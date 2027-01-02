#pragma once

#include <cstdio>
#include <cstring>
#include <string>

#include "kiln-kernels-pq4-2.hpp"

namespace ggml_kiln {

struct alignas(8) ka_dsv4_hc_pre_q8_pq128_t {
    uint64_t x_va;      // 0:  [n_embd, hc, n_tokens]
    uint64_t w_va;      // 8:  [hc, n_tokens] or [n_embd, hc, n_tokens]
    uint64_t dst_va;    // 16: [n_embd, n_tokens]
    uint32_t n_embd;    // 24: multiple of 128
    uint32_t hc;        // 28
    uint32_t gated;     // 32
    float    scale;     // 36
    uint32_t nbx1;      // 40
    uint32_t nbx2;      // 44
    uint32_t nbw0;      // 48
    uint32_t nbw1;      // 52
    uint32_t nbw2;      // 56
    uint32_t nbd1;      // 60
    uint64_t q8_va;     // 64: q8_pq128 output [(n_embd/128)*144 B, n_tokens]
};
static_assert(sizeof(ka_dsv4_hc_pre_q8_pq128_t) == 72, "ka_dsv4_hc_pre_q8_pq128_t size");

struct alignas(8) ka_hc_up_pre_pq4_wmma_t {
    uint64_t w_va;     // 0x00: PQ4_1 [K, 4 * n_embd]
    uint64_t lo_va;    // 0x08: q8_pq128 [K/128 * 144, nt]
    uint64_t xn_va;    // 0x10: F32 [n_embd, 4, nt]
    uint64_t dst_va;   // 0x18: F32 [n_embd, nt]
    uint64_t q8_va;    // 0x20: q8_pq128 [n_embd/128 * 144, nt] (0 = skip inline q8 emit)
    uint32_t K;        // 0x28: multiple of 128
    uint32_t n_embd;   // 0x2c: multiple of 128
    uint32_t nt;       // 0x30: number of tokens M
    uint32_t w_nb1;    // 0x34: bytes per row of w_va
    uint32_t lo_nb1;   // 0x38: bytes per token of lo_va (q8_pq128 stride)
    uint32_t xn_nb1;   // 0x3c: bytes per stream of xn
    uint32_t xn_nb2;   // 0x40: bytes per token of xn
    uint32_t dst_nb1;  // 0x44: bytes per token of dst_va
    uint32_t q8_nb1;   // 0x48: bytes per token of q8_va
    float    scale;    // 0x4c: 1.0f / hc
};
static_assert(sizeof(ka_hc_up_pre_pq4_wmma_t) == 80, "ka_hc_up_pre_pq4_wmma_t size");

struct alignas(8) ka_hc_down_inject_pq4_t {
    uint64_t w_dn_va;      // 0:  PQ4_1/PQ4_2 [K, N_dn]
    uint64_t x_va;         // 8:  q8_pq128/q8_pq128r [K, nt]
    uint64_t lo_dst_va;    // 16: F32 [N_dn, nt]
    uint32_t K_blk;        // 24: K/128 (PQ4_1) or K/256 (PQ4_2)
    uint32_t N_dn;         // 28: down-proj rows
    uint32_t w_dn_nb1;     // 32: w_dn row stride
    uint32_t x_nb1;        // 36: q8_pq row stride
    uint32_t lo_nb1;       // 40: lo_dst row stride
    uint32_t scale_bits;   // 44: f32 scale bits (non-zero -> scale + silu + alt mirror)
    uint64_t alt_dst_va;   // 48: optional hc_lo_bo mirror VA (0 = skip)
    uint64_t w_inj_va;     // 56: PQ4_1/PQ4_2 [K, N_inj]
    uint64_t inj_dst_va;   // 64: F32 [N_inj, nt]
    uint32_t N_inj;        // 72: inject rows
    uint32_t w_inj_nb1;    // 76: w_inj row stride
    uint32_t inj_nb1;      // 80: inj_dst row stride
    uint32_t dn_wgs;       // 84: div_ceil(N_dn, 2)
    uint32_t pad0;         // 88
    uint32_t pad1;         // 92
};
static_assert(sizeof(ka_hc_down_inject_pq4_t) == 96, "ka_hc_down_inject_pq4_t size");

struct alignas(8) ka_hc_mix_fused_pq4_t {
    uint64_t w_dn_va;     // 0x00: PQ4_1 [K, N_dn]
    uint64_t x_q8_va;     // 0x08: q8_pq128 [K, 1]
    uint64_t w_inj_va;    // 0x10: PQ4_1 [K, N_inj]
    uint64_t w_up_va;     // 0x18: PQ4_1 [256, 4*n_embd]
    uint64_t xn_f32_va;   // 0x20: F32 [n_embd, 4]
    uint64_t inj_dst_va;  // 0x28: F32 [N_inj]
    uint64_t pre_dst_va;  // 0x30: F32 [n_embd]
    uint64_t q8_out_va;   // 0x38: optional q8_pq128 [n_embd] (0 = skip)
    uint64_t ws_va;       // 0x40: workspace (0..1023=lo[256], 1028=p1_cnt, 1032=exit_cnt, 1040+=p2_blk_cnts)
    uint64_t silu_dst_va; // 0x48: optional F32 lo[256] (0 = skip)
    uint32_t K_blk;       // 0x50: K / 128 (64 for K=8192)
    uint32_t N_dn;        // 0x54: 256
    uint32_t N_inj;       // 0x58: 4
    uint32_t n_embd;      // 0x5c: 2048
    uint32_t w_dn_nb1;    // 0x60: row bytes of w_dn
    uint32_t w_inj_nb1;   // 0x64: row bytes of w_inj
    uint32_t w_up_nb1;    // 0x68: row bytes of w_up
    uint32_t scale_dn;    // 0x6c: f32 scale bits on hc_down
    uint32_t scale_up;    // 0x70: f32 scale bits on hc_pre (0.25f)
    uint32_t grid_x;      // 0x74: launched grid_x (65)
    uint32_t n_dn_tiles;  // 0x78: ceil((N_dn + N_inj) / 4) = 65
    uint32_t n_up_units;  // 0x7c: n_embd / 32 = 64
};
static_assert(sizeof(ka_hc_mix_fused_pq4_t) == 128, "ka_hc_mix_fused_pq4_t size");

struct alignas(8) ka_mul_mat_id_wsum_k512_t {
    uint64_t src0_va;      // 0:  PQ4_1/PQ4_2 [512, N, n_expert]
    uint64_t src1_va;      // 8:  F32 [512, n_used]
    uint64_t ids_va;       // 16: I32 [n_used]
    uint64_t w_va;         // 24: F32 [n_used]
    uint64_t dst_va;       // 32: F32 [N]
    uint32_t N;            // 40: multiple of 32
    uint32_t n_expert;     // 44
    uint32_t n_used;       // 48
    uint32_t nb01;         // 52: expert row stride
    uint32_t nb02;         // 56: expert matrix stride
    uint32_t nb11;         // 60: src1 slot stride
    uint32_t ids_nb0;      // 64: ids element stride
    uint32_t w_nb0;        // 68: w element stride
    uint32_t pad0;         // 72
    uint32_t pad1;         // 76
};
static_assert(sizeof(ka_mul_mat_id_wsum_k512_t) == 80, "ka_mul_mat_id_wsum_k512_t size");


struct alignas(8) ka_glu_q8_pq128_t {
    uint64_t gate_va;   // 0:  F32 gate [K, n_rows]
    uint64_t up_va;     // 8:  F32 up   [K, n_rows]
    uint64_t dst_va;    // 16: F32 dst  [K, n_rows]
    uint64_t q8_va;     // 24: q8_pq128 output [K/128 * 144 B, n_rows]
    uint32_t n_blocks;  // 32: K / 128
    uint32_t nb_gate;   // 36: gate row stride bytes
    uint32_t nb_up;     // 40: up row stride bytes
    uint32_t nb_dst;    // 44: dst row stride bytes
};
static_assert(sizeof(ka_glu_q8_pq128_t) == 48, "ka_glu_q8_pq128_t size");

struct alignas(8) ka_situ_q8_pq128_t {
    uint64_t gate_va;   // 0:  F32 gate [K, n_rows]
    uint64_t up_va;     // 8:  F32 up   [K, n_rows]
    uint64_t dst_va;    // 16: F32 dst  [K, n_rows]
    uint64_t q8_va;     // 24: optional q8_pq128 output (0 = skip Q8_PQ128)
    uint32_t n_blocks;  // 32: K / 128
    uint32_t nb_gate;   // 36: gate row stride bytes
    uint32_t nb_up;     // 40: up row stride bytes
    uint32_t nb_dst;    // 44: dst row stride bytes
    float    inv_beta;  // 48: 1 / beta
    float    beta;      // 52: beta
    float    inv_lb;    // 56: 1 / lb (0 if lb <= 0)
    float    lb;        // 60: lb     (0 if lb <= 0)
};
static_assert(sizeof(ka_situ_q8_pq128_t) == 64, "ka_situ_q8_pq128_t size");

struct alignas(8) ka_nemochonk_gdn_out_norm_q8_t {
    uint64_t y_va;      // 0x00: F32 strided view [64, h, T]
    uint64_t g_va;      // 0x08: F32 contiguous [64*h, T]
    uint64_t w_va;      // 0x10: F32 contiguous [64*h]
    uint64_t dst_va;    // 0x18: F32 contiguous [64*h, T]
    uint64_t q8_va;     // 0x20: optional q8_pq128 output [h/2 * 144 B, T] (0 = skip)
    uint32_t h;         // 0x28: number of heads (even, e.g. 24)
    uint32_t T;         // 0x2C: n_tokens
    uint32_t y_nb1;     // 0x30: y->nb[1]
    uint32_t y_nb2;     // 0x34: y->nb[2]
    uint32_t g_nb1;     // 0x38: g->nb[1]
    uint32_t dst_nb1;   // 0x3C: dst->nb[1]
    float    eps;       // 0x40: RMSNorm eps
    uint32_t q8_stride; // 0x44: (h/2) * 144
    uint32_t pad0;      // 0x48
    uint32_t pad1;      // 0x4C
};
static_assert(sizeof(ka_nemochonk_gdn_out_norm_q8_t) == 80, "ka_nemochonk_gdn_out_norm_q8_t size");

struct alignas(8) ka_quantize_q8_pq128_t {
    uint64_t x_va;      // 0:  F32 input [K, n_rows]
    uint64_t y_va;      // 8:  q8_pq128 output [K/128 * 144 B, n_rows]
    uint32_t n_blocks;  // 16: K / 128
    uint32_t x_stride;  // 20: input row stride bytes
    uint32_t y_stride;  // 24: output row stride bytes (n_blocks * 144)
    uint32_t n_rows;    // 28: number of rows
};
static_assert(sizeof(ka_quantize_q8_pq128_t) == 32, "ka_quantize_q8_pq128_t size");

struct alignas(8) ka_mul_mat_qkv4_m8_t {
    uint64_t wq_va;      // 0x00
    uint64_t wk_va;      // 0x08
    uint64_t wvc_va;     // 0x10
    uint64_t wvd_va;     // 0x18
    uint64_t x_va;       // 0x20 (q8_pq128)
    uint64_t dstq_va;    // 0x28
    uint64_t dstk_va;    // 0x30
    uint64_t dstvc_va;   // 0x38
    uint64_t dstvd_va;   // 0x40
    uint32_t K_blk;      // 0x48 (K / 128)
    uint32_t nq;         // 0x4C
    uint32_t nk;         // 0x50
    uint32_t nvc;        // 0x54
    uint32_t nvd;        // 0x58
    uint32_t nb01;       // 0x5C
    uint32_t nb11;       // 0x60
    uint32_t M;          // 0x64
    uint32_t dstq_nb1;   // 0x68
    uint32_t dstk_nb1;   // 0x6C
    uint32_t dstvc_nb1;  // 0x70
    uint32_t dstvd_nb1;  // 0x74
    uint32_t pad0;       // 0x78
    uint32_t pad1;       // 0x7C
};
static_assert(sizeof(ka_mul_mat_qkv4_m8_t) == 128, "ka_mul_mat_qkv4_m8_t size");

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
        "  v_mov_b32_dpp v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_mov_b32_dpp v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_mov_b32_dpp v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_mov_b32_dpp v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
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
                                      int s_base, int sc0,
                                      bool is_pq4_2 = false,
                                      bool use_xmask = false) {
    char b[4096];
    if (is_pq4_2) {
        // Pre-FWHT Rademacher sign flips D (contiguous 4-floats/lane Wave32 masks)
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v%d, 0x80000000\n"
            "  s_mov_b32 vcc_lo, 0x8d76bad0\n"
            "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
            "  v_xor_b32_e32 v%d, v%d, v%d\n"
            "  s_mov_b32 vcc_lo, 0xb0917f30\n"
            "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
            "  v_xor_b32_e32 v%d, v%d, v%d\n"
            "  s_mov_b32 vcc_lo, 0xa65a9ccd\n"
            "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
            "  v_xor_b32_e32 v%d, v%d, v%d\n"
            "  s_mov_b32 vcc_lo, 0x9ae890ad\n"
            "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
            "  v_xor_b32_e32 v%d, v%d, v%d\n",
            t0+1,
            t0, t0+1, r0, t0, r0,
            t0, t0+1, r1, t0, r1,
            t0, t0+1, r2, t0, r2,
            t0, t0+1, r3, t0, r3);
        s += b;
    }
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
    // Stages 3..7 (s=4,8,16,32,64) across wave32 lanes via 1-cycle DPP (st=0..1, and st=2..3 when use_xmask) + ds_swizzle
    static const int kStride[5] = { 1, 2, 4, 8, 16 };
    static const char * kSw[5]  = { "0x041f", "0x081f", "0x101f", "0x201f", "0x401f" };
    static const char * kDpp[4] = {
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_xmask:4 row_mask:0xf bank_mask:0xf",
        "row_xmask:8 row_mask:0xf bank_mask:0xf",
    };
    for (int st = 0; st < 5; ++st) {
        const bool do_dpp = (st < 2) || (use_xmask && st < 4);
        std::snprintf(b, sizeof(b),
            "  v_and_b32_e32 v%d, %d, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n",
            t0+4, kStride[st], lane_reg, t0+4);
        s += b;
        if (do_dpp) {
            std::snprintf(b, sizeof(b),
                "  v_mov_b32_dpp v%d, v%d %s\n"
                "  v_mov_b32_dpp v%d, v%d %s\n"
                "  v_mov_b32_dpp v%d, v%d %s\n"
                "  v_mov_b32_dpp v%d, v%d %s\n",
                t0, r0, kDpp[st], t0+1, r1, kDpp[st], t0+2, r2, kDpp[st], t0+3, r3, kDpp[st]);
        } else {
            std::snprintf(b, sizeof(b),
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n",
                t0, r0, kSw[st], t0+1, r1, kSw[st], t0+2, r2, kSw[st], t0+3, r3, kSw[st]);
        }
        s += b;
        std::snprintf(b, sizeof(b),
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
        "  v_max_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_max_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_max_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_max_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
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
        t0, t0, t0,
        t0, t0, t0,
        t0, t0, t0,
        t0, t0, t0,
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
    if (is_pq4_2) {
        std::snprintf(b, sizeof(b),
            "  v_and_b32_e32 v%d, 0xff, v%d\n"
            "  v_and_b32_e32 v%d, 0xff, v%d\n"
            "  v_lshl_or_b32 v%d, v%d, 8, v%d\n"
            "  v_and_b32_e32 v%d, 0xff, v%d\n"
            "  v_lshl_or_b32 v%d, v%d, 16, v%d\n"
            "  v_and_b32_e32 v%d, 0xff, v%d\n"
            "  v_lshl_or_b32 v%d, v%d, 24, v%d\n"
            "  global_store_b32 v%d, v%d, s[%d:%d]\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n"
            "  s_and_saveexec_b32 s%d, vcc_lo\n"
            "  global_store_b32 v%d, v%d, s[%d:%d] offset:128\n"
            "  s_mov_b32 exec_lo, s%d\n",
            t0, r0, t0+1, r1, t0, t0+1, t0,
            t0+1, r2, t0, t0+1, t0,
            t0+1, r3, t0, t0+1, t0,
            v_off, t0, s_base, s_base+1,
            lane_reg, sc0,
            v_off, t0+4, s_base, s_base+1, sc0);
        s += b;
        return;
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
        "  v_mov_b32_dpp v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_mov_b32_dpp v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_mov_b32_dpp v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_mov_b32_dpp v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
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
inline void append_quantize_f32_to_q8_pq128(std::string & s, bool is_pq4_2 = false) {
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
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 12, 0, 6, 16, is_pq4_2);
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

inline const char * pq4_1_nt_hint(bool is_gfx12) {
    static const bool gfx12_no_nt = (std::getenv("GGML_KILN_GFX12_NO_NT") != nullptr);
    return is_gfx12 ? (gfx12_no_nt ? "" : " th:TH_LOAD_NT") : " slc";
}

inline const char * pq4_1_stream_nt_hint(bool is_gfx12) {
    static const bool gfx12_no_nt = (std::getenv("GGML_KILN_GFX12_NO_NT") != nullptr);
    return is_gfx12 ? (gfx12_no_nt ? "" : " th:TH_LOAD_NT") : " slc";
}

// Shared double-buffered 2-row/wave body for mul_mat_w32_pq4_1_q8_r2, mul_mat_qkv3_pq4_1_q8_r2, mul_mat_glu_pq4_1_q8.
// Expects: s[8:9]=row0 ptr, s[10:11]=row1 ptr, s[34:35]=x_q8_pq ptr, s[30:31]=dst ptr,
//          s16=K_blk (K/128), s17=N, s28=r0, v0=lane(0..31).
inline void emit_pq4_1_q8_r2_body(std::string & s, const std::string & pfx, bool is_glu = false, bool has_scale_silu = false, bool is_gfx12 = false) {
    const char * nt = pq4_1_nt_hint(is_gfx12);
    auto emit_load_x = [&]() {
        s +=
            "  global_load_b128 v[16:19], v9, s[34:35]\n"
            "  global_load_b128 v[20:23], v9, s[34:35] offset:64\n"
            "  global_load_b64  v[24:25], v8, s[34:35] offset:128\n";
    };
    auto emit_load_w = [&](int base) {
        char b[320];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v7, s[8:9]%s\n"
            "  global_load_u16  v%d,      v6, s[8:9]%s\n"
            "  global_load_b128 v[%d:%d], v7, s[10:11]%s\n"
            "  global_load_u16  v%d,      v6, s[10:11]%s\n",
            base, base + 3, nt, base + 4, nt,
            base + 8, base + 11, nt, base + 12, nt);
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

    s += pfx + "reduce:\n"
        "  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
        "  ds_swizzle_b32 v64, v1 offset:0x401f\n"
        "  ds_swizzle_b32 v65, v2 offset:0x401f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_f32_e32 v1, v1, v64\n"
        "  v_add_f32_e32 v2, v2, v65\n";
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
            "  s_branch " + pfx + "altchk\n"
            + pfx + "st1:\n"
            "  global_store_b32 v10, v1, s[30:31]\n"
            + pfx + "altchk:\n";
        if (has_scale_silu) {
            s +=
                "  s_cmp_eq_u32 s23, 0\n"
                "  s_cbranch_scc1 " + pfx + "exit\n"
                "  s_or_b32 s32, s42, s43\n"
                "  s_cmp_eq_u32 s32, 0\n"
                "  s_cbranch_scc1 " + pfx + "exit\n"
                "  s_lshl_b32 s32, s17, 2\n"
                "  s_mul_i32  s33, s3, s32\n"
                "  s_lshl_b32 s32, s28, 2\n"
                "  s_add_u32  s32, s32, s33\n"
                "  s_add_u32  s42, s42, s32\n"
                "  s_addc_u32 s43, s43, 0\n"
                "  s_cmp_lt_u32 s25, s17\n"
                "  s_cbranch_scc0 " + pfx + "alt1\n"
                "  global_store_b64 v10, v[1:2], s[42:43]\n"
                "  s_branch " + pfx + "exit\n"
                + pfx + "alt1:\n"
                "  global_store_b32 v10, v1, s[42:43]\n";
        }
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}

// 3. mul_mat_w32_pq4_1_q8_r2: ka_mul_mat_vec4_t (wg=128, gx=div_ceil(N,8), gy=M, gz=B)
inline void append_mul_mat_w32_pq4_1_q8_r2(std::string & s, bool is_gfx12 = false) {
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
    emit_pq4_1_q8_r2_body(s, ".Lmmpq4r2_", false, false, is_gfx12);
}

// 3a. mul_mat_w32_pq4_1_q8_r4_nt: ka_mul_mat_vec4_t (wg=128, gx=div_ceil(N,16), gy=M, gz=B)
//     4 rows/wave (16 rows/WG) with non-temporal W loads (slc/TH_LOAD_NT) for huge streaming
//     projections (N >= 16384, e.g. output.weight 262 MB): 2x fewer X reads, zero 32 MB MALL thrash!
inline void append_mul_mat_w32_pq4_1_q8_r4_nt(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_1_stream_nt_hint(is_gfx12);
    auto emit_load_x = [&]() {
        s +=
            "  global_load_b128 v[16:19], v9, s[34:35]\n"
            "  global_load_b128 v[20:23], v9, s[34:35] offset:64\n"
            "  global_load_b64  v[24:25], v8, s[34:35] offset:128\n";
    };
    auto emit_load_w01 = [&]() {
        char b[320];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[32:35], v7, s[8:9]%s\n"
            "  global_load_u16  v36,      v6, s[8:9]%s\n"
            "  global_load_b128 v[40:43], v7, s[10:11]%s\n"
            "  global_load_u16  v44,      v6, s[10:11]%s\n",
            nt, nt, nt, nt);
        s += b;
    };
    auto emit_load_w23 = [&]() {
        char b[320];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[48:51], v7, s[12:13]%s\n"
            "  global_load_u16  v52,      v6, s[12:13]%s\n"
            "  global_load_b128 v[56:59], v7, s[14:15]%s\n"
            "  global_load_u16  v60,      v6, s[14:15]%s\n",
            nt, nt, nt, nt);
        s += b;
    };

    s += R"ASM(
.kernel mul_mat_w32_pq4_1_q8_r4_nt
  .workgroup_id x y z
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va(8:9), src1_va(10:11)
  s_load_b64  s[30:31], s[0:1], 0x10      ; dst_va(30:31)
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk(16), N(17)
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01(20), nb11(21), nb1(22), pad(23)
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02(40), nb12(41), nb2(42), r2(43)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  4                ; tgid_x * 16
  s_lshl_b32   s29, s29, 2                ; wave * 4
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmpq4r4nt_exit

  ; Batch s4 (ne2) offset if s4 != 0
  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmpq4r4nt_nob
  s_mov_b32    s24, 0
  s_mov_b32    s25, s4
.Lmmpq4r4nt_bdiv:
  s_cmp_lt_u32 s25, s43
  s_cbranch_scc1 .Lmmpq4r4nt_bdone
  s_sub_u32    s25, s25, s43
  s_add_u32    s24, s24, 1
  s_branch     .Lmmpq4r4nt_bdiv
.Lmmpq4r4nt_bdone:
  s_mul_i32    s32, s24, s40
  s_mul_hi_u32 s33, s24, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s4,  s41
  s_mul_hi_u32 s33, s4,  s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4,  s42
  s_mul_hi_u32 s33, s4,  s42
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
.Lmmpq4r4nt_nob:

  ; x ptr -> s[34:35]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  ; dst ptr -> s[30:31]
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 4 clamped row pointers -> s[8:9], s[10:11], s[12:13], s[14:15]
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 3
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33

  s_add_u32    s25, s28, 2
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33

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

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v10, 0
  v_lshrrev_b32_e32 v5, 2, v0             ; blk_id (0..7)
  v_and_b32_e32     v11, 3, v0            ; sub (0..3)
  v_mul_lo_u32      v6, v5, 66            ; dr_off
  v_lshlrev_b32_e32 v7, 4, v11
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7            ; qs_off
  v_mul_lo_u32      v8, v5, 144           ; x meta off
  v_lshlrev_b32_e32 v9, 4, v11
  v_add_nc_u32_e32  v9, v8, v9            ; x_lo off
  s_mov_b32  s60, 0x0f0f0f0f
  s_lshr_b32 s56, s16, 3                  ; n_full = K_blk / 8
  s_and_b32  s57, s16, 7                  ; tail_blks = K_blk & 7
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lmmpq4r4nt_tail
)ASM";
    emit_load_x();
    emit_load_w01();
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         ".Lmmpq4r4nt_lp:\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += "  s_add_u32  s8,  s8,  528\n"
         "  s_addc_u32 s9,  s9,  0\n"
         "  s_add_u32  s10, s10, 528\n"
         "  s_addc_u32 s11, s11, 0\n"
         "  s_cmp_eq_u32 s56, 0\n"
         "  s_cbranch_scc1 .Lmmpq4r4nt_last23\n";
    emit_load_w01();
    s += "  s_waitcnt vmcnt(4)\n";
    emit_pq4_1_q8_row(s, 48, 52, 3);
    emit_pq4_1_q8_row(s, 56, 60, 4);
    s += "  s_add_u32  s12, s12, 528\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 528\n"
         "  s_addc_u32 s15, s15, 0\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n";
    emit_load_x();
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         "  s_branch .Lmmpq4r4nt_lp\n"
         ".Lmmpq4r4nt_last23:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 48, 52, 3);
    emit_pq4_1_q8_row(s, 56, 60, 4);
    s += "  s_add_u32  s12, s12, 528\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 528\n"
         "  s_addc_u32 s15, s15, 0\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n"
         ".Lmmpq4r4nt_tail:\n"
         "  s_cmp_eq_u32 s57, 0\n"
         "  s_cbranch_scc1 .Lmmpq4r4nt_reduce\n"
         "  s_sub_u32 s58, s57, 1\n"
         "  v_min_u32_e32 v12, s58, v5\n"
         "  v_mul_lo_u32      v6, v12, 66\n"
         "  v_lshlrev_b32_e32 v7, 4, v11\n"
         "  v_add_nc_u32_e32  v7, 2, v7\n"
         "  v_add_nc_u32_e32  v7, v6, v7\n"
         "  v_mul_lo_u32      v8, v12, 144\n"
         "  v_lshlrev_b32_e32 v9, 4, v11\n"
         "  v_add_nc_u32_e32  v9, v8, v9\n";
    emit_load_x();
    emit_load_w01();
    emit_load_w23();
    s += "  s_waitcnt vmcnt(0)\n"
         "  v_mov_b32_e32 v26, 0\n"
         "  v_mov_b32_e32 v27, 0\n"
         "  v_mov_b32_e32 v28, 0\n"
         "  v_mov_b32_e32 v29, 0\n";
    emit_pq4_1_q8_row(s, 32, 36, 26);
    emit_pq4_1_q8_row(s, 40, 44, 27);
    emit_pq4_1_q8_row(s, 48, 52, 28);
    emit_pq4_1_q8_row(s, 56, 60, 29);
    s += "  v_cmp_gt_u32_e32 vcc_lo, s57, v5\n"
         "  v_cndmask_b32_e32 v26, 0, v26, vcc_lo\n"
         "  v_cndmask_b32_e32 v27, 0, v27, vcc_lo\n"
         "  v_cndmask_b32_e32 v28, 0, v28, vcc_lo\n"
         "  v_cndmask_b32_e32 v29, 0, v29, vcc_lo\n"
         "  v_add_f32_e32 v1, v1, v26\n"
         "  v_add_f32_e32 v2, v2, v27\n"
         "  v_add_f32_e32 v3, v3, v28\n"
         "  v_add_f32_e32 v4, v4, v29\n"
         ".Lmmpq4r4nt_reduce:\n"
         "  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
         "  ds_swizzle_b32 v64, v1 offset:0x401f\n"
         "  ds_swizzle_b32 v65, v2 offset:0x401f\n"
         "  ds_swizzle_b32 v66, v3 offset:0x401f\n"
         "  ds_swizzle_b32 v67, v4 offset:0x401f\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_add_f32_e32 v1, v1, v64\n"
         "  v_add_f32_e32 v2, v2, v65\n"
         "  v_add_f32_e32 v3, v3, v66\n"
         "  v_add_f32_e32 v4, v4, v67\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s40, vcc_lo\n"
         "  s_cbranch_execz .Lmmpq4r4nt_exit\n"
         "  s_add_u32 s25, s28, 3\n"
         "  s_cmp_lt_u32 s25, s17\n"
         "  s_cbranch_scc0 .Lmmpq4r4nt_sttail\n"
         "  global_store_b128 v10, v[1:4], s[30:31]\n"
         "  s_branch .Lmmpq4r4nt_exit\n"
         ".Lmmpq4r4nt_sttail:\n"
         "  global_store_b32 v10, v1, s[30:31]\n"
         "  s_add_u32 s25, s28, 1\n"
         "  s_cmp_lt_u32 s25, s17\n"
         "  s_cbranch_scc0 .Lmmpq4r4nt_exit\n"
         "  global_store_b32 v10, v2, s[30:31] offset:4\n"
         "  s_add_u32 s25, s28, 2\n"
         "  s_cmp_lt_u32 s25, s17\n"
         "  s_cbranch_scc0 .Lmmpq4r4nt_exit\n"
         "  global_store_b32 v10, v3, s[30:31] offset:8\n"
         ".Lmmpq4r4nt_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// 3a2. mul_mat_w32_r1_q8_0_dp4a: ka_mul_mat_vec4_t (wg=128, gx=div_ceil(N,4), gy=M, gz=B)
//      1 row/wave (4 rows/WG), 0 LDS, 0 barrier, .vgprs 32 (256 waves on N=256 router -> 6.4 waves/CU!)
//      Reads pre-quantized Q8_16 directly from Wave-1 hc_up_gate_mean_pq4_{1,2}_q8_q8out!
inline void append_mul_mat_w32_r1_q8_0_dp4a(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_r1_q8_0_dp4a
  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va(8:9), src1_va(10:11)
  s_load_b64  s[30:31], s[0:1], 0x10      ; dst_va(30:31)
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk(16 = K/32), N(17)
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01(20), nb11(21), nb1(22), pad(23)
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02(40), nb12(41), nb2(42), r2(43)
  v_lshrrev_b32_e32 v2, 5, v0             ; wave (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29              ; row = tgid_x*4 + wave
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmr1q8dp4a_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmr1q8dp4a_nob
  s_mov_b32    s24, 0
  s_mov_b32    s25, s4
.Lmmr1q8dp4a_bdiv:
  s_cmp_lt_u32 s25, s43
  s_cbranch_scc1 .Lmmr1q8dp4a_bdone
  s_sub_u32    s25, s25, s43
  s_add_u32    s24, s24, 1
  s_branch     .Lmmr1q8dp4a_bdiv
.Lmmr1q8dp4a_bdone:
  s_mul_i32    s32, s24, s40
  s_mul_hi_u32 s33, s24, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s4,  s41
  s_mul_hi_u32 s33, s4,  s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4,  s42
  s_mul_hi_u32 s33, s4,  s42
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
.Lmmr1q8dp4a_nob:

  ; x ptr -> s[34:35]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  ; dst ptr -> s[30:31]
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; w row ptr -> s[8:9]
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v10, 0
  v_lshrrev_b32_e32 v3, 3, v0             ; blk32 (0..3)
  v_and_b32_e32     v7, 7, v0             ; sub (0..7)
  v_mul_lo_u32      v6, v3, 34            ; w d_off
  v_lshlrev_b32_e32 v7, 2, v7
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7            ; w qs_off

  v_lshrrev_b32_e32 v9, 2, v0             ; b16 (0..7)
  v_mul_lo_u32      v9, v9, 24
  v_and_b32_e32     v11, 3, v0
  v_lshlrev_b32_e32 v11, 2, v11
  v_add_nc_u32_e32  v5, v9, v11           ; x qs_off
  v_add_nc_u32_e32  v8, 16, v9            ; x d_off

  s_and_b32         s25, s16, 0xfffffff8  ; K_8 = K_blk & ~7
  s_mov_b32         s26, 0
.Lmmr1q8dp4a_loop8:
  s_cmp_lt_u32 s26, s25
  s_cbranch_scc0 .Lmmr1q8dp4a_tail4
  global_load_b32  v12, v5, s[34:35]
  global_load_b32  v13, v8, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  global_load_b32  v14, v5, s[34:35] offset:192
  global_load_b32  v15, v8, s[34:35] offset:192
  global_load_u16  v18, v6, s[8:9]   offset:136
  global_load_b32  v19, v7, s[8:9]   offset:136
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16_e32 v16, v16
  v_dot4_i32_iu8    v20, v17, v12, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v20, v20
  v_mul_f32_e32     v16, v16, v13
  v_fmac_f32_e32    v1,  v16, v20
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v18, v18
  v_dot4_i32_iu8    v20, v19, v14, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v20, v20
  v_mul_f32_e32     v18, v18, v15
  v_fmac_f32_e32    v1,  v18, v20
  v_add_nc_u32_e32 v6, 272, v6
  v_add_nc_u32_e32 v7, 272, v7
  v_add_nc_u32_e32 v5, 384, v5
  v_add_nc_u32_e32 v8, 384, v8
  v_add_nc_u32_e32 v3, 8,   v3
  s_add_u32        s26, s26, 8
  s_branch .Lmmr1q8dp4a_loop8

.Lmmr1q8dp4a_tail4:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lmmr1q8dp4a_reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v3
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lmmr1q8dp4a_tnext
  global_load_b32  v12, v5, s[34:35]
  global_load_b32  v13, v8, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  v_dot4_i32_iu8    v20, v17, v12, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v20, v20
  v_mul_f32_e32     v16, v16, v13
  v_fmac_f32_e32    v1,  v16, v20
.Lmmr1q8dp4a_tnext:
  s_mov_b32 exec_lo, s27
  v_add_nc_u32_e32 v6, 136, v6
  v_add_nc_u32_e32 v7, 136, v7
  v_add_nc_u32_e32 v5, 192, v5
  v_add_nc_u32_e32 v8, 192, v8
  v_add_nc_u32_e32 v3, 4,   v3
  s_add_u32        s26, s26, 4
  s_branch .Lmmr1q8dp4a_tail4

.Lmmr1q8dp4a_reduce:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v12, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v12
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lmmr1q8dp4a_exit
  global_store_b32 v10, v1, s[30:31]
.Lmmr1q8dp4a_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 3b. mul_mat_w32_pq4_1_q8_r2_w1: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=M, gz=B)
//     1-wave/WG (2 rows/WG) for medium-N (N=128..256, e.g. hc_down K=8192 N=256): 128 WGs across 40 CUs,
//     100% active lanes, ZERO s_barrier, ZERO LDS, 2x fewer x reads, full double-buffered K-prefetch!
inline void append_mul_mat_w32_pq4_1_q8_r2_w1(std::string & s, bool is_gfx12 = false) {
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
    emit_pq4_1_q8_r2_body(s, ".Lmmpq4r2w1_", false, true, is_gfx12);
}

// 4. mul_mat_qkv3_pq4_1_q8_r2: ka_mul_mat_qkv3_t (wg=128, gx=g0+g1+g2)
inline void append_mul_mat_qkv3_pq4_1_q8_r2(std::string & s, bool is_gfx12 = false) {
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
    emit_pq4_1_q8_r2_body(s, ".Lmmqkv3pq_", false, false, is_gfx12);
}

// 4b. mul_mat_qkv4_pq4_1_q8_r2: ka_mul_mat_qkv4_t (wg=128, gx=g0+g1+g2+g3, supports 2/3/4 outputs via nvc/nvd=0!)
inline void append_mul_mat_qkv4_pq4_1_q8_r2(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_pq4_1_q8_r2
  .workgroup_id x
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x00      ; wq(4:5), wk(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wvc(8:9), wvd(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; x(12:13), dstq(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; dstk(16:17), dstvc(18:19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; dstvd(20:21), K_blk(22), nq(23)
  s_load_b128 s[36:39], s[0:1], 0x50      ; nk(36), nvc(37), nvd(38), nb01(39)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_mov_b64  s[34:35], s[12:13]           ; x_va
  s_add_u32  s24, s23, 7
  s_lshr_b32 s24, s24, 3                  ; g0 = ceil(nq/8)
  s_add_u32  s25, s36, 7
  s_lshr_b32 s25, s25, 3
  s_add_u32  s25, s24, s25                ; g0 + g1
  s_add_u32  s26, s37, 7
  s_lshr_b32 s26, s26, 3
  s_add_u32  s26, s25, s26                ; g0 + g1 + g2

  s_cmp_lt_u32 s2, s24
  s_cbranch_scc1 .Lmmqkv4pq_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lmmqkv4pq_sel1
  s_cmp_lt_u32 s2, s26
  s_cbranch_scc1 .Lmmqkv4pq_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[30:31], s[20:21]
  s_mov_b32  s17,      s38
  s_sub_u32  s28,      s2, s26
  s_branch   .Lmmqkv4pq_go
.Lmmqkv4pq_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s23
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv4pq_go
.Lmmqkv4pq_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s36
  s_sub_u32  s28,      s2, s24
  s_branch   .Lmmqkv4pq_go
.Lmmqkv4pq_sel2:
  s_mov_b64  s[30:31], s[18:19]
  s_mov_b32  s17,      s37
  s_sub_u32  s28,      s2, s25

.Lmmqkv4pq_go:
  s_mov_b32    s16, s22
  s_mov_b32    s20, s39
  s_lshl_b32   s28, s28, 3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv4pq_exit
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
    emit_pq4_1_q8_r2_body(s, ".Lmmqkv4pq_", false, false, is_gfx12);
}

// 5. mul_mat_glu_pq4_1_q8: ka_mul_mat_glu_t (wg=128, gx=div_ceil(N,4), gy=M)
inline void append_mul_mat_glu_pq4_1_q8(std::string & s, bool is_gfx12 = false) {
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
    emit_pq4_1_q8_r2_body(s, ".Lmmglupq_", true, false, is_gfx12);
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
inline void append_hc_up_gate_mean_pq4_1_q8(std::string & s, bool is_gfx12 = false) {
    const std::string nt(pq4_1_nt_hint(is_gfx12));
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
)ASM";
    s += "  global_load_b128 v[32:35], v58, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[8:9]" + nt + "\n"
         "  global_load_b128 v[40:43], v58, s[10:11]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[10:11]" + nt + "\n"
         "  global_load_b128 v[48:51], v58, s[48:49]" + nt + "\n"
         "  global_load_u16  v52,      v57, s[48:49]" + nt + "\n";
    s += R"ASM(  global_load_b128 v[26:29], v62, s[22:23] ; xn[c, j0..j3]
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
    s += "  global_load_b128 v[32:35], v58, s[50:51]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[50:51]" + nt + "\n"
         "  s_waitcnt vmcnt(6)\n";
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
//     16 waves/WG x 8 cols/wave = 128 cols/WG; Wave 0 writes q8_pq128 & Wave 1 writes Q8_16 (24 B/16 elems) in parallel!
inline void append_hc_up_gate_mean_pq4_1_q8_q8out(std::string & s, bool is_gfx12 = false) {
    const std::string nt(pq4_1_nt_hint(is_gfx12));
    auto emit_stream_acc = [&](int q0, int dreg, int s_w, int v_xn, bool first) {
        char sb[1024];
        s += "  v_mov_b32_e32 v2, 0\n";
        emit_pq4_1_q8_row(s, q0, dreg, 2);
        std::snprintf(sb, sizeof(sb),
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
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

  s_or_b32     s44, s14, s15
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupqf_const_w
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[56:59], s[44:45], 0x0    ; w_vec[0..3] in SGPRs!
  s_branch     .Lhcupqf_w_done
.Lhcupqf_const_w:
  s_mov_b32    s56, s21
  s_mov_b32    s57, s21
  s_mov_b32    s58, s21
  s_mov_b32    s59, s21
.Lhcupqf_w_done:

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
)ASM";
    s += "  global_load_b128 v[32:35], v58, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[8:9]" + nt + "\n"
         "  global_load_b128 v[40:43], v58, s[10:11]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[10:11]" + nt + "\n"
         "  global_load_b128 v[48:51], v58, s[48:49]" + nt + "\n"
         "  global_load_u16  v52,      v57, s[48:49]" + nt + "\n";
    s += R"ASM(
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
    s += "  global_load_b128 v[32:35], v58, s[50:51]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[50:51]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(40, 44, 57, 27, false);
    s += R"ASM(  s_add_u32  s8,  s8,  s46
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s46
  s_addc_u32 s11, s11, 0
  s_add_u32  s48, s48, s46
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, s46
  s_addc_u32 s51, s51, 0
)ASM";
    s += "  global_load_b128 v[40:43], v58, s[8:9]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[8:9]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(48, 52, 58, 28, false);
    s += "  global_load_b128 v[48:51], v58, s[10:11]" + nt + "\n"
         "  global_load_u16  v52,      v57, s[10:11]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(32, 36, 59, 29, false);
    s += R"ASM(  global_load_b32  v26, v62, s[22:23] offset:16
  global_load_b32  v27, v62, s[62:63] offset:16
  global_load_b32  v28, v62, s[64:65] offset:16
  global_load_b32  v29, v62, s[66:67] offset:16
)ASM";
    s += "  global_load_b128 v[32:35], v58, s[48:49]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[48:49]" + nt + "\n";
    s += R"ASM(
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
    s += "  global_load_b128 v[40:43], v58, s[50:51]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[50:51]" + nt + "\n";
    emit_stream_acc(48, 52, 57, 27, false);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_stream_acc(32, 36, 58, 28, false);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_stream_acc(40, 44, 59, 29, false);

    s += R"ASM(  s_load_b64   s[46:47], s[0:1], 0x40
  s_load_b32   s52,      s[0:1], 0x48
  s_load_b64   s[54:55], s[0:1], 0x50
  s_load_b32   s53,      s[0:1], 0x58
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31] offset:16
  v_add_nc_u32_e32 v3, v68, v62
  ds_store_b32 v3, v1 offset:528
  s_mov_b32 exec_lo, s42
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_or_b32     s45, s54, s55
  s_or_b32     s44, s44, s45
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupqf_exit
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lhcupqf_w0
  s_cmp_eq_u32 s29, 1
  s_cbranch_scc0 .Lhcupqf_exit

  ; Wave 1: quantize 128 floats from LDS[512..1023] -> 8 Q8_16 blocks (192 B: [16B qs, f32 d, f32 s_div4] x 8)
  s_or_b32     s44, s54, s55
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupqf_exit
  s_mov_b32    s46, s54
  s_mov_b32    s47, s55
  s_mul_i32    s44, s3, s53
  s_mul_hi_u32 s45, s3, s53
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45
  s_mul_i32    s44, s2, 192
  s_mul_hi_u32 s45, s2, 192
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45
  v_lshlrev_b32_e32 v1, 4, v0
  ds_load_b128 v[4:7], v1 offset:512
  v_lshrrev_b32_e32 v18, 2, v0            ; blk16 = lane >> 2 (0..7)
  v_mul_lo_u32      v18, v18, 24          ; blk16 * 24
  v_and_b32_e32     v19, 3, v0            ; sub4 = lane & 3 (0..3)
  v_lshl_add_u32    v18, v19, 2, v18      ; blk16 * 24 + sub4 * 4
  s_mov_b32 s54, 0x7fffffff
  s_mov_b32 s55, 0x3c010204
  s_mov_b32 s56, 0x42fe0000
  s_mov_b32 s57, -127
  s_mov_b32 s58, 127
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v8,  s54, v4
  v_and_b32_e32 v9,  s54, v5
  v_max_f32_e32 v8,  v8,  v9
  v_and_b32_e32 v9,  s54, v6
  v_max_f32_e32 v8,  v8,  v9
  v_and_b32_e32 v9,  s54, v7
  v_max_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v4,  v5
  v_add_f32_e32 v11, v6,  v7
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v9,  v8  offset:0x081f
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v9,  v8  offset:0x041f
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v8,  v8,  v9              ; block16 amax
  v_add_f32_e32 v10, v10, v11             ; block16 sum
  v_mul_f32_e32 v12, s55, v8              ; d = amax / 127.0f
  v_mul_f32_e32 v13, 0x3e800000, v10      ; s_div4 = sum * 0.25f
  v_rcp_f32_e32 v9,  v8
  v_mul_f32_e32 v9,  s56, v9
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
  v_and_b32_e32 v14, 0xff, v4
  v_and_b32_e32 v15, 0xff, v5
  v_lshl_or_b32 v14, v15, 8, v14
  v_and_b32_e32 v15, 0xff, v6
  v_lshl_or_b32 v14, v15, 16, v14
  v_and_b32_e32 v15, 0xff, v7
  v_lshl_or_b32 v14, v15, 24, v14
  global_store_b32 v18, v14, s[46:47]
  v_cmp_eq_u32_e32 vcc_lo, 0, v19
  s_and_saveexec_b32 s59, vcc_lo
  global_store_b64 v18, v[12:13], s[46:47] offset:16
  s_mov_b32 exec_lo, s59
  s_branch .Lhcupqf_exit

.Lhcupqf_w0:
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupqf_exit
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

// 7c. hc_up_gate_mean_pq4_1_q8_q8out_gx64: ka_hc_up_gate_mean_t (wg=128, gx=div_ceil(n_embd,32), gy=nt, lds=288 B)
//     4 waves/WG (32 cols/WG) -> gx=64 WGs for n_embd=2048 (saturates all 40 CUs vs 16 WGs in wg=512!).
//     Last of the 4 WGs per 128-col block (atomic counter in q8_1_va) immediately emits q8_pq128 from GL2!
inline void append_hc_up_gate_mean_pq4_1_q8_q8out_gx64(std::string & s, bool is_gfx12 = false) {
    if (is_gfx12) return;
    const std::string nt(pq4_1_nt_hint(is_gfx12));
    auto emit_stream_acc = [&](int q0, int dreg, int s_w, int v_xn, bool first) {
        char sb[1024];
        s += "  v_mov_b32_e32 v2, 0\n";
        emit_pq4_1_q8_row(s, q0, dreg, 2);
        std::snprintf(sb, sizeof(sb),
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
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
.kernel hc_up_gate_mean_pq4_1_q8_q8out_gx64
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 288
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va(8:9), lo_f32_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va(12:13), w_va(14:15)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lhcupgx_skip_lold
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
.Lhcupgx_skip_lold:

  s_or_b32     s44, s14, s15
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupgx_const_w
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[56:59], s[44:45], 0x0
  s_branch     .Lhcupgx_w_done
.Lhcupgx_const_w:
  s_mov_b32    s56, s21
  s_mov_b32    s57, s21
  s_mov_b32    s58, s21
  s_mov_b32    s59, s21
.Lhcupgx_w_done:

  s_lshl_b32   s28, s2,  5                ; tgid_x * 32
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
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s38, s16, s17
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  0
  s_add_u32    s48, s10, s38
  s_addc_u32   s49, s11, 0
  s_add_u32    s50, s48, s38
  s_addc_u32   s51, s49, 0

  v_lshrrev_b32_e32 v59, 3, v0
  v_and_b32_e32     v60, 7, v0
  v_lshrrev_b32_e32 v61, 2, v60
  v_and_b32_e32     v62, 3, v60
  v_mul_lo_u32      v57, v59, s17
  v_mul_lo_u32      v63, v61, 66
  v_add_nc_u32_e32  v57, v57, v63
  v_lshlrev_b32_e32 v58, 4, v62
  v_add_nc_u32_e32  v58, 2, v58
  v_add_nc_u32_e32  v58, v57, v58
  v_lshlrev_b32_e32 v62, 2, v59

  s_waitcnt vmcnt(0)
  global_load_b32  v26, v62, s[22:23]
  global_load_b32  v27, v62, s[62:63]
  global_load_b32  v28, v62, s[64:65]
  global_load_b32  v29, v62, s[66:67]
)ASM";
    s += "  global_load_b128 v[32:35], v58, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[8:9]" + nt + "\n"
         "  global_load_b128 v[40:43], v58, s[10:11]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[10:11]" + nt + "\n"
         "  global_load_b128 v[48:51], v58, s[48:49]" + nt + "\n"
         "  global_load_u16  v52,      v57, s[48:49]" + nt + "\n";
    s += R"ASM(
  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lhcupgx_after_q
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
.Lhcupgx_after_q:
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
  s_waitcnt lgkmcnt(0)

  ; ---- Pass 0: j0..j3 ----
  s_waitcnt vmcnt(4)
)ASM";
    emit_stream_acc(32, 36, 56, 26, true);
    s += "  global_load_b128 v[32:35], v58, s[50:51]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[50:51]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(40, 44, 57, 27, false);
    s += R"ASM(  s_add_u32  s8,  s8,  s46
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s46
  s_addc_u32 s11, s11, 0
  s_add_u32  s48, s48, s46
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, s46
  s_addc_u32 s51, s51, 0
)ASM";
    s += "  global_load_b128 v[40:43], v58, s[8:9]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[8:9]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(48, 52, 58, 28, false);
    s += "  global_load_b128 v[48:51], v58, s[10:11]" + nt + "\n"
         "  global_load_u16  v52,      v57, s[10:11]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(32, 36, 59, 29, false);
    s += R"ASM(  global_load_b32  v26, v62, s[22:23] offset:16
  global_load_b32  v27, v62, s[62:63] offset:16
  global_load_b32  v28, v62, s[64:65] offset:16
  global_load_b32  v29, v62, s[66:67] offset:16
)ASM";
    s += "  global_load_b128 v[32:35], v58, s[48:49]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[48:49]" + nt + "\n";
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31] glc
  s_mov_b32 exec_lo, s42

  ; ---- Pass 1: j4..j7 ----
  s_waitcnt vmcnt(2)
)ASM";
    emit_stream_acc(40, 44, 56, 26, true);
    s += "  global_load_b128 v[40:43], v58, s[50:51]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[50:51]" + nt + "\n";
    emit_stream_acc(48, 52, 57, 27, false);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_stream_acc(32, 36, 58, 28, false);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_stream_acc(40, 44, 59, 29, false);

    s += R"ASM(  s_load_b64   s[46:47], s[0:1], 0x40     ; q8_va
  s_load_b32   s52,      s[0:1], 0x48     ; q8_nb1
  s_load_b64   s[54:55], s[0:1], 0x50     ; sync_va (via q8_1_va)
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31] offset:16 glc dlc
  s_mov_b32 exec_lo, s42
  s_waitcnt_vscnt null, 0
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupgx_exit
  s_or_b32     s45, s54, s55
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lhcupgx_exit
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lhcupgx_exit

  ; Wave 0: atomic_add on sync_va[(s3*(n_embd>>7) + (s2>>2)) * 4]
  s_lshr_b32   s56, s16, 7                ; n_blk128
  s_lshr_b32   s57, s2,  2                ; blk_128 = tgid_x >> 2
  s_mul_i32    s58, s3,  s56
  s_add_u32    s58, s58, s57
  s_lshl_b32   s58, s58, 2                ; byte offset in sync_va
  v_mov_b32_e32 v1, s58
  v_mov_b32_e32 v2, 1
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  global_atomic_add_u32 v3, v1, v2, s[54:55] glc
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s42
  v_readfirstlane_b32 s59, v3
  s_cmp_eq_u32 s59, 3
  s_cbranch_scc0 .Lhcupgx_exit

  ; 4th and last WG of this 128-col block: reset counter to 0 and emit q8_pq128 from GL2!
  v_mov_b32_e32 v2, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v1, v2, s[54:55] glc dlc
  s_waitcnt_vscnt null, 0
  s_mov_b32 exec_lo, s42

  s_and_b32    s58, s2, 3
  s_lshl_b32   s58, s58, 7                ; (tgid_x & 3) * 128 B
  s_sub_u32    s30, s30, s58
  s_subb_u32   s31, s31, 0                ; dst_blk128_va

  s_mul_i32    s44, s3, s52
  s_mul_hi_u32 s45, s3, s52
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45
  s_mul_i32    s44, s57, 144
  s_mul_hi_u32 s45, s57, 144
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45

  v_lshlrev_b32_e32 v1,  4, v0
  v_lshlrev_b32_e32 v12, 2, v0
  global_load_b128  v[4:7], v1, s[30:31] glc dlc
  s_waitcnt vmcnt(0)
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 16, 12, 0, 46, 54);
    s += R"ASM(.Lhcupgx_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 8. mul_mat_w32_pq4_1_k512_r4_lds (upgraded to 8 rows/wave = 32 rows/WG, gx=div_ceil(N,32), full 4-pair prefetch at .vgprs 72!)
inline void append_mul_mat_w32_pq4_1_k512_r4_lds(std::string & s, bool is_gfx12 = false) {
    const std::string nt(pq4_1_nt_hint(is_gfx12));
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
)ASM";
    s += "  global_load_b128 v[32:35], v70, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v69, s[8:9]" + nt + "\n"
         "  global_load_b128 v[48:51], v70, s[10:11]" + nt + "\n"
         "  global_load_u16  v52,      v69, s[10:11]" + nt + "\n"
         "  global_load_b128 v[56:59], v70, s[70:71]" + nt + "\n"
         "  global_load_u16  v60,      v69, s[70:71]" + nt + "\n";
    s += R"ASM(.Lmmk5pq_skip_w1:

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
)ASM";
    s += "  global_load_b128 v[40:43], v70, s[72:73]" + nt + "\n"
         "  global_load_u16  v44,      v69, s[72:73]" + nt + "\n";
    s += R"ASM(.Lmmk5pq_skip_w2:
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
inline void append_mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2(std::string & s, bool is_gfx12 = false) {
    static const bool no_moe_slc = (std::getenv("GGML_KILN_NO_MOE_W_SLC") != nullptr);
    const std::string nt(!no_moe_slc ? pq4_1_nt_hint(is_gfx12) : "");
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
)ASM";
    s += "  global_load_b128 v[32:35], v7, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v6, s[8:9]" + nt + "\n"
         "  global_load_b128 v[40:43], v7, s[10:11]" + nt + "\n"
         "  global_load_u16  v44,      v6, s[10:11]" + nt + "\n";
    s += R"ASM(  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglupq_last_A
  s_add_u32  s8,  s8,  528
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 528
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
)ASM";
    s += "  global_load_b128 v[48:51], v7, s[8:9]" + nt + "\n"
         "  global_load_u16  v52,      v6, s[8:9]" + nt + "\n"
         "  global_load_b128 v[56:59], v7, s[10:11]" + nt + "\n"
         "  global_load_u16  v60,      v6, s[10:11]" + nt + "\n";
    s += R"ASM(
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
)ASM";
    s += "  global_load_b128 v[32:35], v7, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v6, s[8:9]" + nt + "\n"
         "  global_load_b128 v[40:43], v7, s[10:11]" + nt + "\n"
         "  global_load_u16  v44,      v6, s[10:11]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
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
)ASM";
    s += "  global_load_b128 v[48:51], v7, s[8:9]" + nt + "\n"
         "  global_load_u16  v52,      v6, s[8:9]" + nt + "\n"
         "  global_load_b128 v[56:59], v7, s[10:11]" + nt + "\n"
         "  global_load_u16  v60,      v6, s[10:11]" + nt + "\n"
         "  s_branch .Lmmidglupq_lp\n";
    s += R"ASM(
.Lmmidglupq_last_A:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += "  s_branch .Lmmidglupq_reduce\n\n.Lmmidglupq_last_B:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    emit_pq4_1_q8_row(s, 56, 60, 2);
    s += "\n.Lmmidglupq_reduce:\n"
         "  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
         "  ds_swizzle_b32 v32, v1 offset:0x401f\n"
         "  ds_swizzle_b32 v34, v2 offset:0x401f\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_add_f32_e32 v1, v1, v32\n"
         "  v_add_f32_e32 v2, v2, v34\n";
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

// 9b. mul_mat_id_glu_w32_pq4_1_q8_r2x2: ka_mul_mat_id_glu_q4k_bias_se_t (wg=128, gx=div_ceil(N,8), gy=n_used)
//     2 output rows/wave (g0, u0, g1, u1 = 4 weight rows/wave, 8 outputs/WG), half-step pipelined at .vgprs 72!
//     Halves wave count & x loads, applies NT/slc to all weight loads, 4-way batched ds_swizzle, global_store_b64!
inline void append_mul_mat_id_glu_w32_pq4_1_q8_r2x2(std::string & s, bool is_gfx12 = false) {
    const std::string nt(pq4_1_nt_hint(is_gfx12));
    auto emit_load_x = [&]() {
        s +=
            "  global_load_b128 v[16:19], v9, s[34:35]\n"
            "  global_load_b128 v[20:23], v9, s[34:35] offset:64\n"
            "  global_load_b64  v[24:25], v8, s[34:35] offset:128\n";
    };
    auto emit_load_pair0 = [&]() {
        s +=
            "  global_load_b128 v[32:35], v7, s[8:9]"   + nt + "\n"
            "  global_load_u16  v36,      v6, s[8:9]"   + nt + "\n"
            "  global_load_b128 v[40:43], v7, s[10:11]" + nt + "\n"
            "  global_load_u16  v44,      v6, s[10:11]" + nt + "\n";
    };
    auto emit_load_pair1 = [&]() {
        s +=
            "  global_load_b128 v[48:51], v7, s[48:49]" + nt + "\n"
            "  global_load_u16  v52,      v6, s[48:49]" + nt + "\n"
            "  global_load_b128 v[56:59], v7, s[50:51]" + nt + "\n"
            "  global_load_u16  v60,      v6, s[50:51]" + nt + "\n";
    };
    s += R"ASM(
.kernel mul_mat_id_glu_w32_pq4_1_q8_r2x2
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
  s_load_b128 s[16:19], s[0:1], 0x50      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x60      ; nb01(20), nb02(21), nb11(22), ids_nb0(23)
  s_load_b64  s[24:25], s[0:1], 0x70      ; dst_nb1(24), dst_nb2(25)
  v_lshrrev_b32_e32 v15, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v15
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; tgid_x * 8
  s_lshl_b32   s29, s29, 1                ; wave * 2
  s_add_u32    s28, s28, s29              ; r0 = tgid_x*8 + wave*2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidglux2_exit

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
  s_cbranch_scc0 .Lmmidglux2_nox
  s_mul_i32    s46, s3, s22
  s_mul_hi_u32 s47, s3, s22
  s_add_u32    s34, s34, s46
  s_addc_u32   s35, s35, s47
.Lmmidglux2_nox:

  s_mul_i32    s46, s3, s23
  s_load_b32   s39, s[36:37], s46         ; e = ids[slot]
  s_waitcnt    lgkmcnt(0)
  s_cmp_ge_u32 s39, s18
  s_cbranch_scc1 .Lmmidglux2_zero

  ; Expert base offset -> gate(s[8:9]) and up(s[10:11])
  s_mul_i32    s46, s39, s21
  s_mul_hi_u32 s47, s39, s21
  s_add_u32    s8,  s8,  s46
  s_addc_u32   s9,  s9,  s47
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47

  ; r1 = min(r0 + 1, N - 1) -> s[48:49]=g1, s[50:51]=u1; s[8:9]=g0, s[10:11]=u0
  s_sub_u32    s44, s17, 1
  s_add_u32    s45, s28, 1
  s_min_u32    s45, s45, s44
  s_mul_i32    s46, s45, s20
  s_mul_hi_u32 s47, s45, s20
  s_add_u32    s48, s8,  s46
  s_addc_u32   s49, s9,  s47
  s_add_u32    s50, s10, s46
  s_addc_u32   s51, s11, s47
  s_mul_i32    s46, s28, s20
  s_mul_hi_u32 s47, s28, s20
  s_add_u32    s8,  s8,  s46
  s_addc_u32   s9,  s9,  s47
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_lshrrev_b32_e32 v5, 2, v0             ; blk_id (0..7)
  v_and_b32_e32     v14, 3, v0            ; sub (0..3)
  v_mul_lo_u32      v6, v5, 66
  v_lshlrev_b32_e32 v7, 4, v14
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v5, 144
  v_lshlrev_b32_e32 v9, 4, v14
  v_add_nc_u32_e32  v9, v8, v9
  s_mov_b32 s60, 0x0f0f0f0f
  s_lshr_b32 s68, s16, 3                  ; K_blk / 8 (>= 1)
)ASM";
    emit_load_x();
    emit_load_pair0();
    emit_load_pair1();
    s += R"ASM(  s_cmp_eq_u32 s68, 1
  s_cbranch_scc1 .Lmmidglux2_last
.Lmmidglux2_lp:
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += R"ASM(  s_add_u32  s8,  s8,  528
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 528
  s_addc_u32 s11, s11, 0
)ASM";
    emit_load_pair0();
    s += "  s_waitcnt vmcnt(4)\n";
    emit_pq4_1_q8_row(s, 48, 52, 3);
    emit_pq4_1_q8_row(s, 56, 60, 4);
    s += R"ASM(  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
  s_add_u32  s48, s48, 528
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 528
  s_addc_u32 s51, s51, 0
)ASM";
    emit_load_x();
    emit_load_pair1();
    s += R"ASM(  s_sub_u32 s68, s68, 1
  s_cmp_gt_u32 s68, 1
  s_cbranch_scc1 .Lmmidglux2_lp

.Lmmidglux2_last:
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 48, 52, 3);
    emit_pq4_1_q8_row(s, 56, 60, 4);
    s += "\n.Lmmidglux2_reduce:\n";
    static const char * kSwGx2[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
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
            kSwGx2[st], kSwGx2[st], kSwGx2[st], kSwGx2[st]);
        s += sb;
    }
    s += R"ASM(  v_mov_b32_e32 v14, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lmmidglux2_exit
  v_mul_f32_e32 v32, 0xbfb8aa3b, v1
  v_mul_f32_e32 v33, 0xbfb8aa3b, v3
  v_exp_f32_e32 v32, v32
  v_exp_f32_e32 v33, v33
  v_add_f32_e32 v32, 0x3f800000, v32
  v_add_f32_e32 v33, 0x3f800000, v33
  v_rcp_f32_e32 v32, v32
  v_rcp_f32_e32 v33, v33
  v_mul_f32_e32 v1, v1, v32
  v_mul_f32_e32 v3, v3, v33
  v_mul_f32_e32 v1, v1, v2
  v_mul_f32_e32 v2, v3, v4
  s_add_u32    s45, s28, 1
  s_cmp_lt_u32 s45, s17
  s_cbranch_scc0 .Lmmidglux2_st1
  global_store_b64 v14, v[1:2], s[30:31]
  s_branch .Lmmidglux2_exit
.Lmmidglux2_st1:
  global_store_b32 v14, v1, s[30:31]
  s_branch .Lmmidglux2_exit
.Lmmidglux2_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lmmidglux2_exit
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  s_add_u32    s45, s28, 1
  s_cmp_lt_u32 s45, s17
  s_cbranch_scc0 .Lmmidglux2_st1
  global_store_b64 v14, v[1:2], s[30:31]
.Lmmidglux2_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 10. mul_mat_id_w32_pq4_1_k512_r8_lds: ka_mul_mat_id_q4k_bias_se_t (wg=128, gx=div_ceil(N,32), gy=n_used)
//     K=512 (4 PQ4_1 blocks): ALL 4 pairs prefetched at .vgprs 72 (max 16 waves/SIMD occupancy!)
//     Pairs 0,1,2 issued BEFORE FWHT+LDS quantize, Pair 3 issued right after FWHT before s_barrier!
inline void append_mul_mat_id_w32_pq4_1_k512_r8_lds(std::string & s, bool is_gfx12 = false) {
    const std::string nt(pq4_1_nt_hint(is_gfx12));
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
)ASM";
    s += "  global_load_b128 v[32:35], v70, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v69, s[8:9]" + nt + "\n"
         "  global_load_b128 v[48:51], v70, s[10:11]" + nt + "\n"
         "  global_load_u16  v52,      v69, s[10:11]" + nt + "\n"
         "  global_load_b128 v[56:59], v70, s[70:71]" + nt + "\n"
         "  global_load_u16  v60,      v69, s[70:71]" + nt + "\n";
    s += R"ASM(.Lmmidk5pq_skip_w1:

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
)ASM";
    s += "  global_load_b128 v[40:43], v70, s[72:73]" + nt + "\n"
         "  global_load_u16  v44,      v69, s[72:73]" + nt + "\n";
    s += R"ASM(.Lmmidk5pq_skip_w2:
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
inline void append_mul_mat_id_w32_pq4_1_q8_r2(std::string & s, bool is_gfx12 = false) {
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

  ; ids[slot=s3, tok=s4] (coherent global_load_b32 to avoid stale s_dcache after super_expert_route!)
  s_mul_i32    s32, s4, s25
  s_mul_i32    s33, s3, s24
  s_add_u32    s32, s32, s33
  v_mov_b32_e32 v1, s32
  global_load_b32 v1, v1, s[12:13]
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s39, v1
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
    emit_pq4_1_q8_r2_body(s, ".Lmmidpq_", false, false, is_gfx12);
}

// ============================================================================
// Shared 1-wave (wg=32), 2-rows x up-to-8-tokens PQ4_1 x Q8_PQ128 DP4A body.
// Zero LDS, zero s_barrier, reads W once for up to 8 tokens, double-buffers X.
// Expects:
//   v0=lane(0..31), s[8:9]=row0_va, s[10:11]=row1_va, s[14:15]=dst_va(already +r0*4),
//   s16=K_blk(K/128), s17=N, s26=dst_nb1, s27=dst_nb2(MoE), s28=r0, s29=count(1..8),
//   s[32:47]=x_ptr[0..7] (valid 64b ptrs, clamped to x_ptr[0] when t>=count),
//   s[48:55]=pairs[0..7] (MoE only: (tok<<8)|slot).
// Uses VGPRs v0..v65 (.vgprs 72 -> max 16 waves/SIMD), SGPRs s0..s79.
// ============================================================================
inline void emit_pq4_1_q8_m8_body(std::string & s, const std::string & pfx, bool is_moe, int mode = 0, bool is_gfx12 = false) {
    const char * nt = pq4_1_nt_hint(is_gfx12);
    auto emit_load_x = [&](int buf_base, int tok) {
        const int sp = 32 + tok * 2;
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v22, s[%d:%d]\n"
            "  global_load_b128 v[%d:%d], v22, s[%d:%d] offset:64\n"
            "  global_load_b64  v[%d:%d], v21, s[%d:%d] offset:128\n",
            buf_base,     buf_base + 3, sp, sp + 1,
            buf_base + 4, buf_base + 7, sp, sp + 1,
            buf_base + 8, buf_base + 9, sp, sp + 1);
        s += b;
    };
    auto emit_load_w = [&]() {
        char b[320];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[44:47], v20, s[8:9]%s\n"
            "  global_load_u16  v52,      v19, s[8:9]%s\n"
            "  global_load_b128 v[53:56], v20, s[10:11]%s\n"
            "  global_load_u16  v61,      v19, s[10:11]%s\n",
            nt, nt, nt, nt);
        s += b;
    };
    auto emit_unpack_w = [&]() {
        // Unpack row0 (v[44:47] -> lo v[44:47], hi v[48:51], dr v52) & row1 (v[53:56] -> lo v[53:56], hi v[57:60], dr v61)
        for (int i = 0; i < 4; ++i) {
            char b[256];
            std::snprintf(b, sizeof(b),
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n",
                48 + i, 44 + i, 48 + i, 48 + i, 44 + i, 44 + i,
                57 + i, 53 + i, 57 + i, 57 + i, 53 + i, 53 + i);
            s += b;
        }
        s +=
            "  v_cvt_f32_f16_e32 v52, v52\n"
            "  v_cvt_f32_f16_e32 v61, v61\n";
    };
    auto emit_dot_tok = [&](int buf_base, int tok) {
        const int xl = buf_base;
        const int xh = buf_base + 4;
        const int xd = buf_base + 8;
        const int xn = buf_base + 9;
        const int a0 = 1 + tok;
        const int a1 = 9 + tok;
        char b[2048];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v62, 0\n"
            "  v_mov_b32_e32 v63, 0\n"
            "  v_dot4_i32_iu8 v62, v44, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v48, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v53, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v57, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v45, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v49, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v54, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v58, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v46, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v50, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v55, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v59, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v47, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v51, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v56, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v60, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v62, v62\n"
            "  v_cvt_f32_i32_e32 v63, v63\n"
            "  v_fma_f32         v62, v62, v%d, v%d\n"
            "  v_fma_f32         v63, v63, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v62, v52\n"
            "  v_fmac_f32_e32    v%d, v63, v61\n",
            xl + 0, xh + 0, xl + 0, xh + 0,
            xl + 1, xh + 1, xl + 1, xh + 1,
            xl + 2, xh + 2, xl + 2, xh + 2,
            xl + 3, xh + 3, xl + 3, xh + 3,
            xd, xn, xd, xn, a0, a1);
        s += b;
    };
    auto emit_tok_loop = [&](const std::string & tag) {
        for (int t = 0; t < 8; ++t) {
            const int cur_buf = (t & 1) ? 34 : 24;
            const int nxt_buf = (t & 1) ? 24 : 34;
            if (t < 7) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_gt_u32 s29, %d\n"
                    "  s_cbranch_scc0 %s%s_w0_%d\n",
                    t + 1, pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_load_x(nxt_buf, t + 1);
                std::snprintf(tb, sizeof(tb),
                    "  s_waitcnt vmcnt(3)\n"
                    "  s_branch %s%s_dot_%d\n"
                    "%s%s_w0_%d:\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "%s%s_dot_%d:\n",
                    pfx.c_str(), tag.c_str(), t,
                    pfx.c_str(), tag.c_str(), t,
                    pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_dot_tok(cur_buf, t);
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_le_u32 s29, %d\n"
                    "  s_cbranch_scc1 %s%s_done\n",
                    t + 1, pfx.c_str(), tag.c_str());
                s += tb;
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_dot_tok(cur_buf, 7);
            }
        }
        s += pfx + tag + "_done:\n";
    };

    for (int i = 1; i <= 16; ++i) {
        char zb[48];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s +=
        "  v_mov_b32_e32     v23, 0\n"
        "  v_lshrrev_b32_e32 v17, 2, v0\n"         // blk_id (0..7)
        "  v_and_b32_e32     v18, 3, v0\n"         // sub (0..3)
        "  v_mul_lo_u32      v19, v17, 66\n"       // dr_off
        "  v_lshlrev_b32_e32 v20, 4, v18\n"
        "  v_add_nc_u32_e32  v20, 2, v20\n"
        "  v_add_nc_u32_e32  v20, v19, v20\n"      // qs_off
        "  v_mul_lo_u32      v21, v17, 144\n"      // x_meta_off
        "  v_lshlrev_b32_e32 v22, 4, v18\n"
        "  v_add_nc_u32_e32  v22, v21, v22\n"      // x_lo_off
        "  s_mov_b32 s60, 0x0f0f0f0f\n"
        "  s_lshr_b32 s56, s16, 3\n"               // n_full = K_blk / 8
        "  s_and_b32  s57, s16, 7\n"               // tail_blks = K_blk & 7
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    s += pfx + "lp:\n";
    emit_load_w();
    emit_load_x(24, 0);
    s += "  s_waitcnt vmcnt(3)\n";
    emit_unpack_w();
    emit_tok_loop("m");
    s +=
        "  v_add_nc_u32_e32 v19, 528,  v19\n"
        "  v_add_nc_u32_e32 v20, 528,  v20\n"
        "  v_add_nc_u32_e32 v21, 1152, v21\n"
        "  v_add_nc_u32_e32 v22, 1152, v22\n"
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_gt_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "lp\n";

    // Tail (< 8 blocks, including K=512 where K_blk=4)
    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_lshr_b32 s58, s16, 3\n"
        "  s_lshl_b32 s58, s58, 3\n"               // base_blk = (K_blk & ~7)
        "  s_sub_u32  s59, s57, 1\n"
        "  v_min_u32_e32 v64, s59, v17\n"
        "  v_add_nc_u32_e32 v64, s58, v64\n"       // clamped global blk
        "  v_mul_lo_u32      v19, v64, 66\n"
        "  v_lshlrev_b32_e32 v20, 4, v18\n"
        "  v_add_nc_u32_e32  v20, 2, v20\n"
        "  v_add_nc_u32_e32  v20, v19, v20\n"
        "  v_mul_lo_u32      v21, v64, 144\n"
        "  v_lshlrev_b32_e32 v22, 4, v18\n"
        "  v_add_nc_u32_e32  v22, v21, v22\n";
    emit_load_w();
    emit_load_x(24, 0);
    s += "  s_waitcnt vmcnt(3)\n";
    emit_unpack_w();
    s +=
        "  v_cmp_gt_u32_e32 vcc_lo, s57, v17\n"
        "  v_cndmask_b32_e32 v52, 0, v52, vcc_lo\n"
        "  v_cndmask_b32_e32 v61, 0, v61, vcc_lo\n";
    emit_tok_loop("t");

    // Wave32 reduction (4x 1-cycle DPP + 1x ds_swizzle) + store for active tokens 0..count-1
    s += pfx + "reduce:\n";
    for (int t = 0; t < 8; ++t) {
        const int a0 = 1 + t;
        const int a1 = 9 + t;
        if (t > 0) {
            char cb[128];
            std::snprintf(cb, sizeof(cb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 %sexit\n",
                t, pfx.c_str());
            s += cb;
        }
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  ds_swizzle_b32 v64, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v65, v%d offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v64\n"
            "  v_add_f32_e32 v%d, v%d, v65\n",
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a1, a0, a0, a1, a1);
        s += sb;
        // Compute dst address (and optional routing weight) for token t
        if (mode == 2) {
            const int pr = 48 + t;
            char stb[1536];
            std::snprintf(stb, sizeof(stb),
                "  s_lshr_b32   s64, s%d, 8\n"      // tok
                "  s_and_b32    s65, s%d, 255\n"    // slot
                "  s_mul_i32    s68, s64, s26\n"    // tok * w_tok_stride
                "  s_mul_hi_u32 s69, s64, s26\n"
                "  s_add_u32    s68, s24, s68\n"    // w_va + tok * w_tok_stride
                "  s_addc_u32   s69, s25, s69\n"
                "  s_lshl_b32   s66, s65, 2\n"      // slot * 4
                "  s_add_u32    s68, s68, s66\n"
                "  s_addc_u32   s69, s69, 0\n"
                "  s_load_b32   s67, s[68:69], 0x0\n"
                "  s_mul_i32    s62, s64, s27\n"    // tok * ws_nb1
                "  s_mul_hi_u32 s63, s64, s27\n"
                "  s_add_u32    s62, s14, s62\n"    // ws_va(+r0*4) + tok * ws_nb1
                "  s_addc_u32   s63, s15, s63\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_mul_f32_e32 v64, s67, v%d\n"
                "  v_mul_f32_e32 v65, s67, v%d\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s66, vcc_lo\n"
                "  s_cbranch_execz %sst_dn_%d\n"
                "  global_atomic_add_f32 v23, v64, s[62:63]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  s_add_u32 s64, s28, 1\n"
                "  s_cmp_lt_u32 s64, s17\n"
                "  s_cbranch_scc0 %sst_dn_%d\n"
                "  global_atomic_add_f32 v23, v65, s[62:63] offset:4\n"
                "  s_waitcnt vmcnt(0)\n"
                "%sst_dn_%d:\n"
                "  s_mov_b32 exec_lo, s66\n",
                pr, pr, a0, a1, pfx.c_str(), t, pfx.c_str(), t, pfx.c_str(), t);
            s += stb;
        } else {
            if (is_moe) {
                const int pr = 48 + t;
                char db[512];
                std::snprintf(db, sizeof(db),
                    "  s_lshr_b32   s64, s%d, 8\n"      // tok
                    "  s_and_b32    s65, s%d, 255\n"    // slot
                    "  s_mul_i32    s62, s64, s27\n"
                    "  s_mul_hi_u32 s63, s64, s27\n"
                    "  s_add_u32    s62, s14, s62\n"
                    "  s_addc_u32   s63, s15, s63\n"
                    "  s_mul_i32    s64, s65, s26\n"
                    "  s_mul_hi_u32 s65, s65, s26\n"
                    "  s_add_u32    s62, s62, s64\n"
                    "  s_addc_u32   s63, s63, s65\n",
                    pr, pr);
                s += db;
            } else {
                char db[256];
                if (t == 0) {
                    std::snprintf(db, sizeof(db),
                        "  s_mov_b32 s62, s14\n"
                        "  s_mov_b32 s63, s15\n");
                } else {
                    std::snprintf(db, sizeof(db),
                        "  s_mul_i32    s64, %d, s26\n"
                        "  s_mul_hi_u32 s65, %d, s26\n"
                        "  s_add_u32    s62, s14, s64\n"
                        "  s_addc_u32   s63, s15, s65\n",
                        t, t);
                }
                s += db;
            }
            if (mode == 1) {
                char stb[1024];
                std::snprintf(stb, sizeof(stb),
                    "  v_mul_f32_e32 v64, 0xbfb8aa3b, v%d\n"
                    "  v_exp_f32_e32 v64, v64\n"
                    "  v_add_f32_e32 v64, 1.0, v64\n"
                    "  v_rcp_f32_e32 v64, v64\n"
                    "  v_mul_f32_e32 v64, v%d, v64\n"
                    "  v_mul_f32_e32 v64, v64, v%d\n"
                    "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                    "  s_and_saveexec_b32 s66, vcc_lo\n"
                    "  s_cbranch_execz %sst_dn_%d\n"
                    "  global_store_b32 v23, v64, s[62:63]\n"
                    "%sst_dn_%d:\n"
                    "  s_mov_b32 exec_lo, s66\n",
                    a0, a0, a1, pfx.c_str(), t, pfx.c_str(), t);
                s += stb;
            } else {
                char stb[1024];
                std::snprintf(stb, sizeof(stb),
                    "  v_mov_b32_e32 v64, v%d\n"
                    "  v_mov_b32_e32 v65, v%d\n"
                    "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                    "  s_and_saveexec_b32 s66, vcc_lo\n"
                    "  s_cbranch_execz %sst_dn_%d\n"
                    "  s_add_u32 s64, s28, 1\n"
                    "  s_cmp_lt_u32 s64, s17\n"
                    "  s_cbranch_scc0 %sst1_%d\n"
                    "  global_store_b64 v23, v[64:65], s[62:63]\n"
                    "  s_branch %sst_dn_%d\n"
                    "%sst1_%d:\n"
                    "  global_store_b32 v23, v64, s[62:63]\n"
                    "%sst_dn_%d:\n"
                    "  s_mov_b32 exec_lo, s66\n",
                    a0, a1, pfx.c_str(), t, pfx.c_str(), t, pfx.c_str(), t,
                    pfx.c_str(), t, pfx.c_str(), t);
                s += stb;
            }
        }
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}

// 12. mul_mat_w32_pq4_1_q8_m8: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=div_ceil(M,8), gz=B)
//     Dense PQ4_1 x Q8_PQ128 multi-token verify/prefill kernel (reads W once for up to 8 tokens!)
inline void append_mul_mat_w32_pq4_1_q8_m8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_1_q8_m8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(q8_pq)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01(20), nb11(21), dst_nb1(22), M(23)
  s_load_b128 s[68:71], s[0:1], 0x30      ; nb02(68), nb12(69), dst_nb2(70), r2(71)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmpq4m8_exit
  s_lshl_b32   s30, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s30, s23
  s_cbranch_scc1 .Lmmpq4m8_exit
  s_sub_u32    s29, s23, s30
  s_min_u32    s29, s29, 8                ; count = min(8, M - m0)
  s_mov_b32    s26, s22                   ; dst_nb1

  ; Batch z offset (if wg_z > 0)
  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmpq4m8_noz
  s_mul_i32    s62, s4, s69
  s_mul_hi_u32 s63, s4, s69
  s_add_u32    s10, s10, s62
  s_addc_u32   s11, s11, s63
  s_mul_i32    s62, s4, s70
  s_mul_hi_u32 s63, s4, s70
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_mov_b32    s64, s4
  s_cmp_le_u32 s71, 1
  s_cbranch_scc1 .Lmmpq4m8_zdone
  s_mov_b32    s64, 0
  s_mov_b32    s65, s4
.Lmmpq4m8_zdiv:
  s_cmp_ge_u32 s65, s71
  s_cbranch_scc0 .Lmmpq4m8_zdone
  s_sub_u32    s65, s65, s71
  s_add_u32    s64, s64, 1
  s_branch .Lmmpq4m8_zdiv
.Lmmpq4m8_zdone:
  s_mul_i32    s62, s64, s68
  s_mul_hi_u32 s63, s64, s68
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
.Lmmpq4m8_noz:

  ; dst_va += m0 * dst_nb1 + r0 * 4
  s_mul_i32    s62, s30, s26
  s_mul_hi_u32 s63, s30, s26
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  ; Precompute x_ptr[0..7] into s[32:47], clamping t >= count to m0
  s_mul_i32    s62, s30, s21
  s_mul_hi_u32 s63, s30, s21
  s_add_u32    s32, s10, s62
  s_addc_u32   s33, s11, s63
)ASM";
    for (int t = 1; t < 8; ++t) {
        const int sp = 32 + t * 2;
        char xb[256];
        std::snprintf(xb, sizeof(xb),
            "  s_cmp_gt_u32 s29, %d\n"
            "  s_cbranch_scc0 .Lmmpq4m8_xc_%d\n"
            "  s_add_u32    s%d, s%d, s21\n"
            "  s_addc_u32   s%d, s%d, 0\n"
            "  s_branch .Lmmpq4m8_xd_%d\n"
            ".Lmmpq4m8_xc_%d:\n"
            "  s_mov_b32 s%d, s32\n"
            "  s_mov_b32 s%d, s33\n"
            ".Lmmpq4m8_xd_%d:\n",
            t, t, sp, sp - 2, sp + 1, sp - 1, t, t, sp, sp + 1, t);
        s += xb;
    }
    s += R"ASM(
  ; row0/row1 weight ptrs
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s10, s8,  s62
  s_addc_u32   s11, s9,  s63
  s_mul_i32    s62, s28, s20
  s_mul_hi_u32 s63, s28, s20
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
)ASM";
    emit_pq4_1_q8_m8_body(s, ".Lmmpq4m8_", false, 0, is_gfx12);
}

// 12b. mul_mat_qkv4_pq4_1_q8_m8: ka_mul_mat_qkv4_m8_t (wg=32, gx=g0+g1+g2+g3, gy=div_ceil(M,8))
//      Fused 2/3/4-output PQ4_1 x Q8_PQ128 multi-token verify/prefill kernel (M=2..16)!
inline void append_mul_mat_qkv4_pq4_1_q8_m8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_pq4_1_q8_m8
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 32
  .arg by_value 0 128

  s_load_b128 s[4:7],   s[0:1], 0x00      ; wq(4:5), wk(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wvc(8:9), wvd(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; x(12:13), dstq(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; dstk(16:17), dstvc(18:19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; dstvd(20:21), K_blk(22), nq(23)
  s_load_b128 s[52:55], s[0:1], 0x50      ; nk(52), nvc(53), nvd(54), nb01(55)
  s_load_b128 s[56:59], s[0:1], 0x60      ; nb11(56), M(57), dstq_nb1(58), dstk_nb1(59)
  s_load_b64  s[60:61], s[0:1], 0x70      ; dstvc_nb1(60), dstvd_nb1(61)
  s_waitcnt lgkmcnt(0)

  s_add_u32  s64, s23, 1
  s_lshr_b32 s64, s64, 1                  ; g0 = ceil(nq/2)
  s_add_u32  s65, s52, 1
  s_lshr_b32 s65, s65, 1
  s_add_u32  s65, s64, s65                ; g0 + g1
  s_add_u32  s66, s53, 1
  s_lshr_b32 s66, s66, 1
  s_add_u32  s66, s65, s66                ; g0 + g1 + g2

  s_cmp_lt_u32 s2, s64
  s_cbranch_scc1 .Lmmqkv4m8_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lmmqkv4m8_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lmmqkv4m8_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s26,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lmmqkv4m8_go
.Lmmqkv4m8_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s26,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv4m8_go
.Lmmqkv4m8_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s26,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lmmqkv4m8_go
.Lmmqkv4m8_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s26,      s60
  s_sub_u32  s28,      s2, s65

.Lmmqkv4m8_go:
  s_mov_b32    s16, s22                   ; K_blk
  s_mov_b32    s20, s55                   ; nb01
  s_mov_b32    s21, s56                   ; nb11
  s_mov_b32    s23, s57                   ; M
  s_lshl_b32   s28, s28, 1                ; r0 = local_wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv4m8_exit
  s_lshl_b32   s30, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s30, s23
  s_cbranch_scc1 .Lmmqkv4m8_exit
  s_sub_u32    s29, s23, s30
  s_min_u32    s29, s29, 8                ; count = min(8, M - m0)

  ; dst_va += m0 * dst_nb1 + r0 * 4
  s_mul_i32    s62, s30, s26
  s_mul_hi_u32 s63, s30, s26
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  ; Precompute x_ptr[0..7] into s[32:47], clamping t >= count to m0
  s_mul_i32    s62, s30, s21
  s_mul_hi_u32 s63, s30, s21
  s_add_u32    s32, s12, s62
  s_addc_u32   s33, s13, s63
)ASM";
    for (int t = 1; t < 8; ++t) {
        const int sp = 32 + t * 2;
        char xb[256];
        std::snprintf(xb, sizeof(xb),
            "  s_cmp_gt_u32 s29, %d\n"
            "  s_cbranch_scc0 .Lmmqkv4m8_xc_%d\n"
            "  s_add_u32    s%d, s%d, s21\n"
            "  s_addc_u32   s%d, s%d, 0\n"
            "  s_branch .Lmmqkv4m8_xd_%d\n"
            ".Lmmqkv4m8_xc_%d:\n"
            "  s_mov_b32 s%d, s32\n"
            "  s_mov_b32 s%d, s33\n"
            ".Lmmqkv4m8_xd_%d:\n",
            t, t, sp, sp - 2, sp + 1, sp - 1, t, t, sp, sp + 1, t);
        s += xb;
    }
    s += R"ASM(
  ; row0/row1 weight ptrs
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s10, s8,  s62
  s_addc_u32   s11, s9,  s63
  s_mul_i32    s62, s28, s20
  s_mul_hi_u32 s63, s28, s20
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
)ASM";
    emit_pq4_1_q8_m8_body(s, ".Lmmqkv4m8_", false, 0, is_gfx12);
}

// 13. mul_mat_id_t8_pq4_1_q8: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks8)
//     Expert-grouped MoE PQ4_1 x Q8_PQ128 via moe_plan_t8 (reads each expert weight once per <=8 tokens!)
inline void append_mul_mat_id_t8_pq4_1_q8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_t8_pq4_1_q8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids(tasks8_va), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01(20), nb02(21), nb11(22), nb12(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0(24), ids_nb1(25), dst_nb1(26), dst_nb2(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidpq8_exit

  ; task = tasks8_va + wg_z * 40
  s_mul_i32    s62, s4, 40
  s_mul_hi_u32 s63, s4, 40
  s_add_u32    s12, s12, s62
  s_addc_u32   s13, s13, s63
  s_load_b64   s[30:31], s[12:13], 0x0    ; s30 = expert, s31 = count (0..8)
  s_load_b128  s[48:51], s[12:13], 0x8    ; pairs[0..3]
  s_load_b128  s[52:55], s[12:13], 0x18   ; pairs[4..7]
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lmmidpq8_exit
  s_min_u32    s29, s31, 8                ; count = min(count, 8)

  ; dst_va += r0 * 4
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  ; Invalid expert (e >= n_expert, e.g. TP expert-sharded -1): zero dst for all active pairs
  s_cmp_ge_u32 s30, s18
  s_cbranch_scc0 .Lmmidpq8_exp_ok
  v_mov_b32_e32 v23, 0
  v_mov_b32_e32 v64, 0
  v_mov_b32_e32 v65, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s66, vcc_lo
  s_cbranch_execz .Lmmidpq8_exit
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int pr = 48 + t;
        char zb[512];
        if (t > 0) {
            std::snprintf(zb, sizeof(zb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lmmidpq8_exit\n", t);
            s += zb;
        }
        std::snprintf(zb, sizeof(zb),
            "  s_lshr_b32   s64, s%d, 8\n"
            "  s_and_b32    s65, s%d, 255\n"
            "  s_mul_i32    s62, s64, s27\n"
            "  s_mul_hi_u32 s63, s64, s27\n"
            "  s_add_u32    s62, s14, s62\n"
            "  s_addc_u32   s63, s15, s63\n"
            "  s_mul_i32    s64, s65, s26\n"
            "  s_mul_hi_u32 s65, s65, s26\n"
            "  s_add_u32    s62, s62, s64\n"
            "  s_addc_u32   s63, s63, s65\n"
            "  s_add_u32    s64, s28, 1\n"
            "  s_cmp_lt_u32 s64, s17\n"
            "  s_cbranch_scc0 .Lmmidpq8_z1_%d\n"
            "  global_store_b64 v23, v[64:65], s[62:63]\n"
            "  s_branch .Lmmidpq8_zd_%d\n"
            ".Lmmidpq8_z1_%d:\n"
            "  global_store_b32 v23, v64, s[62:63]\n"
            ".Lmmidpq8_zd_%d:\n",
            pr, pr, t, t, t, t);
        s += zb;
    }
    s += R"ASM(
  s_branch .Lmmidpq8_exit
.Lmmidpq8_exp_ok:
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lmmidpq8_hasx
  s_mov_b32    s22, 0                     ; nb11 = 0 when n_x <= 1
.Lmmidpq8_hasx:
  ; Precompute x_ptr[0..7] into s[32:47] from pairs[0..7]
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int sp = 32 + t * 2;
        const int pr = 48 + t;
        char xb[512];
        if (t == 0) {
            std::snprintf(xb, sizeof(xb),
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s23\n"
                "  s_mul_hi_u32 s63, s64, s23\n"
                "  s_add_u32    s%d, s10, s62\n"
                "  s_addc_u32   s%d, s11, s63\n"
                "  s_mul_i32    s64, s65, s22\n"
                "  s_mul_hi_u32 s65, s65, s22\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n",
                pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1);
        } else {
            std::snprintf(xb, sizeof(xb),
                "  s_cmp_gt_u32 s29, %d\n"
                "  s_cbranch_scc0 .Lmmidpq8_xc_%d\n"
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s23\n"
                "  s_mul_hi_u32 s63, s64, s23\n"
                "  s_add_u32    s%d, s10, s62\n"
                "  s_addc_u32   s%d, s11, s63\n"
                "  s_mul_i32    s64, s65, s22\n"
                "  s_mul_hi_u32 s65, s65, s22\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n"
                "  s_branch .Lmmidpq8_xd_%d\n"
                ".Lmmidpq8_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lmmidpq8_xd_%d:\n",
                t, t, pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1, t, t, sp, sp + 1, t);
        }
        s += xb;
    }
    s += R"ASM(
  ; src0 expert + row0/row1 ptrs
  s_mul_i32    s62, s30, s21
  s_mul_hi_u32 s63, s30, s21
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s10, s8,  s62
  s_addc_u32   s11, s9,  s63
  s_mul_i32    s62, s28, s20
  s_mul_hi_u32 s63, s28, s20
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
)ASM";
    emit_pq4_1_q8_m8_body(s, ".Lmmidpq8_", true, 0, is_gfx12);
}

// 13b. mul_mat_id_t8_glu_pq4_1_q8: ka_mul_mat_id_glu_t (96 B, wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks8)
//      Fused 2-row-per-wave expert-grouped MoE Gate+Up+SwiGLU for PQ4_1 x Q8_PQ128:
//      - Adjacent-row DRAM fetches (gate[r0,r1], up[r0,r1]) + global_store_b64
//      - Zero extra X loads for count<=2 (keeps x[0..1] in v[40:59] across gate & up!)
//      - VGPRs v0..v79 (.vgprs 80), SGPRs s0..s75 (.sgprs 80), LDS 0, 0 barriers!
inline void append_mul_mat_id_t8_glu_pq4_1_q8(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_1_nt_hint(is_gfx12);
    s += R"ASM(
.kernel mul_mat_id_t8_glu_pq4_1_q8
  .workgroup_id x y z
  .vgprs 80
  .sgprs 80
  .lds 0
  .kernarg_size 96
  .max_workgroup_size 32
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va(8:9), up_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va(12:13), tasks8_va(14:15)
  s_load_b64  s[70:71], s[0:1], 0x20      ; dst_va(70:71)
  s_load_b128 s[16:19], s[0:1], 0x28      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x38      ; nb_g1(20), nb_g2(21), nb_u1(22), nb_u2(23)
  s_load_b64  s[24:25], s[0:1], 0x48      ; nb11(24), nb12(25)
  s_load_b64  s[26:27], s[0:1], 0x58      ; dst_nb1(26), dst_nb2(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidgpq8_exit

  ; task = tasks8_va + wg_z * 40
  s_mul_i32    s62, s4, 40
  s_mul_hi_u32 s63, s4, 40
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_load_b64   s[30:31], s[14:15], 0x0    ; s30 = expert, s31 = count (0..8)
  s_load_b128  s[48:51], s[14:15], 0x8    ; pairs[0..3]
  s_load_b128  s[52:55], s[14:15], 0x18   ; pairs[4..7]
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lmmidgpq8_exit
  s_min_u32    s29, s31, 8                ; count = min(count, 8)

  ; dst_va(s[14:15]) = s[70:71] + r0 * 4
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s70, s62
  s_addc_u32   s15, s71, s63

  ; Invalid expert (e >= n_expert): zero dst (r0 and r0+1) for all active pairs
  s_cmp_ge_u32 s30, s18
  s_cbranch_scc0 .Lmmidgpq8_exp_ok
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v78, 0
  v_mov_b32_e32 v79, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s66, vcc_lo
  s_cbranch_execz .Lmmidgpq8_exit
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int pr = 48 + t;
        char zb[1024];
        if (t > 0) {
            std::snprintf(zb, sizeof(zb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lmmidgpq8_exit\n", t);
            s += zb;
        }
        std::snprintf(zb, sizeof(zb),
            "  s_lshr_b32   s64, s%d, 8\n"
            "  s_and_b32    s65, s%d, 255\n"
            "  s_mul_i32    s62, s64, s27\n"
            "  s_mul_hi_u32 s63, s64, s27\n"
            "  s_add_u32    s62, s14, s62\n"
            "  s_addc_u32   s63, s15, s63\n"
            "  s_mul_i32    s64, s65, s26\n"
            "  s_mul_hi_u32 s65, s65, s26\n"
            "  s_add_u32    s62, s62, s64\n"
            "  s_addc_u32   s63, s63, s65\n"
            "  s_add_u32    s64, s28, 1\n"
            "  s_cmp_lt_u32 s64, s17\n"
            "  s_cbranch_scc0 .Lmmidgpq8_z1_%d\n"
            "  global_store_b64 v39, v[78:79], s[62:63]\n"
            "  s_branch .Lmmidgpq8_zd_%d\n"
            ".Lmmidgpq8_z1_%d:\n"
            "  global_store_b32 v39, v78, s[62:63]\n"
            ".Lmmidgpq8_zd_%d:\n",
            pr, pr, t, t, t, t);
        s += zb;
    }
    s += R"ASM(
  s_branch .Lmmidgpq8_exit
.Lmmidgpq8_exp_ok:
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lmmidgpq8_hasx
  s_mov_b32    s24, 0                     ; nb11 = 0 when n_x <= 1
.Lmmidgpq8_hasx:
  ; Precompute x_ptr[0..7] into s[32:47] from src1_va(s[12:13]), nb11(s24), nb12(s25)
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int sp = 32 + t * 2;
        const int pr = 48 + t;
        char xb[512];
        if (t == 0) {
            std::snprintf(xb, sizeof(xb),
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s25\n"
                "  s_mul_hi_u32 s63, s64, s25\n"
                "  s_add_u32    s%d, s12, s62\n"
                "  s_addc_u32   s%d, s13, s63\n"
                "  s_mul_i32    s64, s65, s24\n"
                "  s_mul_hi_u32 s65, s65, s24\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n",
                pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1);
        } else {
            std::snprintf(xb, sizeof(xb),
                "  s_cmp_gt_u32 s29, %d\n"
                "  s_cbranch_scc0 .Lmmidgpq8_xc_%d\n"
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s25\n"
                "  s_mul_hi_u32 s63, s64, s25\n"
                "  s_add_u32    s%d, s12, s62\n"
                "  s_addc_u32   s%d, s13, s63\n"
                "  s_mul_i32    s64, s65, s24\n"
                "  s_mul_hi_u32 s65, s65, s24\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n"
                "  s_branch .Lmmidgpq8_xd_%d\n"
                ".Lmmidgpq8_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lmmidgpq8_xd_%d:\n",
                t, t, pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1, t, t, sp, sp + 1, t);
        }
        s += xb;
    }
    s += R"ASM(
  ; r1 = min(r0 + 1, N - 1) in s65
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  ; up_r0(s[72:73]), up_r1(s[74:75]) from up_va(s[10:11]) + expert*nb_u2(s23) + {r0,r1}*nb_u1(s22)
  s_mul_i32    s62, s30, s23
  s_mul_hi_u32 s63, s30, s23
  s_add_u32    s72, s10, s62
  s_addc_u32   s73, s11, s63
  s_mul_i32    s62, s65, s22
  s_mul_hi_u32 s63, s65, s22
  s_add_u32    s74, s72, s62
  s_addc_u32   s75, s73, s63
  s_mul_i32    s62, s28, s22
  s_mul_hi_u32 s63, s28, s22
  s_add_u32    s72, s72, s62
  s_addc_u32   s73, s73, s63
  ; gate_r0(s[8:9]), gate_r1(s[10:11]) from gate_va(s[8:9]) + expert*nb_g2(s21) + {r0,r1}*nb_g1(s20)
  s_mul_i32    s62, s30, s21
  s_mul_hi_u32 s63, s30, s21
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s10, s8,  s62
  s_addc_u32   s11, s9,  s63
  s_mul_i32    s62, s28, s20
  s_mul_hi_u32 s63, s28, s20
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
)ASM";
    for (int i = 1; i <= 32; ++i) {
        char zb[48];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_mov_b32_e32     v39, 0
  v_lshrrev_b32_e32 v33, 2, v0            ; blk_id (0..7)
  v_and_b32_e32     v34, 3, v0            ; sub (0..3)
  v_mul_lo_u32      v35, v33, 66          ; dr_off
  v_lshlrev_b32_e32 v36, 4, v34
  v_add_nc_u32_e32  v36, 2, v36
  v_add_nc_u32_e32  v36, v35, v36         ; qs_off
  v_mul_lo_u32      v37, v33, 144         ; x_meta_off
  v_lshlrev_b32_e32 v38, 4, v34
  v_add_nc_u32_e32  v38, v37, v38         ; x_lo_off
  s_mov_b32 s60, 0x0f0f0f0f
  s_lshr_b32 s56, s16, 3                  ; n_full = K_blk / 8
  s_and_b32  s57, s16, 7                  ; tail_blks = K_blk & 7
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lmmidgpq8_tail
)ASM";

    auto emit_load_x = [&](int buf_base, int tok) {
        const int sp = 32 + tok * 2;
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v38, s[%d:%d]\n"
            "  global_load_b128 v[%d:%d], v38, s[%d:%d] offset:64\n"
            "  global_load_b64  v[%d:%d], v37, s[%d:%d] offset:128\n",
            buf_base,     buf_base + 3, sp, sp + 1,
            buf_base + 4, buf_base + 7, sp, sp + 1,
            buf_base + 8, buf_base + 9, sp, sp + 1);
        s += b;
    };
    auto emit_load_w = [&](int sp0, int sp1) {
        char b[320];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[60:63], v36, s[%d:%d]%s\n"
            "  global_load_u16  v68,      v35, s[%d:%d]%s\n"
            "  global_load_b128 v[69:72], v36, s[%d:%d]%s\n"
            "  global_load_u16  v77,      v35, s[%d:%d]%s\n",
            sp0, sp0 + 1, nt, sp0, sp0 + 1, nt, sp1, sp1 + 1, nt, sp1, sp1 + 1, nt);
        s += b;
    };
    auto emit_unpack_w = [&](bool is_tail) {
        for (int i = 0; i < 4; ++i) {
            char b[256];
            std::snprintf(b, sizeof(b),
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n",
                64 + i, 60 + i, 64 + i, 64 + i, 60 + i, 60 + i,
                73 + i, 69 + i, 73 + i, 73 + i, 69 + i, 69 + i);
            s += b;
        }
        s +=
            "  v_cvt_f32_f16_e32 v68, v68\n"
            "  v_cvt_f32_f16_e32 v77, v77\n";
        if (is_tail) {
            s +=
                "  v_cmp_gt_u32_e32 vcc_lo, s57, v33\n"
                "  v_cndmask_b32_e32 v68, 0, v68, vcc_lo\n"
                "  v_cndmask_b32_e32 v77, 0, v77, vcc_lo\n";
        }
    };
    auto emit_dot_tok = [&](int buf_base, int tok, int acc_off) {
        const int xl = buf_base;
        const int xh = buf_base + 4;
        const int xd = buf_base + 8;
        const int xn = buf_base + 9;
        const int a0 = acc_off + 1 + tok;
        const int a1 = acc_off + 9 + tok;
        char b[2048];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v78, 0\n"
            "  v_mov_b32_e32 v79, 0\n"
            "  v_dot4_i32_iu8 v78, v60, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v64, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v69, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v73, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v61, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v65, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v70, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v74, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v62, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v66, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v71, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v75, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v63, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v67, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v72, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v76, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v78, v78\n"
            "  v_cvt_f32_i32_e32 v79, v79\n"
            "  v_fma_f32         v78, v78, v%d, v%d\n"
            "  v_fma_f32         v79, v79, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v78, v68\n"
            "  v_fmac_f32_e32    v%d, v79, v77\n",
            xl + 0, xh + 0, xl + 0, xh + 0,
            xl + 1, xh + 1, xl + 1, xh + 1,
            xl + 2, xh + 2, xl + 2, xh + 2,
            xl + 3, xh + 3, xl + 3, xh + 3,
            xd, xn, xd, xn, a0, a1);
        s += b;
    };
    auto emit_gen_tok_loop = [&](const std::string & tag, int acc_off) {
        for (int t = 0; t < 8; ++t) {
            const int cur_buf = (t & 1) ? 50 : 40;
            const int nxt_buf = (t & 1) ? 40 : 50;
            if (t < 7) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_gt_u32 s29, %d\n"
                    "  s_cbranch_scc0 .Lmmidgpq8_%s_w0_%d\n",
                    t + 1, tag.c_str(), t);
                s += tb;
                emit_load_x(nxt_buf, t + 1);
                std::snprintf(tb, sizeof(tb),
                    "  s_waitcnt vmcnt(3)\n"
                    "  s_branch .Lmmidgpq8_%s_dot_%d\n"
                    ".Lmmidgpq8_%s_w0_%d:\n"
                    "  s_waitcnt vmcnt(0)\n"
                    ".Lmmidgpq8_%s_dot_%d:\n",
                    tag.c_str(), t, tag.c_str(), t, tag.c_str(), t);
                s += tb;
                emit_dot_tok(cur_buf, t, acc_off);
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_le_u32 s29, %d\n"
                    "  s_cbranch_scc1 .Lmmidgpq8_%s_done\n",
                    t + 1, tag.c_str());
                s += tb;
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_dot_tok(cur_buf, 7, acc_off);
            }
        }
        s += ".Lmmidgpq8_" + tag + "_done:\n";
    };
    auto emit_k_step = [&](const std::string & tag, bool is_tail) {
        // Fast path for count <= 2: X stays resident in v[40:59] across BOTH gate & up (ZERO X reload!)
        s += "  s_cmp_gt_u32 s29, 2\n"
             "  s_cbranch_scc1 .Lmmidgpq8_" + tag + "_g3\n";
        emit_load_w(8, 10);
        emit_load_x(40, 0);
        s += "  s_cmp_eq_u32 s29, 2\n"
             "  s_cbranch_scc0 .Lmmidgpq8_" + tag + "_c1\n";
        // count == 2
        emit_load_x(50, 1);
        s += "  s_waitcnt vmcnt(6)\n";
        emit_unpack_w(is_tail);
        s += "  s_waitcnt vmcnt(3)\n";
        emit_dot_tok(40, 0, 0);
        s += "  s_waitcnt vmcnt(0)\n";
        emit_dot_tok(50, 1, 0);
        emit_load_w(72, 74);
        s += "  s_waitcnt vmcnt(0)\n";
        emit_unpack_w(is_tail);
        emit_dot_tok(40, 0, 16);
        emit_dot_tok(50, 1, 16);
        s += "  s_branch .Lmmidgpq8_" + tag + "_end\n"
             ".Lmmidgpq8_" + tag + "_c1:\n"
             "  s_waitcnt vmcnt(3)\n";
        emit_unpack_w(is_tail);
        s += "  s_waitcnt vmcnt(0)\n";
        emit_dot_tok(40, 0, 0);
        emit_load_w(72, 74);
        s += "  s_waitcnt vmcnt(0)\n";
        emit_unpack_w(is_tail);
        emit_dot_tok(40, 0, 16);
        s += "  s_branch .Lmmidgpq8_" + tag + "_end\n"
             ".Lmmidgpq8_" + tag + "_g3:\n";
        // count >= 3: gate pass then up pass (X hot in L0 cache!)
        emit_load_w(8, 10);
        emit_load_x(40, 0);
        s += "  s_waitcnt vmcnt(3)\n";
        emit_unpack_w(is_tail);
        emit_gen_tok_loop(tag + "g", 0);
        emit_load_w(72, 74);
        emit_load_x(40, 0);
        s += "  s_waitcnt vmcnt(3)\n";
        emit_unpack_w(is_tail);
        emit_gen_tok_loop(tag + "u", 16);
        s += ".Lmmidgpq8_" + tag + "_end:\n";
    };

    s += ".Lmmidgpq8_lp:\n";
    emit_k_step("m", false);
    s += R"ASM(
  v_add_nc_u32_e32 v35, 528,  v35
  v_add_nc_u32_e32 v36, 528,  v36
  v_add_nc_u32_e32 v37, 1152, v37
  v_add_nc_u32_e32 v38, 1152, v38
  s_sub_u32 s56, s56, 1
  s_cmp_gt_u32 s56, 0
  s_cbranch_scc1 .Lmmidgpq8_lp

.Lmmidgpq8_tail:
  s_cmp_eq_u32 s57, 0
  s_cbranch_scc1 .Lmmidgpq8_reduce
  s_lshr_b32 s58, s16, 3
  s_lshl_b32 s58, s58, 3
  s_sub_u32  s59, s57, 1
  v_min_u32_e32 v78, s59, v33
  v_add_nc_u32_e32 v78, s58, v78
  v_mul_lo_u32      v35, v78, 66
  v_lshlrev_b32_e32 v36, 4, v34
  v_add_nc_u32_e32  v36, 2, v36
  v_add_nc_u32_e32  v36, v35, v36
  v_mul_lo_u32      v37, v78, 144
  v_lshlrev_b32_e32 v38, 4, v34
  v_add_nc_u32_e32  v38, v37, v38
)ASM";
    emit_k_step("t", true);

    s += ".Lmmidgpq8_reduce:\n";
    for (int t = 0; t < 8; ++t) {
        const int g0 = 1 + t, g1 = 9 + t;
        const int u0 = 17 + t, u1 = 25 + t;
        const int pr = 48 + t;
        if (t > 0) {
            char cb[128];
            std::snprintf(cb, sizeof(cb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lmmidgpq8_exit\n", t);
            s += cb;
        }
        char sb[1792];
        std::snprintf(sb, sizeof(sb),
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  ds_swizzle_b32 v76, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v77, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v78, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v79, v%d offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v76\n"
            "  v_add_f32_e32 v%d, v%d, v77\n"
            "  v_add_f32_e32 v%d, v%d, v78\n"
            "  v_add_f32_e32 v%d, v%d, v79\n",
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g1, u0, u1,
            g0, g0, g1, g1, u0, u0, u1, u1);
        s += sb;
        char stb[1536];
        std::snprintf(stb, sizeof(stb),
            "  s_lshr_b32   s64, s%d, 8\n"
            "  s_and_b32    s65, s%d, 255\n"
            "  s_mul_i32    s62, s64, s27\n"
            "  s_mul_hi_u32 s63, s64, s27\n"
            "  s_add_u32    s62, s14, s62\n"
            "  s_addc_u32   s63, s15, s63\n"
            "  s_mul_i32    s64, s65, s26\n"
            "  s_mul_hi_u32 s65, s65, s26\n"
            "  s_add_u32    s62, s62, s64\n"
            "  s_addc_u32   s63, s63, s65\n"
            "  v_mul_f32_e32 v78, 0xbfb8aa3b, v%d\n"
            "  v_mul_f32_e32 v79, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v78, v78\n"
            "  v_exp_f32_e32 v79, v79\n"
            "  v_add_f32_e32 v78, 1.0, v78\n"
            "  v_add_f32_e32 v79, 1.0, v79\n"
            "  v_rcp_f32_e32 v78, v78\n"
            "  v_rcp_f32_e32 v79, v79\n"
            "  v_mul_f32_e32 v78, v%d, v78\n"
            "  v_mul_f32_e32 v79, v%d, v79\n"
            "  v_mul_f32_e32 v78, v78, v%d\n"
            "  v_mul_f32_e32 v79, v79, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s66, vcc_lo\n"
            "  s_cbranch_execz .Lmmidgpq8_st_dn_%d\n"
            "  s_add_u32 s64, s28, 1\n"
            "  s_cmp_lt_u32 s64, s17\n"
            "  s_cbranch_scc0 .Lmmidgpq8_st1_%d\n"
            "  global_store_b64 v39, v[78:79], s[62:63]\n"
            "  s_branch .Lmmidgpq8_st_dn_%d\n"
            ".Lmmidgpq8_st1_%d:\n"
            "  global_store_b32 v39, v78, s[62:63]\n"
            ".Lmmidgpq8_st_dn_%d:\n"
            "  s_mov_b32 exec_lo, s66\n",
            pr, pr, g0, g1, g0, g1, u0, u1, t, t, t, t, t);
        s += stb;
    }
    s += ".Lmmidgpq8_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// 13d. mul_mat_id_t8_wsum_pq4_1_k512_q8: ka_mul_mat_id_t (80 B, wg=32, gx=div_ceil(N,4), gy=1, gz=max_tasks8)
//      16-lane half-wave (4 rows/Wave32, 100% SIMD utilization on K=512 / K_blk=4!), zero K-loop, 4 swizzles,
//      simultaneous 2-lane global_atomic_add_f32! VGPRs v0..v71 (.vgprs 72), SGPRs s0..s70 (.sgprs 80), LDS 0.
inline void append_mul_mat_id_t8_wsum_pq4_1_k512_q8(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_1_nt_hint(is_gfx12);
    s += R"ASM(
.kernel mul_mat_id_t8_wsum_pq4_1_k512_q8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids(tasks8_va), dst_va(ws)
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk=4(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01(20), nb02(21), nb11(22), nb12(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; w_va_lo(24), w_va_hi(25), w_tok_stride(26), ws_nb1(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; r_base = wg_x * 4
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidwsk5_exit

  ; task = tasks8_va + wg_z * 40
  s_mul_i32    s62, s4, 40
  s_mul_hi_u32 s63, s4, 40
  s_add_u32    s12, s12, s62
  s_addc_u32   s13, s13, s63
  s_load_b64   s[30:31], s[12:13], 0x0    ; s30 = expert, s31 = count (0..8)
  s_load_b128  s[48:51], s[12:13], 0x8    ; pairs[0..3]
  s_load_b128  s[52:55], s[12:13], 0x18   ; pairs[4..7]
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lmmidwsk5_exit
  s_cmp_ge_u32 s30, s18
  s_cbranch_scc1 .Lmmidwsk5_exit
  s_min_u32    s29, s31, 8                ; count = min(count, 8)

  ; dst_va += r_base * 4
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lmmidwsk5_hasx
  s_mov_b32    s22, 0
.Lmmidwsk5_hasx:
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int sp = 32 + t * 2;
        const int pr = 48 + t;
        char xb[512];
        if (t == 0) {
            std::snprintf(xb, sizeof(xb),
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s23\n"
                "  s_mul_hi_u32 s63, s64, s23\n"
                "  s_add_u32    s%d, s10, s62\n"
                "  s_addc_u32   s%d, s11, s63\n"
                "  s_mul_i32    s64, s65, s22\n"
                "  s_mul_hi_u32 s65, s65, s22\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n",
                pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1);
        } else {
            std::snprintf(xb, sizeof(xb),
                "  s_cmp_gt_u32 s29, %d\n"
                "  s_cbranch_scc0 .Lmmidwsk5_xc_%d\n"
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s23\n"
                "  s_mul_hi_u32 s63, s64, s23\n"
                "  s_add_u32    s%d, s10, s62\n"
                "  s_addc_u32   s%d, s11, s63\n"
                "  s_mul_i32    s64, s65, s22\n"
                "  s_mul_hi_u32 s65, s65, s22\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n"
                "  s_branch .Lmmidwsk5_xd_%d\n"
                ".Lmmidwsk5_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lmmidwsk5_xd_%d:\n",
                t, t, pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1, t, t, sp, sp + 1, t);
        }
        s += xb;
    }
    s += R"ASM(
  ; src0 expert + row0(r_base) / row1(min(r_base+1, N-1)) ptrs
  s_mul_i32    s62, s30, s21
  s_mul_hi_u32 s63, s30, s21
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s10, s8,  s62
  s_addc_u32   s11, s9,  s63
  s_mul_i32    s62, s28, s20
  s_mul_hi_u32 s63, s28, s20
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63

  ; Half-wave extra byte offsets (2 * nb01 if in bounds, else 0)
  s_lshl_b32   s56, s20, 1                ; 2 * nb01
  s_add_u32    s64, s28, 2
  s_cmp_lt_u32 s64, s17
  s_cselect_b32 s58, s56, 0               ; extra0 for lanes 16..31
  s_add_u32    s64, s28, 3
  s_cmp_lt_u32 s64, s17
  s_cselect_b32 s59, s56, 0               ; extra1 for lanes 16..31
  s_mov_b32    s60, 0x0f0f0f0f
)ASM";
    for (int i = 1; i <= 16; ++i) {
        char zb[48];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v68, 4, v0            ; half (0 or 1)
  v_and_b32_e32     v70, 15, v0           ; h_lane (0..15)
  v_lshrrev_b32_e32 v17, 2, v70           ; blk_id (0..3)
  v_and_b32_e32     v18, 3, v70           ; sub (0..3)
  v_lshlrev_b32_e32 v23, 3, v68           ; store voffset: 0 (half 0) or 8 (half 1)
  v_lshlrev_b32_e32 v69, 1, v68
  v_add_nc_u32_e32  v69, s28, v69         ; r_eff0 = r_base + half*2
  v_add_nc_u32_e32  v71, 1, v69           ; r_eff1 = r_eff0 + 1

  v_mov_b32_e32     v64, s58
  v_mov_b32_e32     v65, s59
  v_cmp_ne_u32_e32  vcc_lo, 0, v68
  v_cndmask_b32_e32 v64, 0, v64, vcc_lo   ; extra0
  v_cndmask_b32_e32 v65, 0, v65, vcc_lo   ; extra1

  v_mul_lo_u32      v19, v17, 66          ; blk * 66
  v_add_nc_u32_e32  v66, v19, v65         ; dr1_off
  v_add_nc_u32_e32  v19, v19, v64         ; dr0_off
  v_lshlrev_b32_e32 v64, 4, v18           ; sub * 16
  v_add_nc_u32_e32  v64, 2, v64           ; 2 + sub * 16
  v_add_nc_u32_e32  v20, v19, v64         ; qs0_off
  v_add_nc_u32_e32  v67, v66, v64         ; qs1_off
  v_mul_lo_u32      v21, v17, 144         ; x_meta_off
  v_lshlrev_b32_e32 v22, 4, v18
  v_add_nc_u32_e32  v22, v21, v22         ; x_lo_off

  ; Single straight-line K=512 (4 blocks) load + unpack + token loop
)ASM";
    {
        char wb[320];
        std::snprintf(wb, sizeof(wb),
            "  global_load_b128 v[44:47], v20, s[8:9]%s\n"
            "  global_load_u16  v52,      v19, s[8:9]%s\n"
            "  global_load_b128 v[53:56], v67, s[10:11]%s\n"
            "  global_load_u16  v61,      v66, s[10:11]%s\n",
            nt, nt, nt, nt);
        s += wb;
    }
    s += R"ASM(  global_load_b128 v[24:27], v22, s[32:33]
  global_load_b128 v[28:31], v22, s[32:33] offset:64
  global_load_b64  v[32:33], v21, s[32:33] offset:128
  s_waitcnt vmcnt(3)
)ASM";
    for (int i = 0; i < 4; ++i) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_and_b32_e32     v%d, s60, v%d\n"
            "  v_and_b32_e32     v%d, s60, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_and_b32_e32     v%d, s60, v%d\n"
            "  v_and_b32_e32     v%d, s60, v%d\n",
            48 + i, 44 + i, 48 + i, 48 + i, 44 + i, 44 + i,
            57 + i, 53 + i, 57 + i, 57 + i, 53 + i, 53 + i);
        s += b;
    }
    s +=
        "  v_cvt_f32_f16_e32 v52, v52\n"
        "  v_cvt_f32_f16_e32 v61, v61\n";

    auto emit_dot_k5 = [&](int buf_base, int tok) {
        const int xl = buf_base, xh = buf_base + 4, xd = buf_base + 8, xn = buf_base + 9;
        const int a0 = 1 + tok, a1 = 9 + tok;
        char b[2048];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v62, 0\n"
            "  v_mov_b32_e32 v63, 0\n"
            "  v_dot4_i32_iu8 v62, v44, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v48, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v53, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v57, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v45, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v49, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v54, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v58, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v46, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v50, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v55, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v59, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v47, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v51, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v56, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v60, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v62, v62\n"
            "  v_cvt_f32_i32_e32 v63, v63\n"
            "  v_fma_f32         v62, v62, v%d, v%d\n"
            "  v_fma_f32         v63, v63, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v62, v52\n"
            "  v_fmac_f32_e32    v%d, v63, v61\n",
            xl + 0, xh + 0, xl + 0, xh + 0,
            xl + 1, xh + 1, xl + 1, xh + 1,
            xl + 2, xh + 2, xl + 2, xh + 2,
            xl + 3, xh + 3, xl + 3, xh + 3,
            xd, xn, xd, xn, a0, a1);
        s += b;
    };
    for (int t = 0; t < 8; ++t) {
        const int cur_buf = (t & 1) ? 34 : 24;
        const int nxt_buf = (t & 1) ? 24 : 34;
        if (t < 7) {
            const int sp = 32 + (t + 1) * 2;
            char tb[512];
            std::snprintf(tb, sizeof(tb),
                "  s_cmp_gt_u32 s29, %d\n"
                "  s_cbranch_scc0 .Lmmidwsk5_w0_%d\n"
                "  global_load_b128 v[%d:%d], v22, s[%d:%d]\n"
                "  global_load_b128 v[%d:%d], v22, s[%d:%d] offset:64\n"
                "  global_load_b64  v[%d:%d], v21, s[%d:%d] offset:128\n"
                "  s_waitcnt vmcnt(3)\n"
                "  s_branch .Lmmidwsk5_dot_%d\n"
                ".Lmmidwsk5_w0_%d:\n"
                "  s_waitcnt vmcnt(0)\n"
                ".Lmmidwsk5_dot_%d:\n",
                t + 1, t,
                nxt_buf, nxt_buf + 3, sp, sp + 1,
                nxt_buf + 4, nxt_buf + 7, sp, sp + 1,
                nxt_buf + 8, nxt_buf + 9, sp, sp + 1,
                t, t, t);
            s += tb;
            emit_dot_k5(cur_buf, t);
            std::snprintf(tb, sizeof(tb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lmmidwsk5_reduce\n",
                t + 1);
            s += tb;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
            emit_dot_k5(cur_buf, 7);
        }
    }

    s += ".Lmmidwsk5_reduce:\n";
    for (int t = 0; t < 8; ++t) {
        const int a0 = 1 + t, a1 = 9 + t;
        const int pr = 48 + t;
        if (t > 0) {
            char cb[128];
            std::snprintf(cb, sizeof(cb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lmmidwsk5_exit\n", t);
            s += cb;
        }
        char sb[768];
        std::snprintf(sb, sizeof(sb),
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n",
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1);
        s += sb;
        char stb[1536];
        std::snprintf(stb, sizeof(stb),
            "  s_lshr_b32   s64, s%d, 8\n"
            "  s_and_b32    s65, s%d, 255\n"
            "  s_mul_i32    s68, s64, s26\n"
            "  s_mul_hi_u32 s69, s64, s26\n"
            "  s_add_u32    s68, s24, s68\n"
            "  s_addc_u32   s69, s25, s69\n"
            "  s_lshl_b32   s66, s65, 2\n"
            "  s_add_u32    s68, s68, s66\n"
            "  s_addc_u32   s69, s69, 0\n"
            "  s_load_b32   s67, s[68:69], 0x0\n"
            "  s_mul_i32    s62, s64, s27\n"
            "  s_mul_hi_u32 s63, s64, s27\n"
            "  s_add_u32    s62, s14, s62\n"
            "  s_addc_u32   s63, s15, s63\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_mul_f32_e32 v64, s67, v%d\n"
            "  v_mul_f32_e32 v65, s67, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v70\n"
            "  s_and_saveexec_b32 s66, vcc_lo\n"
            "  s_cbranch_execz .Lmmidwsk5_st_dn_%d\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v69\n"
            "  s_and_saveexec_b32 s70, vcc_lo\n"
            "  s_cbranch_execz .Lmmidwsk5_st0_%d\n"
            "  global_atomic_add_f32 v23, v64, s[62:63]\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lmmidwsk5_st0_%d:\n"
            "  s_mov_b32 exec_lo, s70\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v71\n"
            "  s_and_saveexec_b32 s70, vcc_lo\n"
            "  s_cbranch_execz .Lmmidwsk5_st1_%d\n"
            "  global_atomic_add_f32 v23, v65, s[62:63] offset:4\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lmmidwsk5_st1_%d:\n"
            "  s_mov_b32 exec_lo, s70\n"
            ".Lmmidwsk5_st_dn_%d:\n"
            "  s_mov_b32 exec_lo, s66\n",
            pr, pr, a0, a1, t, t, t, t, t, t);
        s += stb;
    }
    s += ".Lmmidwsk5_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// 13c. mul_mat_id_t8_wsum_pq4_1_q8: ka_mul_mat_id_t (80 B, wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks8)
//      Fused expert-grouped MoE Down + Weighted Sum via global_atomic_add_f32 (2 rows/WG, 0 LDS, 0 barriers!)
//      ids_nb0/ids_nb1 = w_va(lo/hi), dst_nb1 = n_used*4 (w tok stride), dst_nb2 = ws->nb[1] (ws tok stride).
inline void append_mul_mat_id_t8_wsum_pq4_1_q8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_t8_wsum_pq4_1_q8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids(tasks8_va), dst_va(ws)
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01(20), nb02(21), nb11(22), nb12(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; w_va_lo(24), w_va_hi(25), w_tok_stride(26), ws_nb1(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidwspq8_exit

  ; task = tasks8_va + wg_z * 40
  s_mul_i32    s62, s4, 40
  s_mul_hi_u32 s63, s4, 40
  s_add_u32    s12, s12, s62
  s_addc_u32   s13, s13, s63
  s_load_b64   s[30:31], s[12:13], 0x0    ; s30 = expert, s31 = count (0..8)
  s_load_b128  s[48:51], s[12:13], 0x8    ; pairs[0..3]
  s_load_b128  s[52:55], s[12:13], 0x18   ; pairs[4..7]
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lmmidwspq8_exit
  s_cmp_ge_u32 s30, s18
  s_cbranch_scc1 .Lmmidwspq8_exit
  s_min_u32    s29, s31, 8                ; count = min(count, 8)

  ; dst_va += r0 * 4
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lmmidwspq8_hasx
  s_mov_b32    s22, 0                     ; nb11 = 0 when n_x <= 1
.Lmmidwspq8_hasx:
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int sp = 32 + t * 2;
        const int pr = 48 + t;
        char xb[512];
        if (t == 0) {
            std::snprintf(xb, sizeof(xb),
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s23\n"
                "  s_mul_hi_u32 s63, s64, s23\n"
                "  s_add_u32    s%d, s10, s62\n"
                "  s_addc_u32   s%d, s11, s63\n"
                "  s_mul_i32    s64, s65, s22\n"
                "  s_mul_hi_u32 s65, s65, s22\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n",
                pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1);
        } else {
            std::snprintf(xb, sizeof(xb),
                "  s_cmp_gt_u32 s29, %d\n"
                "  s_cbranch_scc0 .Lmmidwspq8_xc_%d\n"
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s23\n"
                "  s_mul_hi_u32 s63, s64, s23\n"
                "  s_add_u32    s%d, s10, s62\n"
                "  s_addc_u32   s%d, s11, s63\n"
                "  s_mul_i32    s64, s65, s22\n"
                "  s_mul_hi_u32 s65, s65, s22\n"
                "  s_add_u32    s%d, s%d, s64\n"
                "  s_addc_u32   s%d, s%d, s65\n"
                "  s_branch .Lmmidwspq8_xd_%d\n"
                ".Lmmidwspq8_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lmmidwspq8_xd_%d:\n",
                t, t, pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1, t, t, sp, sp + 1, t);
        }
        s += xb;
    }
    s += R"ASM(
  ; src0 expert + row0/row1 ptrs
  s_mul_i32    s62, s30, s21
  s_mul_hi_u32 s63, s30, s21
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s10, s8,  s62
  s_addc_u32   s11, s9,  s63
  s_mul_i32    s62, s28, s20
  s_mul_hi_u32 s63, s28, s20
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
)ASM";
    emit_pq4_1_q8_m8_body(s, ".Lmmidwspq8_", true, 2, is_gfx12);
}

// ============================================================================
// Shared 1-wave (wg=32), 2-row x up-to-16-tokens PQ4_1 x Q8_PQ128 DP4A body.
// Zero LDS, zero s_barrier, reads W ONCE for up to 16 tokens, amortizes every
// X load across 2 output rows, and double-buffers X across tokens.
// Expects:
//   v0=lane(0..31), s[8:9]=row0_va, s[10:11]=row1_va, s[14:15]=dst_va(+r0*4),
//   s16=K_blk(K/128), s17=N, s26=dst_nb1, s27=dst_nb2(MoE), s28=r0, s29=count(1..16),
//   Dense: s[34:35]=x_base_va(m0), s21=x_stride (nb11)
//   MoE:   s[34:35]=src1_q8_va, s22=nb11(0 if n_x<=1), s23=nb12, s[48:63]=pairs[0..15].
// Uses VGPRs v0..v79 (.vgprs 80), SGPRs s0..s79 (.sgprs 80).
// ============================================================================
inline void emit_pq4_1_q8_m16_body(std::string & s, const std::string & pfx, bool is_moe, bool is_gfx12 = false) {
    const char * nt = pq4_1_nt_hint(is_gfx12);
    auto emit_setup_xptr = [&](int tok) {
        if (!is_moe) {
            if (tok == 0) {
                s +=
                    "  s_mov_b32 s32, s34\n"
                    "  s_mov_b32 s33, s35\n";
            } else {
                s +=
                    "  s_add_u32  s32, s32, s21\n"
                    "  s_addc_u32 s33, s33, 0\n";
            }
        } else {
            const int pr = 48 + tok;
            char xb[512];
            std::snprintf(xb, sizeof(xb),
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s32, s64, s23\n"
                "  s_mul_hi_u32 s33, s64, s23\n"
                "  s_add_u32    s32, s34, s32\n"
                "  s_addc_u32   s33, s35, s33\n"
                "  s_mul_i32    s64, s65, s22\n"
                "  s_mul_hi_u32 s65, s65, s22\n"
                "  s_add_u32    s32, s32, s64\n"
                "  s_addc_u32   s33, s33, s65\n",
                pr, pr);
            s += xb;
        }
    };
    auto emit_load_x = [&](int buf_base, int tok) {
        emit_setup_xptr(tok);
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v38, s[32:33]\n"
            "  global_load_b128 v[%d:%d], v38, s[32:33] offset:64\n"
            "  global_load_b64  v[%d:%d], v37, s[32:33] offset:128\n",
            buf_base,     buf_base + 3,
            buf_base + 4, buf_base + 7,
            buf_base + 8, buf_base + 9);
        s += b;
    };
    auto emit_load_w = [&]() {
        char b[320];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[60:63], v36, s[8:9]%s\n"
            "  global_load_u16  v68,      v35, s[8:9]%s\n"
            "  global_load_b128 v[69:72], v36, s[10:11]%s\n"
            "  global_load_u16  v77,      v35, s[10:11]%s\n",
            nt, nt, nt, nt);
        s += b;
    };
    auto emit_unpack_w = [&]() {
        for (int i = 0; i < 4; ++i) {
            char b[320];
            std::snprintf(b, sizeof(b),
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s74, v%d\n"
                "  v_and_b32_e32     v%d, s74, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s74, v%d\n"
                "  v_and_b32_e32     v%d, s74, v%d\n",
                64 + i, 60 + i, 64 + i, 64 + i, 60 + i, 60 + i,
                73 + i, 69 + i, 73 + i, 73 + i, 69 + i, 69 + i);
            s += b;
        }
        s +=
            "  v_cvt_f32_f16_e32 v68, v68\n"
            "  v_cvt_f32_f16_e32 v77, v77\n";
    };
    auto emit_dot_tok = [&](int buf_base, int tok) {
        const int xl = buf_base;
        const int xh = buf_base + 4;
        const int xd = buf_base + 8;
        const int xn = buf_base + 9;
        const int a0 = 1 + tok;
        const int a1 = 17 + tok;
        char b[2048];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v78, 0\n"
            "  v_mov_b32_e32 v79, 0\n"
            "  v_dot4_i32_iu8 v78, v60, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v64, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v69, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v73, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v61, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v65, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v70, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v74, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v62, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v66, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v71, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v75, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v63, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v78, v67, v%d, v78 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v72, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v79, v76, v%d, v79 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v78, v78\n"
            "  v_cvt_f32_i32_e32 v79, v79\n"
            "  v_fma_f32         v78, v78, v%d, v%d\n"
            "  v_fma_f32         v79, v79, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v78, v68\n"
            "  v_fmac_f32_e32    v%d, v79, v77\n",
            xl + 0, xh + 0, xl + 0, xh + 0,
            xl + 1, xh + 1, xl + 1, xh + 1,
            xl + 2, xh + 2, xl + 2, xh + 2,
            xl + 3, xh + 3, xl + 3, xh + 3,
            xd, xn, xd, xn, a0, a1);
        s += b;
    };
    auto emit_tok_loop = [&](const std::string & tag) {
        for (int t = 0; t < 16; ++t) {
            const int cur_buf = (t & 1) ? 50 : 40;
            const int nxt_buf = (t & 1) ? 40 : 50;
            if (t < 15) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_gt_u32 s29, %d\n"
                    "  s_cbranch_scc0 %s%s_w0_%d\n",
                    t + 1, pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_load_x(nxt_buf, t + 1);
                std::snprintf(tb, sizeof(tb),
                    "  s_waitcnt vmcnt(3)\n"
                    "  s_branch %s%s_dot_%d\n"
                    "%s%s_w0_%d:\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "%s%s_dot_%d:\n",
                    pfx.c_str(), tag.c_str(), t,
                    pfx.c_str(), tag.c_str(), t,
                    pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_dot_tok(cur_buf, t);
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_le_u32 s29, %d\n"
                    "  s_cbranch_scc1 %s%s_done\n",
                    t + 1, pfx.c_str(), tag.c_str());
                s += tb;
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_dot_tok(cur_buf, 15);
            }
        }
        s += pfx + tag + "_done:\n";
    };

    for (int i = 1; i <= 32; ++i) {
        char zb[48];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s +=
        "  v_mov_b32_e32     v39, 0\n"
        "  v_lshrrev_b32_e32 v33, 2, v0\n"
        "  v_and_b32_e32     v34, 3, v0\n"
        "  v_mul_lo_u32      v35, v33, 66\n"
        "  v_lshlrev_b32_e32 v36, 4, v34\n"
        "  v_add_nc_u32_e32  v36, 2, v36\n"
        "  v_add_nc_u32_e32  v36, v35, v36\n"
        "  v_mul_lo_u32      v37, v33, 144\n"
        "  v_lshlrev_b32_e32 v38, 4, v34\n"
        "  v_add_nc_u32_e32  v38, v37, v38\n"
        "  s_mov_b32 s74, 0x0f0f0f0f\n"
        "  s_lshr_b32 s70, s16, 3\n"
        "  s_and_b32  s71, s16, 7\n"
        "  s_cmp_eq_u32 s70, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    s += pfx + "lp:\n";
    emit_load_w();
    emit_load_x(40, 0);
    s += "  s_waitcnt vmcnt(3)\n";
    emit_unpack_w();
    emit_tok_loop("m");
    s +=
        "  v_add_nc_u32_e32 v35, 528,  v35\n"
        "  v_add_nc_u32_e32 v36, 528,  v36\n"
        "  v_add_nc_u32_e32 v37, 1152, v37\n"
        "  v_add_nc_u32_e32 v38, 1152, v38\n"
        "  s_sub_u32 s70, s70, 1\n"
        "  s_cmp_gt_u32 s70, 0\n"
        "  s_cbranch_scc1 " + pfx + "lp\n";

    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s71, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_lshr_b32 s72, s16, 3\n"
        "  s_lshl_b32 s72, s72, 3\n"
        "  s_sub_u32  s73, s71, 1\n"
        "  v_min_u32_e32 v79, s73, v33\n"
        "  v_add_nc_u32_e32 v79, s72, v79\n"
        "  v_mul_lo_u32      v35, v79, 66\n"
        "  v_lshlrev_b32_e32 v36, 4, v34\n"
        "  v_add_nc_u32_e32  v36, 2, v36\n"
        "  v_add_nc_u32_e32  v36, v35, v36\n"
        "  v_mul_lo_u32      v37, v79, 144\n"
        "  v_lshlrev_b32_e32 v38, 4, v34\n"
        "  v_add_nc_u32_e32  v38, v37, v38\n";
    emit_load_w();
    emit_load_x(40, 0);
    s += "  s_waitcnt vmcnt(3)\n";
    emit_unpack_w();
    s +=
        "  v_cmp_gt_u32_e32 vcc_lo, s71, v33\n"
        "  v_cndmask_b32_e32 v68, 0, v68, vcc_lo\n"
        "  v_cndmask_b32_e32 v77, 0, v77, vcc_lo\n";
    emit_tok_loop("t");

    s += pfx + "reduce:\n";
    for (int t = 0; t < 16; ++t) {
        const int a0 = 1 + t;
        const int a1 = 17 + t;
        if (t > 0) {
            char cb[128];
            std::snprintf(cb, sizeof(cb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 %sexit\n",
                t, pfx.c_str());
            s += cb;
        }
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_half_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_mirror row_mask:0xf bank_mask:0xf\n"
            "  ds_swizzle_b32 v78, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v79, v%d offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v78\n"
            "  v_add_f32_e32 v%d, v%d, v79\n",
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a1, a0, a0, a1, a1);
        s += sb;
        if (is_moe) {
            const int pr = 48 + t;
            char db[512];
            std::snprintf(db, sizeof(db),
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s66, s64, s27\n"
                "  s_mul_hi_u32 s67, s64, s27\n"
                "  s_add_u32    s66, s14, s66\n"
                "  s_addc_u32   s67, s15, s67\n"
                "  s_mul_i32    s64, s65, s26\n"
                "  s_mul_hi_u32 s65, s65, s26\n"
                "  s_add_u32    s66, s66, s64\n"
                "  s_addc_u32   s67, s67, s65\n",
                pr, pr);
            s += db;
        } else {
            char db[256];
            if (t == 0) {
                std::snprintf(db, sizeof(db),
                    "  s_mov_b32 s66, s14\n"
                    "  s_mov_b32 s67, s15\n");
            } else {
                std::snprintf(db, sizeof(db),
                    "  s_mul_i32    s64, %d, s26\n"
                    "  s_mul_hi_u32 s65, %d, s26\n"
                    "  s_add_u32    s66, s14, s64\n"
                    "  s_addc_u32   s67, s15, s65\n",
                    t, t);
            }
            s += db;
        }
        char stb[1024];
        std::snprintf(stb, sizeof(stb),
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s75, vcc_lo\n"
            "  s_cbranch_execz %sst_dn_%d\n"
            "  s_add_u32    s76, s28, 1\n"
            "  s_cmp_lt_u32 s76, s17\n"
            "  s_cbranch_scc0 %sst_1_%d\n"
            "  v_mov_b32_e32 v78, v%d\n"
            "  v_mov_b32_e32 v79, v%d\n"
            "  global_store_b64 v39, v[78:79], s[66:67]\n"
            "  s_branch %sst_dn_%d\n"
            "%sst_1_%d:\n"
            "  global_store_b32 v39, v%d, s[66:67]\n"
            "%sst_dn_%d:\n"
            "  s_mov_b32 exec_lo, s75\n",
            pfx.c_str(), t, pfx.c_str(), t, a0, a1, pfx.c_str(), t,
            pfx.c_str(), t, a0, pfx.c_str(), t);
        s += stb;
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}

// 14. mul_mat_w32_pq4_1_q8_m16: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=div_ceil(M,16), gz=B)
//     Dense PQ4_1 x Q8_PQ128 (2 rows x up to 16 tokens: reads W ONCE per 16 tokens, 2-row X reuse!)
inline void append_mul_mat_w32_pq4_1_q8_m16(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_1_q8_m16
  .workgroup_id x y z
  .vgprs 80
  .sgprs 80
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(q8_pq)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01(20), nb11(21), dst_nb1(22), M(23)
  s_load_b128 s[68:71], s[0:1], 0x30      ; nb02(68), nb12(69), dst_nb2(70), r2(71)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmpq4m16_exit
  s_lshl_b32   s30, s3, 4                 ; m0 = wg_y * 16
  s_cmp_ge_u32 s30, s23
  s_cbranch_scc1 .Lmmpq4m16_exit
  s_sub_u32    s29, s23, s30
  s_min_u32    s29, s29, 16               ; count = min(16, M - m0)
  s_mov_b32    s26, s22                   ; dst_nb1

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmpq4m16_noz
  s_mul_i32    s64, s4, s69
  s_mul_hi_u32 s65, s4, s69
  s_add_u32    s10, s10, s64
  s_addc_u32   s11, s11, s65
  s_mul_i32    s64, s4, s70
  s_mul_hi_u32 s65, s4, s70
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65
  s_mov_b32    s64, s4
  s_cmp_le_u32 s71, 1
  s_cbranch_scc1 .Lmmpq4m16_zdone
  s_mov_b32    s64, 0
  s_mov_b32    s65, s4
.Lmmpq4m16_zdiv:
  s_cmp_ge_u32 s65, s71
  s_cbranch_scc0 .Lmmpq4m16_zdone
  s_sub_u32    s65, s65, s71
  s_add_u32    s64, s64, 1
  s_branch .Lmmpq4m16_zdiv
.Lmmpq4m16_zdone:
  s_mul_i32    s66, s64, s68
  s_mul_hi_u32 s67, s64, s68
  s_add_u32    s8,  s8,  s66
  s_addc_u32   s9,  s9,  s67
.Lmmpq4m16_noz:

  ; dst_va += m0 * dst_nb1 + r0 * 4
  s_mul_i32    s64, s30, s26
  s_mul_hi_u32 s65, s30, s26
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65
  s_lshl_b32   s64, s28, 2
  s_lshr_b32   s65, s28, 30
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65

  ; x_base_va(m0) -> s[34:35] (before overwriting s[10:11] with row1_va)
  s_mul_i32    s64, s30, s21
  s_mul_hi_u32 s65, s30, s21
  s_add_u32    s34, s10, s64
  s_addc_u32   s35, s11, s65

  ; row1_va -> s[10:11], row0_va -> s[8:9]
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s66, s65, s20
  s_mul_hi_u32 s67, s65, s20
  s_add_u32    s10, s8,  s66
  s_addc_u32   s11, s9,  s67
  s_mul_i32    s66, s28, s20
  s_mul_hi_u32 s67, s28, s20
  s_add_u32    s8,  s8,  s66
  s_addc_u32   s9,  s9,  s67
)ASM";
    emit_pq4_1_q8_m16_body(s, ".Lmmpq4m16_", false, is_gfx12);
}

// 15. mul_mat_id_t16_pq4_1_q8: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks16)
//     Expert-grouped MoE PQ4_1 x Q8_PQ128 via moe_plan_t16 (2 rows x <=16 tokens, reads W ONCE!)
inline void append_mul_mat_id_t16_pq4_1_q8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_t16_pq4_1_q8
  .workgroup_id x y z
  .vgprs 80
  .sgprs 80
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids(tasks16_va), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01(20), nb02(21), nb11(22), nb12(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0(24), ids_nb1(25), dst_nb1(26), dst_nb2(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidpq16_exit

  ; task = tasks16_va + wg_z * 72
  s_mul_i32    s64, s4, 72
  s_mul_hi_u32 s65, s4, 72
  s_add_u32    s12, s12, s64
  s_addc_u32   s13, s13, s65
  s_load_b64   s[30:31], s[12:13], 0x0    ; s30 = expert, s31 = count (0..16)
  s_load_b128  s[48:51], s[12:13], 0x8    ; pairs[0..3]
  s_load_b128  s[52:55], s[12:13], 0x18   ; pairs[4..7]
  s_load_b128  s[56:59], s[12:13], 0x28   ; pairs[8..11]
  s_load_b128  s[60:63], s[12:13], 0x38   ; pairs[12..15]
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lmmidpq16_exit
  s_min_u32    s29, s31, 16               ; count = min(count, 16)

  ; dst_va += r0 * 4
  s_lshl_b32   s64, s28, 2
  s_lshr_b32   s65, s28, 30
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65

  ; Invalid expert (e >= n_expert): zero dst for all active pairs
  s_cmp_ge_u32 s30, s18
  s_cbranch_scc0 .Lmmidpq16_exp_ok
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v78, 0
  v_mov_b32_e32 v79, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s75, vcc_lo
  s_cbranch_execz .Lmmidpq16_exit
)ASM";
    for (int t = 0; t < 16; ++t) {
        const int pr = 48 + t;
        char zb[1024];
        if (t > 0) {
            std::snprintf(zb, sizeof(zb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lmmidpq16_exit\n", t);
            s += zb;
        }
        std::snprintf(zb, sizeof(zb),
            "  s_lshr_b32   s64, s%d, 8\n"
            "  s_and_b32    s65, s%d, 255\n"
            "  s_mul_i32    s66, s64, s27\n"
            "  s_mul_hi_u32 s67, s64, s27\n"
            "  s_add_u32    s66, s14, s66\n"
            "  s_addc_u32   s67, s15, s67\n"
            "  s_mul_i32    s64, s65, s26\n"
            "  s_mul_hi_u32 s65, s65, s26\n"
            "  s_add_u32    s66, s66, s64\n"
            "  s_addc_u32   s67, s67, s65\n"
            "  s_add_u32    s76, s28, 1\n"
            "  s_cmp_lt_u32 s76, s17\n"
            "  s_cbranch_scc0 .Lmmidpq16_z1_%d\n"
            "  global_store_b64 v39, v[78:79], s[66:67]\n"
            "  s_branch .Lmmidpq16_zd_%d\n"
            ".Lmmidpq16_z1_%d:\n"
            "  global_store_b32 v39, v78, s[66:67]\n"
            ".Lmmidpq16_zd_%d:\n",
            pr, pr, t, t, t, t);
        s += zb;
    }
    s += R"ASM(
  s_branch .Lmmidpq16_exit
.Lmmidpq16_exp_ok:
  ; Save src1_q8_va in s[34:35] before overwriting s[10:11] with row1_va
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lmmidpq16_hasx
  s_mov_b32    s22, 0
.Lmmidpq16_hasx:
  ; src0 expert base -> s[8:9], then row1_va -> s[10:11], row0_va -> s[8:9]
  s_mul_i32    s64, s30, s21
  s_mul_hi_u32 s65, s30, s21
  s_add_u32    s8,  s8,  s64
  s_addc_u32   s9,  s9,  s65
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s66, s65, s20
  s_mul_hi_u32 s67, s65, s20
  s_add_u32    s10, s8,  s66
  s_addc_u32   s11, s9,  s67
  s_mul_i32    s66, s28, s20
  s_mul_hi_u32 s67, s28, s20
  s_add_u32    s8,  s8,  s66
  s_addc_u32   s9,  s9,  s67
)ASM";
    emit_pq4_1_q8_m16_body(s, ".Lmmidpq16_", true, is_gfx12);
}

// 2b. fwht128_f32_to_f16: ka_quantize_q8_pq128_t (wg=128, gx=div_ceil(n_blocks,4), gy=n_rows)
//     Fused 128-point FWHT + FP32->FP16 output (256 B / 128 elems, half bandwidth for WMMA!)
inline void append_fwht128_f32_to_f16(std::string & s) {
    s += R"ASM(
.kernel fwht128_f32_to_f16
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
  s_cbranch_scc1 .Lfwhth_exit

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
  s_lshl_b32   s14, s13, 8                ; blk * 256 bytes (128 FP16)
  s_lshr_b32   s15, s13, 24
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  v_lshlrev_b32_e32 v11, 2, v0
  v_lshlrev_b32_e32 v12, 1, v0
  global_load_b32 v1, v11, s[4:5]
  global_load_b32 v2, v11, s[4:5] offset:128
  global_load_b32 v3, v11, s[4:5] offset:256
  global_load_b32 v4, v11, s[4:5] offset:384
  s_waitcnt vmcnt(0)
)ASM";
    emit_fwht128_wave32(s, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0);
    s += R"ASM(
  v_cvt_f16_f32_e32 v1, v1
  v_cvt_f16_f32_e32 v2, v2
  v_cvt_f16_f32_e32 v3, v3
  v_cvt_f16_f32_e32 v4, v4
  global_store_b16 v12, v1, s[6:7]
  global_store_b16 v12, v2, s[6:7] offset:64
  global_store_b16 v12, v3, s[6:7] offset:128
  global_store_b16 v12, v4, s[6:7] offset:192
.Lfwhth_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 16. mul_mat_w32_wmma16_pq4_1: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,16), gy=1, gz=div_ceil(M,16) or max_tasks16)
//     1-wave (wg=32) 16x16 GFX11 WMMA for PQ4_1 x FP16(fwht128_f32_to_f16).
//     Zero s_barrier, reads each PQ4_1 weight block ONCE (both low & high nibbles from registers),
//     overlaps X half1 prefetch with half0 WMMAs, 4.6 KB LDS, 64 VGPRs -> max occupancy!
inline void append_mul_mat_w32_wmma16_pq4_1(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_w32_wmma16_pq4_1
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 4672
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  v_mov_b32_e32 v52, v0                   ; save lane (0..31)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(x_rot FP16)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks16), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert(0=dense), n_x(M if dense)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 4                 ; n_base = wg_x * 16
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqw16_exit

  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqw16_dense_hdr

  ; MoE mode: task = tasks16_va + wg_z * 72
  s_mul_i32    s48, s4, 72
  s_mul_hi_u32 s49, s4, 72
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0    ; s46 = expert, s47 = count (0..16)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqw16_exit
  s_min_u32    s47, s47, 16
  s_branch .Lpqw16_hdr_done

.Lpqw16_dense_hdr:
  s_mov_b32    s46, 0
  s_lshl_b32   s49, s4, 4                 ; tok_base = wg_z * 16
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lpqw16_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 16               ; count = min(16, M - tok_base)

.Lpqw16_hdr_done:
  ; Cache sh_pairs[0..count-1] in LDS @ 4608 (1 wave -> no s_barrier!)
  v_cmp_gt_u32_e32 vcc_lo, s47, v52
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqw16_pairs_dn
  v_lshlrev_b32_e32 v8, 2, v52
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqw16_dense_pairs
  v_add_nc_u32_e32  v9, 8, v8
  global_load_b32   v10, v9, s[12:13]
  s_waitcnt vmcnt(0)
  s_branch .Lpqw16_pairs_st
.Lpqw16_dense_pairs:
  v_add_nc_u32_e32  v10, s49, v52
  v_lshlrev_b32_e32 v10, 8, v10
.Lpqw16_pairs_st:
  ds_store_b32      v8, v10 offset:4608
.Lpqw16_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)

  ; Invalid expert check (MoE only)
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqw16_exp_ok
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lpqw16_zero
  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lpqw16_exp_ok
  s_mov_b32    s22, 0
.Lpqw16_exp_ok:

  s_mov_b32  s56, 0x64006400
  s_mov_b32  s57, 0xe408e408
  s_lshr_b32 s49, s16, 7                  ; K_blk = K / 128
  v_mov_b32_e32 v0, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0

  ; Loader coords: lr = lane >> 1 (0..15), lh = lane & 1 (0..1)
  v_lshrrev_b32_e32 v8,  1, v52           ; lr
  v_and_b32_e32     v9,  1, v52           ; lh
  v_add_nc_u32_e32  v10, s28, v8          ; n_global = n_base + lr
  v_cmp_gt_u32_e32  vcc_lo, s17, v10
  s_mov_b32         s60, vcc_lo           ; w_valid
  v_cmp_gt_u32_e32  vcc_lo, s47, v8
  s_mov_b32         s62, vcc_lo           ; x_valid

  ; w_row_ptr = src0_exp + n_global * nb01 -> v[42:43]
  v_mul_lo_u32      v61, v10, s20
  v_mul_hi_u32      v62, v10, s20
  v_add_co_u32      v42, vcc_lo, s8, v61
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v62, vcc_lo

  ; x_row_ptr = src1 + tok(lr)*nb12 + slot(lr)*nb11 -> v[44:45]
  v_mov_b32_e32 v44, s10
  v_mov_b32_e32 v45, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqw16_xptr_dn
  v_lshlrev_b32_e32 v61, 2, v8
  ds_load_b32       v61, v61 offset:4608
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v62, 8,   v61         ; tok
  v_and_b32_e32     v63, 255, v61         ; slot
  v_mul_lo_u32      v61, v62, s23
  v_mul_hi_u32      v62, v62, s23
  v_add_co_u32      v44, vcc_lo, v44, v61
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v62, vcc_lo
  v_mul_lo_u32      v61, v63, s22
  v_mul_hi_u32      v62, v63, s22
  v_add_co_u32      v44, vcc_lo, v44, v61
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v62, vcc_lo
.Lpqw16_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; LDS write/read offsets (row stride 144 B = 64 FP16 + 8 FP16 pad)
  v_mul_lo_u32      v46, v8,  144
  v_lshlrev_b32_e32 v61, 6,   v9          ; lh * 64 B (32 FP16)
  v_add_nc_u32_e32  v46, v46, v61         ; lds_w_wr
  v_add_nc_u32_e32  v47, 2304, v46        ; lds_x_wr
  v_and_b32_e32     v61, 15,  v52         ; lane & 15
  v_mul_lo_u32      v48, v61, 144         ; w_rd (sh_W @ 0)
  v_add_nc_u32_e32  v49, 2304, v48        ; x_rd (sh_X @ 2304)
)ASM";
    if (is_gfx12) {
        s += "  v_bfe_u32         v61, v52, 4, 1\n"
             "  v_lshlrev_b32_e32 v61, 4, v61\n"
             "  v_add_nc_u32_e32  v48, v48, v61\n"
             "  v_add_nc_u32_e32  v49, v49, v61\n";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v50, 5,   v9
  v_add_nc_u32_e32  v50, 2,   v50         ; w_q_off = 2 + lh * 32
  v_lshlrev_b32_e32 v51, 6,   v9          ; x_h_off = lh * 64

  s_mov_b32 s48, 0                        ; k_blk = 0
.Lpqw16_kloop:
  s_cmp_lt_u32 s48, s49
  s_cbranch_scc0 .Lpqw16_store

  s_mul_i32  s52, s48, 66                 ; k_blk * 66
  s_lshl_b32 s53, s48, 8                  ; k_blk * 256 (128 FP16)

  ; Load 1 full PQ4_1 block (dr + 32B qs per lane -> 64B per row) ONCE!
  s_cmp_eq_u32 s60, 0xffffffff
  s_cbranch_scc1 .Lpqw16_w_all
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_mov_b32_e32 v32, 0
.Lpqw16_w_all:
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz .Lpqw16_wld_dn
  v_add_co_u32        v61, vcc_lo, s52, v42
  v_add_co_ci_u32_e32 v62, vcc_lo, 0,   v43, vcc_lo
  global_load_u16     v32,      v[61:62], off
  v_add_co_u32        v61, vcc_lo, v61, v50
  v_add_co_ci_u32_e32 v62, vcc_lo, 0,   v62, vcc_lo
  global_load_b128    v[24:27], v[61:62], off
  global_load_b128    v[28:31], v[61:62], off offset:16
.Lpqw16_wld_dn:
  s_mov_b32 exec_lo, s50

  ; Issue FP16 X half0 loads (k = 0..63 -> 64 B/lane = 4x b128) alongside W!
  s_cmp_eq_u32 s62, 0xffffffff
  s_cbranch_scc1 .Lpqw16_x0_all
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v53, 0
  v_mov_b32_e32 v54, 0
  v_mov_b32_e32 v55, 0
  v_mov_b32_e32 v56, 0
  v_mov_b32_e32 v57, 0
  v_mov_b32_e32 v58, 0
  v_mov_b32_e32 v59, 0
  v_mov_b32_e32 v60, 0
.Lpqw16_x0_all:
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqw16_x0_dn
  v_add_nc_u32_e32    v63, s53, v51
  v_add_co_u32        v61, vcc_lo, v44, v63
  v_add_co_ci_u32_e32 v62, vcc_lo, 0,   v45, vcc_lo
  global_load_b128    v[33:36], v[61:62], off
  global_load_b128    v[37:40], v[61:62], off offset:16
  global_load_b128    v[53:56], v[61:62], off offset:32
  global_load_b128    v[57:60], v[61:62], off offset:48
.Lpqw16_x0_dn:
  s_mov_b32 exec_lo, s50
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lpqw16_w_wait0
  s_waitcnt vmcnt(4)
  s_branch .Lpqw16_unp0
.Lpqw16_w_wait0:
  s_waitcnt vmcnt(0)
.Lpqw16_unp0:
  v_lshl_or_b32 v32, v32, 16, v32         ; packed {dr, dr} FP16
)ASM";
    auto emit_unpack_half = [&](bool is_high) {
        for (int ch = 0; ch < 4; ++ch) {
            const int dst_base = (ch & 1) ? 12 : 8;
            for (int w = 0; w < 2; ++w) {
                const int qr = 24 + ch * 2 + w;
                const int d0 = dst_base + w * 2;
                const int d1 = d0 + 1;
                char ub[768];
                if (!is_high) {
                    std::snprintf(ub, sizeof(ub),
                        "  v_and_b32_e32     v61, 15, v%d\n"
                        "  v_bfe_u32         v62, v%d, 8, 4\n"
                        "  v_lshl_or_b32     v%d, v62, 16, v61\n"
                        "  v_or_b32_e32      v%d, s56, v%d\n"
                        "  v_pk_add_f16      v%d, v%d, s57\n"
                        "  v_pk_mul_f16      v%d, v%d, v32\n"
                        "  v_bfe_u32         v61, v%d, 16, 4\n"
                        "  v_bfe_u32         v62, v%d, 24, 4\n"
                        "  v_lshl_or_b32     v%d, v62, 16, v61\n"
                        "  v_or_b32_e32      v%d, s56, v%d\n"
                        "  v_pk_add_f16      v%d, v%d, s57\n"
                        "  v_pk_mul_f16      v%d, v%d, v32\n",
                        qr, qr, d0, d0, d0, d0, d0, d0, d0,
                        qr, qr, d1, d1, d1, d1, d1, d1, d1);
                } else {
                    std::snprintf(ub, sizeof(ub),
                        "  v_lshrrev_b32_e32 v63, 4,  v%d\n"
                        "  v_and_b32_e32     v61, 15, v63\n"
                        "  v_bfe_u32         v62, v63, 8, 4\n"
                        "  v_lshl_or_b32     v%d, v62, 16, v61\n"
                        "  v_or_b32_e32      v%d, s56, v%d\n"
                        "  v_pk_add_f16      v%d, v%d, s57\n"
                        "  v_pk_mul_f16      v%d, v%d, v32\n"
                        "  v_bfe_u32         v61, v63, 16, 4\n"
                        "  v_bfe_u32         v62, v63, 24, 4\n"
                        "  v_lshl_or_b32     v%d, v62, 16, v61\n"
                        "  v_or_b32_e32      v%d, s56, v%d\n"
                        "  v_pk_add_f16      v%d, v%d, s57\n"
                        "  v_pk_mul_f16      v%d, v%d, v32\n",
                        qr, d0, d0, d0, d0, d0, d0, d0,
                        d1, d1, d1, d1, d1, d1, d1);
                }
                s += ub;
            }
            char st[96];
            std::snprintf(st, sizeof(st),
                "  ds_store_b128 v46, v[%d:%d] offset:%d\n",
                dst_base, dst_base + 3, ch * 16);
            s += st;
        }
    };
    auto emit_4_wmmas = [&]() {
        for (int kk = 0; kk < 4; ++kk) {
            const int off0 = kk * 32;
            const int off1 = off0 + 16;
            char wb[320];
            if (is_gfx12) {
                std::snprintf(wb, sizeof(wb),
                    "  ds_load_b128 v[8:11],  v48 offset:%d\n"
                    "  ds_load_b128 v[16:19], v49 offset:%d\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[0:7], v[16:19], v[8:11], v[0:7]\n",
                    off0, off0);
            } else {
                std::snprintf(wb, sizeof(wb),
                    "  ds_load_b128 v[8:11],  v48 offset:%d\n"
                    "  ds_load_b128 v[12:15], v48 offset:%d\n"
                    "  ds_load_b128 v[16:19], v49 offset:%d\n"
                    "  ds_load_b128 v[20:23], v49 offset:%d\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[0:7], v[16:23], v[8:15], v[0:7]\n",
                    off0, off1, off0, off1);
            }
            s += wb;
        }
    };

    emit_unpack_half(false);
    s += R"ASM(
  s_waitcnt vmcnt(0)
  ds_store_b128 v47, v[33:36] offset:0
  ds_store_b128 v47, v[37:40] offset:16
  ds_store_b128 v47, v[53:56] offset:32
  ds_store_b128 v47, v[57:60] offset:48

  ; Prefetch X half1 (k = 64..127 -> +128 bytes) OVERLAPPED with half0 WMMAs + W half1 unpack!
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqw16_x1_dn
  v_add_nc_u32_e32    v63, s53, v51
  v_add_nc_u32_e32    v63, 128, v63
  v_add_co_u32        v61, vcc_lo, v44, v63
  v_add_co_ci_u32_e32 v62, vcc_lo, 0,   v45, vcc_lo
  global_load_b128    v[33:36], v[61:62], off
  global_load_b128    v[37:40], v[61:62], off offset:16
  global_load_b128    v[53:56], v[61:62], off offset:32
  global_load_b128    v[57:60], v[61:62], off offset:48
.Lpqw16_x1_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
)ASM";
    emit_4_wmmas();
    emit_unpack_half(true);
    s += R"ASM(
  s_waitcnt vmcnt(0)
  ds_store_b128 v47, v[33:36] offset:0
  ds_store_b128 v47, v[37:40] offset:16
  ds_store_b128 v47, v[53:56] offset:32
  ds_store_b128 v47, v[57:60] offset:48
  s_waitcnt lgkmcnt(0)
)ASM";
    emit_4_wmmas();
    s += R"ASM(
  s_add_u32 s48, s48, 1
  s_branch .Lpqw16_kloop

.Lpqw16_store:
  v_and_b32_e32     v40, 15, v52
  v_add_nc_u32_e32  v40, s28, v40         ; n_out
  v_bfe_u32         v41, v52, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqw16_exit
  v_lshlrev_b32_e32 v42, 2, v40           ; n_out * 4
)ASM";
    for (int r = 0; r < 8; ++r) {
        const int t_off = is_gfx12 ? r : (r * 2);
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
            "  s_and_saveexec_b32 s51, vcc_lo\n"
            "  s_cbranch_execz .Lpqw16_st_sk_%d\n"
            "  v_lshlrev_b32_e32 v44, 2, v43\n"
            "  ds_load_b32      v44, v44 offset:4608\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshrrev_b32_e32 v45, 8, v44\n"
            "  v_and_b32_e32     v46, 255, v44\n"
            "  v_mul_lo_u32      v47, v45, s27\n"
            "  v_mul_hi_u32      v48, v45, s27\n"
            "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
            "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
            "  v_mul_lo_u32      v47, v46, s26\n"
            "  v_mul_hi_u32      v48, v46, s26\n"
            "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
            "  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo\n"
            "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
            "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
            "  global_store_b32  v[49:50], v%d, off\n"
            ".Lpqw16_st_sk_%d:\n"
            "  s_mov_b32 exec_lo, s51\n",
            t_off, r, r, r);
        s += sb;
    }
    s += R"ASM(  s_endpgm

.Lpqw16_zero:
  v_cmp_gt_u32_e32 vcc_lo, 16, v52
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqw16_exit
  v_add_nc_u32_e32 v40, s28, v52
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s51, vcc_lo
  s_cbranch_execz .Lpqw16_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s48, 0
.Lpqw16_zloop:
  s_cmp_lt_u32 s48, s47
  s_cbranch_scc0 .Lpqw16_exit
  s_lshl_b32    s49, s48, 2
  v_mov_b32_e32 v44, s49
  ds_load_b32   v44, v44 offset:4608
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s48, s48, 1
  s_branch .Lpqw16_zloop

.Lpqw16_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 17. rms_norm_fused_2048_q8_pq128_f32: ka_rms_norm_fused_q8_16_t (wg=256, gx=M, gy=ne2)
//     Fused RMSNorm(ne0==2048) * weight -> F32 dst + in-register FWHT-128 -> q8_pq128!
//     Eliminates all 83 separate quantize_f32_to_q8_pq128 launches + barriers per graph!
inline void append_rms_norm_fused_2048_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel rms_norm_fused_2048_q8_pq128_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 44
  .lds 32
  .kernarg_size 104
  .max_workgroup_size 256
  .arg by_value 0 104

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, res_va (unused)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va (unused), w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0 (2048), nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b128 s[24:27], s[0:1], 0x50      ; nb_w1, nb_w2, q8_va_lo, q8_va_hi
  s_load_b64  s[30:31], s[0:1], 0x60      ; q8_nb1, q8_nb2
  s_waitcnt lgkmcnt(0)

  ; q8_row_va -> s[36:37] = q8_va + s3*q8_nb2 + s2*q8_nb1
  s_mul_i32    s38, s3, s31
  s_mul_hi_u32 s39, s3, s31
  s_add_u32    s36, s26, s38
  s_addc_u32   s37, s27, s39
  s_mul_i32    s38, s2, s30
  s_mul_hi_u32 s39, s2, s30
  s_add_u32    s36, s36, s38
  s_addc_u32   s37, s37, s39

  ; src += s3*nb02 + s2*nb01
  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27
  s_mul_i32    s26, s2, s15
  s_mul_hi_u32 s27, s2, s15
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  ; dst += s3*nb2 + s2*nb1
  s_mul_i32    s26, s3, s19
  s_mul_hi_u32 s27, s3, s19
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27
  s_mul_i32    s26, s2, s16
  s_mul_hi_u32 s27, s2, s16
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27

  ; w += s3*nb_w2 + s2*nb_w1
  s_mul_i32    s26, s3, s25
  s_mul_hi_u32 s27, s3, s25
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_mul_i32    s26, s2, s24
  s_mul_hi_u32 s27, s2, s24
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27

  ; 2 byte offsets: tid*16 + {0, 4096}
  v_lshlrev_b32_e32 v20, 4, v0
  v_add_nc_u32_e32  v21, 4096, v20

  global_load_b128 v[4:7],   v20, s[4:5]
  global_load_b128 v[8:11],  v21, s[4:5]
  global_load_b128 v[12:15], v20, s[10:11]
  global_load_b128 v[16:19], v21, s[10:11]
  s_waitcnt vmcnt(2)

  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v2, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_add_f32_e32  v1, v1,  v2

  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2

  v_and_b32_e32     v2, 31, v0
  v_lshrrev_b32_e32 v3, 5,  v0
  v_readfirstlane_b32 s38, v3             ; wave_id (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lrn2kpq_wskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1
.Lrn2kpq_wskip:
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[22:25], v3
  ds_load_b64   v[26:27], v3 offset:16
  s_waitcnt lgkmcnt(1)
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v1,  v22, v24
  ds_load_b64   v[22:23], v3 offset:24
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v26, v26, v22
  v_add_f32_e32 v1,  v1,  v26
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1/2048)
  v_add_f32_e32 v1,  s17, v1
  v_rsq_f32_e32 v1,  v1                   ; rrms

  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v12
  v_mul_f32_e32 v5,  v5,  v13
  v_mul_f32_e32 v6,  v6,  v14
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v16
  v_mul_f32_e32 v9,  v9,  v17
  v_mul_f32_e32 v10, v10, v18
  v_mul_f32_e32 v11, v11, v19
  global_store_b128 v20, v[4:7],  s[12:13]
  global_store_b128 v21, v[8:11], s[12:13]

  ; In-register FWHT-128 -> q8_pq128 for block wave_id and block wave_id + 8!
  s_mul_i32         s39, s38, 144
  s_add_u32         s36, s36, s39
  s_addc_u32        s37, s37, 0
  v_lshlrev_b32_e32 v22, 2,   v2          ; lane * 4
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 12, 22, 2, 36, 28, is_pq4_2);
    s += R"ASM(
  s_add_u32         s36, s36, 1152        ; + 8 * 144
  s_addc_u32        s37, s37, 0
)ASM";
    emit_fwht128_q8_pq_contig(s, 8, 9, 10, 11, 12, 22, 2, 36, 28, is_pq4_2);
    s += R"ASM(
  s_endpgm
.end_kernel
)ASM";
}

// 18. glu_2d_q8_pq128_f32: ka_glu_q8_pq128_t (wg=128, gx=div_ceil(n_blocks,4), gy=n_rows)
//     Fused SwiGLU(gate, up) -> F32 dst + in-register FWHT-128 -> q8_pq128!
//     Eliminates all 80 SwiGLU quantize_f32_to_q8_pq128 launches + barriers per graph!
inline void append_glu_2d_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel glu_2d_q8_pq128_f32
  .workgroup_id x y
  .vgprs 20
  .sgprs 28
  .lds 0
  .kernarg_size 48
  .max_workgroup_size 128
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; gate_va(4:5), up_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), q8_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_blocks(12), nb_gate(13), nb_up(14), nb_dst(15)
  v_lshrrev_b32_e32 v14, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s16, v14            ; wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s17, s2, 2
  s_add_u32    s17, s17, s16              ; blk = wg_x*4 + wave
  s_cmp_ge_u32 s17, s12
  s_cbranch_scc1 .Lglupq_exit

  ; gate_va += row*nb_gate + blk*512
  s_mul_i32    s18, s3, s13
  s_mul_hi_u32 s19, s3, s13
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19
  s_lshl_b32   s18, s17, 9
  s_lshr_b32   s19, s17, 23
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19

  ; up_va += row*nb_up + blk*512
  s_mul_i32    s20, s3, s14
  s_mul_hi_u32 s21, s3, s14
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_add_u32    s6,  s6, s18
  s_addc_u32   s7,  s7, s19

  ; dst_va += row*nb_dst + blk*512
  s_mul_i32    s20, s3, s15
  s_mul_hi_u32 s21, s3, s15
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
  s_add_u32    s8,  s8, s18
  s_addc_u32   s9,  s9, s19

  ; q8_va += row*(n_blocks*144) + blk*144
  s_mul_i32    s20, s12, 144
  s_mul_i32    s18, s3,  s20
  s_mul_hi_u32 s19, s3,  s20
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19
  s_mul_i32    s18, s17, 144
  s_mul_hi_u32 s19, s17, 144
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19

  v_lshlrev_b32_e32 v13, 4, v0            ; lane * 16
  v_lshlrev_b32_e32 v12, 2, v0            ; lane * 4
  global_load_b128 v[1:4], v13, s[4:5]
  global_load_b128 v[5:8], v13, s[6:7]
  s_waitcnt vmcnt(0)

  ; SwiGLU: y = (g / (1 + exp(-g))) * u
  v_mul_f32_e32 v9, 0xbfb8aa3b, v1
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v1, v1, v9
  v_mul_f32_e32 v1, v1, v5

  v_mul_f32_e32 v9, 0xbfb8aa3b, v2
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v2, v2, v9
  v_mul_f32_e32 v2, v2, v6

  v_mul_f32_e32 v9, 0xbfb8aa3b, v3
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v3, v3, v9
  v_mul_f32_e32 v3, v3, v7

  v_mul_f32_e32 v9, 0xbfb8aa3b, v4
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v4, v4, v9
  v_mul_f32_e32 v4, v4, v8

  global_store_b128 v13, v[1:4], s[8:9]
)ASM";
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 12, 0, 10, 18, is_pq4_2);
    s += R"ASM(.Lglupq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 18d. dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128{,r}_{f32,f16n}: ka_dsv4_hc_post_rms_shexp_t (160 B, wg=256, gx=hc, gy=n_tokens, lds=64)
//      Fuses shexp_gate_mul_add_bf16 + DSV4_HC_POST + RMS_NORM + MUL(w) + FWHT-128 Q8_PQ128 into ONE launch!
//      Eliminates 39 launches + 39 barriers on decode AND 1.25 GB DRAM round-trip on pp2048!
inline void append_dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128_f32(std::string & s, bool is_pq4_2 = false, bool f16_norm = false) {
    s += f16_norm ? "\n.kernel dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128_f16n\n"
                  : "\n.kernel dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128_f32\n";
    s += R"ASM(  .workgroup_id x y
  .vgprs 40
  .sgprs 64
  .lds 64
  .kernarg_size 160
  .max_workgroup_size 256
  .arg by_value 0 160

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va(unused)[4:5], r_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; p_va[8:9], post_dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; w_va[12:13], norm_dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; q8_va[16:17], eps(18), hc(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; nbx1(20), nbr1(21), nbr2(22), nbp0(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; nbp1(24), nbd1(25), nbd2(26), nb_w1(27)
  s_load_b128 s[28:31], s[0:1], 0x60      ; nbn1(28), nbn2(29), q8_nb1(30), q8_nb2(31)
  s_load_b128 s[40:43], s[0:1], 0x70      ; wg_va[40:41], cur_va[42:43]
  s_load_b128 s[44:47], s[0:1], 0x80      ; sh_va[44:45], moe_va[46:47]
  s_load_b128 s[48:51], s[0:1], 0x90      ; cur_nb1(48), sh_nb1(49), moe_nb1(50), pad0(51)
  s_waitcnt lgkmcnt(0)

  ; Advance cur/sh/moe by token s3
  s_mul_i32    s32, s3, s48
  s_mul_hi_u32 s33, s3, s48
  s_add_u32    s42, s42, s32
  s_addc_u32   s43, s43, s33
  s_mul_i32    s32, s3, s49
  s_mul_hi_u32 s33, s3, s49
  s_add_u32    s44, s44, s32
  s_addc_u32   s45, s45, s33
  s_mul_i32    s32, s3, s50
  s_mul_hi_u32 s33, s3, s50
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33

  ; q8_va += t*q8_nb2 + s*q8_nb1
  s_mul_i32    s32, s3, s31
  s_mul_hi_u32 s33, s3, s31
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
  s_mul_i32    s32, s2, s30
  s_mul_hi_u32 s33, s2, s30
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33

  ; p_va -> s36 = p[t, s]
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s2, s23
  s_mul_hi_u32 s33, s2, s23
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_load_b32   s36, s[8:9], 0x0

  ; r_va, post_dst_va, w_va, norm_dst_va
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33
  s_mul_i32    s32, s2, s21
  s_mul_hi_u32 s33, s2, s21
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s2, s25
  s_mul_hi_u32 s33, s2, s25
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33

  s_mul_i32    s32, s2, s27
  s_mul_hi_u32 s33, s2, s27
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33

  s_mul_i32    s32, s3, s29
  s_mul_hi_u32 s33, s3, s29
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mul_i32    s32, s2, s28
  s_mul_hi_u32 s33, s2, s28
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33

  v_lshlrev_b32_e32 v28, 4, v0            ; tid * 16 (F32)
  v_add_nc_u32_e32  v29, 4096, v28        ; tid * 16 + 4096
  v_lshlrev_b32_e32 v26, 3, v0            ; tid * 8  (BF16)
  v_add_nc_u32_e32  v27, 2048, v26        ; tid * 8 + 2048

  ; Phase 1: g_shexp = sigmoid(dot(wg_bf16[0..2047], cur_f32[t, 0..2047])) in LDS[0..31]
  global_load_b64  v[4:5],   v26, s[40:41]
  global_load_b64  v[6:7],   v27, s[40:41]
  global_load_b128 v[12:15], v28, s[42:43]
  global_load_b128 v[16:19], v29, s[42:43]
  s_waitcnt vmcnt(0)

  v_lshlrev_b32_e32 v20, 16,         v4
  v_and_b32_e32     v21, 0xffff0000, v4
  v_lshlrev_b32_e32 v22, 16,         v5
  v_and_b32_e32     v23, 0xffff0000, v5
  v_mul_f32_e32     v1,  v20, v12
  v_fmac_f32_e32    v1,  v21, v13
  v_fmac_f32_e32    v1,  v22, v14
  v_fmac_f32_e32    v1,  v23, v15
  v_lshlrev_b32_e32 v20, 16,         v6
  v_and_b32_e32     v21, 0xffff0000, v6
  v_lshlrev_b32_e32 v22, 16,         v7
  v_and_b32_e32     v23, 0xffff0000, v7
  v_fmac_f32_e32    v1,  v20, v16
  v_fmac_f32_e32    v1,  v21, v17
  v_fmac_f32_e32    v1,  v22, v18
  v_fmac_f32_e32    v1,  v23, v19

  ; Start streaming r, sh, moe loads RIGHT NOW while reducing g_shexp!
  s_bitcmp1_b32 s19, 28
  s_cbranch_scc0 .Lhprsh_r_ld_f32
  global_load_b64  v[4:5],   v26, s[6:7]   slc ; r_f16[0..3]
  global_load_b64  v[6:7],   v27, s[6:7]   slc ; r_f16[4..7]
  s_branch .Lhprsh_r_ld_ok
.Lhprsh_r_ld_f32:
  global_load_b128 v[4:7],   v28, s[6:7]   slc ; r[0..3]
  global_load_b128 v[8:11],  v29, s[6:7]   slc ; r[4..7]
.Lhprsh_r_ld_ok:
  global_load_b128 v[12:15], v28, s[44:45]     ; sh[0..3]
  global_load_b128 v[16:19], v29, s[44:45]     ; sh[4..7]
  global_load_b128 v[20:23], v28, s[46:47]     ; moe[0..3]
  global_load_b128 v[24:27], v29, s[46:47]     ; moe[4..7]
  global_load_b128 v[30:33], v28, s[12:13]     ; w[0..3]
  global_load_b128 v[34:37], v29, s[12:13]     ; w[4..7]

  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2

  v_and_b32_e32     v2, 31, v0
  v_lshrrev_b32_e32 v3, 5,  v0
  v_readfirstlane_b32 s38, v3             ; wave_id (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz .Lhprsh_gskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1 offset:0
.Lhprsh_gskip:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[38:39], v3 offset:0
  s_waitcnt lgkmcnt(0)
  ; Use lane-0 safe 8-float sum in v38/v39? Need 4+4 loads cleanly using v38/v39!
  ; Wait: ds_load_b128 writes 4 VGPRs -> use ds_load_b64 x4 into v[38:39] sequentially!
)ASM";
    // Replace placeholder above cleanly: let's read LDS[0..31] into v38, v39 in 4 b64 loads!
    s.resize(s.size() - std::strlen(
        "  ds_load_b128  v[38:39], v3 offset:0\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  ; Use lane-0 safe 8-float sum in v38/v39? Need 4+4 loads cleanly using v38/v39!\n"
        "  ; Wait: ds_load_b128 writes 4 VGPRs -> use ds_load_b64 x4 into v[38:39] sequentially!\n"));
    s += R"ASM(  ds_load_b64   v[38:39], v3 offset:0
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v38, v39
  ds_load_b64   v[38:39], v3 offset:8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v38, v38, v39
  v_add_f32_e32 v1,  v1,  v38
  ds_load_b64   v[38:39], v3 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v38, v38, v39
  v_add_f32_e32 v1,  v1,  v38
  ds_load_b64   v[38:39], v3 offset:24
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v38, v38, v39
  v_add_f32_e32 v1,  v1,  v38
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_exp_f32_e32 v1, v1
  v_add_f32_e32 v1, 1.0, v1
  v_rcp_f32_e32 v1, v1
  v_readfirstlane_b32 s52, v1             ; g_shexp = sigmoid(dot)

  ; Optional inline p = 2*sigmoid([0.25*]p)
  s_and_b32     s37, s19, 0xc0000000
  s_cmp_eq_u32  s37, 0
  s_cbranch_scc1 .Lhprsh_p_ok
  v_mov_b32_e32 v38, s36
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc0 .Lhprsh_p_nos1
  v_mul_f32_e32 v38, 0x3e800000, v38
.Lhprsh_p_nos1:
  v_mul_f32_e32 v38, 0xbfb8aa3b, v38
  v_exp_f32_e32 v38, v38
  v_add_f32_e32 v38, 1.0, v38
  v_rcp_f32_e32 v38, v38
  v_mul_f32_e32 v38, 2.0, v38
  v_readfirstlane_b32 s36, v38
.Lhprsh_p_ok:

  ; Wait for ALL loads (r slc DRAM + sh + moe + w L1): on GFX11 L1-hit w can return before slc r!
  s_waitcnt vmcnt(0)
  s_bitcmp1_b32 s19, 28
  s_cbranch_scc0 .Lhprsh_r_unp_ok
  v_lshrrev_b32_e32 v11, 16, v7
  v_cvt_f32_f16_e32 v11, v11
  v_cvt_f32_f16_e32 v10, v7
  v_lshrrev_b32_e32 v9,  16, v6
  v_cvt_f32_f16_e32 v9,  v9
  v_cvt_f32_f16_e32 v8,  v6
  v_lshrrev_b32_e32 v7,  16, v5
  v_cvt_f32_f16_e32 v7,  v7
  v_cvt_f32_f16_e32 v6,  v5
  v_lshrrev_b32_e32 v5,  16, v4
  v_cvt_f32_f16_e32 v5,  v5
  v_cvt_f32_f16_e32 v4,  v4
.Lhprsh_r_unp_ok:
  ; x = moe + g_shexp * sh; h_out = r + p * x
  v_fmac_f32_e32 v20, s52, v12
  v_fmac_f32_e32 v21, s52, v13
  v_fmac_f32_e32 v22, s52, v14
  v_fmac_f32_e32 v23, s52, v15
  v_fmac_f32_e32 v24, s52, v16
  v_fmac_f32_e32 v25, s52, v17
  v_fmac_f32_e32 v26, s52, v18
  v_fmac_f32_e32 v27, s52, v19
  v_fmac_f32_e32 v4,  s36, v20
  v_fmac_f32_e32 v5,  s36, v21
  v_fmac_f32_e32 v6,  s36, v22
  v_fmac_f32_e32 v7,  s36, v23
  v_fmac_f32_e32 v8,  s36, v24
  v_fmac_f32_e32 v9,  s36, v25
  v_fmac_f32_e32 v10, s36, v26
  v_fmac_f32_e32 v11, s36, v27

  ; Phase 2: RMSNorm over h_out using LDS[32..63] (0 barrier needed vs LDS[0..31]!)
  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v38, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v38, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v38, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v38, v11, v11
  v_add_f32_e32  v1, v1,  v38

  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v38, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v38

  v_lshrrev_b32_e32 v3, 5, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz .Lhprsh_wskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1 offset:32
.Lhprsh_wskip:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[12:15], v3 offset:32
  ds_load_b128  v[16:19], v3 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v16, v16, v18
  v_add_f32_e32 v1,  v12, v16
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1/2048)
  v_add_f32_e32 v1,  s18, v1
  v_rsq_f32_e32 v1,  v1
  s_bitcmp1_b32 s19, 29
  s_cbranch_scc0 .Lhprsh_pst_f32
  v_lshlrev_b32_e32 v20, 3, v0
  v_add_nc_u32_e32  v21, 2048, v20
  v_cvt_pkrtz_f16_f32_e32 v12, v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v13, v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v14, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v15, v10, v11
  global_store_b64 v20, v[12:13], s[10:11] slc
  global_store_b64 v21, v[14:15], s[10:11] slc
  s_branch .Lhprsh_pst_ok
.Lhprsh_pst_f32:
  global_store_b128 v28, v[4:7],  s[10:11] slc
  global_store_b128 v29, v[8:11], s[10:11] slc
.Lhprsh_pst_ok:

  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v30
  v_mul_f32_e32 v5,  v5,  v31
  v_mul_f32_e32 v6,  v6,  v32
  v_mul_f32_e32 v7,  v7,  v33
  v_mul_f32_e32 v8,  v8,  v34
  v_mul_f32_e32 v9,  v9,  v35
  v_mul_f32_e32 v10, v10, v36
  v_mul_f32_e32 v11, v11, v37
)ASM";
    if (f16_norm) {
        s += R"ASM(  v_lshlrev_b32_e32 v24, 3, v0
  v_add_nc_u32_e32  v25, 2048, v24
  v_cvt_pkrtz_f16_f32_e32 v20, v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v21, v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v22, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v23, v10, v11
  global_store_b64 v24, v[20:21], s[14:15]
  global_store_b64 v25, v[22:23], s[14:15]
)ASM";
    } else {
        s += R"ASM(  global_store_b128 v28, v[4:7],  s[14:15]
  global_store_b128 v29, v[8:11], s[14:15]
)ASM";
    }
    s += R"ASM(
  s_mul_i32         s39, s38, 144
  s_add_u32         s16, s16, s39
  s_addc_u32        s17, s17, 0
  v_lshlrev_b32_e32 v22, 2,   v2
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 12, 22, 2, 16, 28, is_pq4_2, true);
    s += R"ASM(
  s_add_u32         s16, s16, 1152
  s_addc_u32        s17, s17, 0
)ASM";
    emit_fwht128_q8_pq_contig(s, 8, 9, 10, 11, 12, 22, 2, 16, 28, is_pq4_2, true);
    s += R"ASM(
  s_endpgm
.end_kernel
)ASM";
}

// 18e. dsv4_hc_post_rms_{shexp_bf16_}2048_4s_q8_pq128{,r}_{f16n,f32}: (wg=256, gx=n_tokens, gy=1)
//      Single-WG-per-token 4-stream fused kernel: loads x[t] (or computes shexp moe + sigmoid(dot(wg,cur))*sh)
//      EXACTLY ONCE into v[20:27] and loops s=0..3 in-register, cutting 3x redundant x/wg/cur/sh/moe reads!
inline void append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(std::string & s, bool is_pq4_2 = false, bool with_shexp = false, bool f16_norm = true) {
    const std::string pfx = std::string(with_shexp ? ".Lhpr4sh" : ".Lhpr4s") + (f16_norm ? "" : "f");
    if (f16_norm) {
        s += with_shexp ? "\n.kernel dsv4_hc_post_rms_shexp_bf16_2048_4s_q8_pq128_f16n\n"
                        : "\n.kernel dsv4_hc_post_rms_2048_4s_q8_pq128_f16n\n";
    } else {
        s += with_shexp ? "\n.kernel dsv4_hc_post_rms_shexp_bf16_2048_4s_q8_pq128_f32\n"
                        : "\n.kernel dsv4_hc_post_rms_2048_4s_q8_pq128_f32\n";
    }
    s += "  .workgroup_id x\n"
         "  .vgprs 48\n"
         "  .sgprs 72\n";
    s += with_shexp ? "  .lds 160\n  .kernarg_size 160\n  .max_workgroup_size 256\n  .arg by_value 0 160\n\n"
                    : "  .lds 128\n  .kernarg_size 112\n  .max_workgroup_size 256\n  .arg by_value 0 112\n\n";
    s += R"ASM(  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], r_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; p_va[8:9], post_dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; w_va[12:13], norm_dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; q8_va[16:17], eps(18), hc(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; nbx1(20), nbr1(21), nbr2(22), nbp0(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; nbp1(24), nbd1(25), nbd2(26), nb_w1(27)
  s_load_b128 s[28:31], s[0:1], 0x60      ; nbn1(28), nbn2(29), q8_nb1(30), q8_nb2(31)
)ASM";
    if (with_shexp) {
        s += R"ASM(  s_load_b128 s[40:43], s[0:1], 0x70      ; wg_va[40:41], cur_va[42:43]
  s_load_b128 s[44:47], s[0:1], 0x80      ; sh_va[44:45], moe_va[46:47]
  s_load_b128 s[48:51], s[0:1], 0x90      ; cur_nb1(48), sh_nb1(49), moe_nb1(50), pad0(51)
)ASM";
    }
    s += R"ASM(  s_waitcnt lgkmcnt(0)

  ; s2 = token t (0..T-1)
  ; Load p[t, 0..3] into s[52:55]
  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_load_b32   s52, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s53, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s54, s[8:9], 0x0
  s_add_u32    s8,  s8, s23
  s_addc_u32   s9,  s9, 0
  s_load_b32   s55, s[8:9], 0x0

  ; Advance r_va, post_dst_va, norm_dst_va, q8_va by token s2
  s_mul_i32    s32, s2, s22
  s_mul_hi_u32 s33, s2, s22
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33
  s_mul_i32    s32, s2, s26
  s_mul_hi_u32 s33, s2, s26
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s2, s29
  s_mul_hi_u32 s33, s2, s29
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mul_i32    s32, s2, s31
  s_mul_hi_u32 s33, s2, s31
  s_add_u32    s56, s16, s32
  s_addc_u32   s57, s17, s33

  v_and_b32_e32     v2,  31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v3,  5,  v0           ; wave_id (0..7)
  v_readfirstlane_b32 s38, v3
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_mul_i32         s39, s38, 144
  s_add_u32         s56, s56, s39
  s_addc_u32        s57, s57, 0           ; q8_stream_base = q8_va + t*q8_nb2 + wave_id*144

  v_lshlrev_b32_e32 v28, 4,    v0         ; tid * 16 (F32)
  v_add_nc_u32_e32  v29, 4096, v28        ; tid * 16 + 4096
  v_lshlrev_b32_e32 v30, 2,    v2         ; lane * 4 (q8 store)
  v_lshlrev_b32_e32 v31, 3,    v0         ; tid * 8 (F16 / BF16)
  v_add_nc_u32_e32  v32, 2048, v31        ; tid * 8 + 2048
)ASM";
    if (with_shexp) {
        s += R"ASM(
  ; Advance cur/sh/moe by token s2
  s_mul_i32    s32, s2, s48
  s_mul_hi_u32 s33, s2, s48
  s_add_u32    s42, s42, s32
  s_addc_u32   s43, s43, s33
  s_mul_i32    s32, s2, s49
  s_mul_hi_u32 s33, s2, s49
  s_add_u32    s44, s44, s32
  s_addc_u32   s45, s45, s33
  s_mul_i32    s32, s2, s50
  s_mul_hi_u32 s33, s2, s50
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33

  ; Phase 1: g_shexp = sigmoid(dot(wg_bf16, cur_f32)) ONCE for all 4 streams!
  global_load_b64  v[4:5],   v31, s[40:41]
  global_load_b64  v[6:7],   v32, s[40:41]
  global_load_b128 v[12:15], v28, s[42:43]
  global_load_b128 v[16:19], v29, s[42:43]
  s_waitcnt vmcnt(0)

  v_lshlrev_b32_e32 v20, 16,         v4
  v_and_b32_e32     v21, 0xffff0000, v4
  v_lshlrev_b32_e32 v22, 16,         v5
  v_and_b32_e32     v23, 0xffff0000, v5
  v_mul_f32_e32     v1,  v20, v12
  v_fmac_f32_e32    v1,  v21, v13
  v_fmac_f32_e32    v1,  v22, v14
  v_fmac_f32_e32    v1,  v23, v15
  v_lshlrev_b32_e32 v20, 16,         v6
  v_and_b32_e32     v21, 0xffff0000, v6
  v_lshlrev_b32_e32 v22, 16,         v7
  v_and_b32_e32     v23, 0xffff0000, v7
  v_fmac_f32_e32    v1,  v20, v16
  v_fmac_f32_e32    v1,  v21, v17
  v_fmac_f32_e32    v1,  v22, v18
  v_fmac_f32_e32    v1,  v23, v19

  ; Overlap sh + moe loads behind g_shexp reduction!
  global_load_b128 v[12:15], v28, s[44:45]
  global_load_b128 v[16:19], v29, s[44:45]
  global_load_b128 v[20:23], v28, s[46:47]
  global_load_b128 v[24:27], v29, s[46:47]

  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3

  v_lshrrev_b32_e32 v3, 5, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz .Lhpr4sh_gskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1 offset:0
.Lhpr4sh_gskip:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[4:7],   v3 offset:0
  ds_load_b128  v[8:11],  v3 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v1, v4, v8
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_exp_f32_e32 v1, v1
  v_add_f32_e32 v1, 1.0, v1
  v_rcp_f32_e32 v1, v1
  v_readfirstlane_b32 s61, v1
  s_waitcnt_depctr depctr_va_sdst(0)

  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v20, s61, v12
  v_fmac_f32_e32 v21, s61, v13
  v_fmac_f32_e32 v22, s61, v14
  v_fmac_f32_e32 v23, s61, v15
  v_fmac_f32_e32 v24, s61, v16
  v_fmac_f32_e32 v25, s61, v17
  v_fmac_f32_e32 v26, s61, v18
  v_fmac_f32_e32 v27, s61, v19
  s_mov_b32 s60, 32                       ; LDS slice offset starts at 32
)ASM";
        if (!f16_norm) {
            const std::string from = ".Lhpr4sh_gskip";
            const std::string to   = pfx + "_gskip";
            size_t pos = s.rfind(from);
            while (pos != std::string::npos) {
                s.replace(pos, from.size(), to);
                if (pos == 0) break;
                pos = s.rfind(from, pos - 1);
            }
        }
    } else {
        s += R"ASM(
  ; Load x[t] ONCE into v[20:27] for all 4 streams!
  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s4,  s4, s32
  s_addc_u32   s5,  s5, s33
  global_load_b128 v[20:23], v28, s[4:5]
  global_load_b128 v[24:27], v29, s[4:5]
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s60, 0                        ; LDS slice offset starts at 0
)ASM";
    }
    // Optional inline p = 2*sigmoid([0.25*]p) for all 4 streams at once!
    s += "  s_and_b32     s32, s19, 0xc0000000\n"
         "  s_cmp_eq_u32  s32, 0\n"
         "  s_cbranch_scc1 " + pfx + "_p_ok\n"
         "  v_mov_b32_e32 v42, s52\n"
         "  v_mov_b32_e32 v43, s53\n"
         "  v_mov_b32_e32 v44, s54\n"
         "  v_mov_b32_e32 v45, s55\n"
         "  s_bitcmp1_b32 s19, 31\n"
         "  s_cbranch_scc0 " + pfx + "_p_nos1\n"
         "  v_mul_f32_e32 v42, 0x3e800000, v42\n"
         "  v_mul_f32_e32 v43, 0x3e800000, v43\n"
         "  v_mul_f32_e32 v44, 0x3e800000, v44\n"
         "  v_mul_f32_e32 v45, 0x3e800000, v45\n"
         + pfx + "_p_nos1:\n"
         "  v_mul_f32_e32 v42, 0xbfb8aa3b, v42\n"
         "  v_mul_f32_e32 v43, 0xbfb8aa3b, v43\n"
         "  v_mul_f32_e32 v44, 0xbfb8aa3b, v44\n"
         "  v_mul_f32_e32 v45, 0xbfb8aa3b, v45\n"
         "  v_exp_f32_e32 v42, v42\n"
         "  v_exp_f32_e32 v43, v43\n"
         "  v_exp_f32_e32 v44, v44\n"
         "  v_exp_f32_e32 v45, v45\n"
         "  v_add_f32_e32 v42, 1.0, v42\n"
         "  v_add_f32_e32 v43, 1.0, v43\n"
         "  v_add_f32_e32 v44, 1.0, v44\n"
         "  v_add_f32_e32 v45, 1.0, v45\n"
         "  v_rcp_f32_e32 v42, v42\n"
         "  v_rcp_f32_e32 v43, v43\n"
         "  v_rcp_f32_e32 v44, v44\n"
         "  v_rcp_f32_e32 v45, v45\n"
         "  v_mul_f32_e32 v42, 2.0, v42\n"
         "  v_mul_f32_e32 v43, 2.0, v43\n"
         "  v_mul_f32_e32 v44, 2.0, v44\n"
         "  v_mul_f32_e32 v45, 2.0, v45\n"
         "  v_readfirstlane_b32 s52, v42\n"
         "  v_readfirstlane_b32 s53, v43\n"
         "  v_readfirstlane_b32 s54, v44\n"
         "  v_readfirstlane_b32 s55, v45\n"
         "  s_waitcnt_depctr depctr_va_sdst(0)\n"
         + pfx + "_p_ok:\n"
         "  s_mov_b32 s59, 4\n"
         "  s_bitcmp1_b32 s19, 28\n"
         "  s_cbranch_scc0 " + pfx + "_r0_f32\n"
         "  global_load_b64 v[42:43], v31, s[6:7] slc\n"
         "  global_load_b64 v[44:45], v32, s[6:7] slc\n"
         "  s_branch " + pfx + "_sloop\n"
         + pfx + "_r0_f32:\n"
         "  global_load_b128 v[34:37], v28, s[6:7] slc\n"
         "  global_load_b128 v[38:41], v29, s[6:7] slc\n"
         + pfx + "_sloop:\n"
         "  s_mov_b32 s58, s52\n"
         "  s_mov_b32 s52, s53\n"
         "  s_mov_b32 s53, s54\n"
         "  s_mov_b32 s54, s55\n"
         "  s_waitcnt vmcnt(0)\n"
         "  s_bitcmp1_b32 s19, 28\n"
         "  s_cbranch_scc0 " + pfx + "_r_f32\n"
         "  v_cvt_f32_f16_e32 v4,  v42\n"
         "  v_lshrrev_b32_e32 v5,  16, v42\n"
         "  v_cvt_f32_f16_e32 v5,  v5\n"
         "  v_cvt_f32_f16_e32 v6,  v43\n"
         "  v_lshrrev_b32_e32 v7,  16, v43\n"
         "  v_cvt_f32_f16_e32 v7,  v7\n"
         "  v_cvt_f32_f16_e32 v8,  v44\n"
         "  v_lshrrev_b32_e32 v9,  16, v44\n"
         "  v_cvt_f32_f16_e32 v9,  v9\n"
         "  v_cvt_f32_f16_e32 v10, v45\n"
         "  v_lshrrev_b32_e32 v11, 16, v45\n"
         "  v_cvt_f32_f16_e32 v11, v11\n"
         "  s_branch " + pfx + "_r_ok\n"
         + pfx + "_r_f32:\n"
         "  v_mov_b32_e32 v4,  v34\n"
         "  v_mov_b32_e32 v5,  v35\n"
         "  v_mov_b32_e32 v6,  v36\n"
         "  v_mov_b32_e32 v7,  v37\n"
         "  v_mov_b32_e32 v8,  v38\n"
         "  v_mov_b32_e32 v9,  v39\n"
         "  v_mov_b32_e32 v10, v40\n"
         "  v_mov_b32_e32 v11, v41\n"
         + pfx + "_r_ok:\n"
         "  global_load_b128 v[34:37], v28, s[12:13]\n"
         "  global_load_b128 v[38:41], v29, s[12:13]\n"
         "  v_fmac_f32_e32 v4,  s58, v20\n"
         "  v_fmac_f32_e32 v5,  s58, v21\n"
         "  v_fmac_f32_e32 v6,  s58, v22\n"
         "  v_fmac_f32_e32 v7,  s58, v23\n"
         "  v_fmac_f32_e32 v8,  s58, v24\n"
         "  v_fmac_f32_e32 v9,  s58, v25\n"
         "  v_fmac_f32_e32 v10, s58, v26\n"
         "  v_fmac_f32_e32 v11, s58, v27\n"
         "  v_mul_f32_e32  v1,  v4,  v4\n"
         "  v_mul_f32_e32  v3,  v5,  v5\n"
         "  v_fmac_f32_e32 v1,  v6,  v6\n"
         "  v_fmac_f32_e32 v3,  v7,  v7\n"
         "  v_fmac_f32_e32 v1,  v8,  v8\n"
         "  v_fmac_f32_e32 v3,  v9,  v9\n"
         "  v_fmac_f32_e32 v1,  v10, v10\n"
         "  v_fmac_f32_e32 v3,  v11, v11\n"
         "  v_add_f32_e32  v1,  v1,  v3\n"
         "  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
         "  ds_swizzle_b32 v3, v1 offset:0x401f\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_add_f32_e32 v1, v1, v3\n"
         "  v_lshrrev_b32_e32 v3, 5, v0\n"
         "  v_cmp_eq_u32_e32  vcc_lo, 0, v2\n"
         "  s_and_saveexec_b32 s34, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "_wskip\n"
         "  v_lshl_add_u32 v3, v3, 2, s60\n"
         "  ds_store_b32 v3, v1\n"
         + pfx + "_wskip:\n"
         "  s_mov_b32 exec_lo, s34\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  s_waitcnt_vscnt null, 0\n"
         "  s_barrier\n"
         "  v_mov_b32_e32 v3, s60\n"
         "  ds_load_b128  v[12:15], v3 offset:0\n"
         "  ds_load_b128  v[16:19], v3 offset:16\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_add_f32_e32 v12, v12, v13\n"
         "  v_add_f32_e32 v14, v14, v15\n"
         "  v_add_f32_e32 v16, v16, v17\n"
         "  v_add_f32_e32 v18, v18, v19\n"
         "  v_add_f32_e32 v12, v12, v14\n"
         "  v_add_f32_e32 v16, v16, v18\n"
         "  v_add_f32_e32 v1,  v12, v16\n"
         "  v_mul_f32_e32 v1,  0x3a000000, v1\n"
         "  v_add_f32_e32 v1,  s18, v1\n"
         "  v_rsq_f32_e32 v1,  v1\n"
         "  s_bitcmp1_b32 s19, 29\n"
         "  s_cbranch_scc0 " + pfx + "_pst_f32\n"
         "  v_cvt_pkrtz_f16_f32_e32 v42, v4,  v5\n"
         "  v_cvt_pkrtz_f16_f32_e32 v43, v6,  v7\n"
         "  v_cvt_pkrtz_f16_f32_e32 v44, v8,  v9\n"
         "  v_cvt_pkrtz_f16_f32_e32 v45, v10, v11\n"
         "  global_store_b64 v31, v[42:43], s[10:11] slc\n"
         "  global_store_b64 v32, v[44:45], s[10:11] slc\n"
         "  s_branch " + pfx + "_pst_ok\n"
         + pfx + "_pst_f32:\n"
         "  global_store_b128 v28, v[4:7],  s[10:11] slc\n"
         "  global_store_b128 v29, v[8:11], s[10:11] slc\n"
         + pfx + "_pst_ok:\n"
         "  s_waitcnt vmcnt(0)\n"
         "  v_mul_f32_e32 v4,  v4,  v1\n"
         "  v_mul_f32_e32 v5,  v5,  v1\n"
         "  v_mul_f32_e32 v6,  v6,  v1\n"
         "  v_mul_f32_e32 v7,  v7,  v1\n"
         "  v_mul_f32_e32 v8,  v8,  v1\n"
         "  v_mul_f32_e32 v9,  v9,  v1\n"
         "  v_mul_f32_e32 v10, v10, v1\n"
         "  v_mul_f32_e32 v11, v11, v1\n"
         "  v_mul_f32_e32 v4,  v4,  v34\n"
         "  v_mul_f32_e32 v5,  v5,  v35\n"
         "  v_mul_f32_e32 v6,  v6,  v36\n"
         "  v_mul_f32_e32 v7,  v7,  v37\n"
         "  v_mul_f32_e32 v8,  v8,  v38\n"
         "  v_mul_f32_e32 v9,  v9,  v39\n"
         "  v_mul_f32_e32 v10, v10, v40\n"
         "  v_mul_f32_e32 v11, v11, v41\n" +
         std::string(f16_norm
             ? "  v_cvt_pkrtz_f16_f32_e32 v42, v4,  v5\n"
               "  v_cvt_pkrtz_f16_f32_e32 v43, v6,  v7\n"
               "  v_cvt_pkrtz_f16_f32_e32 v44, v8,  v9\n"
               "  v_cvt_pkrtz_f16_f32_e32 v45, v10, v11\n"
               "  global_store_b64 v31, v[42:43], s[14:15]\n"
               "  global_store_b64 v32, v[44:45], s[14:15]\n"
             : "  global_store_b128 v28, v[4:7],  s[14:15]\n"
               "  global_store_b128 v29, v[8:11], s[14:15]\n") +
         "  s_sub_u32 s59, s59, 1\n"
         "  s_cmp_eq_u32 s59, 0\n"
         "  s_cbranch_scc1 " + pfx + "_no_pf\n"
         "  s_add_u32  s6,  s6,  s21\n"
         "  s_addc_u32 s7,  s7,  0\n"
         "  s_bitcmp1_b32 s19, 28\n"
         "  s_cbranch_scc0 " + pfx + "_pf_f32\n"
         "  global_load_b64 v[42:43], v31, s[6:7] slc\n"
         "  global_load_b64 v[44:45], v32, s[6:7] slc\n"
         "  s_branch " + pfx + "_no_pf\n"
         + pfx + "_pf_f32:\n"
         "  global_load_b128 v[34:37], v28, s[6:7] slc\n"
         "  global_load_b128 v[38:41], v29, s[6:7] slc\n"
         + pfx + "_no_pf:\n"
         "  s_mov_b32 s16, s56\n"
         "  s_mov_b32 s17, s57\n";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 12, 30, 2, 16, 32, is_pq4_2, true);
    s += "  s_add_u32  s16, s16, 1152\n"
         "  s_addc_u32 s17, s17, 0\n";
    emit_fwht128_q8_pq_contig(s, 8, 9, 10, 11, 12, 30, 2, 16, 32, is_pq4_2, true);
    s += "  s_cmp_eq_u32 s59, 0\n"
         "  s_cbranch_scc1 " + pfx + "_exit\n"
         "  s_add_u32  s10, s10, s25\n"
         "  s_addc_u32 s11, s11, 0\n"
         "  s_add_u32  s12, s12, s27\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, s28\n"
         "  s_addc_u32 s15, s15, 0\n"
         "  s_add_u32  s56, s56, s30\n"
         "  s_addc_u32 s57, s57, 0\n"
         "  s_add_u32  s60, s60, 32\n"
         "  s_branch " + pfx + "_sloop\n"
         + pfx + "_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}
//     Fused dsv4_hc_pre_vec4_f32 -> F32 dst + in-register FWHT-128 -> q8_pq128!
//     Eliminates all 80 attn_in/ffn_in quantize_f32_to_q8_pq128 launches + barriers per graph!
inline void append_dsv4_hc_pre_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel dsv4_hc_pre_q8_pq128_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 48
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 128
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va, w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va, n_embd, hc
  s_load_b128 s[12:15], s[0:1], 0x20      ; gated, scale, nbx1, nbx2
  s_load_b128 s[16:19], s[0:1], 0x30      ; nbw0, nbw1, nbw2, nbd1
  s_load_b64  s[20:21], s[0:1], 0x40      ; q8_va
  v_lshrrev_b32_e32 v16, 5, v0
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s22, v16            ; wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshr_b32   s29, s10, 7                ; n_blocks = n_embd / 128
  s_lshl_b32   s30, s2,  2
  s_add_u32    s30, s30, s22              ; blk = wg_x*4 + wave
  s_cmp_ge_u32 s30, s29
  s_cbranch_scc1 .Ldhppq_done

  ; Advance x_va (s[4:5]) by tok * nbx2
  s_mul_i32    s24, s3, s15
  s_mul_hi_u32 s25, s3, s15
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25

  ; Advance dst_va (s[8:9]) by tok * nbd1
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  ; Advance q8_va (s[20:21]) by tok*(n_blocks*144) + blk*144
  s_mul_i32    s26, s29, 144
  s_mul_i32    s24, s3,  s26
  s_mul_hi_u32 s25, s3,  s26
  s_add_u32    s20, s20, s24
  s_addc_u32   s21, s21, s25
  s_mul_i32    s24, s30, 144
  s_mul_hi_u32 s25, s30, 144
  s_add_u32    s20, s20, s24
  s_addc_u32   s21, s21, s25

  ; Advance w_va (s[6:7]) by tok * (gated ? nbw2 : nbw1)
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Ldhppq_wt_ungated
  s_mul_i32    s24, s3, s18
  s_mul_hi_u32 s25, s3, s18
  s_branch .Ldhppq_wt_add
.Ldhppq_wt_ungated:
  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
.Ldhppq_wt_add:
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25

  ; v2 = blk*512 + lane*16 (F32 byte offset), v3 = lane*4 (q8 byte offset)
  s_lshl_b32        s24, s30, 9
  v_lshlrev_b32_e32 v2,  4,   v0
  v_add_nc_u32_e32  v2,  s24, v2
  v_lshlrev_b32_e32 v3,  2,   v0

  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0

  ; Fast path for hc == 4 (Qwen4 mHC): 4-way parallel loads (ungated) or double-buffered prefetch (gated)!
  s_cmp_eq_u32 s11, 4
  s_cbranch_scc0 .Ldhppq_gen
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc0 .Ldhppq_hc4_gated

  ; hc == 4, gated == 0: issue all 4 x streams + all 4 scalar weights in parallel (1 waitcnt!)
  s_add_u32    s32, s4,  s14
  s_addc_u32   s33, s5,  0
  s_add_u32    s34, s32, s14
  s_addc_u32   s35, s33, 0
  s_add_u32    s36, s34, s14
  s_addc_u32   s37, s35, 0
  s_add_u32    s24, s6,  s16
  s_addc_u32   s25, s7,  0
  s_add_u32    s26, s24, s16
  s_addc_u32   s27, s25, 0
  s_add_u32    s42, s26, s16
  s_addc_u32   s43, s27, 0
  global_load_b128 v[8:11],  v2, s[4:5]
  global_load_b128 v[12:15], v2, s[32:33]
  global_load_b128 v[16:19], v2, s[34:35]
  global_load_b128 v[20:23], v2, s[36:37]
  s_load_b32       s38, s[6:7],   0x0
  s_load_b32       s39, s[24:25], 0x0
  s_load_b32       s40, s[26:27], 0x0
  s_load_b32       s41, s[42:43], 0x0
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32  v4, s38, v8
  v_mul_f32_e32  v5, s38, v9
  v_mul_f32_e32  v6, s38, v10
  v_mul_f32_e32  v7, s38, v11
  v_fmac_f32_e32 v4, s39, v12
  v_fmac_f32_e32 v5, s39, v13
  v_fmac_f32_e32 v6, s39, v14
  v_fmac_f32_e32 v7, s39, v15
  v_fmac_f32_e32 v4, s40, v16
  v_fmac_f32_e32 v5, s40, v17
  v_fmac_f32_e32 v6, s40, v18
  v_fmac_f32_e32 v7, s40, v19
  v_fmac_f32_e32 v4, s41, v20
  v_fmac_f32_e32 v5, s41, v21
  v_fmac_f32_e32 v6, s41, v22
  v_fmac_f32_e32 v7, s41, v23
  s_branch .Ldhppq_store

.Ldhppq_hc4_gated:
  ; hc == 4, gated == 1: double-buffer (x[c], w[c]) behind 4x sigmoid VALU ops!
  s_add_u32    s32, s4,  s14
  s_addc_u32   s33, s5,  0
  s_add_u32    s34, s32, s14
  s_addc_u32   s35, s33, 0
  s_add_u32    s36, s34, s14
  s_addc_u32   s37, s35, 0
  s_add_u32    s24, s6,  s17
  s_addc_u32   s25, s7,  0
  s_add_u32    s26, s24, s17
  s_addc_u32   s27, s25, 0
  s_add_u32    s42, s26, s17
  s_addc_u32   s43, s27, 0
  global_load_b128 v[8:11],  v2, s[4:5]
  global_load_b128 v[12:15], v2, s[6:7]
  global_load_b128 v[16:19], v2, s[32:33]
  global_load_b128 v[20:23], v2, s[24:25]
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v12, 0xbfb8aa3b, v12
  v_exp_f32_e32  v12, v12
  v_add_f32_e32  v12, 0x3f800000, v12
  v_rcp_f32_e32  v12, v12
  v_fmac_f32_e32 v4,  v8, v12
  v_mul_f32_e32  v13, 0xbfb8aa3b, v13
  v_exp_f32_e32  v13, v13
  v_add_f32_e32  v13, 0x3f800000, v13
  v_rcp_f32_e32  v13, v13
  v_fmac_f32_e32 v5,  v9, v13
  v_mul_f32_e32  v14, 0xbfb8aa3b, v14
  v_exp_f32_e32  v14, v14
  v_add_f32_e32  v14, 0x3f800000, v14
  v_rcp_f32_e32  v14, v14
  v_fmac_f32_e32 v6,  v10, v14
  v_mul_f32_e32  v15, 0xbfb8aa3b, v15
  v_exp_f32_e32  v15, v15
  v_add_f32_e32  v15, 0x3f800000, v15
  v_rcp_f32_e32  v15, v15
  v_fmac_f32_e32 v7,  v11, v15
  global_load_b128 v[8:11],  v2, s[34:35]
  global_load_b128 v[12:15], v2, s[26:27]
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v20, 0xbfb8aa3b, v20
  v_exp_f32_e32  v20, v20
  v_add_f32_e32  v20, 0x3f800000, v20
  v_rcp_f32_e32  v20, v20
  v_fmac_f32_e32 v4,  v16, v20
  v_mul_f32_e32  v21, 0xbfb8aa3b, v21
  v_exp_f32_e32  v21, v21
  v_add_f32_e32  v21, 0x3f800000, v21
  v_rcp_f32_e32  v21, v21
  v_fmac_f32_e32 v5,  v17, v21
  v_mul_f32_e32  v22, 0xbfb8aa3b, v22
  v_exp_f32_e32  v22, v22
  v_add_f32_e32  v22, 0x3f800000, v22
  v_rcp_f32_e32  v22, v22
  v_fmac_f32_e32 v6,  v18, v22
  v_mul_f32_e32  v23, 0xbfb8aa3b, v23
  v_exp_f32_e32  v23, v23
  v_add_f32_e32  v23, 0x3f800000, v23
  v_rcp_f32_e32  v23, v23
  v_fmac_f32_e32 v7,  v19, v23
  global_load_b128 v[16:19], v2, s[36:37]
  global_load_b128 v[20:23], v2, s[42:43]
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v12, 0xbfb8aa3b, v12
  v_exp_f32_e32  v12, v12
  v_add_f32_e32  v12, 0x3f800000, v12
  v_rcp_f32_e32  v12, v12
  v_fmac_f32_e32 v4,  v8, v12
  v_mul_f32_e32  v13, 0xbfb8aa3b, v13
  v_exp_f32_e32  v13, v13
  v_add_f32_e32  v13, 0x3f800000, v13
  v_rcp_f32_e32  v13, v13
  v_fmac_f32_e32 v5,  v9, v13
  v_mul_f32_e32  v14, 0xbfb8aa3b, v14
  v_exp_f32_e32  v14, v14
  v_add_f32_e32  v14, 0x3f800000, v14
  v_rcp_f32_e32  v14, v14
  v_fmac_f32_e32 v6,  v10, v14
  v_mul_f32_e32  v15, 0xbfb8aa3b, v15
  v_exp_f32_e32  v15, v15
  v_add_f32_e32  v15, 0x3f800000, v15
  v_rcp_f32_e32  v15, v15
  v_fmac_f32_e32 v7,  v11, v15
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v20, 0xbfb8aa3b, v20
  v_exp_f32_e32  v20, v20
  v_add_f32_e32  v20, 0x3f800000, v20
  v_rcp_f32_e32  v20, v20
  v_fmac_f32_e32 v4,  v16, v20
  v_mul_f32_e32  v21, 0xbfb8aa3b, v21
  v_exp_f32_e32  v21, v21
  v_add_f32_e32  v21, 0x3f800000, v21
  v_rcp_f32_e32  v21, v21
  v_fmac_f32_e32 v5,  v17, v21
  v_mul_f32_e32  v22, 0xbfb8aa3b, v22
  v_exp_f32_e32  v22, v22
  v_add_f32_e32  v22, 0x3f800000, v22
  v_rcp_f32_e32  v22, v22
  v_fmac_f32_e32 v6,  v18, v22
  v_mul_f32_e32  v23, 0xbfb8aa3b, v23
  v_exp_f32_e32  v23, v23
  v_add_f32_e32  v23, 0x3f800000, v23
  v_rcp_f32_e32  v23, v23
  v_fmac_f32_e32 v7,  v19, v23
  s_branch .Ldhppq_store

.Ldhppq_gen:
  s_mov_b32     s23, 0
.Ldhppq_loop:
  s_cmp_lt_u32 s23, s11
  s_cbranch_scc0 .Ldhppq_store
  global_load_b128 v[8:11], v2, s[4:5]
  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Ldhppq_w_scalar
  global_load_b128 v[12:15], v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v12, 0xbfb8aa3b, v12
  v_exp_f32_e32  v12, v12
  v_add_f32_e32  v12, 0x3f800000, v12
  v_rcp_f32_e32  v12, v12
  v_fmac_f32_e32 v4,  v8, v12
  v_mul_f32_e32  v13, 0xbfb8aa3b, v13
  v_exp_f32_e32  v13, v13
  v_add_f32_e32  v13, 0x3f800000, v13
  v_rcp_f32_e32  v13, v13
  v_fmac_f32_e32 v5,  v9, v13
  v_mul_f32_e32  v14, 0xbfb8aa3b, v14
  v_exp_f32_e32  v14, v14
  v_add_f32_e32  v14, 0x3f800000, v14
  v_rcp_f32_e32  v14, v14
  v_fmac_f32_e32 v6,  v10, v14
  v_mul_f32_e32  v15, 0xbfb8aa3b, v15
  v_exp_f32_e32  v15, v15
  v_add_f32_e32  v15, 0x3f800000, v15
  v_rcp_f32_e32  v15, v15
  v_fmac_f32_e32 v7,  v11, v15
  s_add_u32      s6, s6, s17
  s_addc_u32     s7, s7, 0
  s_branch .Ldhppq_next
.Ldhppq_w_scalar:
  s_load_b32     s24, s[6:7], 0x0
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32 v4, s24, v8
  v_fmac_f32_e32 v5, s24, v9
  v_fmac_f32_e32 v6, s24, v10
  v_fmac_f32_e32 v7, s24, v11
  s_add_u32      s6, s6, s16
  s_addc_u32     s7, s7, 0
.Ldhppq_next:
  s_add_u32      s4, s4, s14
  s_addc_u32     s5, s5, 0
  s_add_u32      s23, s23, 1
  s_branch .Ldhppq_loop

.Ldhppq_store:
  v_mul_f32_e32     v4, s13, v4
  v_mul_f32_e32     v5, s13, v5
  v_mul_f32_e32     v6, s13, v6
  v_mul_f32_e32     v7, s13, v7
  global_store_b128 v2, v[4:7], s[8:9]
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 8, 3, 0, 20, 24, is_pq4_2);
    s += R"ASM(.Ldhppq_done:
  s_endpgm
.end_kernel
)ASM";
}

// 17. mul_mat_wmma_64x32_pq4_1_iu8: ka_mul_mat_id_t (wg=128, gx=div_ceil(N,64), gy=1, gz=div_ceil(M,32) or max_tasks32)
//     GFX1151 INT8 WMMA (v_wmma_i32_16x16x16_iu8, 118.8 TOPS = 2x FP16 WMMA!) for PQ4_1 x Q8_PQ128!
//     64x32 tile (4 waves), 14.6 KB LDS (4 WGs/CU), 8 consecutive iu8 WMMAs per 128-elem block before 1 FP32 dr*dx scale!
// Shared zero-stall register-prefetched K-loop (v[72:90], .vgprs 92 <= 96 = 4 WGs/CU!)
// Overlaps next 128-elem K-block W+X+scale global_loads behind current block's 8x INT8 WMMAs + FP32 scale accum.
inline void emit_pq4_iu8_64x32_kloop_prefetched(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false) {
    auto emit_loads = [&](const char * tag) {
        char lb[1536];
        std::snprintf(lb, sizeof(lb),
            "  s_mul_i32         s51, s48, 66\n"
            "  v_add_co_u32      v32, vcc_lo, s51, v57\n"
            "  v_add_co_ci_u32_e32 v33, vcc_lo, 0, v58, vcc_lo\n"
            "  v_add_co_u32      v34, vcc_lo, v32, v67\n"
            "  v_add_co_ci_u32_e32 v35, vcc_lo, 0, v33, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz %s_%s_dr\n"
            "  global_load_u16   v80, v[32:33], off\n"
            "%s_%s_dr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  global_load_b128  v[72:75], v[34:35], off offset:0\n"
            "  global_load_b128  v[76:79], v[34:35], off offset:16\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_mul_i32         s52, s48, 144\n"
            "  v_add_co_u32      v32, vcc_lo, s52, v59\n"
            "  v_add_co_ci_u32_e32 v33, vcc_lo, 0, v60, vcc_lo\n"
            "  v_add_co_u32      v34, vcc_lo, v32, v68\n"
            "  v_add_co_ci_u32_e32 v35, vcc_lo, 0, v33, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_xd\n"
            "  global_load_b64   v[89:90], v[32:33], off offset:128\n"
            "%s_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_xld\n"
            "  global_load_b128  v[81:84], v[34:35], off offset:0\n"
            "  global_load_b128  v[85:88], v[34:35], off offset:16\n"
            "%s_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    // Zero prefetch regs once so OOB lanes stay 0 across all K-blocks without per-iter clears
    char ent[96];
    std::snprintf(ent, sizeof(ent), "%s_kentry:\n", pfx);
    s += ent;
    for (int v = 72; v <= 90; ++v) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    char hdr[160];
    std::snprintf(hdr, sizeof(hdr),
        "  s_cmp_lt_u32 s48, s49\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += hdr;
    emit_loads("pre");

    char kl[128];
    std::snprintf(kl, sizeof(kl), "%s_kloop:\n  s_waitcnt vmcnt(0)\n", pfx);
    s += kl;

    // Store sh_X + sh_dx/sh_n8 + sh_dr + unpack sh_W from v[72:90] (non-destructive on v[72:90]!)
    s += "  ds_store_b128     v62, v[81:84] offset:0\n"
         "  ds_store_b128     v62, v[85:88] offset:16\n"
         "  s_and_saveexec_b32 s50, s65\n"
         "  v_mul_f32_e32     v32, s57, v90\n"
         "  ds_store_b32      v70, v89 offset:14080\n"
         "  ds_store_b32      v70, v32 offset:14208\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  s_and_saveexec_b32 s50, s64\n"
         "  v_cvt_f32_f16_e32 v32, v80\n"
         "  ds_store_b32      v69, v32 offset:13824\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  v_and_b32_e32     v32, s56, v72\n"
         "  v_and_b32_e32     v33, s56, v73\n"
         "  v_and_b32_e32     v34, s56, v74\n"
         "  v_and_b32_e32     v35, s56, v75\n"
         "  ds_store_b128     v61, v[32:35] offset:0\n"
         "  v_and_b32_e32     v36, s56, v76\n"
         "  v_and_b32_e32     v37, s56, v77\n"
         "  v_and_b32_e32     v38, s56, v78\n"
         "  v_and_b32_e32     v39, s56, v79\n"
         "  ds_store_b128     v61, v[36:39] offset:16\n"
         "  v_lshrrev_b32_e32 v32, 4, v72\n"
         "  v_lshrrev_b32_e32 v33, 4, v73\n"
         "  v_lshrrev_b32_e32 v34, 4, v74\n"
         "  v_lshrrev_b32_e32 v35, 4, v75\n"
         "  v_and_b32_e32     v32, s56, v32\n"
         "  v_and_b32_e32     v33, s56, v33\n"
         "  v_and_b32_e32     v34, s56, v34\n"
         "  v_and_b32_e32     v35, s56, v35\n"
         "  ds_store_b128     v61, v[32:35] offset:64\n"
         "  v_lshrrev_b32_e32 v36, 4, v76\n"
         "  v_lshrrev_b32_e32 v37, 4, v77\n"
         "  v_lshrrev_b32_e32 v38, 4, v78\n"
         "  v_lshrrev_b32_e32 v39, 4, v79\n"
         "  v_and_b32_e32     v36, s56, v36\n"
         "  v_and_b32_e32     v37, s56, v37\n"
         "  v_and_b32_e32     v38, s56, v38\n"
         "  v_and_b32_e32     v39, s56, v39\n"
         "  ds_store_b128     v61, v[36:39] offset:80\n";
    for (int i = 16; i < 32; ++i) {
        char zb[40];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    char pf_hdr[192];
    std::snprintf(pf_hdr, sizeof(pf_hdr),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s49\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += pf_hdr;
    emit_loads("pf");
    const char * ds_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    vr    = is_gfx12 ? 1 : 3;
    const int    sc_st = is_gfx12 ? 4 : 8;
    char pf_end[256];
    std::snprintf(pf_end, sizeof(pf_end),
        "%s_skip_pf:\n"
        "  %s v[32:%d], v63 offset:0\n"
        "  %s v[36:%d], v64 offset:0\n"
        "  %s v[40:%d], v64 offset:2304\n",
        pfx, ds_ld, 32 + vr, ds_ld, 36 + vr, ds_ld, 40 + vr);
    s += pf_end;

    for (int kk = 0; kk < 8; ++kk) {
        const int cur_w  = (kk & 1) ? 44 : 32;
        const int cur_x0 = (kk & 1) ? 48 : 36;
        const int cur_x1 = (kk & 1) ? 52 : 40;
        const int nxt_w  = (kk & 1) ? 32 : 44;
        const int nxt_x0 = (kk & 1) ? 36 : 48;
        const int nxt_x1 = (kk & 1) ? 40 : 52;
        char wbuf[768];
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v63 offset:%d\n"
                "  %s v[%d:%d], v64 offset:%d\n"
                "  %s v[%d:%d], v64 offset:%d\n"
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[%d:%d], v[%d:%d], v[16:23] neg_lo:[1,0,0]\n"
                "  s_cmp_gt_u32 s47, 16\n"
                "  s_cbranch_scc0 %s_kk%d\n"
                "  v_wmma_i32_16x16x16_iu8 v[24:31], v[%d:%d], v[%d:%d], v[24:31] neg_lo:[1,0,0]\n"
                "%s_kk%d:\n",
                ds_ld, nxt_w, nxt_w + vr, noff,
                ds_ld, nxt_x0, nxt_x0 + vr, noff,
                ds_ld, nxt_x1, nxt_x1 + vr, 2304 + noff,
                cur_x0, cur_x0 + vr, cur_w, cur_w + vr,
                pfx, kk, cur_x1, cur_x1 + vr, cur_w, cur_w + vr, pfx, kk);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[%d:%d], v[%d:%d], v[16:23] neg_lo:[1,0,0]\n"
                "  s_cmp_gt_u32 s47, 16\n"
                "  s_cbranch_scc0 %s_kk%d\n"
                "  v_wmma_i32_16x16x16_iu8 v[24:31], v[%d:%d], v[%d:%d], v[24:31] neg_lo:[1,0,0]\n"
                "%s_kk%d:\n",
                cur_x0, cur_x0 + vr, cur_w, cur_w + vr,
                pfx, kk, cur_x1, cur_x1 + vr, cur_w, cur_w + vr, pfx, kk);
        }
        s += wbuf;
    }

    s += "  ds_load_b32 v52, v65 offset:13824\n";
    for (int r = 0; r < 8; ++r) {
        char ld[160];
        std::snprintf(ld, sizeof(ld),
            "  ds_load_b32 v%d, v66 offset:%d\n"
            "  ds_load_b32 v%d, v66 offset:%d\n",
            32 + r, 14080 + r * sc_st, 40 + r, 14208 + r * sc_st);
        s += ld;
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    for (int r = 0; r < 8; r += 2) {
        char sc[384];
        std::snprintf(sc, sizeof(sc),
            "  v_cvt_f32_i32_e32 v54, v%d\n"
            "  v_cvt_f32_i32_e32 v55, v%d\n"
            "  v_fma_f32         v54, v54, v%d, v%d\n"
            "  v_fma_f32         v55, v55, v%d, v%d\n"
            "  v_fma_f32         v%d, v52, v54, v%d\n"
            "  v_fma_f32         v%d, v52, v55, v%d\n",
            16 + r, 16 + r + 1,
            32 + r, 40 + r,
            32 + r + 1, 40 + r + 1,
            r, r, r + 1, r + 1);
        s += sc;
    }
    char mid[128];
    std::snprintf(mid, sizeof(mid),
        "  s_cmp_gt_u32 s47, 16\n"
        "  s_cbranch_scc0 %s_knext\n",
        pfx);
    s += mid;
    for (int r = 0; r < 8; ++r) {
        char ld[160];
        std::snprintf(ld, sizeof(ld),
            "  ds_load_b32 v%d, v66 offset:%d\n"
            "  ds_load_b32 v%d, v66 offset:%d\n",
            32 + r, 14080 + 64 + r * sc_st, 40 + r, 14208 + 64 + r * sc_st);
        s += ld;
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    for (int r = 0; r < 8; r += 2) {
        char sc[384];
        std::snprintf(sc, sizeof(sc),
            "  v_cvt_f32_i32_e32 v54, v%d\n"
            "  v_cvt_f32_i32_e32 v55, v%d\n"
            "  v_fma_f32         v54, v54, v%d, v%d\n"
            "  v_fma_f32         v55, v55, v%d, v%d\n"
            "  v_fma_f32         v%d, v52, v54, v%d\n"
            "  v_fma_f32         v%d, v52, v55, v%d\n",
            24 + r, 24 + r + 1,
            32 + r, 40 + r,
            32 + r + 1, 40 + r + 1,
            8 + r, 8 + r, 8 + r + 1, 8 + r + 1);
        s += sc;
    }
    char tail[192];
    std::snprintf(tail, sizeof(tail),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s49\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
    s += tail;
}

inline void append_mul_mat_wmma_64x32_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_wmma_64x32_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 92
  .sgprs 72
  .lds 14592
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq128)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks32), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert(0=dense), n_x(M if dense)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqiu8_exit

  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqiu8_dense_hdr

  ; MoE mode: task = tasks32_va + wg_z * 136
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqiu8_exit
  s_min_u32    s47, s47, 32
  s_branch .Lpqiu8_hdr_done

.Lpqiu8_dense_hdr:
  s_mov_b32    s46, 0
  s_lshl_b32   s49, s4, 5                 ; tok_base = wg_z * 32
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lpqiu8_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 32               ; count = min(32, M - tok_base)

.Lpqiu8_hdr_done:
  ; Cache sh_pairs[0..count-1] in LDS @ 14336
  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqiu8_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v56
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqiu8_dense_pairs
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  s_branch .Lpqiu8_pairs_st
.Lpqiu8_dense_pairs:
  v_add_nc_u32_e32  v34, s49, v56
  v_lshlrev_b32_e32 v34, 8, v34
.Lpqiu8_pairs_st:
  ds_store_b32      v32, v34 offset:14336
.Lpqiu8_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert check (MoE only)
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqiu8_exp_ok
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lpqiu8_zero
  s_mul_i32    s48, s46, s21              ; e * nb02
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lpqiu8_exp_ok
  s_mov_b32    s22, 0
.Lpqiu8_exp_ok:

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f (converts neg8q = -2*d*sum -> -8*d*sum)
  s_lshr_b32 s49, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 128 threads = 64 rows x 2 lanes/row (lr=tid>>1, lh=tid&1)
  v_lshrrev_b32_e32 v32, 1, v56           ; lr (0..63)
  v_and_b32_e32     v33, 1, v56           ; lh (0..1)
  v_add_nc_u32_e32  v34, s28, v32         ; n_global = n_base + lr
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo           ; w_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo           ; lh == 0
  s_and_b32         s61, s60, s64         ; w_dr_valid = w_valid && lh==0

  ; w_row_ptr = src0_exp + n_global * nb01 -> v[57:58]
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v57, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s9, v36, vcc_lo

  ; lds_w_wr = lr * 144 + lh * 32 -> v61; lds_dr_wr = lr * 4 -> v69; w_q_off = 2 + lh * 32 -> v67
  v_mul_lo_u32      v61, v32, 144
  v_lshlrev_b32_e32 v67, 5, v33           ; lh * 32
  v_add_nc_u32_e32  v61, v61, v67
  v_add_nc_u32_e32  v67, 2,   v67
  v_lshlrev_b32_e32 v69, 2,   v32

  ; X loader: 128 threads = 32 tokens x 4 lanes/token (xr=tid>>2, xl=tid&3)
  v_lshrrev_b32_e32 v32, 2, v56           ; xr (0..31)
  v_and_b32_e32     v33, 3, v56           ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo           ; x_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo           ; xl == 0
  s_and_b32         s63, s62, s65         ; x_d_valid = x_valid && xl==0

  ; lds_x_wr = 9216 + xr * 144 + xl * 32 -> v62; x_q_off = xl * 32 -> v68; lds_dx_wr = xr * 4 -> v70
  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v68, 5, v33           ; xl * 32
  v_add_nc_u32_e32  v62, v62, v68
  v_add_nc_u32_e32  v62, 9216, v62
  v_lshlrev_b32_e32 v70, 2, v32

  ; x_row_ptr = src1 + tok(xr)*nb12 + slot(xr)*nb11 -> v[59:60]
  v_mov_b32_e32 v59, s10
  v_mov_b32_e32 v60, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqiu8_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:14336
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35         ; tok
  v_and_b32_e32     v37, 255, v35         ; slot
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s22
  v_mul_hi_u32      v39, v37, s22
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
.Lpqiu8_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA read offsets: wave = tid >> 5 (0..3), lane16 = tid & 15, half = (tid >> 4) & 1
  v_and_b32_e32     v32, 15, v56          ; lane16
  v_lshrrev_b32_e32 v33, 5,  v56          ; wave
  v_lshlrev_b32_e32 v33, 4,  v33          ; wave * 16
  v_add_nc_u32_e32  v33, v33, v32         ; n_local = wave*16 + lane16
  v_mul_lo_u32      v63, v33, 144         ; w_rd (sh_W @ 0)
  v_lshlrev_b32_e32 v65, 2,   v33         ; dr_rd (sh_dr @ 13824)
  v_mul_lo_u32      v64, v32, 144
  v_add_nc_u32_e32  v64, 9216, v64        ; x0_rd (x1_rd is +2304)
  v_bfe_u32         v66, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v34, 3, v66\n"
             "  v_add_nc_u32_e32  v63, v63, v34\n"
             "  v_add_nc_u32_e32  v64, v64, v34\n"
             "  v_lshlrev_b32_e32 v66, 5, v66\n";
    } else {
        s += "  v_lshlrev_b32_e32 v66, 2, v66           ; half * 4\n";
    }
    s += R"ASM(
  ; --- Main PQ4_1 INT8 WMMA loop: 128 K-elements (8x iu8 WMMAs) per iteration! ---
  ; Dense Split-K mode: if s18 == 0 && s24 (ids_nb0 = k_per_split) > 0, split K across wg_y (s3)!
  s_mov_b32 s48, 0                        ; blk = 0
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc0 .Lpqiu8_kentry
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lpqiu8_kentry
  s_mul_i32    s48, s3, s24               ; blk_start = wg_y * k_per_split
  s_cmp_ge_u32 s48, s49
  s_cbranch_scc1 .Lpqiu8_exit
  s_add_u32    s50, s48, s24
  s_min_u32    s49, s49, s50              ; blk_end = min(K_blk, blk_start + k_per_split)
)ASM";
    emit_pq4_iu8_64x32_kloop_prefetched(s, ".Lpqiu8", ".Lpqiu8_store", is_gfx12);
    s += R"ASM(.Lpqiu8_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s28, v40         ; n_out
  v_bfe_u32         v41, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    } else {
        s += R"ASM(  ; Branchless fast path for full dense non-splitK tile (s18==0 && s24==0 && s47==32 && n_base+64<=N)
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc0 .Lpqiu8_st_slow
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .Lpqiu8_st_slow
  s_cmp_lt_u32 s47, 32
  s_cbranch_scc1 .Lpqiu8_st_slow
  s_add_u32    s50, s28, 64
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lpqiu8_st_slow
  s_lshl_b32   s48, s4, 5                 ; tok_base = wg_z * 32
  v_add_nc_u32_e32  v45, s48, v41         ; tok_base + half
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_lshlrev_b32_e32 v42, 2,   v40
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  s_lshl_b32        s52, s27, 1           ; 2 * dst_nb2 (lo)
  s_lshr_b32        s53, s27, 31          ; 2 * dst_nb2 (hi)
)ASM";
        for (int acc = 0; acc < 16; ++acc) {
            char fb[192];
            std::snprintf(fb, sizeof(fb),
                "  global_store_b32 v[49:50], v%d, off\n", acc);
            s += fb;
            if (acc < 15) {
                s += "  v_add_co_u32      v49, vcc_lo, s52, v49\n"
                     "  v_add_co_ci_u32_e32 v50, vcc_lo, s53, v50, vcc_lo\n";
            }
        }
        s += "  s_endpgm\n.Lpqiu8_st_slow:\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqiu8_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lpqiu8_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = is_gfx12 ? (h * 16 + r) : (h * 16 + r * 2);
            char sbuf[2048];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lpqiu8_st_sk_%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:14336\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  v_mul_lo_u32      v47, v45, s27\n"
                "  v_mul_hi_u32      v48, v45, s27\n"
                "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s26\n"
                "  v_mul_hi_u32      v48, v46, s26\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  s_cmp_eq_u32 s18, 0\n"
                "  s_cbranch_scc0 .Lpqiu8_st_wr_%d\n"
                "  s_cmp_eq_u32 s24, 0\n"
                "  s_cbranch_scc1 .Lpqiu8_st_wr_%d\n"
                "  global_atomic_add_f32 v[49:50], v%d, off\n"
                "  s_branch .Lpqiu8_st_sk_%d\n"
                ".Lpqiu8_st_wr_%d:\n"
                "  global_store_b32  v[49:50], v%d, off\n"
                ".Lpqiu8_st_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(  s_endpgm

.Lpqiu8_zero:
  v_cmp_gt_u32_e32 vcc_lo, 64, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqiu8_exit
  v_add_nc_u32_e32 v40, s28, v56
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s51, vcc_lo
  s_cbranch_execz .Lpqiu8_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s48, 0
.Lpqiu8_zloop:
  s_cmp_lt_u32 s48, s47
  s_cbranch_scc0 .Lpqiu8_exit
  s_lshl_b32    s49, s48, 2
  v_mov_b32_e32 v44, s49
  ds_load_b32   v44, v44 offset:14336
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s48, s48, 1
  s_branch .Lpqiu8_zloop

.Lpqiu8_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_rms_norm_fused_2304_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    // 17b. rms_norm_fused_2304_q8_pq128_f32: ka_rms_norm_fused_q8_16_t (wg=288 = 9 wave32s, gx=M, gy=ne2)
    //      Fused RMSNorm(ne0==2304) * weight -> F32 dst + in-register FWHT-128 -> q8_pq128 (18 blocks)!
    s += R"ASM(
.kernel rms_norm_fused_2304_q8_pq128_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 44
  .lds 36
  .kernarg_size 104
  .max_workgroup_size 288
  .arg by_value 0 104

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, res_va (unused)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va (unused), w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0 (2304), nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b128 s[24:27], s[0:1], 0x50      ; nb_w1, nb_w2, q8_va_lo, q8_va_hi
  s_load_b64  s[30:31], s[0:1], 0x60      ; q8_nb1, q8_nb2
  s_waitcnt lgkmcnt(0)

  ; q8_row_va -> s[36:37] = q8_va + s3*q8_nb2 + s2*q8_nb1
  s_mul_i32    s38, s3, s31
  s_mul_hi_u32 s39, s3, s31
  s_add_u32    s36, s26, s38
  s_addc_u32   s37, s27, s39
  s_mul_i32    s38, s2, s30
  s_mul_hi_u32 s39, s2, s30
  s_add_u32    s36, s36, s38
  s_addc_u32   s37, s37, s39

  ; src += s3*nb02 + s2*nb01
  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27
  s_mul_i32    s26, s2, s15
  s_mul_hi_u32 s27, s2, s15
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  ; dst += s3*nb2 + s2*nb1
  s_mul_i32    s26, s3, s19
  s_mul_hi_u32 s27, s3, s19
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27
  s_mul_i32    s26, s2, s16
  s_mul_hi_u32 s27, s2, s16
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27

  ; w += s3*nb_w2 + s2*nb_w1
  s_mul_i32    s26, s3, s25
  s_mul_hi_u32 s27, s3, s25
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_mul_i32    s26, s2, s24
  s_mul_hi_u32 s27, s2, s24
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27

  ; 2 byte offsets: tid*16 + {0, 4608} (288*4 = 1152 floats per half = 2304 total)
  v_lshlrev_b32_e32 v20, 4, v0
  v_add_nc_u32_e32  v21, 4608, v20

  global_load_b128 v[4:7],   v20, s[4:5]
  global_load_b128 v[8:11],  v21, s[4:5]
  global_load_b128 v[12:15], v20, s[10:11]
  global_load_b128 v[16:19], v21, s[10:11]
  s_waitcnt vmcnt(2)

  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v2, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_add_f32_e32  v1, v1,  v2

  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2

  v_and_b32_e32     v2, 31, v0
  v_lshrrev_b32_e32 v3, 5,  v0
  v_readfirstlane_b32 s38, v3             ; wave_id (0..8)
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lrn23pq_wskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1
.Lrn23pq_wskip:
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[22:25], v3
  ds_load_b64   v[26:27], v3 offset:16
  s_waitcnt lgkmcnt(1)
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v1,  v22, v24
  ds_load_b64   v[22:23], v3 offset:24
  ds_load_b32   v24,      v3 offset:32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v26, v26, v22
  v_add_f32_e32 v26, v26, v24
  v_add_f32_e32 v1,  v1,  v26
  v_mul_f32_e32 v1,  0x39e38e39, v1       ; * (1/2304)
  v_add_f32_e32 v1,  s17, v1
  v_rsq_f32_e32 v1,  v1                   ; rrms

  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v12
  v_mul_f32_e32 v5,  v5,  v13
  v_mul_f32_e32 v6,  v6,  v14
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v16
  v_mul_f32_e32 v9,  v9,  v17
  v_mul_f32_e32 v10, v10, v18
  v_mul_f32_e32 v11, v11, v19
  global_store_b128 v20, v[4:7],  s[12:13]
  global_store_b128 v21, v[8:11], s[12:13]

  ; In-register FWHT-128 -> q8_pq128 for block wave_id and block wave_id + 9!
  s_mul_i32         s39, s38, 144
  s_add_u32         s36, s36, s39
  s_addc_u32        s37, s37, 0
  v_lshlrev_b32_e32 v22, 2,   v2          ; lane * 4
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 12, 22, 2, 36, 28, is_pq4_2);
    s += R"ASM(
  s_add_u32         s36, s36, 1296        ; + 9 * 144
  s_addc_u32        s37, s37, 0
)ASM";
    emit_fwht128_q8_pq_contig(s, 8, 9, 10, 11, 12, 22, 2, 36, 28, is_pq4_2);
    s += R"ASM(
  s_endpgm
.end_kernel
)ASM";
}

// 18b. situ_q8_pq128_f32: ka_situ_q8_pq128_t (wg=128, gx=div_ceil(n_blocks,4), gy=n_rows)
//      Fused Inkling-2 SITU: beta*tanh(gate/beta)*sigmoid(gate) * (lb>0 ? lb*tanh(up/lb) : up)
//      Writes F32 dst AND optional in-register FWHT-128 -> q8_pq128 when q8_va != 0!
// 18b. scale_silu_q8_pq128_f32: 48 B kernarg (src_va[0], dst_va[8], q8_va[16], n_blocks[24], nb_src[28], nb_dst[32], pre_scale[36], post_scale[40], pad[44])
//      Fused dst = post_scale * silu(pre_scale * src) + in-register FWHT-128 Q8_PQ128!
//      Eliminates all 80 hc_lo quantize_f32_to_q8_pq128 launches + barriers per graph!
inline void append_scale_silu_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel scale_silu_q8_pq128_f32
  .workgroup_id x y
  .vgprs 20
  .sgprs 28
  .lds 0
  .kernarg_size 48
  .max_workgroup_size 128
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va(4:5), dst_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; q8_va(8:9), n_blocks(10), nb_src(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb_dst(12), pre_scale(13), post_scale(14), pad(15)
  v_lshrrev_b32_e32 v14, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s16, v14            ; wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s17, s2, 2
  s_add_u32    s17, s17, s16              ; blk = wg_x*4 + wave
  s_cmp_ge_u32 s17, s10
  s_cbranch_scc1 .Lsspq_exit

  ; src_va += row*nb_src + blk*512
  s_mul_i32    s18, s3, s11
  s_mul_hi_u32 s19, s3, s11
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19
  s_lshl_b32   s18, s17, 9
  s_lshr_b32   s19, s17, 23
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19

  ; dst_va += row*nb_dst + blk*512
  s_mul_i32    s20, s3, s12
  s_mul_hi_u32 s21, s3, s12
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_add_u32    s6,  s6, s18
  s_addc_u32   s7,  s7, s19

  ; q8_va += row*(n_blocks*144) + blk*144 -> move to s[10:11] for emit_fwht128_q8_pq_contig!
  s_mul_i32    s20, s10, 144
  s_mul_i32    s18, s3,  s20
  s_mul_hi_u32 s19, s3,  s20
  s_add_u32    s10, s8,  s18
  s_addc_u32   s11, s9,  s19
  s_mul_i32    s18, s17, 144
  s_mul_hi_u32 s19, s17, 144
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19

  v_lshlrev_b32_e32 v13, 4, v0            ; lane * 16
  v_lshlrev_b32_e32 v12, 2, v0            ; lane * 4
  global_load_b128 v[1:4], v13, s[4:5]
  s_waitcnt vmcnt(0)

  v_mul_f32_e32 v1, s13, v1
  v_mul_f32_e32 v9, 0xbfb8aa3b, v1
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v1, v1, v9
  v_mul_f32_e32 v1, s14, v1

  v_mul_f32_e32 v2, s13, v2
  v_mul_f32_e32 v9, 0xbfb8aa3b, v2
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v2, v2, v9
  v_mul_f32_e32 v2, s14, v2

  v_mul_f32_e32 v3, s13, v3
  v_mul_f32_e32 v9, 0xbfb8aa3b, v3
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v3, v3, v9
  v_mul_f32_e32 v3, s14, v3

  v_mul_f32_e32 v4, s13, v4
  v_mul_f32_e32 v9, 0xbfb8aa3b, v4
  v_exp_f32_e32 v9, v9
  v_add_f32_e32 v9, 1.0, v9
  v_rcp_f32_e32 v9, v9
  v_mul_f32_e32 v4, v4, v9
  v_mul_f32_e32 v4, s14, v4

  global_store_b128 v13, v[1:4], s[6:7]
)ASM";
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 12, 0, 10, 18, is_pq4_2);
    s += R"ASM(.Lsspq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 18c. dsv4_hc_post_rms_2048_q8_pq128_f32: ka_dsv4_hc_post_rms_t (wg=256, gx=hc, gy=n_tokens)
//      Fused DSV4_HC_POST(c==null, n_embd==2048) + RMS_NORM + MUL(w) + in-register FWHT-128 Q8_PQ128!
//      Eliminates all 79 hc_post_rms quantize_f32_to_q8_pq128 launches + barriers per Qwen4 graph!
//      f16_dst_va holds q8_va; f16_nb1 = 16*144 (2304 B/stream); f16_nb2 = hc*2304 (B/token).
inline void append_dsv4_hc_post_rms_2048_q8_pq128_f32(std::string & s, bool is_pq4_2 = false, bool f16_norm = false) {
    s += f16_norm ? "\n.kernel dsv4_hc_post_rms_2048_q8_pq128_f16n\n"
                  : "\n.kernel dsv4_hc_post_rms_2048_q8_pq128_f32\n";
    s += R"ASM(  .workgroup_id x y
  .vgprs 32
  .sgprs 48
  .lds 32
  .kernarg_size 112
  .max_workgroup_size 256
  .arg by_value 0 112

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], r_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; p_va[8:9], post_dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; w_va[12:13], norm_dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; q8_va[16:17], eps(18), hc(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; nbx1(20), nbr1(21), nbr2(22), nbp0(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; nbp1(24), nbd1(25), nbd2(26), nb_w1(27)
  s_load_b128 s[28:31], s[0:1], 0x60      ; nbn1(28), nbn2(29), q8_nb1(30), q8_nb2(31)
  s_waitcnt lgkmcnt(0)

  ; s2 = stream s (0..hc-1), s3 = token t (0..T-1)
  ; q8_va[16:17] += t * q8_nb2 + s * q8_nb1
  s_mul_i32    s32, s3, s31
  s_mul_hi_u32 s33, s3, s31
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
  s_mul_i32    s32, s2, s30
  s_mul_hi_u32 s33, s2, s30
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33

  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s2, s23
  s_mul_hi_u32 s33, s2, s23
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_load_b32   s36, s[8:9], 0x0           ; p_val = p[t, s]

  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s4,  s4, s32
  s_addc_u32   s5,  s5, s33               ; x_va += t * nbx1

  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33
  s_mul_i32    s32, s2, s21
  s_mul_hi_u32 s33, s2, s21
  s_add_u32    s6,  s6, s32
  s_addc_u32   s7,  s7, s33               ; r_va += t*nbr2 + s*nbr1

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s2, s25
  s_mul_hi_u32 s33, s2, s25
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33              ; post_dst_va += t*nbd2 + s*nbd1

  s_mul_i32    s32, s2, s27
  s_mul_hi_u32 s33, s2, s27
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33              ; w_va += s*nb_w1

  s_mul_i32    s32, s3, s29
  s_mul_hi_u32 s33, s3, s29
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mul_i32    s32, s2, s28
  s_mul_hi_u32 s33, s2, s28
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33              ; norm_dst_va += t*nbn2 + s*nbn1

  v_lshlrev_b32_e32 v28, 4, v0            ; tid * 16
  v_add_nc_u32_e32  v29, 4096, v28        ; tid * 16 + 4096
  v_lshlrev_b32_e32 v30, 3, v0            ; tid * 8 (F16)
  v_add_nc_u32_e32  v31, 2048, v30        ; tid * 8 + 2048

  s_bitcmp1_b32 s19, 28
  s_cbranch_scc0 .Lhprpq_r_f32
  global_load_b64  v[4:5],   v30, s[6:7] slc
  global_load_b64  v[6:7],   v31, s[6:7] slc
  global_load_b128 v[12:15], v28, s[4:5]  ; x[0..3]
  global_load_b128 v[16:19], v29, s[4:5]  ; x[4..7]
  global_load_b128 v[20:23], v28, s[12:13] ; w[0..3]
  global_load_b128 v[24:27], v29, s[12:13] ; w[4..7]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_lshrrev_b32_e32 v11, 16, v7
  v_cvt_f32_f16_e32 v11, v11
  v_cvt_f32_f16_e32 v10, v7
  v_lshrrev_b32_e32 v9,  16, v6
  v_cvt_f32_f16_e32 v9,  v9
  v_cvt_f32_f16_e32 v8,  v6
  v_lshrrev_b32_e32 v7,  16, v5
  v_cvt_f32_f16_e32 v7,  v7
  v_cvt_f32_f16_e32 v6,  v5
  v_lshrrev_b32_e32 v5,  16, v4
  v_cvt_f32_f16_e32 v5,  v5
  v_cvt_f32_f16_e32 v4,  v4
  s_branch .Lhprpq_r_ok
.Lhprpq_r_f32:
  global_load_b128 v[4:7],   v28, s[6:7] slc  ; r[0..3] (streaming)
  global_load_b128 v[8:11],  v29, s[6:7] slc  ; r[4..7] (streaming)
  global_load_b128 v[12:15], v28, s[4:5]  ; x[0..3]
  global_load_b128 v[16:19], v29, s[4:5]  ; x[4..7]
  global_load_b128 v[20:23], v28, s[12:13] ; w[0..3]
  global_load_b128 v[24:27], v29, s[12:13] ; w[4..7]
  s_waitcnt vmcnt(0) lgkmcnt(0)
.Lhprpq_r_ok:

  s_and_b32     s37, s19, 0xc0000000
  s_cmp_eq_u32  s37, 0
  s_cbranch_scc1 .Lhprpq_p_ok
  v_mov_b32_e32 v1, s36
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc0 .Lhprpq_p_nos1
  v_mul_f32_e32 v1, 0x3e800000, v1
.Lhprpq_p_nos1:
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_exp_f32_e32 v1, v1
  v_add_f32_e32 v1, 1.0, v1
  v_rcp_f32_e32 v1, v1
  v_mul_f32_e32 v1, 2.0, v1
  v_readfirstlane_b32 s36, v1
.Lhprpq_p_ok:

  v_fmac_f32_e32 v4,  s36, v12
  v_fmac_f32_e32 v5,  s36, v13
  v_fmac_f32_e32 v6,  s36, v14
  v_fmac_f32_e32 v7,  s36, v15
  v_fmac_f32_e32 v8,  s36, v16
  v_fmac_f32_e32 v9,  s36, v17
  v_fmac_f32_e32 v10, s36, v18
  v_fmac_f32_e32 v11, s36, v19

  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v2, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_add_f32_e32  v1, v1,  v2

  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2

  v_and_b32_e32     v2, 31, v0
  v_lshrrev_b32_e32 v3, 5,  v0
  v_readfirstlane_b32 s38, v3             ; wave_id (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz .Lhpr2kpq_wskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1
.Lhpr2kpq_wskip:
  s_mov_b32 exec_lo, s34
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[12:15], v3
  ds_load_b64   v[16:17], v3 offset:16
  s_waitcnt lgkmcnt(1)
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v1,  v12, v14
  ds_load_b64   v[12:13], v3 offset:24
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v16, v16, v12
  v_add_f32_e32 v1,  v1,  v16
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1/2048)
  v_add_f32_e32 v1,  s18, v1
  v_rsq_f32_e32 v1,  v1
  s_bitcmp1_b32 s19, 29
  s_cbranch_scc0 .Lhprpq_pst_f32
  v_cvt_pkrtz_f16_f32_e32 v12, v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v13, v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v14, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v15, v10, v11
  global_store_b64 v30, v[12:13], s[10:11] slc
  global_store_b64 v31, v[14:15], s[10:11] slc
  s_branch .Lhprpq_pst_ok
.Lhprpq_pst_f32:
  global_store_b128 v28, v[4:7],  s[10:11] slc
  global_store_b128 v29, v[8:11], s[10:11] slc
.Lhprpq_pst_ok:

  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v20
  v_mul_f32_e32 v5,  v5,  v21
  v_mul_f32_e32 v6,  v6,  v22
  v_mul_f32_e32 v7,  v7,  v23
  v_mul_f32_e32 v8,  v8,  v24
  v_mul_f32_e32 v9,  v9,  v25
  v_mul_f32_e32 v10, v10, v26
  v_mul_f32_e32 v11, v11, v27
)ASM";
    if (f16_norm) {
        s += R"ASM(  v_lshlrev_b32_e32 v24, 3, v0            ; tid * 8 (F16 norm_dst: 32 MB fits in MALL!)
  v_add_nc_u32_e32  v25, 2048, v24
  v_cvt_pkrtz_f16_f32_e32 v20, v4,  v5
  v_cvt_pkrtz_f16_f32_e32 v21, v6,  v7
  v_cvt_pkrtz_f16_f32_e32 v22, v8,  v9
  v_cvt_pkrtz_f16_f32_e32 v23, v10, v11
  global_store_b64 v24, v[20:21], s[14:15]
  global_store_b64 v25, v[22:23], s[14:15]
)ASM";
    } else {
        s += R"ASM(  global_store_b128 v28, v[4:7],  s[14:15]
  global_store_b128 v29, v[8:11], s[14:15]
)ASM";
    }
    s += R"ASM(
  ; In-register FWHT-128 -> q8_pq128 for block wave_id and block wave_id + 8!
  s_mul_i32         s39, s38, 144
  s_add_u32         s16, s16, s39
  s_addc_u32        s17, s17, 0
  v_lshlrev_b32_e32 v22, 2,   v2          ; lane * 4
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 12, 22, 2, 16, 28, is_pq4_2, true);
    s += R"ASM(
  s_add_u32         s16, s16, 1152        ; + 8 * 144
  s_addc_u32        s17, s17, 0
)ASM";
    emit_fwht128_q8_pq_contig(s, 8, 9, 10, 11, 12, 22, 2, 16, 28, is_pq4_2, true);
    s += R"ASM(
  s_endpgm
.end_kernel
)ASM";
}


inline void append_situ_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel situ_q8_pq128_f32
  .workgroup_id x y
  .vgprs 20
  .sgprs 32
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; gate_va(4:5), up_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), q8_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_blocks(12), nb_gate(13), nb_up(14), nb_dst(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; inv_beta(16), beta(17), inv_lb(18), lb(19)
  v_lshrrev_b32_e32 v14, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s20, v14            ; wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s21, s2, 2
  s_add_u32    s21, s21, s20              ; blk = wg_x*4 + wave
  s_cmp_ge_u32 s21, s12
  s_cbranch_scc1 .Lsitupq_exit

  ; gate_va += row*nb_gate + blk*512
  s_mul_i32    s22, s3, s13
  s_mul_hi_u32 s23, s3, s13
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23
  s_lshl_b32   s22, s21, 9
  s_lshr_b32   s23, s21, 23
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23

  ; up_va += row*nb_up + blk*512
  s_mul_i32    s24, s3, s14
  s_mul_hi_u32 s25, s3, s14
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25
  s_add_u32    s6,  s6, s22
  s_addc_u32   s7,  s7, s23

  ; dst_va += row*nb_dst + blk*512
  s_mul_i32    s24, s3, s15
  s_mul_hi_u32 s25, s3, s15
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, s23

  ; q8_va (if != 0) += row*(n_blocks*144) + blk*144
  s_or_b32     s27, s10, s11
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lsitupq_noq8off
  s_mul_i32    s24, s12, 144
  s_mul_i32    s22, s3,  s24
  s_mul_hi_u32 s23, s3,  s24
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23
  s_mul_i32    s22, s21, 144
  s_mul_hi_u32 s23, s21, 144
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23
.Lsitupq_noq8off:

  v_lshlrev_b32_e32 v13, 4, v0            ; lane * 16
  v_lshlrev_b32_e32 v12, 2, v0            ; lane * 4
  global_load_b128 v[1:4], v13, s[4:5]    ; gate[0..3]
  global_load_b128 v[5:8], v13, s[6:7]    ; up[0..3]
  s_mov_b32 s22, 0x80000000               ; sign mask
  s_mov_b32 s23, 0x7fffffff               ; abs mask
  s_mov_b32 s24, 0xc038aa3b               ; -2 * log2(e)
  s_mov_b32 s25, 0xbfb8aa3b               ; -log2(e)
  s_waitcnt vmcnt(0)
)ASM";
    // Gate activation: act = beta * tanh(g * inv_beta) * sigmoid(g)
    for (int k = 1; k <= 4; ++k) {
        char gb[512];
        std::snprintf(gb, sizeof(gb),
            "  v_mul_f32_e32 v9,  s16, v%d\n"
            "  v_and_b32_e32 v10, s22, v9\n"
            "  v_and_b32_e32 v9,  s23, v9\n"
            "  v_mul_f32_e32 v9,  s24, v9\n"
            "  v_exp_f32_e32 v9,  v9\n"
            "  v_sub_f32_e32 v11, 1.0, v9\n"
            "  v_add_f32_e32 v9,  1.0, v9\n"
            "  v_rcp_f32_e32 v9,  v9\n"
            "  v_mul_f32_e32 v9,  v11, v9\n"
            "  v_or_b32_e32  v9,  v10, v9\n"
            "  v_mul_f32_e32 v9,  s17, v9\n"
            "  v_mul_f32_e32 v10, s25, v%d\n"
            "  v_exp_f32_e32 v10, v10\n"
            "  v_add_f32_e32 v10, 1.0, v10\n"
            "  v_rcp_f32_e32 v10, v10\n"
            "  v_mul_f32_e32 v%d, v9,  v10\n",
            k, k, k);
        s += gb;
    }
    s += R"ASM(
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .Lsitupq_nolb
)ASM";
    for (int k = 5; k <= 8; ++k) {
        char ub[384];
        std::snprintf(ub, sizeof(ub),
            "  v_mul_f32_e32 v9,  s18, v%d\n"
            "  v_and_b32_e32 v10, s22, v9\n"
            "  v_and_b32_e32 v9,  s23, v9\n"
            "  v_mul_f32_e32 v9,  s24, v9\n"
            "  v_exp_f32_e32 v9,  v9\n"
            "  v_sub_f32_e32 v11, 1.0, v9\n"
            "  v_add_f32_e32 v9,  1.0, v9\n"
            "  v_rcp_f32_e32 v9,  v9\n"
            "  v_mul_f32_e32 v9,  v11, v9\n"
            "  v_or_b32_e32  v9,  v10, v9\n"
            "  v_mul_f32_e32 v%d, s19, v9\n",
            k, k);
        s += ub;
    }
    s += R"ASM(
.Lsitupq_nolb:
  v_mul_f32_e32 v1, v1, v5
  v_mul_f32_e32 v2, v2, v6
  v_mul_f32_e32 v3, v3, v7
  v_mul_f32_e32 v4, v4, v8
  global_store_b128 v13, v[1:4], s[8:9]
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lsitupq_exit
)ASM";
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 12, 0, 10, 22, is_pq4_2);
    s += R"ASM(.Lsitupq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 18d. relu_sqr_q8_pq128_f32: ka_situ_q8_pq128_t (wg=128, gx=div_ceil(n_blocks,4), gy=n_rows)
//      Fused NemoChonk RELU_SQR (with optional tanh clamp via inv_beta=neg2_l2e_inv_lim, beta=limit):
//      max(0, L*tanh(x/L))^2 -> F32 dst + in-register FWHT-128 -> q8_pq128!
inline void append_relu_sqr_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel relu_sqr_q8_pq128_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 32
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va(4:5)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), q8_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_blocks(12), nb_src(13), _, nb_dst(15)
  s_load_b64  s[16:17], s[0:1], 0x30      ; neg2_l2e_inv_lim(16), limit(17)
  v_lshrrev_b32_e32 v14, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s20, v14            ; wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s21, s2, 2
  s_add_u32    s21, s21, s20              ; blk = wg_x*4 + wave
  s_cmp_ge_u32 s21, s12
  s_cbranch_scc1 .Lrsqrpq_exit

  ; src_va += row*nb_src + blk*512
  s_mul_i32    s22, s3, s13
  s_mul_hi_u32 s23, s3, s13
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23
  s_lshl_b32   s22, s21, 9
  s_lshr_b32   s23, s21, 23
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23

  ; dst_va += row*nb_dst + blk*512
  s_mul_i32    s24, s3, s15
  s_mul_hi_u32 s25, s3, s15
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, s23

  ; q8_va += row*(n_blocks*144) + blk*144
  s_mul_i32    s24, s12, 144
  s_mul_i32    s22, s3,  s24
  s_mul_hi_u32 s23, s3,  s24
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23
  s_mul_i32    s22, s21, 144
  s_mul_hi_u32 s23, s21, 144
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23

  v_lshlrev_b32_e32 v13, 4, v0            ; lane * 16
  v_lshlrev_b32_e32 v12, 2, v0            ; lane * 4
  global_load_b128 v[1:4], v13, s[4:5]
  s_waitcnt vmcnt(0)

  v_max_f32_e32 v1, 0, v1
  v_max_f32_e32 v2, 0, v2
  v_max_f32_e32 v3, 0, v3
  v_max_f32_e32 v4, 0, v4
  s_cmp_eq_u32  s17, 0
  s_cbranch_scc1 .Lrsqrpq_sq
  ; Fused tanh clamp for x >= 0: y = limit * (1 - exp(-2*x/lim)) / (1 + exp(-2*x/lim))
  v_mul_f32_e32 v5, s16, v1
  v_exp_f32_e32 v5, v5
  v_sub_f32_e32 v6, 0x3f800000, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v1, v6, v5
  v_mul_f32_e32 v1, s17, v1

  v_mul_f32_e32 v5, s16, v2
  v_exp_f32_e32 v5, v5
  v_sub_f32_e32 v6, 0x3f800000, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v2, v6, v5
  v_mul_f32_e32 v2, s17, v2

  v_mul_f32_e32 v5, s16, v3
  v_exp_f32_e32 v5, v5
  v_sub_f32_e32 v6, 0x3f800000, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v3, v6, v5
  v_mul_f32_e32 v3, s17, v3

  v_mul_f32_e32 v5, s16, v4
  v_exp_f32_e32 v5, v5
  v_sub_f32_e32 v6, 0x3f800000, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v4, v6, v5
  v_mul_f32_e32 v4, s17, v4
.Lrsqrpq_sq:
  v_mul_f32_e32 v1, v1, v1
  v_mul_f32_e32 v2, v2, v2
  v_mul_f32_e32 v3, v3, v3
  v_mul_f32_e32 v4, v4, v4
  global_store_b128 v13, v[1:4], s[8:9]
)ASM";
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 12, 0, 10, 22, is_pq4_2);
    s += R"ASM(.Lrsqrpq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 18e. nemochonk_gdn_out_norm_q8_pq128_f32: ka_nemochonk_gdn_out_norm_q8_t (wg=128, gx=div_ceil(h/2,4), gy=T)
//      Fused NemoChonk Pattern 11E (9 nodes -> 1 Wave32 kernel, 0 LDS, 0 barriers!)
//      + optional in-register FWHT-128 -> q8_pq128(r) for ssm_out!
//      Each Wave32 processes 2 adjacent 64-elem heads (128 floats = 1 PQ128 block):
//        lanes 0..15 = head 2*blk, lanes 16..31 = head 2*blk+1; 16-lane DPP row reduces each head independently!
inline void append_nemochonk_gdn_out_norm_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel nemochonk_gdn_out_norm_q8_pq128_f32
  .workgroup_id x y
  .vgprs 24
  .sgprs 36
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x00      ; y_va(4:5), g_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va(8:9), dst_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; q8_va(12:13), h(14), T(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; y_nb1(16), y_nb2(17), g_nb1(18), dst_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x40      ; eps(20), q8_stride(21)
  v_lshrrev_b32_e32 v18, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s22, v18            ; wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s23, s2, 2
  s_add_u32    s23, s23, s22              ; blk = wg_x*4 + wave (pair of 64-elem heads)
  s_lshr_b32   s24, s14, 1                ; n_blk = h / 2
  s_cmp_ge_u32 s23, s24
  s_cbranch_scc1 .Lngon_exit
  s_lshl_b32   s25, s23, 1                ; head_even = blk * 2

  ; y_va += tok * y_nb2 + head_even * y_nb1
  s_mul_i32    s26, s3,  s17
  s_mul_hi_u32 s27, s3,  s17
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s25, s16
  s_mul_hi_u32 s27, s25, s16
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27

  ; g_va += tok * g_nb1 + blk * 512; w_va += blk * 512; dst_va += tok * dst_nb1 + blk * 512
  s_lshl_b32   s28, s23, 9
  s_lshr_b32   s29, s23, 23
  s_mul_i32    s26, s3,  s18
  s_mul_hi_u32 s27, s3,  s18
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_add_u32    s6,  s6,  s28
  s_addc_u32   s7,  s7,  s29

  s_add_u32    s8,  s8,  s28
  s_addc_u32   s9,  s9,  s29

  s_mul_i32    s26, s3,  s19
  s_mul_hi_u32 s27, s3,  s19
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_add_u32    s10, s10, s28
  s_addc_u32   s11, s11, s29

  ; Per-lane offsets: v19 = (lane & 15)*16 + (lane >= 16 ? y_nb1 : 0), v21 = lane*16, v22 = lane*4
  v_and_b32_e32     v19, 15, v0
  v_lshlrev_b32_e32 v19, 4,  v19
  v_cmp_le_u32_e32  vcc_lo, 16, v0
  v_add_nc_u32_e32  v20, s16, v19
  v_cndmask_b32_e32 v19, v19, v20, vcc_lo
  v_lshlrev_b32_e32 v21, 4,  v0
  v_lshlrev_b32_e32 v22, 2,  v0

  global_load_b128 v[1:4],  v19, s[4:5]
  global_load_b128 v[5:8],  v21, s[6:7]
  global_load_b128 v[9:12], v21, s[8:9]
  s_waitcnt vmcnt(0)

  ; v[1:4] = y * silu(g)
  v_mul_f32_e32 v13, 0xbfb8aa3b, v5
  v_exp_f32_e32 v13, v13
  v_add_f32_e32 v13, 0x3f800000, v13
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v13, v5, v13
  v_mul_f32_e32 v1,  v1, v13

  v_mul_f32_e32 v13, 0xbfb8aa3b, v6
  v_exp_f32_e32 v13, v13
  v_add_f32_e32 v13, 0x3f800000, v13
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v13, v6, v13
  v_mul_f32_e32 v2,  v2, v13

  v_mul_f32_e32 v13, 0xbfb8aa3b, v7
  v_exp_f32_e32 v13, v13
  v_add_f32_e32 v13, 0x3f800000, v13
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v13, v7, v13
  v_mul_f32_e32 v3,  v3, v13

  v_mul_f32_e32 v13, 0xbfb8aa3b, v8
  v_exp_f32_e32 v13, v13
  v_add_f32_e32 v13, 0x3f800000, v13
  v_rcp_f32_e32 v13, v13
  v_mul_f32_e32 v13, v8, v13
  v_mul_f32_e32 v4,  v4, v13

  ; Per-head (16-lane DPP row) RMSNorm: lanes 0..15 reduce head_even, lanes 16..31 reduce head_odd!
  v_mul_f32_e32  v13, v1, v1
  v_fmac_f32_e32 v13, v2, v2
  v_fmac_f32_e32 v13, v3, v3
  v_fmac_f32_e32 v13, v4, v4
  v_add_f32_dpp  v13, v13, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v13, v13, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v13, v13, v13 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v13, v13, v13 row_mirror row_mask:0xf bank_mask:0xf
  v_mul_f32_e32  v13, 0x3c800000, v13     ; * (1/64.0f)
  v_add_f32_e32  v13, s20, v13            ; + eps
  v_rsq_f32_e32  v13, v13                 ; inv_rms

  v_mul_f32_e32 v1, v1, v13
  v_mul_f32_e32 v2, v2, v13
  v_mul_f32_e32 v3, v3, v13
  v_mul_f32_e32 v4, v4, v13
  v_mul_f32_e32 v1, v1, v9
  v_mul_f32_e32 v2, v2, v10
  v_mul_f32_e32 v3, v3, v11
  v_mul_f32_e32 v4, v4, v12
  global_store_b128 v21, v[1:4], s[10:11]

  ; Optional in-register FWHT-128 -> q8_pq128(r) when q8_va != 0
  s_or_b32     s24, s12, s13
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lngon_exit
  s_mul_i32    s26, s3,  s21
  s_mul_hi_u32 s27, s3,  s21
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27
  s_mul_i32    s26, s23, 144
  s_mul_hi_u32 s27, s23, 144
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27
)ASM";
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 22, 0, 12, 24, is_pq4_2);
    s += R"ASM(.Lngon_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 18f. hc3_read_rms_q8_pq128_f32: ka_hc3_read_rms_q8_t (wg=256, gx=T, gy=1)
//      Fused NemoChonk 3-stream HC read + RMSNorm + norm_w + in-register FWHT-128 -> q8_pq128!
//      D must be a positive multiple of 128 (e.g. 3072 = 24*128).
//      Fast single-pass register-cached path for D <= 4096 (reads streams ONCE with 128-bit coalesced loads!).
inline void append_hc3_read_rms_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel hc3_read_rms_q8_pq128_f32
  .workgroup_id x
  .vgprs 40
  .sgprs 40
  .lds 32
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0       ; streams_va(4:5), w_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; norm_va(8:9), dst_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; q8_va(12:13), D(14), T(15)
  s_load_b64  s[16:17], s[0:1], 0x30      ; eps(16), q8_stride(17)
  v_mov_b32_e32 v18, v0                   ; tid (0..255)
  s_waitcnt lgkmcnt(0)

  ; Load w[0..2] -> s28, s29, s30
  s_load_b64  s[28:29], s[6:7], 0x0
  s_load_b32  s30,      s[6:7], 0x8

  ; Advance streams_va += t * D * 12, dst_va += t * D * 4, q8_va += t * q8_stride
  s_mul_i32    s20, s2,  s14              ; t * D
  s_mul_i32    s21, s20, 12
  s_mul_hi_u32 s22, s20, 12
  s_add_u32    s4,  s4,  s21
  s_addc_u32   s5,  s5,  s22
  s_lshl_b32   s21, s20, 2
  s_lshr_b32   s22, s20, 30
  s_add_u32    s10, s10, s21
  s_addc_u32   s11, s11, s22
  s_mul_i32    s21, s2,  s17
  s_mul_hi_u32 s22, s2,  s17
  s_add_u32    s12, s12, s21
  s_addc_u32   s13, s13, s22

  v_and_b32_e32     v0,  31, v18          ; lane (0..31)
  v_lshrrev_b32_e32 v17, 5,  v18          ; wave (0..7)
  v_readfirstlane_b32 s32, v17
  s_lshr_b32        s33, s14, 7           ; n_blocks = D / 128
  v_lshlrev_b32_e32 v19, 4,  v0           ; lane * 16 B
  v_lshlrev_b32_e32 v20, 2,  v0           ; lane * 4 B
  v_mul_lo_u32      v21, v0, 48           ; lane * 48 B (4 elems * 3 streams)
  v_mov_b32_e32     v15, 0                ; partial sum of squares
  s_waitcnt lgkmcnt(0)

  ; Fast single-pass path when n_blocks <= 32 (D <= 4096): cache reduced 4-elem blocks in v[24:39]!
  s_cmp_le_u32 s33, 32
  s_cbranch_scc0 .Lhc3rq_p1_gen
)ASM";
    for (int k = 0; k < 4; ++k) {
        const int base = 24 + k * 4;
        char b[1024];
        std::snprintf(b, sizeof(b),
            "  s_add_u32    s34, s32, %d\n"
            "  s_cmp_lt_u32 s34, s33\n"
            "  s_cbranch_scc0 .Lhc3rq_red\n"
            "  s_mul_i32    s35, s34, 1536\n"
            "  v_add_nc_u32_e32 v22, s35, v21\n"
            "  global_load_b128 v[1:4],  v22, s[4:5] offset:0\n"
            "  global_load_b128 v[5:8],  v22, s[4:5] offset:16\n"
            "  global_load_b128 v[9:12], v22, s[4:5] offset:32\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_mul_f32_e32  v%d, s28, v1\n"
            "  v_fmac_f32_e32 v%d, s29, v2\n"
            "  v_fmac_f32_e32 v%d, s30, v3\n"
            "  v_mul_f32_e32  v%d, s28, v4\n"
            "  v_fmac_f32_e32 v%d, s29, v5\n"
            "  v_fmac_f32_e32 v%d, s30, v6\n"
            "  v_mul_f32_e32  v%d, s28, v7\n"
            "  v_fmac_f32_e32 v%d, s29, v8\n"
            "  v_fmac_f32_e32 v%d, s30, v9\n"
            "  v_mul_f32_e32  v%d, s28, v10\n"
            "  v_fmac_f32_e32 v%d, s29, v11\n"
            "  v_fmac_f32_e32 v%d, s30, v12\n"
            "  v_fmac_f32_e32 v15, v%d, v%d\n"
            "  v_fmac_f32_e32 v15, v%d, v%d\n"
            "  v_fmac_f32_e32 v15, v%d, v%d\n"
            "  v_fmac_f32_e32 v15, v%d, v%d\n",
            k * 8,
            base+0, base+0, base+0,
            base+1, base+1, base+1,
            base+2, base+2, base+2,
            base+3, base+3, base+3,
            base+0, base+0, base+1, base+1, base+2, base+2, base+3, base+3);
        s += b;
    }
    s += R"ASM(  s_branch .Lhc3rq_red

  ; General vectorized Pass 1 for D > 4096 (128-bit coalesced loads across blocks)
.Lhc3rq_p1_gen:
  s_mov_b32 s34, s32                      ; blk = wave
.Lhc3rq_p1_glp:
  s_cmp_lt_u32 s34, s33
  s_cbranch_scc0 .Lhc3rq_red
  s_mul_i32    s35, s34, 1536
  v_add_nc_u32_e32 v22, s35, v21
  global_load_b128 v[1:4],  v22, s[4:5] offset:0
  global_load_b128 v[5:8],  v22, s[4:5] offset:16
  global_load_b128 v[9:12], v22, s[4:5] offset:32
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v13, s28, v1
  v_fmac_f32_e32 v13, s29, v2
  v_fmac_f32_e32 v13, s30, v3
  v_fmac_f32_e32 v15, v13, v13
  v_mul_f32_e32  v13, s28, v4
  v_fmac_f32_e32 v13, s29, v5
  v_fmac_f32_e32 v13, s30, v6
  v_fmac_f32_e32 v15, v13, v13
  v_mul_f32_e32  v13, s28, v7
  v_fmac_f32_e32 v13, s29, v8
  v_fmac_f32_e32 v13, s30, v9
  v_fmac_f32_e32 v15, v13, v13
  v_mul_f32_e32  v13, s28, v10
  v_fmac_f32_e32 v13, s29, v11
  v_fmac_f32_e32 v13, s30, v12
  v_fmac_f32_e32 v15, v13, v13
  s_add_u32 s34, s34, 8
  s_branch .Lhc3rq_p1_glp

.Lhc3rq_red:
  ds_swizzle_b32 v1, v15 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v15, v15, v1
  ds_swizzle_b32 v1, v15 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v15, v15, v1
  ds_swizzle_b32 v1, v15 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v15, v15, v1
  ds_swizzle_b32 v1, v15 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v15, v15, v1
  ds_swizzle_b32 v1, v15 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v15, v15, v1

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhc3rq_lds_sk
  v_lshlrev_b32_e32 v1, 2, v17
  ds_store_b32      v1, v15
.Lhc3rq_lds_sk:
  s_mov_b32 exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v1, 0
  ds_load_b128  v[2:5], v1 offset:0
  ds_load_b128  v[6:9], v1 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v2, v2, v3
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v2, v2, v4
  v_add_f32_e32 v6, v6, v8
  v_add_f32_e32 v2, v2, v6
  v_cvt_f32_u32_e32 v3, s14
  v_rcp_f32_e32     v3, v3
  v_mul_f32_e32     v2, v2, v3
  v_add_f32_e32     v2, s16, v2
  v_rsq_f32_e32     v2, v2
  v_readfirstlane_b32 s31, v2             ; inv_rms
  s_waitcnt_depctr  depctr_va_sdst(0)

  ; Pass 2 fast path (D <= 4096): ZERO streams DRAM reads — use cached v[24:39]!
  s_cmp_le_u32 s33, 32
  s_cbranch_scc0 .Lhc3rq_p2_gen
)ASM";
    for (int k = 0; k < 4; ++k) {
        const int base = 24 + k * 4;
        char b[1024];
        std::snprintf(b, sizeof(b),
            "  s_add_u32    s34, s32, %d\n"
            "  s_cmp_lt_u32 s34, s33\n"
            "  s_cbranch_scc0 .Lhc3rq_done\n"
            "  s_lshl_b32   s36, s34, 9\n"
            "  v_add_nc_u32_e32 v23, s36, v19\n"
            "  global_load_b128 v[13:16], v23, s[8:9] offset:0\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_mul_f32_e32 v1, s31, v%d\n"
            "  v_mul_f32_e32 v2, s31, v%d\n"
            "  v_mul_f32_e32 v3, s31, v%d\n"
            "  v_mul_f32_e32 v4, s31, v%d\n"
            "  v_mul_f32_e32 v1, v1, v13\n"
            "  v_mul_f32_e32 v2, v2, v14\n"
            "  v_mul_f32_e32 v3, v3, v15\n"
            "  v_mul_f32_e32 v4, v4, v16\n"
            "  global_store_b128 v23, v[1:4], s[10:11]\n"
            "  s_mul_i32    s20, s34, 144\n"
            "  s_mul_hi_u32 s21, s34, 144\n"
            "  s_add_u32    s26, s12, s20\n"
            "  s_addc_u32   s27, s13, s21\n",
            k * 8, base+0, base+1, base+2, base+3);
        s += b;
        emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 20, 0, 26, 20, is_pq4_2);
    }
    s += R"ASM(  s_branch .Lhc3rq_done

  ; Pass 2 general path (D > 4096): 8 waves process 8 blocks of 128 elems/iter
.Lhc3rq_p2_gen:
  s_mov_b32 s34, s32                      ; blk = wave
.Lhc3rq_p2:
  s_cmp_lt_u32 s34, s33
  s_cbranch_scc0 .Lhc3rq_done
  s_mul_i32    s35, s34, 1536             ; blk * 128 * 12 B
  s_lshl_b32   s36, s34, 9                ; blk * 128 * 4 B
  v_add_nc_u32_e32 v22, s35, v21
  v_add_nc_u32_e32 v23, s36, v19
  global_load_b128 v[1:4],   v22, s[4:5] offset:0
  global_load_b128 v[5:8],   v22, s[4:5] offset:16
  global_load_b128 v[9:12],  v22, s[4:5] offset:32
  global_load_b128 v[13:16], v23, s[8:9] offset:0
  s_waitcnt vmcnt(0)

  v_mul_f32_e32  v17, s28, v1
  v_fmac_f32_e32 v17, s29, v2
  v_fmac_f32_e32 v17, s30, v3
  v_mul_f32_e32  v2,  s28, v4
  v_fmac_f32_e32 v2,  s29, v5
  v_fmac_f32_e32 v2,  s30, v6
  v_mul_f32_e32  v3,  s28, v7
  v_fmac_f32_e32 v3,  s29, v8
  v_fmac_f32_e32 v3,  s30, v9
  v_mul_f32_e32  v4,  s28, v10
  v_fmac_f32_e32 v4,  s29, v11
  v_fmac_f32_e32 v4,  s30, v12
  v_mul_f32_e32  v1,  s31, v17
  v_mul_f32_e32  v2,  s31, v2
  v_mul_f32_e32  v3,  s31, v3
  v_mul_f32_e32  v4,  s31, v4
  v_mul_f32_e32  v1,  v1,  v13
  v_mul_f32_e32  v2,  v2,  v14
  v_mul_f32_e32  v3,  v3,  v15
  v_mul_f32_e32  v4,  v4,  v16
  global_store_b128 v23, v[1:4], s[10:11]

  ; q8_blk_va -> s[26:27] = q8_va + blk * 144 (s[20:24] are clobbered by emit_fwht128_q8_pq_contig)
  s_mul_i32    s20, s34, 144
  s_mul_hi_u32 s21, s34, 144
  s_add_u32    s26, s12, s20
  s_addc_u32   s27, s13, s21
)ASM";
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 20, 0, 26, 20, is_pq4_2);
    s += R"ASM(  s_add_u32 s34, s34, 8
  s_branch .Lhc3rq_p2

.Lhc3rq_done:
  s_endpgm
.end_kernel
)ASM";
}

// 18c. situ_q8_16_f32: fused Inkling-2 SITU + inline Q8_16 (24 B / 16 floats) emission
//      ka_situ_q8_pq128_t (wg=128, gx=div_ceil(n_blocks,4), gy=n_rows), zero LDS
inline void append_situ_q8_16_f32(std::string & s) {
    s += R"ASM(
.kernel situ_q8_16_f32
  .workgroup_id x y
  .vgprs 20
  .sgprs 32
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; gate_va(4:5), up_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), q8_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_blocks(12), nb_gate(13), nb_up(14), nb_dst(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; inv_beta(16), beta(17), inv_lb(18), lb(19)
  v_lshrrev_b32_e32 v14, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s20, v14            ; wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s21, s2, 2
  s_add_u32    s21, s21, s20              ; blk = wg_x*4 + wave
  s_cmp_ge_u32 s21, s12
  s_cbranch_scc1 .Lsitu16_exit

  ; gate_va += row*nb_gate + blk*512
  s_mul_i32    s22, s3, s13
  s_mul_hi_u32 s23, s3, s13
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23
  s_lshl_b32   s22, s21, 9
  s_lshr_b32   s23, s21, 23
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23

  ; up_va += row*nb_up + blk*512
  s_mul_i32    s24, s3, s14
  s_mul_hi_u32 s25, s3, s14
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25
  s_add_u32    s6,  s6, s22
  s_addc_u32   s7,  s7, s23

  ; dst_va += row*nb_dst + blk*512
  s_mul_i32    s24, s3, s15
  s_mul_hi_u32 s25, s3, s15
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, s23

  ; q8_va (if != 0) += row*(n_blocks*192) + blk*192 (8 Q8_16 blocks per 128 floats)
  s_or_b32     s27, s10, s11
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lsitu16_noq8off
  s_mul_i32    s24, s12, 192
  s_mul_i32    s22, s3,  s24
  s_mul_hi_u32 s23, s3,  s24
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23
  s_mul_i32    s22, s21, 192
  s_mul_hi_u32 s23, s21, 192
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23
.Lsitu16_noq8off:

  v_lshlrev_b32_e32 v13, 4, v0            ; lane * 16
  global_load_b128 v[1:4], v13, s[4:5]    ; gate[0..3]
  global_load_b128 v[5:8], v13, s[6:7]    ; up[0..3]
  s_mov_b32 s22, 0x80000000               ; sign mask
  s_mov_b32 s23, 0x7fffffff               ; abs mask
  s_mov_b32 s24, 0xc038aa3b               ; -2 * log2(e)
  s_mov_b32 s25, 0xbfb8aa3b               ; -log2(e)
  s_waitcnt vmcnt(0)
)ASM";
    for (int k = 1; k <= 4; ++k) {
        char gb[512];
        std::snprintf(gb, sizeof(gb),
            "  v_mul_f32_e32 v9,  s16, v%d\n"
            "  v_and_b32_e32 v10, s22, v9\n"
            "  v_and_b32_e32 v9,  s23, v9\n"
            "  v_mul_f32_e32 v9,  s24, v9\n"
            "  v_exp_f32_e32 v9,  v9\n"
            "  v_sub_f32_e32 v11, 1.0, v9\n"
            "  v_add_f32_e32 v9,  1.0, v9\n"
            "  v_rcp_f32_e32 v9,  v9\n"
            "  v_mul_f32_e32 v9,  v11, v9\n"
            "  v_or_b32_e32  v9,  v10, v9\n"
            "  v_mul_f32_e32 v9,  s17, v9\n"
            "  v_mul_f32_e32 v10, s25, v%d\n"
            "  v_exp_f32_e32 v10, v10\n"
            "  v_add_f32_e32 v10, 1.0, v10\n"
            "  v_rcp_f32_e32 v10, v10\n"
            "  v_mul_f32_e32 v%d, v9,  v10\n",
            k, k, k);
        s += gb;
    }
    s += R"ASM(
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .Lsitu16_nolb
)ASM";
    for (int k = 5; k <= 8; ++k) {
        char ub[384];
        std::snprintf(ub, sizeof(ub),
            "  v_mul_f32_e32 v9,  s18, v%d\n"
            "  v_and_b32_e32 v10, s22, v9\n"
            "  v_and_b32_e32 v9,  s23, v9\n"
            "  v_mul_f32_e32 v9,  s24, v9\n"
            "  v_exp_f32_e32 v9,  v9\n"
            "  v_sub_f32_e32 v11, 1.0, v9\n"
            "  v_add_f32_e32 v9,  1.0, v9\n"
            "  v_rcp_f32_e32 v9,  v9\n"
            "  v_mul_f32_e32 v9,  v11, v9\n"
            "  v_or_b32_e32  v9,  v10, v9\n"
            "  v_mul_f32_e32 v%d, s19, v9\n",
            k, k);
        s += ub;
    }
    s += R"ASM(
.Lsitu16_nolb:
  v_mul_f32_e32 v1, v1, v5
  v_mul_f32_e32 v2, v2, v6
  v_mul_f32_e32 v3, v3, v7
  v_mul_f32_e32 v4, v4, v8
  global_store_b128 v13, v[1:4], s[8:9]
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lsitu16_exit

  ; Inline Q8_16 quantize: 4 consecutive lanes = 16 floats = 1 Q8_16 block (24 B)
  v_and_b32_e32 v5,  s23, v1
  v_and_b32_e32 v7,  s23, v2
  v_max_f32_e32 v5,  v5,  v7
  v_and_b32_e32 v7,  s23, v3
  v_max_f32_e32 v5,  v5,  v7
  v_and_b32_e32 v7,  s23, v4
  v_max_f32_e32 v5,  v5,  v7

  v_add_f32_e32 v6,  v1,  v2
  v_add_f32_e32 v7,  v3,  v4
  v_add_f32_e32 v6,  v6,  v7

  ds_swizzle_b32 v7, v5 offset:0x081f
  ds_swizzle_b32 v8, v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v5, v5, v7
  v_add_f32_e32  v6, v6, v8

  ds_swizzle_b32 v7, v5 offset:0x041f
  ds_swizzle_b32 v8, v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v5, v5, v7               ; 16-elem amax
  v_add_f32_e32  v6, v6, v8               ; 16-elem sum

  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo    ; inv = amax > 0 ? 127/amax : 0
  v_mul_f32_e32     v14, 0x3c010204, v5   ; d = amax / 127
  v_mul_f32_e32     v15, 0x3e800000, v6   ; s_div4 = sum * 0.25

  v_mul_f32_e32     v8,  v1, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8

  v_mul_f32_e32     v9,  v2, v7
  v_rndne_f32_e32   v9,  v9
  v_cvt_i32_f32_e32 v9,  v9
  v_and_b32_e32     v9,  0xff, v9
  v_lshl_or_b32     v8,  v9, 8, v8

  v_mul_f32_e32     v9,  v3, v7
  v_rndne_f32_e32   v9,  v9
  v_cvt_i32_f32_e32 v9,  v9
  v_and_b32_e32     v9,  0xff, v9
  v_lshl_or_b32     v8,  v9, 16, v8

  v_mul_f32_e32     v9,  v4, v7
  v_rndne_f32_e32   v9,  v9
  v_cvt_i32_f32_e32 v9,  v9
  v_and_b32_e32     v9,  0xff, v9
  v_lshl_or_b32     v8,  v9, 24, v8

  v_lshrrev_b32_e32 v9,  2,  v0           ; blk16 in 128 (0..7)
  v_mul_lo_u32      v9,  v9, 24           ; blk16 * 24
  v_and_b32_e32     v10, 3,  v0           ; sub4 (0..3)
  v_lshlrev_b32_e32 v11, 2,  v10          ; sub4 * 4
  v_add_nc_u32_e32  v11, v9, v11
  global_store_b32  v11, v8, s[10:11]

  v_cmp_eq_u32_e32  vcc_lo, 0, v10
  s_and_saveexec_b32 s26, vcc_lo
  global_store_b64  v9,  v[14:15], s[10:11] offset:16
  s_mov_b32 exec_lo, s26

.Lsitu16_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 19. get_rows_pq4_1_f32: dequantize PQ4_1 rows -> F32 via in-wave FWHT-128 (uses ka_get_rows_t, 56 B)
//     grid = { ne0 / 128, ne1, ne2 }, wg = { 32, 1, 1 }
inline void append_get_rows_pq4_1_f32(std::string & s) {
    s += R"ASM(
.kernel get_rows_pq4_1_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 32
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 32
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0_va, s[10:11]=src1_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=dst_va, s14=ne0, s15=nb01
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=nb10, s17=nb1, s18=src_type, s19=nb02
  s_load_b64  s[20:21], s[0:1], 0x30      ; s20=nb11, s21=nb2
  s_waitcnt lgkmcnt(0)

  ; row = *(int32_t*)(src1_va + wg_y*nb10 + wg_z*nb11)
  s_mul_i32    s24, s3, s16
  s_mul_i32    s25, s4, s20
  s_add_u32    s24, s24, s25
  s_load_b32   s26, s[10:11], s24
  s_waitcnt lgkmcnt(0)

  ; src_blk = src0_va + wg_z*nb02 + row*nb01 + wg_x*66
  s_mul_i32    s24, s4, s19
  s_mul_hi_u32 s25, s4, s19
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s26, s15
  s_mul_hi_u32 s25, s26, s15
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s2,  66
  s_mul_hi_u32 s25, s2,  66
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  ; dst_blk = dst_va + wg_z*nb2 + wg_y*nb1 + wg_x*512
  s_mul_i32    s24, s4,  s21
  s_mul_hi_u32 s25, s4,  s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3,  s17
  s_mul_hi_u32 s25, s3,  s17
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2,  9
  s_lshr_b32   s25, s2,  23
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  ; Load dr (fp16 @ 0), qs[lane] (@ 2+lane), qs[lane+32] (@ 34+lane)
  v_mov_b32_e32 v15, 0
  global_load_u16 v12, v15, s[8:9]
  global_load_u8  v13, v0,  s[8:9] offset:2
  global_load_u8  v14, v0,  s[8:9] offset:34
  s_waitcnt vmcnt(0)

  ; Unpack 4 signed (nibble - 8) floats into v4..v7 (lanes 0..31 -> [0..31], [32..63], [64..95], [96..127])
  v_and_b32_e32     v4, 15, v13
  v_and_b32_e32     v5, 15, v14
  v_lshrrev_b32_e32 v6, 4,  v13
  v_lshrrev_b32_e32 v7, 4,  v14
  v_cvt_f32_u32_e32 v4, v4
  v_cvt_f32_u32_e32 v5, v5
  v_cvt_f32_u32_e32 v6, v6
  v_cvt_f32_u32_e32 v7, v7
  v_add_f32_e32     v4, -8.0, v4
  v_add_f32_e32     v5, -8.0, v5
  v_add_f32_e32     v6, -8.0, v6
  v_add_f32_e32     v7, -8.0, v7
)ASM";
    emit_fwht128_wave32(s, 4, 5, 6, 7, 8, 9, 10, 11, 15, 0);
    s += R"ASM(  v_cvt_f32_f16_e32 v12, v12
  v_mul_f32_e32     v4,  v4, v12
  v_mul_f32_e32     v5,  v5, v12
  v_mul_f32_e32     v6,  v6, v12
  v_mul_f32_e32     v7,  v7, v12
  v_lshlrev_b32_e32 v15, 2,  v0
  global_store_b32  v15, v4, s[12:13]
  global_store_b32  v15, v5, s[12:13] offset:128
  global_store_b32  v15, v6, s[12:13] offset:256
  global_store_b32  v15, v7, s[12:13] offset:384
  s_endpgm
.end_kernel
)ASM";
}

// 17b. mul_mat_qkv4_wmma_64x32_pq4_1_iu8: ka_mul_mat_qkv4_m8_t (wg=128, gx=g0+g1+g2+g3, gy=div_ceil(M,32), gz=ks)
//      Fused 2/3/4-output dense PQ4_1 x Q8_PQ128 GFX1151 INT8 WMMA (118.8 TOPS, 14.3 KB LDS)!
//      Optional Split-K: pack k_per_split in K_blk[31:16] and launch gz=ks (zero dst first; atomic_add epilogue).
inline void append_mul_mat_qkv4_wmma_64x32_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_wmma_64x32_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 92
  .sgprs 80
  .lds 14336
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_mov_b32     s67, s4                   ; save wg_z (k_split) before s[4:7] load
  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[4:7],   s[0:1], 0x00      ; wq(4:5), wk(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wvc(8:9), wvd(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; x(12:13), dstq(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; dstk(16:17), dstvc(18:19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; dstvd(20:21), K_blk|(k_per_split<<16)(22), nq(23)
  s_load_b128 s[52:55], s[0:1], 0x50      ; nk(52), nvc(53), nvd(54), nb01(55)
  s_load_b128 s[56:59], s[0:1], 0x60      ; nb11(56), M(57), dstq_nb1(58), dstk_nb1(59)
  s_load_b64  s[60:61], s[0:1], 0x70      ; dstvc_nb1(60), dstvd_nb1(61)
  s_waitcnt lgkmcnt(0)

  s_add_u32  s64, s23, 63
  s_lshr_b32 s64, s64, 6                  ; g0 = ceil(nq/64)
  s_add_u32  s65, s52, 63
  s_lshr_b32 s65, s65, 6
  s_add_u32  s65, s64, s65                ; g0 + g1
  s_add_u32  s66, s53, 63
  s_lshr_b32 s66, s66, 6
  s_add_u32  s66, s65, s66                ; g0 + g1 + g2

  s_cmp_lt_u32 s2, s64
  s_cbranch_scc1 .Lpqkv_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lpqkv_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lpqkv_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s27,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lpqkv_go
.Lpqkv_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s27,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lpqkv_go
.Lpqkv_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s27,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lpqkv_go
.Lpqkv_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s27,      s60
  s_sub_u32  s28,      s2, s65

.Lpqkv_go:
  s_mov_b64    s[10:11], s[12:13]         ; x_va (q8_pq128)
  s_lshr_b32   s68, s22, 16               ; k_per_split (0 = no Split-K)
  s_and_b32    s49, s22, 0xffff           ; K_blk
  s_mov_b32    s20, s55                   ; nb01
  s_mov_b32    s23, s56                   ; nb11
  s_mov_b32    s19, s57                   ; M
  s_lshl_b32   s28, s28, 6                ; n_base = local_wg_x * 64
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqkv_exit

  s_lshl_b32   s46, s3, 5                 ; tok_base = wg_y * 32
  s_cmp_ge_u32 s46, s19
  s_cbranch_scc1 .Lpqkv_exit
  s_sub_u32    s47, s19, s46
  s_min_u32    s47, s47, 32               ; count = min(32, M - tok_base)

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 128 threads = 64 rows x 2 lanes/row (lr=tid>>1, lh=tid&1)
  v_lshrrev_b32_e32 v32, 1, v56
  v_and_b32_e32     v33, 1, v56
  v_add_nc_u32_e32  v34, s28, v32         ; n_global = n_base + lr
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo           ; w_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo           ; lh == 0
  s_and_b32         s61, s60, s64         ; w_dr_valid = w_valid && lh==0

  ; w_row_ptr = src0 + n_global * nb01 -> v[57:58]
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v57, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s9, v36, vcc_lo

  v_mul_lo_u32      v61, v32, 144
  v_lshlrev_b32_e32 v67, 5, v33
  v_add_nc_u32_e32  v61, v61, v67
  v_add_nc_u32_e32  v67, 2,   v67
  v_lshlrev_b32_e32 v69, 2,   v32

  ; X loader: 128 threads = 32 tokens x 4 lanes/token (xr=tid>>2, xl=tid&3)
  v_lshrrev_b32_e32 v32, 2, v56
  v_and_b32_e32     v33, 3, v56
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo           ; x_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo           ; xl == 0
  s_and_b32         s63, s62, s65         ; x_d_valid = x_valid && xl==0

  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v68, 5, v33
  v_add_nc_u32_e32  v62, v62, v68
  v_add_nc_u32_e32  v62, 9216, v62
  v_lshlrev_b32_e32 v70, 2, v32

  ; x_row_ptr = x_va + (tok_base + xr) * nb11 -> v[59:60]
  v_add_nc_u32_e32  v36, s46, v32
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v59, vcc_lo, s10, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, s11, v39, vcc_lo

  ; Wave WMMA read offsets
  v_and_b32_e32     v32, 15, v56
  v_lshrrev_b32_e32 v33, 5,  v56
  v_lshlrev_b32_e32 v33, 4,  v33
  v_add_nc_u32_e32  v33, v33, v32
  v_mul_lo_u32      v63, v33, 144
  v_lshlrev_b32_e32 v65, 2,   v33
  v_mul_lo_u32      v64, v32, 144
  v_add_nc_u32_e32  v64, 9216, v64
  v_bfe_u32         v66, v56, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v34, 3, v66\n"
             "  v_add_nc_u32_e32  v63, v63, v34\n"
             "  v_add_nc_u32_e32  v64, v64, v34\n"
             "  v_lshlrev_b32_e32 v66, 5, v66\n";
    } else {
        s += "  v_lshlrev_b32_e32 v66, 2, v66\n";
    }
    s += R"ASM(
  s_mov_b32    s48, 0
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lpqkv_kentry
  s_mul_i32    s48, s67, s68              ; blk_start = wg_z * k_per_split
  s_cmp_ge_u32 s48, s49
  s_cbranch_scc1 .Lpqkv_exit
  s_add_u32    s50, s48, s68
  s_min_u32    s49, s49, s50              ; blk_end = min(K_blk, blk_start + k_per_split)
)ASM";
    emit_pq4_iu8_64x32_kloop_prefetched(s, ".Lpqkv", ".Lpqkv_store", is_gfx12);
    s += R"ASM(.Lpqkv_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s28, v40         ; n_out
  v_bfe_u32         v41, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqkv_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lpqkv_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = is_gfx12 ? (h * 16 + r) : (h * 16 + r * 2);
            char sbuf[1024];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lpqkv_st_sk_%d\n"
                "  v_add_nc_u32_e32 v45, s46, v43\n"
                "  v_mul_lo_u32     v47, v45, s27\n"
                "  v_mul_hi_u32     v48, v45, s27\n"
                "  v_add_co_u32     v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_add_co_u32     v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  s_cmp_eq_u32 s68, 0\n"
                "  s_cbranch_scc1 .Lpqkv_st_wr_%d\n"
                "  global_atomic_add_f32 v[49:50], v%d, off\n"
                "  s_branch .Lpqkv_st_sk_%d\n"
                ".Lpqkv_st_wr_%d:\n"
                "  global_store_b32 v[49:50], v%d, off\n"
                ".Lpqkv_st_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(.Lpqkv_exit:
  s_endpgm
.end_kernel
)ASM";
}

// Shared zero-stall register-prefetched 128x64 INT8 WMMA K-loop (v[88:90] + v[112:127], .vgprs 128 = 2 WGs/CU).
// Overlaps next 128-elem K-block W+X+scale global_loads behind current block's 32x INT8 WMMAs + FP32 scale accum.
// Contract:
//   v[0:31]  FP32 accumulators (zeroed by caller)
//   v80      tid (0..255)
//   v[81:82] w_row_ptr, v[83:84] x_row_ptr
//   v85      lds_w_wr, v86 lds_x_wr, v87 w_q_off, v95 x_q_off
//   v91      w0_rd, v92 x0_rd, v93 dr0_rd, v94 dx0_rd
//   s46      blk_end, s48 blk_start, s56 0x0f0f0f0f, s57 4.0f, s59 m_wave_cnt
//   s60..s65 w_valid, w_dr_valid, x_valid, x_d_valid, lh==0, xl==0
//   s50..s52 scratch
inline void emit_pq4_iu8_128x64_kloop_prefetched(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false, bool slc_w = false) {
    if (!is_gfx12) {
        const char * wslc = slc_w ? " slc" : "";
        auto emit_loads = [&](const char * tag) {
            char lb[1536];
            std::snprintf(lb, sizeof(lb),
                "  s_mul_i32         s51, s48, 66\n"
                "  v_add_co_u32      v64, vcc_lo, s51, v81\n"
                "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
                "  v_add_co_u32      v66, vcc_lo, v64, v87\n"
                "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
                "  s_and_saveexec_b32 s50, s61\n"
                "  s_cbranch_execz %s_%s_dr\n"
                "  global_load_u16   v90, v[64:65], off%s\n"
                "%s_%s_dr:\n"
                "  s_mov_b32 exec_lo, s50\n"
                "  s_and_saveexec_b32 s50, s60\n"
                "  s_cbranch_execz %s_%s_wld\n"
                "  global_load_b128  v[112:115], v[66:67], off offset:0%s\n"
                "  global_load_b128  v[116:119], v[66:67], off offset:16%s\n"
                "%s_%s_wld:\n"
                "  s_mov_b32 exec_lo, s50\n"
                "  s_mul_i32         s52, s48, 144\n"
                "  v_add_co_u32      v64, vcc_lo, s52, v83\n"
                "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
                "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
                "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
                "  s_and_saveexec_b32 s50, s63\n"
                "  s_cbranch_execz %s_%s_xd\n"
                "  global_load_b64   v[88:89], v[64:65], off offset:128\n"
                "%s_%s_xd:\n"
                "  s_mov_b32 exec_lo, s50\n"
                "  s_and_saveexec_b32 s50, s62\n"
                "  s_cbranch_execz %s_%s_xld\n"
                "  global_load_b128  v[120:123], v[66:67], off offset:0\n"
                "  global_load_b128  v[124:127], v[66:67], off offset:16\n"
                "%s_%s_xld:\n"
                "  s_mov_b32 exec_lo, s50\n",
                pfx, tag, wslc, pfx, tag,
                pfx, tag, wslc, wslc, pfx, tag,
                pfx, tag, pfx, tag,
                pfx, tag, pfx, tag);
            s += lb;
        };

        char ent[96];
        std::snprintf(ent, sizeof(ent), "%s_kentry:\n", pfx);
        s += ent;
        // Zero prefetch regs once so OOB lanes stay 0 across all K-blocks without per-iter clears
        s += "  v_mov_b32_e32 v88, 0\n"
             "  v_mov_b32_e32 v89, 0\n"
             "  v_mov_b32_e32 v90, 0\n";
        for (int v = 112; v <= 127; ++v) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
            s += zb;
        }
        char hdr[160];
        std::snprintf(hdr, sizeof(hdr),
            "  s_cmp_lt_u32 s48, s46\n"
            "  s_cbranch_scc0 %s\n",
            done_label);
        s += hdr;
        emit_loads("pre");

        char kl[128];
        std::snprintf(kl, sizeof(kl), "%s_kloop:\n  s_waitcnt vmcnt(0)\n", pfx);
        s += kl;

        // Store sh_X + de-interleaved even/odd {dx[28160..28415], n8[28416..28671]} for b128 scale loads + sh_dr + unpack sh_W
        s += "  ds_store_b128     v86, v[120:123] offset:0\n"
             "  ds_store_b128     v86, v[124:127] offset:16\n"
             "  s_and_saveexec_b32 s50, s65\n"
             "  v_mul_f32_e32     v35, s57, v89\n"
             "  v_and_b32_e32     v33, 0xc0, v80\n"
             "  v_and_b32_e32     v36, 4,    v80\n"
             "  v_lshlrev_b32_e32 v36, 3,    v36\n"
             "  v_and_b32_e32     v37, 0x38, v80\n"
             "  v_lshrrev_b32_e32 v37, 1,    v37\n"
             "  v_or_b32_e32      v33, v33,  v36\n"
             "  v_or_b32_e32      v33, v33,  v37\n"
             "  ds_store_b32      v33, v88 offset:28160\n"
             "  ds_store_b32      v33, v35 offset:28416\n"
             "  s_mov_b32 exec_lo, s50\n"
             "  s_and_saveexec_b32 s50, s64\n"
             "  v_cvt_f32_f16_e32 v32, v90\n"
             "  v_lshlrev_b32_e32 v33, 1, v80\n"
             "  ds_store_b32      v33, v32 offset:27648\n"
             "  s_mov_b32 exec_lo, s50\n"
             "  v_and_b32_e32     v32, s56, v112\n"
             "  v_and_b32_e32     v33, s56, v113\n"
             "  v_and_b32_e32     v34, s56, v114\n"
             "  v_and_b32_e32     v35, s56, v115\n"
             "  ds_store_b128     v85, v[32:35] offset:0\n"
             "  v_and_b32_e32     v36, s56, v116\n"
             "  v_and_b32_e32     v37, s56, v117\n"
             "  v_and_b32_e32     v38, s56, v118\n"
             "  v_and_b32_e32     v39, s56, v119\n"
             "  ds_store_b128     v85, v[36:39] offset:16\n"
             "  v_lshrrev_b32_e32 v32, 4, v112\n"
             "  v_lshrrev_b32_e32 v33, 4, v113\n"
             "  v_lshrrev_b32_e32 v34, 4, v114\n"
             "  v_lshrrev_b32_e32 v35, 4, v115\n"
             "  v_and_b32_e32     v32, s56, v32\n"
             "  v_and_b32_e32     v33, s56, v33\n"
             "  v_and_b32_e32     v34, s56, v34\n"
             "  v_and_b32_e32     v35, s56, v35\n"
             "  ds_store_b128     v85, v[32:35] offset:64\n"
             "  v_lshrrev_b32_e32 v36, 4, v116\n"
             "  v_lshrrev_b32_e32 v37, 4, v117\n"
             "  v_lshrrev_b32_e32 v38, 4, v118\n"
             "  v_lshrrev_b32_e32 v39, 4, v119\n"
             "  v_and_b32_e32     v36, s56, v36\n"
             "  v_and_b32_e32     v37, s56, v37\n"
             "  v_and_b32_e32     v38, s56, v38\n"
             "  v_and_b32_e32     v39, s56, v39\n"
             "  ds_store_b128     v85, v[36:39] offset:80\n";
        // Issue next K-block prefetch BEFORE s_cmp_eq_u32 s59, 0 so ALL 8 waves still prefetch W rows 0..127!
        char pf_hdr[256];
        std::snprintf(pf_hdr, sizeof(pf_hdr),
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  s_add_u32 s48, s48, 1\n"
            "  s_cmp_lt_u32 s48, s46\n"
            "  s_cbranch_scc0 %s_skip_pf\n",
            pfx);
        s += pf_hdr;
        emit_loads("pf");
        char pf_end[320];
        std::snprintf(pf_end, sizeof(pf_end),
            "%s_skip_pf:\n"
            "  s_cmp_eq_u32 s59, 0\n"
            "  s_cbranch_scc1 %s_knext\n"
            "  s_cmp_gt_u32 s59, 16\n"
            "  s_cbranch_scc0 %s_m16\n"
            "  ds_load_b128 v[64:67], v91 offset:0\n"
            "  ds_load_b128 v[68:71], v91 offset:2304\n"
            "  ds_load_b128 v[72:75], v92 offset:0\n"
            "  ds_load_b128 v[76:79], v92 offset:2304\n",
            pfx, pfx, pfx);
        s += pf_end;
        // Hide 32x INT32 accumulator kFloatBias (0x4B400000 = 1.5*2^23) init behind prefetch + first 4 LDS loads via VOPD!
        s += "  s_mov_b32 s51, 0x4b400000\n";
        for (int i = 32; i < 64; i += 2) {
            char zb[64];
            std::snprintf(zb, sizeof(zb), "  v_dual_mov_b32 v%d, s51 :: v_dual_mov_b32 v%d, s51\n", i, i + 1);
            s += zb;
        }

        // 2-wide interleaved F32 rescaling: bit-exact kFloatBias VOPD v_dual_add_f32 (-1.5*2^23) + v_dual_fmac_f32!
        auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base, int n8_base) {
            for (int p = 0; p < 2; ++p) {
                const int r0 = p * 2;
                const int r1 = p * 2 + 1;
                const int d0 = (acc0_base - 32) + r0;
                const int d1 = (acc1_base - 32) + r0;
                char sc[768];
                std::snprintf(sc, sizeof(sc),
                    "  v_dual_add_f32  v66,  s51, v%d :: v_dual_add_f32  v109, s51, v%d\n"
                    "  v_dual_add_f32  v108, s51, v%d :: v_dual_add_f32  v67,  s51, v%d\n"
                    "  v_fma_f32       v66,  v66,  v%d, v%d\n"
                    "  v_fma_f32       v108, v108, v%d, v%d\n"
                    "  v_fma_f32       v109, v109, v%d, v%d\n"
                    "  v_fma_f32       v67,  v67,  v%d, v%d\n"
                    "  v_dual_fmac_f32 v%d,  v64, v66  :: v_dual_fmac_f32 v%d,  v65, v67\n"
                    "  v_dual_fmac_f32 v%d,  v65, v108 :: v_dual_fmac_f32 v%d,  v64, v109\n",
                    acc0_base + r0, acc0_base + r1,
                    acc1_base + r0, acc1_base + r1,
                    dx_base + r0, n8_base + r0, dx_base + r0, n8_base + r0,
                    dx_base + r1, n8_base + r1, dx_base + r1, n8_base + r1,
                    d0, d1 + 1,
                    d1, d0 + 1);
                s += sc;
            }
        };

        // Fast path (s59 > 16): branchless 32x INT8 WMMA + b128 vectorized overlapped scale pipeline!
        for (int kk = 0; kk < 8; ++kk) {
            const int cw0 = (kk & 1) ? 96  : 64;
            const int cw1 = (kk & 1) ? 100 : 68;
            const int cx0 = (kk & 1) ? 104 : 72;
            const int cx1 = (kk & 1) ? 108 : 76;
            const int nw0 = (kk & 1) ? 64  : 96;
            const int nw1 = (kk & 1) ? 68  : 100;
            const int nx0 = (kk & 1) ? 72  : 104;
            const int nx1 = (kk & 1) ? 76  : 108;
            char wbuf[1024];
            if (kk < 7) {
                const int noff = (kk + 1) * 16;
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v92 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v92 offset:%d\n"
                    "  s_waitcnt lgkmcnt(4)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                    nw0, nw0 + 3, noff,
                    nw1, nw1 + 3, 2304 + noff,
                    nx0, nx0 + 3, noff,
                    nx1, nx1 + 3, 2304 + noff,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3,
                    cx1, cx1 + 3, cw0, cw0 + 3,
                    cx1, cx1 + 3, cw1, cw1 + 3);
                s += wbuf;
            } else {
                // Overlap dr0, dr1, mh=0 dx[0..7] & n8[0..3] (5 b32/b128 loads) behind final 4 WMMAs!
                s += "  ds_load_b32  v64,      v93 offset:27648\n"
                     "  ds_load_b32  v65,      v93 offset:27712\n"
                     "  ds_load_b128 v[68:71], v94 offset:28160\n"
                     "  ds_load_b128 v[72:75], v94 offset:28176\n"
                     "  ds_load_b128 v[76:79], v94 offset:28416\n";
                std::snprintf(wbuf, sizeof(wbuf),
                    "  s_waitcnt lgkmcnt(5)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3,
                    cx1, cx1 + 3, cw0, cw0 + 3,
                    cx1, cx1 + 3, cw1, cw1 + 3);
                s += wbuf;
            }
        }
        s += "  s_mov_b32 s51, 0xcb400000\n"
             "  ds_load_b128 v[96:99],   v94 offset:28432\n"
             "  ds_load_b128 v[100:103], v94 offset:28224\n"
             "  ds_load_b128 v[104:107], v94 offset:28240\n"
             "  s_waitcnt lgkmcnt(3)\n";
        emit_scale_4(32, 48, 68, 76);
        s += "  ds_load_b128 v[68:71],   v94 offset:28480\n"
             "  ds_load_b128 v[76:79],   v94 offset:28496\n"
             "  s_waitcnt lgkmcnt(4)\n";
        emit_scale_4(36, 52, 72, 96);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(40, 56, 100, 68);
        emit_scale_4(44, 60, 104, 76);
        char m16_hdr[256];
        std::snprintf(m16_hdr, sizeof(m16_hdr),
            "  s_branch %s_knext\n"
            "%s_m16:\n"
            "  ds_load_b128 v[64:67], v91 offset:0\n"
            "  ds_load_b128 v[68:71], v91 offset:2304\n"
            "  ds_load_b128 v[72:75], v92 offset:0\n",
            pfx, pfx);
        s += m16_hdr;
        // Hide 16x INT32 accumulator kFloatBias init behind first 3 LDS loads via VOPD!
        s += "  s_mov_b32 s51, 0x4b400000\n";
        for (int i = 32; i < 40; i += 2) {
            char zb[64];
            std::snprintf(zb, sizeof(zb), "  v_dual_mov_b32 v%d, s51 :: v_dual_mov_b32 v%d, s51\n", i, i + 1);
            s += zb;
        }
        for (int i = 48; i < 56; i += 2) {
            char zb[64];
            std::snprintf(zb, sizeof(zb), "  v_dual_mov_b32 v%d, s51 :: v_dual_mov_b32 v%d, s51\n", i, i + 1);
            s += zb;
        }

        // Small-M path (1 <= s59 <= 16): skips x1 LDS loads (-25% LDS traffic!) + branchless 16x INT8 WMMA!
        for (int kk = 0; kk < 8; ++kk) {
            const int cw0 = (kk & 1) ? 96  : 64;
            const int cw1 = (kk & 1) ? 100 : 68;
            const int cx0 = (kk & 1) ? 104 : 72;
            const int nw0 = (kk & 1) ? 64  : 96;
            const int nw1 = (kk & 1) ? 68  : 100;
            const int nx0 = (kk & 1) ? 72  : 104;
            char wbuf[768];
            if (kk < 7) {
                const int noff = (kk + 1) * 16;
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v92 offset:%d\n"
                    "  s_waitcnt lgkmcnt(3)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                    nw0, nw0 + 3, noff,
                    nw1, nw1 + 3, 2304 + noff,
                    nx0, nx0 + 3, noff,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3);
                s += wbuf;
            } else {
                s += "  ds_load_b32  v64,      v93 offset:27648\n"
                     "  ds_load_b32  v65,      v93 offset:27712\n"
                     "  ds_load_b128 v[68:71], v94 offset:28160\n"
                     "  ds_load_b128 v[72:75], v94 offset:28176\n"
                     "  ds_load_b128 v[76:79], v94 offset:28416\n";
                std::snprintf(wbuf, sizeof(wbuf),
                    "  s_waitcnt lgkmcnt(5)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3);
                s += wbuf;
            }
        }
        s += "  s_mov_b32 s51, 0xcb400000\n"
             "  ds_load_b128 v[96:99], v94 offset:28432\n"
             "  s_waitcnt lgkmcnt(1)\n";
        emit_scale_4(32, 48, 68, 76);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(36, 52, 72, 96);
        char tail[192];
        std::snprintf(tail, sizeof(tail),
            "%s_knext:\n"
            "  s_cmp_lt_u32 s48, s46\n"
            "  s_cbranch_scc0 %s\n"
            "  s_barrier\n"
            "  s_branch %s_kloop\n",
            pfx, done_label, pfx);
        s += tail;
        return;
    }
    const char * wslc = slc_w ? " slc" : "";
    auto emit_loads = [&](const char * tag) {
        char lb[1536];
        std::snprintf(lb, sizeof(lb),
            "  s_mul_i32         s51, s48, 66\n"
            "  v_add_co_u32      v64, vcc_lo, s51, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v87\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz %s_%s_dr\n"
            "  global_load_u16   v90, v[64:65], off%s\n"
            "%s_%s_dr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  global_load_b128  v[112:115], v[66:67], off offset:0%s\n"
            "  global_load_b128  v[116:119], v[66:67], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_mul_i32         s52, s48, 144\n"
            "  v_add_co_u32      v64, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_xd\n"
            "  global_load_b64   v[88:89], v[64:65], off offset:128\n"
            "%s_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_xld\n"
            "  global_load_b128  v[120:123], v[66:67], off offset:0\n"
            "  global_load_b128  v[124:127], v[66:67], off offset:16\n"
            "%s_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, pfx, tag,
            pfx, tag, wslc, wslc, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    char ent[96];
    std::snprintf(ent, sizeof(ent), "%s_kentry:\n", pfx);
    s += ent;
    // Zero prefetch regs once so OOB lanes stay 0 across all K-blocks without per-iter clears
    s += "  v_mov_b32_e32 v88, 0\n"
         "  v_mov_b32_e32 v89, 0\n"
         "  v_mov_b32_e32 v90, 0\n";
    for (int v = 112; v <= 127; ++v) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    char hdr[160];
    std::snprintf(hdr, sizeof(hdr),
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += hdr;
    emit_loads("pre");

    char kl[128];
    std::snprintf(kl, sizeof(kl), "%s_kloop:\n  s_waitcnt vmcnt(0)\n", pfx);
    s += kl;

    // Store sh_X + {dx, n8} (GFX11 de-interleaved b32; GFX12 interleaved b64) + sh_dr + unpack sh_W
    s += "  ds_store_b128     v86, v[120:123] offset:0\n"
         "  ds_store_b128     v86, v[124:127] offset:16\n"
         "  s_and_saveexec_b32 s50, s65\n";
    if (!is_gfx12) {
        s += "  v_mul_f32_e32     v35, s57, v89\n"
             "  v_and_b32_e32     v33, 0xc0, v80\n"
             "  v_and_b32_e32     v36, 4,    v80\n"
             "  v_lshlrev_b32_e32 v36, 3,    v36\n"
             "  v_and_b32_e32     v37, 0x38, v80\n"
             "  v_lshrrev_b32_e32 v37, 1,    v37\n"
             "  v_or_b32_e32      v33, v33,  v36\n"
             "  v_or_b32_e32      v33, v33,  v37\n"
             "  ds_store_b32      v33, v88 offset:28160\n"
             "  ds_store_b32      v33, v35 offset:28416\n";
    } else {
        s += "  v_mov_b32_e32     v34, v88\n"
             "  v_mul_f32_e32     v35, s57, v89\n"
             "  v_lshlrev_b32_e32 v33, 1, v80\n"
             "  ds_store_b64      v33, v[34:35] offset:28160\n";
    }
    s += "  s_mov_b32 exec_lo, s50\n"
         "  s_and_saveexec_b32 s50, s64\n"
         "  v_cvt_f32_f16_e32 v32, v90\n"
         "  v_lshlrev_b32_e32 v33, 1, v80\n"
         "  ds_store_b32      v33, v32 offset:27648\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  v_and_b32_e32     v32, s56, v112\n"
         "  v_and_b32_e32     v33, s56, v113\n"
         "  v_and_b32_e32     v34, s56, v114\n"
         "  v_and_b32_e32     v35, s56, v115\n"
         "  ds_store_b128     v85, v[32:35] offset:0\n"
         "  v_and_b32_e32     v36, s56, v116\n"
         "  v_and_b32_e32     v37, s56, v117\n"
         "  v_and_b32_e32     v38, s56, v118\n"
         "  v_and_b32_e32     v39, s56, v119\n"
         "  ds_store_b128     v85, v[36:39] offset:16\n"
         "  v_lshrrev_b32_e32 v32, 4, v112\n"
         "  v_lshrrev_b32_e32 v33, 4, v113\n"
         "  v_lshrrev_b32_e32 v34, 4, v114\n"
         "  v_lshrrev_b32_e32 v35, 4, v115\n"
         "  v_and_b32_e32     v32, s56, v32\n"
         "  v_and_b32_e32     v33, s56, v33\n"
         "  v_and_b32_e32     v34, s56, v34\n"
         "  v_and_b32_e32     v35, s56, v35\n"
         "  ds_store_b128     v85, v[32:35] offset:64\n"
         "  v_lshrrev_b32_e32 v36, 4, v116\n"
         "  v_lshrrev_b32_e32 v37, 4, v117\n"
         "  v_lshrrev_b32_e32 v38, 4, v118\n"
         "  v_lshrrev_b32_e32 v39, 4, v119\n"
         "  v_and_b32_e32     v36, s56, v36\n"
         "  v_and_b32_e32     v37, s56, v37\n"
         "  v_and_b32_e32     v38, s56, v38\n"
         "  v_and_b32_e32     v39, s56, v39\n"
         "  ds_store_b128     v85, v[36:39] offset:80\n";
    // Issue next K-block prefetch BEFORE s_cmp_eq_u32 s59, 0 so all 8 waves still prefetch W rows 0..127.
    char pf_hdr[256];
    std::snprintf(pf_hdr, sizeof(pf_hdr),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += pf_hdr;
    emit_loads("pf");
    const char * ds_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    vr    = is_gfx12 ? 1 : 3;
    const int    sc_st = is_gfx12 ? 8 : 16;
    char pf_end[384];
    std::snprintf(pf_end, sizeof(pf_end),
        "%s_skip_pf:\n"
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %s_knext\n"
        "  s_cmp_gt_u32 s59, 16\n"
        "  s_cbranch_scc0 %s_m16\n"
        "  %s v[64:%d], v91 offset:0\n"
        "  %s v[68:%d], v91 offset:2304\n"
        "  %s v[72:%d], v92 offset:0\n"
        "  %s v[76:%d], v92 offset:2304\n",
        pfx, pfx, pfx,
        ds_ld, 64 + vr, ds_ld, 68 + vr, ds_ld, 72 + vr, ds_ld, 76 + vr);
    s += pf_end;
    // Hide 32x INT32 accumulator zeroing behind prefetch + first 4 LDS loads.
    for (int i = 32; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }

    auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base, int n8_base) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = p * 2;
            const int r1 = p * 2 + 1;
            char sc[640];
            std::snprintf(sc, sizeof(sc),
                "  v_cvt_f32_i32_e32 v66,  v%d\n"
                "  v_cvt_f32_i32_e32 v67,  v%d\n"
                "  v_cvt_f32_i32_e32 v108, v%d\n"
                "  v_cvt_f32_i32_e32 v109, v%d\n"
                "  v_fma_f32         v66,  v66,  v%d, v%d\n"
                "  v_fma_f32         v67,  v67,  v%d, v%d\n"
                "  v_fma_f32         v108, v108, v%d, v%d\n"
                "  v_fma_f32         v109, v109, v%d, v%d\n"
                "  v_fmac_f32_e32    v%d,  v64,  v66\n"
                "  v_fmac_f32_e32    v%d,  v65,  v67\n"
                "  v_fmac_f32_e32    v%d,  v64,  v108\n"
                "  v_fmac_f32_e32    v%d,  v65,  v109\n",
                acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                dx_base + r0, n8_base + r0, dx_base + r0, n8_base + r0,
                dx_base + r1, n8_base + r1, dx_base + r1, n8_base + r1,
                (acc0_base - 32) + r0, (acc1_base - 32) + r0,
                (acc0_base - 32) + r1, (acc1_base - 32) + r1);
            s += sc;
        }
    };

    auto emit_scale_r = [&](int acc_base0, int acc_base1, int r_start, int r_end) {
        for (int r = r_start; r < r_end; ++r) {
            const int pv = (r < 6) ? (66 + 2 * r) : (96 + 2 * (r - 6));
            char sc[320];
            std::snprintf(sc, sizeof(sc),
                "  v_cvt_f32_i32_e32 v104, v%d\n"
                "  v_cvt_f32_i32_e32 v105, v%d\n"
                "  v_fma_f32         v104, v104, v%d, v%d\n"
                "  v_fma_f32         v105, v105, v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v64, v104\n"
                "  v_fmac_f32_e32    v%d, v65, v105\n",
                acc_base0 + r, acc_base1 + r,
                pv, pv + 1, pv, pv + 1,
                (acc_base0 - 32) + r, (acc_base1 - 32) + r);
            s += sc;
        }
    };

    // Fast path (s59 > 16): branchless 32x INT8 WMMA + overlapped scale pipeline
    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 96  : 64;
        const int cw1 = (kk & 1) ? 100 : 68;
        const int cx0 = (kk & 1) ? 104 : 72;
        const int cx1 = (kk & 1) ? 108 : 76;
        const int nw0 = (kk & 1) ? 64  : 96;
        const int nw1 = (kk & 1) ? 68  : 100;
        const int nx0 = (kk & 1) ? 72  : 104;
        const int nx1 = (kk & 1) ? 76  : 108;
        char wbuf[1024];
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  s_waitcnt lgkmcnt(4)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                ds_ld, nw0, nw0 + vr, noff,
                ds_ld, nw1, nw1 + vr, 2304 + noff,
                ds_ld, nx0, nx0 + vr, noff,
                ds_ld, nx1, nx1 + vr, 2304 + noff,
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr,
                cx1, cx1 + vr, cw0, cw0 + vr,
                cx1, cx1 + vr, cw1, cw1 + vr);
            s += wbuf;
        } else {
            if (!is_gfx12) {
                s += "  ds_load_b32  v64,      v93 offset:27648\n"
                     "  ds_load_b32  v65,      v93 offset:27712\n"
                     "  ds_load_b128 v[68:71], v94 offset:28160\n"
                     "  ds_load_b128 v[72:75], v94 offset:28176\n"
                     "  ds_load_b128 v[76:79], v94 offset:28416\n";
            } else {
                s += "  ds_load_b32 v64, v93 offset:27648\n"
                     "  ds_load_b32 v65, v93 offset:27712\n";
                for (int r = 0; r < 6; ++r) {
                    char ld[96];
                    std::snprintf(ld, sizeof(ld), "  ds_load_b64 v[%d:%d], v94 offset:%d\n",
                                  66 + 2 * r, 67 + 2 * r, 28160 + r * sc_st);
                    s += ld;
                }
            }
            std::snprintf(wbuf, sizeof(wbuf),
                "  s_waitcnt lgkmcnt(%d)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                is_gfx12 ? 8 : 5,
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr,
                cx1, cx1 + vr, cw0, cw0 + vr,
                cx1, cx1 + vr, cw1, cw1 + vr);
            s += wbuf;
        }
    }
    if (!is_gfx12) {
        s += "  ds_load_b128 v[96:99],   v94 offset:28432\n"
             "  ds_load_b128 v[100:103], v94 offset:28224\n"
             "  ds_load_b128 v[104:107], v94 offset:28240\n"
             "  s_waitcnt lgkmcnt(3)\n";
        emit_scale_4(32, 48, 68, 76);
        s += "  ds_load_b128 v[68:71],   v94 offset:28480\n"
             "  ds_load_b128 v[76:79],   v94 offset:28496\n"
             "  s_waitcnt lgkmcnt(4)\n";
        emit_scale_4(36, 52, 72, 96);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(40, 56, 100, 68);
        emit_scale_4(44, 60, 104, 76);
    } else {
        {
            char ld67[192];
            std::snprintf(ld67, sizeof(ld67),
                "  ds_load_b64 v[96:97], v94 offset:%d\n"
                "  ds_load_b64 v[98:99], v94 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n",
                28160 + 6 * sc_st, 28160 + 7 * sc_st);
            s += ld67;
        }
        emit_scale_r(32, 48, 0, 6);
        for (int r = 0; r < 6; ++r) {
            char ld[96];
            std::snprintf(ld, sizeof(ld), "  ds_load_b64 v[%d:%d], v94 offset:%d\n",
                          66 + 2 * r, 67 + 2 * r, 28160 + 128 + r * sc_st);
            s += ld;
        }
        s += "  s_waitcnt lgkmcnt(6)\n";
        emit_scale_r(32, 48, 6, 8);
        {
            char ld67[192];
            std::snprintf(ld67, sizeof(ld67),
                "  ds_load_b64 v[96:97], v94 offset:%d\n"
                "  ds_load_b64 v[98:99], v94 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n",
                28160 + 128 + 6 * sc_st, 28160 + 128 + 7 * sc_st);
            s += ld67;
        }
        emit_scale_r(40, 56, 0, 6);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_r(40, 56, 6, 8);
    }
    char m16_hdr[320];
    std::snprintf(m16_hdr, sizeof(m16_hdr),
        "  s_branch %s_knext\n"
        "%s_m16:\n"
        "  %s v[64:%d], v91 offset:0\n"
        "  %s v[68:%d], v91 offset:2304\n"
        "  %s v[72:%d], v92 offset:0\n",
        pfx, pfx, ds_ld, 64 + vr, ds_ld, 68 + vr, ds_ld, 72 + vr);
    s += m16_hdr;
    // Hide 16x INT32 accumulator zeroing behind first 3 LDS loads.
    for (int i = 32; i < 40; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    for (int i = 48; i < 56; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }

    // Small-M path (1 <= s59 <= 16): skips x1 LDS loads (-25% LDS traffic) + branchless 16x INT8 WMMA
    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 96  : 64;
        const int cw1 = (kk & 1) ? 100 : 68;
        const int cx0 = (kk & 1) ? 104 : 72;
        const int nw0 = (kk & 1) ? 64  : 96;
        const int nw1 = (kk & 1) ? 68  : 100;
        const int nx0 = (kk & 1) ? 72  : 104;
        char wbuf[768];
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                ds_ld, nw0, nw0 + vr, noff,
                ds_ld, nw1, nw1 + vr, 2304 + noff,
                ds_ld, nx0, nx0 + vr, noff,
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr);
            s += wbuf;
        } else {
            if (!is_gfx12) {
                s += "  ds_load_b32  v64,      v93 offset:27648\n"
                     "  ds_load_b32  v65,      v93 offset:27712\n"
                     "  ds_load_b128 v[68:71], v94 offset:28160\n"
                     "  ds_load_b128 v[72:75], v94 offset:28176\n"
                     "  ds_load_b128 v[76:79], v94 offset:28416\n";
            } else {
                s += "  ds_load_b32 v64, v93 offset:27648\n"
                     "  ds_load_b32 v65, v93 offset:27712\n";
                for (int r = 0; r < 6; ++r) {
                    char ld[96];
                    std::snprintf(ld, sizeof(ld), "  ds_load_b64 v[%d:%d], v94 offset:%d\n",
                                  66 + 2 * r, 67 + 2 * r, 28160 + r * sc_st);
                    s += ld;
                }
            }
            std::snprintf(wbuf, sizeof(wbuf),
                "  s_waitcnt lgkmcnt(%d)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                is_gfx12 ? 8 : 5,
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr);
            s += wbuf;
        }
    }
    if (!is_gfx12) {
        s += "  ds_load_b128 v[96:99], v94 offset:28432\n"
             "  s_waitcnt lgkmcnt(1)\n";
        emit_scale_4(32, 48, 68, 76);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(36, 52, 72, 96);
    } else {
        {
            char ld67[192];
            std::snprintf(ld67, sizeof(ld67),
                "  ds_load_b64 v[96:97], v94 offset:%d\n"
                "  ds_load_b64 v[98:99], v94 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n",
                28160 + 6 * sc_st, 28160 + 7 * sc_st);
            s += ld67;
        }
        emit_scale_r(32, 48, 0, 6);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_r(32, 48, 6, 8);
    }
    char tail[192];
    std::snprintf(tail, sizeof(tail),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
    s += tail;
}

// 17c. mul_mat_wmma_128x64_pq4_1_iu8: ka_mul_mat_id_t (wg=256 = 8 Wave32s, gx=div_ceil(N,128), gy=1, gz=div_ceil(M,64))
//      GFX11 128x64 INT8 WMMA (v_wmma_i32_16x16x16_iu8) for dense & GRIFFIN row-idx PQ4_1 x Q8_PQ128
//      4 N-halves x 2 M-halves (each wave computes 32x32 = 4x 16x16 tiles), 28 KB LDS (2 WGs/CU), register-prefetched K-loop
//      When ids_va != 0, prologue gathers w_row = idx[n_global]
inline void append_mul_mat_wmma_128x64_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_wmma_128x64_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 72
  .lds 28672
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0                   ; save tid (0..255)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq128)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(0=dense, else GRIFFIN idx), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert(0), M
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12(q8_st)
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2(op_nb1)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpq128_exit

  s_lshl_b32   s49, s4, 6                 ; tok_base = wg_z * 64
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lpq128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 64               ; m_count = min(64, M - tok_base)

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f (neg8q -> -8*d*sum)
  s_lshr_b32 s46, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 256 threads = 128 rows x 2 lanes/row (lr=tid>>1, lh=tid&1)
  v_lshrrev_b32_e32 v32, 1, v80           ; lr (0..127)
  v_and_b32_e32     v33, 1, v80           ; lh (0..1)
  v_add_nc_u32_e32  v34, s28, v32         ; n_global = n_base + lr
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo           ; w_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo           ; lh == 0
  s_and_b32         s61, s60, s64         ; w_dr_valid

  ; Optional GRIFFIN row-index gather: if ids_va != 0, v34 = idx[v34]
  s_or_b32          s50, s12, s13
  s_cmp_eq_u32      s50, 0
  s_cbranch_scc1    .Lpq128_noidx
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz   .Lpq128_idx_sk
  v_lshlrev_b32_e32 v35, 2, v34
  global_load_b32   v34, v35, s[12:13]
  s_waitcnt         vmcnt(0)
.Lpq128_idx_sk:
  s_mov_b32         exec_lo, s50
.Lpq128_noidx:

  ; w_row_ptr = src0 + w_row * nb01 -> v[81:82]
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo

  ; lds_w_wr = lr*144 + lh*32 -> v85; w_q_off = 2 + lh*32 -> v87
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v87, 5, v33
  v_add_nc_u32_e32  v85, v85, v87
  v_add_nc_u32_e32  v87, 2, v87

  ; X loader: 256 threads = 64 tokens x 4 lanes/token (xr=tid>>2, xl=tid&3)
  v_lshrrev_b32_e32 v32, 2, v80           ; xr (0..63)
  v_and_b32_e32     v33, 3, v80           ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo           ; x_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo           ; xl == 0
  s_and_b32         s63, s62, s65         ; x_d_valid

  ; lds_x_wr = 18432 + xr*144 + xl*32 -> v86; x_q_off = xl*32 -> v95
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 5, v33
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 18432, v86

  ; x_row_ptr = src1 + (tok_base + xr) * nb12 -> v[83:84]
  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s23
  v_mul_hi_u32      v37, v35, s23
  v_add_co_u32      v83, vcc_lo, s10, v36
  v_add_co_ci_u32_e32 v84, vcc_lo, s11, v37, vcc_lo

  ; Wave WMMA layout: wave = tid >> 5 (0..7), w_n = wave & 3 (0..3), w_m = wave >> 2 (0..1)
  v_and_b32_e32     v32, 15, v80          ; lane16 (0..15)
  v_lshrrev_b32_e32 v33, 5,  v80          ; wave (0..7)
  v_and_b32_e32     v34, 3,  v33          ; w_n (0..3)
  v_lshrrev_b32_e32 v35, 2,  v33          ; w_m (0..1)
  v_lshlrev_b32_e32 v34, 5,  v34          ; w_n * 32
  v_add_nc_u32_e32  v36, v34, v32         ; n_local0 = w_n*32 + lane16 (0..127)
  v_mul_lo_u32      v91, v36, 144         ; w0_rd (sh_W @ 0; w1_rd is +2304)
  v_lshlrev_b32_e32 v93, 2,   v36         ; dr0_rd (sh_dr @ 27648; dr1_rd is +64)

  v_lshlrev_b32_e32 v35, 5,  v35          ; w_m * 32 (0 or 32)
  v_readfirstlane_b32 s58, v35            ; uniform w_m_off (0 or 32)
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s66, s49, s58         ; uniform m_base_wave = tok_base + w_m_off
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0           ; uniform m_wave_cnt (0..32)

  v_add_nc_u32_e32  v37, v35, v32         ; m_local0 = w_m*32 + lane16
  v_mul_lo_u32      v92, v37, 144
  v_add_nc_u32_e32  v92, 18432, v92       ; x0_rd (sh_X @ 18432; x1_rd is +2304)

  v_bfe_u32         v38, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v38, 3,   v38\n"
             "  v_add_nc_u32_e32  v91, v91, v38\n"
             "  v_add_nc_u32_e32  v92, v92, v38\n"
             "  v_add_nc_u32_e32  v39, v35, v38         ; w_m*32 + half*8\n"
             "  v_lshlrev_b32_e32 v94, 3,   v39         ; dx0_rd (interleaved {dx,n8} @ 28160; dx1 is +128)\n";
    } else {
        s += "  v_lshlrev_b32_e32 v94, 2,   v35         ; w_m * 128\n"
             "  v_lshlrev_b32_e32 v39, 5,   v38         ; half * 32\n"
             "  v_add_nc_u32_e32  v94, v94, v39         ; dx0_rd (b128 even/odd layout @ 28160/28416)\n";
    }
    s += R"ASM(
  s_mov_b32 s48, 0                        ; blk = 0
)ASM";
    emit_pq4_iu8_128x64_kloop_prefetched(s, ".Lpq128", ".Lpq128_store", is_gfx12);
    s += R"ASM(.Lpq128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpq128_exit
  v_and_b32_e32     v97, 15, v80          ; lane16
  v_lshrrev_b32_e32 v98, 5,  v80          ; wave (0..7)
  v_and_b32_e32     v98, 3,  v98          ; w_n (0..3)
  v_lshlrev_b32_e32 v98, 5,  v98          ; w_n * 32
  v_add_nc_u32_e32  v97, v98, v97         ; n_local0
  v_add_nc_u32_e32  v95, s28, v97         ; n_out0
  v_bfe_u32         v96, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96\n";
    } else {
        s += R"ASM(  ; Branchless fast-path when full 32 rows & full 128 cols in-bounds
  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lpq128_slow_st
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lpq128_slow_st
  v_add_nc_u32_e32 v100, s66, v96         ; m_base_wave + half
  v_mul_lo_u32     v101, v100, s27
  v_mul_hi_u32     v102, v100, s27
  v_lshlrev_b32_e32 v98, 2, v95           ; n_out0 * 4
  v_add_co_u32     v103, vcc_lo, s14, v101
  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo
  v_add_co_u32     v103, vcc_lo, v103, v98
  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo
  s_lshl_b32       s52, s27, 1            ; step2_lo = 2 * dst_nb1
  s_lshr_b32       s53, s27, 31           ; step2_hi
)ASM";
        for (int mh = 0; mh < 2; ++mh) {
            for (int r = 0; r < 8; ++r) {
                const int acc0 = 0  + mh * 8 + r;
                const int acc1 = 16 + mh * 8 + r;
                char fb[256];
                std::snprintf(fb, sizeof(fb),
                    "  global_store_b32 v[103:104], v%d, off\n"
                    "  global_store_b32 v[103:104], v%d, off offset:64\n",
                    acc0, acc1);
                s += fb;
                if (!(mh == 1 && r == 7)) {
                    s += "  v_add_co_u32     v103, vcc_lo, s52, v103\n"
                         "  v_add_co_ci_u32_e32 v104, vcc_lo, s53, v104, vcc_lo\n";
                }
            }
        }
        s += "  s_branch .Lpq128_exit\n.Lpq128_slow_st:\n";
    }
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v97, %d, v95\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v97\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lpq128_nh_sk_%d\n"
            "  v_lshlrev_b32_e32 v98, 2, v97\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lpq128_nh_sk_%d\n",
                    nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc   = nh * 16 + mh * 8 + r;
                const int t_off = is_gfx12 ? (mh * 16 + r) : (mh * 16 + r * 2);
                char sbuf[1024];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_add_nc_u32_e32 v99, %d, v96\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v99\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lpq128_st_%d\n"
                    "  v_add_nc_u32_e32 v100, s66, v99\n"
                    "  v_mul_lo_u32     v101, v100, s27\n"
                    "  v_mul_hi_u32     v102, v100, s27\n"
                    "  v_add_co_u32     v103, vcc_lo, s14, v101\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo\n"
                    "  v_add_co_u32     v103, vcc_lo, v103, v98\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo\n"
                    "  global_store_b32 v[103:104], v%d, off\n"
                    ".Lpq128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc);
                s += sbuf;
            }
        }
        char nend[96];
        std::snprintf(nend, sizeof(nend),
            ".Lpq128_nh_sk_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            nh);
        s += nend;
    }
    s += R"ASM(.Lpq128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 17d. mul_mat_qkv4_wmma_128x64_pq4_1_iu8: ka_mul_mat_qkv4_m8_t (wg=256, gx=g0+g1+g2+g3, gy=div_ceil(M,64), gz=ks)
//      Fused 2/3/4-output dense PQ4_1 x Q8_PQ128 GFX1151 128x64 INT8 WMMA with register prefetch!
inline void append_mul_mat_qkv4_wmma_128x64_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_wmma_128x64_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 80
  .lds 28672
  .kernarg_size 128
  .max_workgroup_size 256
  .arg by_value 0 128

  s_mov_b32     s67, s4                   ; save wg_z (k_split) before s[4:7] load
  v_mov_b32_e32 v80, v0                   ; save tid (0..255)
  s_load_b128 s[4:7],   s[0:1], 0x00      ; wq(4:5), wk(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wvc(8:9), wvd(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; x(12:13), dstq(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; dstk(16:17), dstvc(18:19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; dstvd(20:21), K_blk|(k_per_split<<16)(22), nq(23)
  s_load_b128 s[52:55], s[0:1], 0x50      ; nk(52), nvc(53), nvd(54), nb01(55)
  s_load_b128 s[56:59], s[0:1], 0x60      ; nb11(56), M(57), dstq_nb1(58), dstk_nb1(59)
  s_load_b64  s[60:61], s[0:1], 0x70      ; dstvc_nb1(60), dstvd_nb1(61)
  s_waitcnt lgkmcnt(0)

  s_add_u32  s64, s23, 127
  s_lshr_b32 s64, s64, 7                  ; g0 = ceil(nq/128)
  s_add_u32  s65, s52, 127
  s_lshr_b32 s65, s65, 7
  s_add_u32  s65, s64, s65                ; g0 + g1
  s_add_u32  s66, s53, 127
  s_lshr_b32 s66, s66, 7
  s_add_u32  s66, s65, s66                ; g0 + g1 + g2

  s_cmp_lt_u32 s2, s64
  s_cbranch_scc1 .Lpqkv128_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lpqkv128_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lpqkv128_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s27,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lpqkv128_go
.Lpqkv128_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s27,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lpqkv128_go
.Lpqkv128_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s27,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lpqkv128_go
.Lpqkv128_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s27,      s60
  s_sub_u32  s28,      s2, s65

.Lpqkv128_go:
  s_mov_b64    s[10:11], s[12:13]         ; x_va (q8_pq128)
  s_lshr_b32   s68, s22, 16               ; k_per_split (0 = no Split-K)
  s_and_b32    s46, s22, 0xffff           ; K_blk
  s_mov_b32    s20, s55                   ; nb01
  s_mov_b32    s23, s56                   ; nb11
  s_mov_b32    s19, s57                   ; M
  s_lshl_b32   s28, s28, 7                ; n_base = local_wg_x * 128
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqkv128_exit

  s_lshl_b32   s49, s3, 6                 ; tok_base = wg_y * 64
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lpqkv128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 64               ; m_count = min(64, M - tok_base)

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 256 threads = 128 rows x 2 lanes/row (lr=tid>>1, lh=tid&1)
  v_lshrrev_b32_e32 v32, 1, v80
  v_and_b32_e32     v33, 1, v80
  v_add_nc_u32_e32  v34, s28, v32
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo

  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v87, 5, v33
  v_add_nc_u32_e32  v85, v85, v87
  v_add_nc_u32_e32  v87, 2, v87

  ; X loader: 256 threads = 64 tokens x 4 lanes/token (xr=tid>>2, xl=tid&3)
  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65

  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 5, v33
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 18432, v86

  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s23
  v_mul_hi_u32      v37, v35, s23
  v_add_co_u32      v83, vcc_lo, s10, v36
  v_add_co_ci_u32_e32 v84, vcc_lo, s11, v37, vcc_lo

  ; Wave WMMA layout
  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v91, v36, 144
  v_lshlrev_b32_e32 v93, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s66, s49, s58         ; m_base_wave = tok_base + w_m_off
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v92, v37, 144
  v_add_nc_u32_e32  v92, 18432, v92

  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v38, 3,   v38\n"
             "  v_add_nc_u32_e32  v91, v91, v38\n"
             "  v_add_nc_u32_e32  v92, v92, v38\n"
             "  v_add_nc_u32_e32  v39, v35, v38\n"
             "  v_lshlrev_b32_e32 v94, 3,   v39\n";
    } else {
        s += "  v_lshlrev_b32_e32 v94, 2,   v35         ; w_m * 128\n"
             "  v_lshlrev_b32_e32 v39, 5,   v38         ; half * 32\n"
             "  v_add_nc_u32_e32  v94, v94, v39         ; dx0_rd (b128 even/odd layout)\n";
    }
    s += R"ASM(
  s_mov_b32    s48, 0
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lpqkv128_kentry
  s_mul_i32    s48, s67, s68
  s_cmp_ge_u32 s48, s46
  s_cbranch_scc1 .Lpqkv128_exit
  s_add_u32    s50, s48, s68
  s_min_u32    s46, s46, s50
)ASM";
    emit_pq4_iu8_128x64_kloop_prefetched(s, ".Lpqkv128", ".Lpqkv128_store", is_gfx12);
    s += R"ASM(.Lpqkv128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqkv128_exit
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_and_b32_e32     v98, 3,  v98
  v_lshlrev_b32_e32 v98, 5,  v98
  v_add_nc_u32_e32  v97, v98, v97
  v_add_nc_u32_e32  v95, s28, v97         ; n_out0
  v_bfe_u32         v96, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96\n";
    } else {
        s += R"ASM(  ; Branchless fast-path when full 32 rows, full 128 cols, and non-SplitK (s68 == 0)
  s_cmp_lg_u32 s68, 0
  s_cbranch_scc1 .Lpqkv128_slow_st
  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lpqkv128_slow_st
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lpqkv128_slow_st
  v_add_nc_u32_e32 v100, s66, v96
  v_mul_lo_u32     v101, v100, s27
  v_mul_hi_u32     v102, v100, s27
  v_lshlrev_b32_e32 v98, 2, v95
  v_add_co_u32     v103, vcc_lo, s14, v101
  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo
  v_add_co_u32     v103, vcc_lo, v103, v98
  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo
  s_lshl_b32       s52, s27, 1
  s_lshr_b32       s53, s27, 31
)ASM";
        for (int mh = 0; mh < 2; ++mh) {
            for (int r = 0; r < 8; ++r) {
                const int acc0 = 0  + mh * 8 + r;
                const int acc1 = 16 + mh * 8 + r;
                char fb[256];
                std::snprintf(fb, sizeof(fb),
                    "  global_store_b32 v[103:104], v%d, off\n"
                    "  global_store_b32 v[103:104], v%d, off offset:64\n",
                    acc0, acc1);
                s += fb;
                if (!(mh == 1 && r == 7)) {
                    s += "  v_add_co_u32     v103, vcc_lo, s52, v103\n"
                         "  v_add_co_ci_u32_e32 v104, vcc_lo, s53, v104, vcc_lo\n";
                }
            }
        }
        s += "  s_branch .Lpqkv128_exit\n.Lpqkv128_slow_st:\n";
    }
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v97, %d, v95\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v97\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lpqkv128_nh_sk_%d\n"
            "  v_lshlrev_b32_e32 v98, 2, v97\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lpqkv128_nh_sk_%d\n",
                    nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc   = nh * 16 + mh * 8 + r;
                const int t_off = is_gfx12 ? (mh * 16 + r) : (mh * 16 + r * 2);
                char sbuf[1024];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_add_nc_u32_e32 v99, %d, v96\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v99\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lpqkv128_st_%d\n"
                    "  v_add_nc_u32_e32 v100, s66, v99\n"
                    "  v_mul_lo_u32     v101, v100, s27\n"
                    "  v_mul_hi_u32     v102, v100, s27\n"
                    "  v_add_co_u32     v103, vcc_lo, s14, v101\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo\n"
                    "  v_add_co_u32     v103, vcc_lo, v103, v98\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo\n"
                    "  s_cmp_eq_u32 s68, 0\n"
                    "  s_cbranch_scc1 .Lpqkv128_wr_%d\n"
                    "  global_atomic_add_f32 v[103:104], v%d, off\n"
                    "  s_branch .Lpqkv128_st_%d\n"
                    ".Lpqkv128_wr_%d:\n"
                    "  global_store_b32 v[103:104], v%d, off\n"
                    ".Lpqkv128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc, acc, acc, acc, acc);
                s += sbuf;
            }
        }
        char nend[96];
        std::snprintf(nend, sizeof(nend),
            ".Lpqkv128_nh_sk_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            nh);
        s += nend;
    }
    s += R"ASM(.Lpqkv128_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void emit_pq4_1_q8_m8_wg128_body(std::string & s, const std::string & pfx, bool is_moe, bool is_glu = false) {
    auto emit_coop_load_x_and_w = [&](const std::string & tag) {
        char b[1536];
        std::snprintf(b, sizeof(b),
            "  s_cmp_lt_u32 s72, s29\n"
            "  s_cbranch_scc0 %s%s_noxa\n"
            "  global_load_b128 v[24:27], v22, s[32:33]\n"
            "  global_load_b128 v[28:31], v22, s[32:33] offset:64\n"
            "  global_load_b64  v[32:33], v21, s[32:33] offset:128\n"
            "%s%s_noxa:\n"
            "  s_cmp_lt_u32 s73, s29\n"
            "  s_cbranch_scc0 %s%s_noxb\n"
            "  global_load_b128 v[34:37], v22, s[34:35]\n"
            "  global_load_b128 v[38:41], v22, s[34:35] offset:64\n"
            "  global_load_b64  v[42:43], v21, s[34:35] offset:128\n"
            "%s%s_noxb:\n"
            "  s_waitcnt vmcnt(0)\n"
            "  s_cmp_lt_u32 s72, s29\n"
            "  s_cbranch_scc0 %s%s_nosa\n"
            "  ds_store_b128 v68, v[24:27]\n"
            "  ds_store_b128 v68, v[28:31] offset:512\n"
            "  ds_store_b64  v69, v[32:33]\n"
            "%s%s_nosa:\n"
            "  s_cmp_lt_u32 s73, s29\n"
            "  s_cbranch_scc0 %s%s_nosb\n"
            "  ds_store_b128 v68, v[34:37] offset:5120\n"
            "  ds_store_b128 v68, v[38:41] offset:5632\n"
            "  ds_store_b64  v69, v[42:43] offset:5120\n"
            "%s%s_nosb:\n"
            "  global_load_b128 v[44:47], v20, s[8:9]\n"
            "  global_load_u16  v52,      v19, s[8:9]\n"
            "  global_load_b128 v[53:56], v20, s[10:11]\n"
            "  global_load_u16  v61,      v19, s[10:11]\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  ds_load_b128 v[24:27], v66\n"
            "  ds_load_b128 v[28:31], v66 offset:512\n"
            "  ds_load_b64  v[32:33], v67\n"
            "  s_waitcnt vmcnt(0)\n",
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str());
        s += b;
    };
    auto emit_ds_load_x = [&](int buf_base, int tok) {
        const int off = tok * 1280;
        char b[256];
        std::snprintf(b, sizeof(b),
            "  ds_load_b128 v[%d:%d], v66 offset:%d\n"
            "  ds_load_b128 v[%d:%d], v66 offset:%d\n"
            "  ds_load_b64  v[%d:%d], v67 offset:%d\n",
            buf_base,     buf_base + 3, off,
            buf_base + 4, buf_base + 7, off + 512,
            buf_base + 8, buf_base + 9, off);
        s += b;
    };
    auto emit_unpack_w = [&]() {
        for (int i = 0; i < 4; ++i) {
            char b[256];
            std::snprintf(b, sizeof(b),
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n"
                "  v_and_b32_e32     v%d, s60, v%d\n",
                48 + i, 44 + i, 48 + i, 48 + i, 44 + i, 44 + i,
                57 + i, 53 + i, 57 + i, 57 + i, 53 + i, 53 + i);
            s += b;
        }
        s +=
            "  v_cvt_f32_f16_e32 v52, v52\n"
            "  v_cvt_f32_f16_e32 v61, v61\n";
    };
    auto emit_dot_tok = [&](int buf_base, int tok) {
        const int xl = buf_base;
        const int xh = buf_base + 4;
        const int xd = buf_base + 8;
        const int xn = buf_base + 9;
        const int a0 = 1 + tok;
        const int a1 = 9 + tok;
        char b[2048];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v62, 0\n"
            "  v_mov_b32_e32 v63, 0\n"
            "  v_dot4_i32_iu8 v62, v44, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v48, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v53, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v57, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v45, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v49, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v54, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v58, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v46, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v50, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v55, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v59, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v47, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v62, v51, v%d, v62 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v56, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v63, v60, v%d, v63 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v62, v62\n"
            "  v_cvt_f32_i32_e32 v63, v63\n"
            "  v_fma_f32         v62, v62, v%d, v%d\n"
            "  v_fma_f32         v63, v63, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v62, v52\n"
            "  v_fmac_f32_e32    v%d, v63, v61\n",
            xl + 0, xh + 0, xl + 0, xh + 0,
            xl + 1, xh + 1, xl + 1, xh + 1,
            xl + 2, xh + 2, xl + 2, xh + 2,
            xl + 3, xh + 3, xl + 3, xh + 3,
            xd, xn, xd, xn, a0, a1);
        s += b;
    };
    auto emit_tok_loop = [&](const std::string & tag) {
        // Fast branchless path for count == 8
        char fb[128];
        std::snprintf(fb, sizeof(fb),
            "  s_cmp_eq_u32 s29, 8\n"
            "  s_cbranch_scc0 %s%s_gen\n",
            pfx.c_str(), tag.c_str());
        s += fb;
        for (int t = 0; t < 8; ++t) {
            const int cur_buf = (t & 1) ? 34 : 24;
            const int nxt_buf = (t & 1) ? 24 : 34;
            if (t < 7) {
                emit_ds_load_x(nxt_buf, t + 1);
                s += "  s_waitcnt lgkmcnt(3)\n";
            } else {
                s += "  s_waitcnt lgkmcnt(0)\n";
            }
            emit_dot_tok(cur_buf, t);
        }
        s += "  s_branch " + pfx + tag + "_done\n";
        s += pfx + tag + "_gen:\n";
        for (int t = 0; t < 8; ++t) {
            const int cur_buf = (t & 1) ? 34 : 24;
            const int nxt_buf = (t & 1) ? 24 : 34;
            if (t < 7) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_gt_u32 s29, %d\n"
                    "  s_cbranch_scc0 %s%s_w0_%d\n",
                    t + 1, pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_ds_load_x(nxt_buf, t + 1);
                std::snprintf(tb, sizeof(tb),
                    "  s_waitcnt lgkmcnt(3)\n"
                    "  s_branch %s%s_dot_%d\n"
                    "%s%s_w0_%d:\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "%s%s_dot_%d:\n",
                    pfx.c_str(), tag.c_str(), t,
                    pfx.c_str(), tag.c_str(), t,
                    pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_dot_tok(cur_buf, t);
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_le_u32 s29, %d\n"
                    "  s_cbranch_scc1 %s%s_done\n",
                    t + 1, pfx.c_str(), tag.c_str());
                s += tb;
            } else {
                s += "  s_waitcnt lgkmcnt(0)\n";
                emit_dot_tok(cur_buf, 7);
            }
        }
        s += pfx + tag + "_done:\n";
    };

    for (int i = 1; i <= 16; ++i) {
        char zb[48];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s +=
        "  v_mov_b32_e32     v23, 0\n"
        "  v_lshrrev_b32_e32 v17, 2, v0\n"         // blk_id (0..7)
        "  v_and_b32_e32     v18, 3, v0\n"         // sub (0..3)
        "  v_mul_lo_u32      v19, v17, 66\n"       // dr_off
        "  v_lshlrev_b32_e32 v20, 4, v18\n"
        "  v_add_nc_u32_e32  v20, 2, v20\n"
        "  v_add_nc_u32_e32  v20, v19, v20\n"      // qs_off
        "  v_mul_lo_u32      v21, v17, 144\n"      // x_meta_off
        "  v_lshlrev_b32_e32 v22, 4, v18\n"
        "  v_add_nc_u32_e32  v22, v21, v22\n"      // x_lo_off
        "  v_lshlrev_b32_e32 v66, 4, v0\n"         // lds_rd_q = lane * 16
        "  v_lshlrev_b32_e32 v67, 3, v0\n"
        "  v_add_nc_u32_e32  v67, 1024, v67\n"     // lds_rd_m = 1024 + lane * 8
        "  s_mul_i32         s64, s72, 1280\n"     // wave_lds_base = wave_id * 1280
        "  v_add_nc_u32_e32  v68, s64, v66\n"      // lds_wr_q
        "  v_add_nc_u32_e32  v69, s64, v67\n"      // lds_wr_m
        "  s_mov_b32 s60, 0x0f0f0f0f\n"
        "  s_lshr_b32 s56, s16, 3\n"               // n_full = K_blk / 8
        "  s_and_b32  s57, s16, 7\n"               // tail_blks = K_blk & 7
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    s += pfx + "lp:\n";
    emit_coop_load_x_and_w("m");
    emit_unpack_w();
    emit_tok_loop("m");
    s +=
        "  v_add_nc_u32_e32 v19, 528,  v19\n"
        "  v_add_nc_u32_e32 v20, 528,  v20\n"
        "  v_add_nc_u32_e32 v21, 1152, v21\n"
        "  v_add_nc_u32_e32 v22, 1152, v22\n"
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_gt_u32 s56, 0\n"
        "  s_cbranch_scc0 " + pfx + "lp_done\n"
        "  s_barrier\n"
        "  s_branch " + pfx + "lp\n"
        + pfx + "lp_done:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_barrier\n";

    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_lshr_b32 s58, s16, 3\n"
        "  s_lshl_b32 s58, s58, 3\n"
        "  s_sub_u32  s59, s57, 1\n"
        "  v_min_u32_e32 v64, s59, v17\n"
        "  v_add_nc_u32_e32 v64, s58, v64\n"
        "  v_mul_lo_u32      v19, v64, 66\n"
        "  v_lshlrev_b32_e32 v20, 4, v18\n"
        "  v_add_nc_u32_e32  v20, 2, v20\n"
        "  v_add_nc_u32_e32  v20, v19, v20\n"
        "  v_mul_lo_u32      v21, v64, 144\n"
        "  v_lshlrev_b32_e32 v22, 4, v18\n"
        "  v_add_nc_u32_e32  v22, v21, v22\n";
    emit_coop_load_x_and_w("t");
    emit_unpack_w();
    s +=
        "  v_cmp_gt_u32_e32 vcc_lo, s57, v17\n"
        "  v_cndmask_b32_e32 v52, 0, v52, vcc_lo\n"
        "  v_cndmask_b32_e32 v61, 0, v61, vcc_lo\n";
    emit_tok_loop("t");

    s += pfx + "reduce:\n"
        "  s_cmp_ge_u32 s28, s17\n"
        "  s_cbranch_scc1 " + pfx + "exit\n";
    static const char * kSw[5] = { "0x201f", "0x101f", "0x081f", "0x041f", "0x401f" };
    for (int t = 0; t < 8; ++t) {
        const int a0 = 1 + t;
        const int a1 = 9 + t;
        if (t > 0) {
            char cb[128];
            std::snprintf(cb, sizeof(cb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 %sexit\n",
                t, pfx.c_str());
            s += cb;
        }
        for (int st = 0; st < 5; ++st) {
            char sb[256];
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v64, v%d offset:%s\n"
                "  ds_swizzle_b32 v65, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v64\n"
                "  v_add_f32_e32 v%d, v%d, v65\n",
                a0, kSw[st], a1, kSw[st], a0, a0, a1, a1);
            s += sb;
        }
        if (is_moe) {
            const int pr = 48 + t;
            char db[2048];
            std::snprintf(db, sizeof(db),
                "  s_lshr_b32   s64, s%d, 8\n"
                "  s_and_b32    s65, s%d, 255\n"
                "  s_mul_i32    s62, s64, s27\n"
                "  s_mul_hi_u32 s63, s64, s27\n"
                "  s_add_u32    s62, s14, s62\n"
                "  s_addc_u32   s63, s15, s63\n"
                "  s_mul_i32    s64, s65, s26\n"
                "  s_mul_hi_u32 s65, s65, s26\n"
                "  s_add_u32    s62, s62, s64\n"
                "  s_addc_u32   s63, s63, s65\n",
                pr, pr);
            s += db;
        } else {
            char db[256];
            if (t == 0) {
                std::snprintf(db, sizeof(db),
                    "  s_mov_b32 s62, s14\n"
                    "  s_mov_b32 s63, s15\n");
            } else {
                std::snprintf(db, sizeof(db),
                    "  s_mul_i32    s64, %d, s26\n"
                    "  s_mul_hi_u32 s65, %d, s26\n"
                    "  s_add_u32    s62, s14, s64\n"
                    "  s_addc_u32   s63, s15, s65\n",
                    t, t);
            }
            s += db;
        }
        if (is_glu) {
            char stb[1024];
            std::snprintf(stb, sizeof(stb),
                "  v_mul_f32_e32 v64, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v64, v64\n"
                "  v_add_f32_e32 v64, 1.0, v64\n"
                "  v_rcp_f32_e32 v64, v64\n"
                "  v_mul_f32_e32 v64, v%d, v64\n"
                "  v_mul_f32_e32 v64, v64, v%d\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s66, vcc_lo\n"
                "  s_cbranch_execz %sst_dn_%d\n"
                "  global_store_b32 v23, v64, s[62:63]\n"
                "%sst_dn_%d:\n"
                "  s_mov_b32 exec_lo, s66\n",
                a0, a0, a1, pfx.c_str(), t, pfx.c_str(), t);
            s += stb;
        } else {
            char stb[1024];
            std::snprintf(stb, sizeof(stb),
                "  v_mov_b32_e32 v64, v%d\n"
                "  v_mov_b32_e32 v65, v%d\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s66, vcc_lo\n"
                "  s_cbranch_execz %sst_dn_%d\n"
                "  s_add_u32 s64, s28, 1\n"
                "  s_cmp_lt_u32 s64, s17\n"
                "  s_cbranch_scc0 %sst1_%d\n"
                "  global_store_b64 v23, v[64:65], s[62:63]\n"
                "  s_branch %sst_dn_%d\n"
                "%sst1_%d:\n"
                "  global_store_b32 v23, v64, s[62:63]\n"
                "%sst_dn_%d:\n"
                "  s_mov_b32 exec_lo, s66\n",
                a0, a1, pfx.c_str(), t, pfx.c_str(), t, pfx.c_str(), t,
                pfx.c_str(), t, pfx.c_str(), t);
            s += stb;
        }
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}


inline void append_mul_mat_wg128_pq4_1_q8_m8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_wg128_pq4_1_q8_m8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 10240
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s72, v1
  s_add_u32         s73, s72, 4

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(q8_pq)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01(20), nb11(21), dst_nb1(22), M(23)
  s_load_b128 s[68:71], s[0:1], 0x30      ; nb02(68), nb12(69), dst_nb2(70), r2(71)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s62, s2, 3                 ; wg_r0 = wg_x * 8
  s_cmp_ge_u32 s62, s17
  s_cbranch_scc1 .Lmmpq4w4m8_exit
  s_lshl_b32   s30, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s30, s23
  s_cbranch_scc1 .Lmmpq4w4m8_exit
  s_sub_u32    s29, s23, s30
  s_min_u32    s29, s29, 8                ; count = min(8, M - m0)
  s_mov_b32    s26, s22                   ; dst_nb1
  s_lshl_b32   s63, s72, 1
  s_add_u32    s28, s62, s63              ; r0 = wg_x * 8 + wave_id * 2

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmpq4w4m8_noz
  s_mul_i32    s62, s4, s69
  s_mul_hi_u32 s63, s4, s69
  s_add_u32    s10, s10, s62
  s_addc_u32   s11, s11, s63
  s_mul_i32    s62, s4, s70
  s_mul_hi_u32 s63, s4, s70
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_mov_b32    s64, s4
  s_cmp_le_u32 s71, 1
  s_cbranch_scc1 .Lmmpq4w4m8_zdone
  s_mov_b32    s64, 0
  s_mov_b32    s65, s4
.Lmmpq4w4m8_zdiv:
  s_cmp_ge_u32 s65, s71
  s_cbranch_scc0 .Lmmpq4w4m8_zdone
  s_sub_u32    s65, s65, s71
  s_add_u32    s64, s64, 1
  s_branch .Lmmpq4w4m8_zdiv
.Lmmpq4w4m8_zdone:
  s_mul_i32    s62, s64, s68
  s_mul_hi_u32 s63, s64, s68
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
.Lmmpq4w4m8_noz:

  ; dst_va += m0 * dst_nb1 + r0 * 4
  s_mul_i32    s62, s30, s26
  s_mul_hi_u32 s63, s30, s26
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  ; Per-wave x_ptr_a = src1 + (m0 + wave_id) * nb11, x_ptr_b = src1 + (m0 + wave_id + 4) * nb11
  s_add_u32    s64, s30, s72
  s_mul_i32    s62, s64, s21
  s_mul_hi_u32 s63, s64, s21
  s_add_u32    s32, s10, s62
  s_addc_u32   s33, s11, s63
  s_lshl_b32   s62, s21, 2
  s_lshr_b32   s63, s21, 30
  s_add_u32    s34, s32, s62
  s_addc_u32   s35, s33, s63

  ; Clamped row0/row1 weight ptrs (barrier-safe if N % 8 != 0)
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s10, s8,  s62
  s_addc_u32   s11, s9,  s63
  s_min_u32    s65, s28, s64
  s_mul_i32    s62, s65, s20
  s_mul_hi_u32 s63, s65, s20
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
)ASM";
    emit_pq4_1_q8_m8_wg128_body(s, ".Lmmpq4w4m8_", false);
}


inline void append_mul_mat_wmma_128x128_pq4_1(std::string & s, bool is_gfx12 = false) {
    const std::string pfx = ".Lw128pq4_";
    s += R"ASM(
.kernel mul_mat_wmma_128x128_pq4_1
  .workgroup_id x y z
  .vgprs 128
  .sgprs 52
  .lds 32768
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v125, v0                  ; save tid (0..255)
  s_mov_b32   s28, s4                     ; save wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0(PQ4_1), src1(F16 x_rot)
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; K, N
  s_load_b128 s[12:15], s[0:1], 0x20      ; M, nb01, nb11, nb1
  s_load_b128 s[24:27], s[0:1], 0x30      ; nb02, nb12, nb2, ne2
  s_load_b128 s[36:39], s[0:1], 0x40      ; nb03, nb13, nb3, pad1
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s31, 0                     ; i3 = 0
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lw128pq4_z4d_done
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lw128pq4_z4d_done
  v_cvt_f32_u32_e32 v1, s28
  v_cvt_f32_u32_e32 v2, s27
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s31, v1
  s_mul_i32         s29, s31, s27
  s_cmp_gt_u32      s29, s28
  s_cbranch_scc0    .Lw128pq4_z4d_lo
  s_sub_u32         s31, s31, 1
  s_sub_u32         s29, s29, s27
.Lw128pq4_z4d_lo:
  s_sub_u32         s28, s28, s29
  s_cmp_ge_u32      s28, s27
  s_cbranch_scc0    .Lw128pq4_z4d_done
  s_add_u32         s31, s31, 1
  s_sub_u32         s28, s28, s27
.Lw128pq4_z4d_done:
  s_mul_i32    s29, s28, s24
  s_mul_hi_u32 s30, s28, s24
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s31, s36
  s_mul_hi_u32 s30, s31, s36
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s28, s25
  s_mul_hi_u32 s30, s28, s25
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s31, s37
  s_mul_hi_u32 s30, s31, s37
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s28, s26
  s_mul_hi_u32 s30, s28, s26
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30
  s_mul_i32    s29, s31, s38
  s_mul_hi_u32 s30, s31, s38
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30

  ; Smart wg_x + 2D L2/MALL tile swizzle:
  ;   pad1(s39)==0 -> m_fast (wg_x=m_tile, wg_y=n_tile)
  ;   pad1(s39)==1 -> n_fast (wg_x=n_tile, wg_y=m_tile)
  ;   pad1(s39)==2 -> G=4 2D swizzle (in_strip = (wg_y&3)*n_tiles + wg_x; n=in_strip>>2; m=(wg_y&~3)|(in_strip&3))
  ;   pad1(s39)==3 -> G=8 2D swizzle (in_strip = (wg_y&7)*n_tiles + wg_x; n=in_strip>>3; m=(wg_y&~7)|(in_strip&7))
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc1 .Lw128pq4_mfast
  s_cmp_eq_u32 s39, 2
  s_cbranch_scc1 .Lw128pq4_swz4
  s_cmp_eq_u32 s39, 3
  s_cbranch_scc1 .Lw128pq4_swz8
  s_lshl_b32   s16, s2, 7                 ; n_base = wg_x * 128
  s_lshl_b32   s17, s3, 7                 ; m_base = wg_y * 128
  s_branch .Lw128pq4_gdone
.Lw128pq4_swz4:
  s_add_u32    s28, s11, 127
  s_lshr_b32   s28, s28, 7                ; n_tiles
  s_and_b32    s29, s3, 3                 ; wg_y & 3
  s_mul_i32    s29, s29, s28
  s_add_u32    s29, s29, s2               ; in_strip
  s_lshr_b32   s30, s29, 2                ; new n_tile
  s_and_b32    s31, s29, 3                ; new m_sub
  s_and_b32    s28, s3, 0xfffffffc
  s_or_b32     s31, s28, s31              ; new m_tile
  s_lshl_b32   s16, s30, 7
  s_lshl_b32   s17, s31, 7
  s_branch .Lw128pq4_gdone
.Lw128pq4_swz8:
  s_add_u32    s28, s11, 127
  s_lshr_b32   s28, s28, 7                ; n_tiles
  s_and_b32    s29, s3, 7                 ; wg_y & 7
  s_mul_i32    s29, s29, s28
  s_add_u32    s29, s29, s2               ; in_strip
  s_lshr_b32   s30, s29, 3                ; new n_tile
  s_and_b32    s31, s29, 7                ; new m_sub
  s_and_b32    s28, s3, 0xfffffff8
  s_or_b32     s31, s28, s31              ; new m_tile
  s_lshl_b32   s16, s30, 7
  s_lshl_b32   s17, s31, 7
  s_branch .Lw128pq4_gdone
.Lw128pq4_mfast:
  s_lshl_b32   s16, s3, 7                 ; n_base = wg_y * 128
  s_lshl_b32   s17, s2, 7                 ; m_base = wg_x * 128
.Lw128pq4_gdone:
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zbuf[32];
        std::snprintf(zbuf, sizeof(zbuf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zbuf;
    }
    s += R"ASM(
  ; 32 KiB double-buffered LDS, stride = 64 B with 0-bank-conflict XOR swizzle
  v_lshrrev_b32_e32 v64, 1,  v125         ; lr (0..127)
  v_and_b32_e32     v65, 1,  v125         ; lk (0 or 1)
  v_and_b32_e32     v66, 1,  v64
  v_bfe_u32         v67, v64, 1, 2
  v_xor_b32_e32     v66, v66, v67         ; swiz(lr)
  v_lshlrev_b32_e32 v67, 1,  v65          ; lk * 2
  v_xor_b32_e32     v67, v67, v66         ; c0_swiz
  v_lshlrev_b32_e32 v67, 4,  v67          ; c0_swiz * 16
  v_lshlrev_b32_e32 v66, 6,  v64          ; lr * 64
  v_add_nc_u32_e32  v124, v66, v67        ; lds_w0
  v_xor_b32_e32     v117, 16,  v124       ; lds_w1

  ; Wave WMMA LDS read offsets
  v_lshrrev_b32_e32 v68, 5,  v125         ; wave
  v_and_b32_e32     v69, 3,  v68          ; wx (0..3)
  v_lshrrev_b32_e32 v70, 2,  v68          ; wy (0..1)
  v_and_b32_e32     v71, 15, v125         ; lane16
  v_and_b32_e32     v66, 1,  v71
  v_bfe_u32         v67, v71, 1, 2
  v_xor_b32_e32     v66, v66, v67
  v_lshlrev_b32_e32 v66, 4,  v66
)ASM";
    if (is_gfx12) {
        s += "  v_bfe_u32         v67, v125, 4, 1\n"
             "  v_lshlrev_b32_e32 v67, 4,  v67\n"
             "  v_xor_b32_e32     v66, v66, v67\n";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v69, 5,  v69
  v_add_nc_u32_e32  v69, v69, v71
  v_lshlrev_b32_e32 v69, 6,  v69
  v_add_nc_u32_e32  v126, v69, v66        ; a_lds_r0
  v_xor_b32_e32     v120, 16,  v126       ; a_lds_r1
  v_xor_b32_e32     v122, 32,  v126       ; a_lds_r2
  v_xor_b32_e32     v123, 48,  v126       ; a_lds_r3
  v_lshlrev_b32_e32 v70, 6,  v70
  v_add_nc_u32_e32  v70, v70, v71
  v_lshlrev_b32_e32 v70, 6,  v70
  v_add_nc_u32_e32  v70, v70, v66
  v_add_nc_u32_e32  v127, 8192, v70       ; b_lds_r0
  v_xor_b32_e32     v121, 16,   v127      ; b_lds_r1
  v_xor_b32_e32     v118, 32,   v127      ; b_lds_r2
  v_xor_b32_e32     v119, 48,   v127      ; b_lds_r3

  ; Global row pointers for A (2 threads/row) and B (4 threads/row, 2 passes of 64 rows -> 100% coalesced 64B cache lines!)
  v_add_nc_u32_e32  v72, s16, v64
  v_cmp_gt_u32_e32  vcc_lo, s11, v72
  s_mov_b32         s32, vcc_lo           ; a_valid
  v_mul_lo_u32      v74, v72, s13
  v_mul_hi_u32      v75, v72, s13
  v_add_co_u32      v96, vcc_lo, s4, v74
  v_add_co_ci_u32_e32 v97, vcc_lo, s5, v75, vcc_lo

  ; B coalesced 4-threads/row setup: lr_b = tid>>2 (0..63), lk_b = tid&3 (0..3)
  v_lshrrev_b32_e32 v76, 2,  v125         ; lr_b (0..63)
  v_and_b32_e32     v77, 3,  v125         ; lk_b (0..3)
  v_and_b32_e32     v66, 1,  v76
  v_bfe_u32         v67, v76, 1, 2
  v_xor_b32_e32     v66, v66, v67         ; swiz(lr_b) == swiz(lr_b + 64)
  v_xor_b32_e32     v66, v77, v66         ; lk_b ^ swiz(lr_b)
  v_lshlrev_b32_e32 v66, 4,  v66          ; * 16
  v_lshlrev_b32_e32 v67, 6,  v76          ; lr_b * 64
  v_add_nc_u32_e32  v103, v67, v66        ; lds_b_w0 (pass0 @ +8192, pass1 @ +12288)
  v_add_nc_u32_e32  v73, s17, v76         ; m_global_lo = m_base + lr_b
  v_cmp_gt_u32_e32  vcc_lo, s12, v73
  s_mov_b32         s33, vcc_lo           ; b_valid_lo
  v_add_nc_u32_e32  v78, 64,  v73         ; m_global_hi = m_base + lr_b + 64
  v_cmp_gt_u32_e32  vcc_lo, s12, v78
  s_mov_b32         s43, vcc_lo           ; b_valid_hi
  v_mul_lo_u32      v74, v73, s14
  v_mul_hi_u32      v75, v73, s14
  v_lshlrev_b32_e32 v77, 4,   v77         ; lk_b * 16
  v_add_co_u32      v98, vcc_lo, s6, v74
  v_add_co_ci_u32_e32 v99, vcc_lo, s7, v75, vcc_lo
  v_add_co_u32      v98, vcc_lo, v98, v77 ; b_ptr0 = src1 + m_global_lo*nb11 + lk_b*16
  v_add_co_ci_u32_e32 v99, vcc_lo, 0, v99, vcc_lo
  s_lshl_b32        s23, s14, 6           ; 64 * nb11 (hi pass stride)

  s_mov_b32 s18, 0                        ; k_cur = 0 (step 128)
  s_mov_b32 s19, 0                        ; k_blk_off = 0 (step 66)
  s_mov_b32 s20, 0                        ; k_b_base = 0 (step 256)
  s_mov_b32 s22, 0                        ; wr_off = buf 0
  s_mov_b32 s34, 0x000f000f
  s_mov_b32 s35, 0x0c010c00
  s_mov_b32 s36, 0x0c030c02
  s_mov_b32 s37, 0xe408e408               ; packed f16x2(-1032.0, -1032.0)
  s_cmp_lt_u32 s18, s10
  s_cbranch_scc0 .Lw128pq4_store
)ASM";

    static const int kBSubOff[4] = { 0, 128, 64, 192 };

    auto emit_load_a = [&](const std::string & tag, bool load_dr, int qs_off) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  s_and_saveexec_b32 s40, s32\n"
            "  s_cbranch_execz %s%s_ask\n"
            "  v_add_co_u32     v80, vcc_lo, s19, v96\n"
            "  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v97, vcc_lo\n"
            "%s"
            "  v_and_b32_e32    v82, 1, v125\n"
            "  v_lshlrev_b32_e32 v82, 4, v82\n"
            "  v_add_co_u32     v80, vcc_lo, v80, v82\n"
            "  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v81, vcc_lo\n"
            "  global_load_b128 v[104:107], v[80:81], off offset:%d\n"
            "%s%s_ask:\n"
            "  s_mov_b32 exec_lo, s40\n",
            pfx.c_str(), tag.c_str(),
            load_dr ? "  global_load_u16  v100, v[80:81], off\n" : "",
            qs_off,
            pfx.c_str(), tag.c_str());
        s += buf;
    };

    auto emit_load_b = [&](const std::string & tag, int st) {
        char buf[1536];
        std::snprintf(buf, sizeof(buf),
            "  s_add_u32        s42, s20, %d\n"
            "  s_cmp_eq_u32     s33, -1\n"
            "  s_cbranch_scc1   %s%s_b0f\n"
            "  v_mov_b32_e32 v108, 0\n  v_mov_b32_e32 v109, 0\n  v_mov_b32_e32 v110, 0\n  v_mov_b32_e32 v111, 0\n"
            "  s_and_saveexec_b32 s40, s33\n"
            "  s_cbranch_execz %s%s_b0sk\n"
            "  v_add_co_u32     v80, vcc_lo, s42, v98\n"
            "  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v99, vcc_lo\n"
            "  global_load_b128 v[108:111], v[80:81], off\n"
            "%s%s_b0sk:\n"
            "  s_mov_b32 exec_lo, s40\n"
            "  s_branch %s%s_b1\n"
            "%s%s_b0f:\n"
            "  v_add_co_u32     v80, vcc_lo, s42, v98\n"
            "  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v99, vcc_lo\n"
            "  global_load_b128 v[108:111], v[80:81], off\n"
            "%s%s_b1:\n"
            "  s_add_u32        s44, s42, s23\n"
            "  s_cmp_eq_u32     s43, -1\n"
            "  s_cbranch_scc1   %s%s_b1f\n"
            "  v_mov_b32_e32 v112, 0\n  v_mov_b32_e32 v113, 0\n  v_mov_b32_e32 v114, 0\n  v_mov_b32_e32 v115, 0\n"
            "  s_and_saveexec_b32 s40, s43\n"
            "  s_cbranch_execz %s%s_b1sk\n"
            "  v_add_co_u32     v80, vcc_lo, s44, v98\n"
            "  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v99, vcc_lo\n"
            "  global_load_b128 v[112:115], v[80:81], off\n"
            "%s%s_b1sk:\n"
            "  s_mov_b32 exec_lo, s40\n"
            "  s_branch %s%s_bdn\n"
            "%s%s_b1f:\n"
            "  v_add_co_u32     v80, vcc_lo, s44, v98\n"
            "  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v99, vcc_lo\n"
            "  global_load_b128 v[112:115], v[80:81], off\n"
            "%s%s_bdn:\n",
            kBSubOff[st],
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str());
        s += buf;
    };

    auto emit_store_a = [&](const std::string & tag, int st, bool wait_a) {
        if (wait_a) {
            char wbuf[384];
            std::snprintf(wbuf, sizeof(wbuf),
                "  s_and_b32 s40, s33, s43\n"
                "  s_cmp_eq_u32 s40, -1\n"
                "  s_cbranch_scc0 %s%s_aw0\n"
                "  s_waitcnt vmcnt(2)\n"
                "  s_branch %s%s_awdn\n"
                "%s%s_aw0:\n"
                "  s_waitcnt vmcnt(0)\n"
                "%s%s_awdn:\n",
                pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
                pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str());
            s += wbuf;
        }
        const int hi = st & 1;
        char pre[768];
        std::snprintf(pre, sizeof(pre),
            "  s_cmp_eq_u32 s32, -1\n"
            "  s_cbranch_scc1 %s%s_afull\n"
            "  v_mov_b32_e32 v64, 0\n  v_mov_b32_e32 v65, 0\n  v_mov_b32_e32 v66, 0\n  v_mov_b32_e32 v67, 0\n"
            "  v_mov_b32_e32 v68, 0\n  v_mov_b32_e32 v69, 0\n  v_mov_b32_e32 v70, 0\n  v_mov_b32_e32 v71, 0\n"
            "%s%s_afull:\n"
            "  s_and_saveexec_b32 s40, s32\n"
            "  s_cbranch_execz %s%s_adq\n"
            "%s"
            "  v_mov_b32_e32 v78, 0x64006400\n",
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            (st == 0) ? "  v_lshl_or_b32 v101, v100, 16, v100\n  v_pk_mul_f16  v102, s37, v101\n" : "");
        s += pre;
        for (int w = 0; w < 4; ++w) {
            const int vq = 104 + w;
            const int vd = 64 + w * 2;
            char qbuf[768];
            if (hi == 0) {
                std::snprintf(qbuf, sizeof(qbuf),
                    "  v_perm_b32   v74, 0, v%d, s35\n"
                    "  v_perm_b32   v75, 0, v%d, s36\n"
                    "  v_and_or_b32 v74, v74, s34, v78\n"
                    "  v_and_or_b32 v75, v75, s34, v78\n"
                    "  v_pk_fma_f16 v%d, v74, v101, v102\n"
                    "  v_pk_fma_f16 v%d, v75, v101, v102\n",
                    vq, vq, vd, vd + 1);
            } else {
                std::snprintf(qbuf, sizeof(qbuf),
                    "  v_lshrrev_b32_e32 v76, 4, v%d\n"
                    "  v_perm_b32   v74, 0, v76, s35\n"
                    "  v_perm_b32   v75, 0, v76, s36\n"
                    "  v_and_or_b32 v74, v74, s34, v78\n"
                    "  v_and_or_b32 v75, v75, s34, v78\n"
                    "  v_pk_fma_f16 v%d, v74, v101, v102\n"
                    "  v_pk_fma_f16 v%d, v75, v101, v102\n",
                    vq, vd, vd + 1);
            }
            s += qbuf;
        }
        char stbuf[256];
        std::snprintf(stbuf, sizeof(stbuf),
            "%s%s_adq:\n"
            "  s_mov_b32 exec_lo, s40\n"
            "  v_add_nc_u32_e32 v80, s22, v124\n"
            "  v_add_nc_u32_e32 v81, s22, v117\n"
            "  ds_store_b128    v80, v[64:67] offset:0\n"
            "  ds_store_b128    v81, v[68:71] offset:0\n",
            pfx.c_str(), tag.c_str());
        s += stbuf;
    };

    auto emit_store_b = [&]() {
        s += "  s_waitcnt vmcnt(0)\n"
             "  v_add_nc_u32_e32 v80, s22, v103\n"
             "  ds_store_b128    v80, v[108:111] offset:8192\n"
             "  ds_store_b128    v80, v[112:115] offset:12288\n";
    };

    auto emit_wmma_step = [&]() {
        for (int kk = 0; kk < 2; ++kk) {
            const int ar0 = (kk == 0) ? 126 : 122;
            const int ar1 = (kk == 0) ? 120 : 123;
            const int br0 = (kk == 0) ? 127 : 118;
            const int br1 = (kk == 0) ? 121 : 119;
            char wbuf[1536];
            if (is_gfx12) {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[64:67], v%d offset:0\n"
                    "  ds_load_b128 v[72:75], v%d offset:1024\n"
                    "  ds_load_b128 v[80:83], v%d offset:0\n"
                    "  ds_load_b128 v[88:91], v%d offset:1024\n"
                    "  s_waitcnt lgkmcnt(1)\n"
                    "  v_wmma_f32_16x16x16_f16 v[0:7],   v[80:83], v[64:67], v[0:7]\n"
                    "  v_wmma_f32_16x16x16_f16 v[8:15],  v[80:83], v[72:75], v[8:15]\n"
                    "  ds_load_b128 v[80:83], v%d offset:2048\n"
                    "  s_waitcnt lgkmcnt(1)\n"
                    "  v_wmma_f32_16x16x16_f16 v[16:23], v[88:91], v[64:67], v[16:23]\n"
                    "  v_wmma_f32_16x16x16_f16 v[24:31], v[88:91], v[72:75], v[24:31]\n"
                    "  ds_load_b128 v[88:91], v%d offset:3072\n"
                    "  s_waitcnt lgkmcnt(1)\n"
                    "  v_wmma_f32_16x16x16_f16 v[32:39], v[80:83], v[64:67], v[32:39]\n"
                    "  v_wmma_f32_16x16x16_f16 v[40:47], v[80:83], v[72:75], v[40:47]\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[48:55], v[88:91], v[64:67], v[48:55]\n"
                    "  v_wmma_f32_16x16x16_f16 v[56:63], v[88:91], v[72:75], v[56:63]\n",
                    ar0, ar0, br0, br0, br0, br0);
            } else {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[64:67], v%d offset:0\n"
                    "  ds_load_b128 v[68:71], v%d offset:0\n"
                    "  ds_load_b128 v[72:75], v%d offset:1024\n"
                    "  ds_load_b128 v[76:79], v%d offset:1024\n"
                    "  ds_load_b128 v[80:83], v%d offset:0\n"
                    "  ds_load_b128 v[84:87], v%d offset:0\n"
                    "  ds_load_b128 v[88:91], v%d offset:1024\n"
                    "  ds_load_b128 v[92:95], v%d offset:1024\n"
                    "  s_waitcnt lgkmcnt(2)\n"
                    "  v_wmma_f32_16x16x16_f16 v[0:7],   v[80:87], v[64:71], v[0:7]\n"
                    "  v_wmma_f32_16x16x16_f16 v[8:15],  v[80:87], v[72:79], v[8:15]\n"
                    "  ds_load_b128 v[80:83], v%d offset:2048\n"
                    "  ds_load_b128 v[84:87], v%d offset:2048\n"
                    "  s_waitcnt lgkmcnt(2)\n"
                    "  v_wmma_f32_16x16x16_f16 v[16:23], v[88:95], v[64:71], v[16:23]\n"
                    "  v_wmma_f32_16x16x16_f16 v[24:31], v[88:95], v[72:79], v[24:31]\n"
                    "  ds_load_b128 v[88:91], v%d offset:3072\n"
                    "  ds_load_b128 v[92:95], v%d offset:3072\n"
                    "  s_waitcnt lgkmcnt(2)\n"
                    "  v_wmma_f32_16x16x16_f16 v[32:39], v[80:87], v[64:71], v[32:39]\n"
                    "  v_wmma_f32_16x16x16_f16 v[40:47], v[80:87], v[72:79], v[40:47]\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[48:55], v[88:95], v[64:71], v[48:55]\n"
                    "  v_wmma_f32_16x16x16_f16 v[56:63], v[88:95], v[72:79], v[56:63]\n",
                    ar0, ar1, ar0, ar1,
                    br0, br1, br0, br1,
                    br0, br1,
                    br0, br1);
            }
            s += wbuf;
        }
    };

    auto emit_swap = [&]() {
        s += "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n"
             "  s_xor_b32        s22, s22, s21\n"
             "  v_xor_b32_e32    v126, s21, v126\n"
             "  v_xor_b32_e32    v120, s21, v120\n"
             "  v_xor_b32_e32    v122, s21, v122\n"
             "  v_xor_b32_e32    v123, s21, v123\n"
             "  v_xor_b32_e32    v127, s21, v127\n"
             "  v_xor_b32_e32    v121, s21, v121\n"
             "  v_xor_b32_e32    v118, s21, v118\n"
             "  v_xor_b32_e32    v119, s21, v119\n";
    };

    // Prologue: load blk=0, st=0 into buf 0
    emit_load_a("p0", true, 2);
    emit_load_b("p0", 0);
    emit_store_a("p0", 0, true);
    emit_store_b();
    s += R"ASM(
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s22, 16384
  s_mov_b32 s21, 16384

.Lw128pq4_kloop:
)ASM";
    // 1-step-ahead A-prefetch pipeline: ALL 4 substeps overlap PQ4 dequant + ds_store with load_b!
    // st=0: load_b(1) + dequant_store_a(1) + load_a(qs_32..63) + wmma(0) + store_b(1) + swap
    emit_load_b("s0", 1);
    emit_store_a("s0", 1, false);
    emit_load_a("s0", false, 34);
    emit_wmma_step();
    emit_store_b();
    emit_swap();
    // st=1: load_b(2) + dequant_store_a(2) (qs_32..63 already ready!) + wmma(1) + store_b(2) + swap
    emit_load_b("s1", 2);
    emit_store_a("s1", 2, false);
    emit_wmma_step();
    emit_store_b();
    emit_swap();
    // st=2: load_b(3) + dequant_store_a(3) + advance K & prefetch next blk's dr+qs_0..31 + wmma(2) + store_b(3) + swap
    emit_load_b("s2", 3);
    emit_store_a("s2", 3, false);
    s += "  s_add_u32    s18, s18, 128\n"
         "  s_add_u32    s19, s19, 66\n"
         "  s_add_u32    s20, s20, 256\n"
         "  s_cmp_lt_u32 s18, s10\n"
         "  s_cbranch_scc0 .Lw128pq4_s2_nopf\n";
    emit_load_a("s2", true, 2);
    s += ".Lw128pq4_s2_nopf:\n";
    emit_wmma_step();
    emit_store_b();
    emit_swap();
    // st=3: if next_k < K, load_b(next,0) + dequant_store_a(next,0) (dr+qs already ready!) -> wmma(3) -> store_b -> swap
    s += "  s_cmp_lt_u32 s18, s10\n"
         "  s_cbranch_scc0 .Lw128pq4_s3_nopf\n";
    emit_load_b("s3", 0);
    emit_store_a("s3", 0, false);
    s += ".Lw128pq4_s3_nopf:\n";
    emit_wmma_step();
    s += "  s_cmp_lt_u32 s18, s10\n"
         "  s_cbranch_scc0 .Lw128pq4_store\n";
    emit_store_b();
    emit_swap();
    s += "  s_branch .Lw128pq4_kloop\n\n"
         ".Lw128pq4_store:\n"
         "  v_and_b32_e32     v64, 15, v125\n"
         "  v_bfe_u32         v65, v125, 4, 1\n"
         + std::string(is_gfx12 ? "  v_lshlrev_b32_e32 v65, 3,  v65\n" : "") +
         "  v_lshrrev_b32_e32 v66, 5,  v125\n"
         "  v_and_b32_e32     v67, 3,  v66\n"
         "  v_lshrrev_b32_e32 v66, 2,  v66\n"
         "  v_lshlrev_b32_e32 v67, 5,  v67\n"
         "  v_add_nc_u32_e32  v67, s16, v67\n"
         "  v_add_nc_u32_e32  v68, v67, v64\n"
         "  v_add_nc_u32_e32  v69, 16,  v68\n"
         "  v_lshlrev_b32_e32 v66, 6,  v66\n"
         "  v_add_nc_u32_e32  v66, s17, v66\n"
         "  v_add_nc_u32_e32  v70, v66, v65\n"
         "  ; Fast interior epilogue: when n_base+128 <= N && m_base+128 <= M, straight-line 64 stores with 1 base ptr!\n"
         "  s_add_u32    s40, s16, 128\n"
         "  s_cmp_le_u32 s40, s11\n"
         "  s_cbranch_scc0 .Lw128pq4_store_slow\n"
         "  s_add_u32    s40, s17, 128\n"
         "  s_cmp_le_u32 s40, s12\n"
         "  s_cbranch_scc0 .Lw128pq4_store_slow\n"
         "  v_mul_lo_u32     v73, v70, s15\n"
         "  v_mul_hi_u32     v74, v70, s15\n"
         "  v_lshlrev_b32_e32 v75, 2, v68\n"
         "  v_add_co_u32     v73, vcc_lo, v73, v75\n"
         "  v_add_co_ci_u32_e32 v74, vcc_lo, 0, v74, vcc_lo\n"
         "  v_add_co_u32     v75, vcc_lo, s8, v73\n"
         "  v_add_co_ci_u32_e32 v76, vcc_lo, s9, v74, vcc_lo\n"
         + std::string(is_gfx12 ? "  s_mov_b32        s41, s15\n  s_mul_i32        s42, s15, 9\n" : "  s_lshl_b32       s41, s15, 1\n");
    for (int sub_m = 0; sub_m < 4; ++sub_m) {
        const int c0_base = sub_m * 16;
        const int c1_base = sub_m * 16 + 8;
        for (int r = 0; r < 8; ++r) {
            const char * step_s = (is_gfx12 && r == 7) ? "s42" : "s41";
            char fbuf[256];
            std::snprintf(fbuf, sizeof(fbuf),
                "  global_store_b32 v[75:76], v%d, off offset:0\n"
                "  global_store_b32 v[75:76], v%d, off offset:64\n"
                "%s",
                c0_base + r, c1_base + r,
                (sub_m == 3 && r == 7) ? "" :
                (std::string("  v_add_co_u32     v75, vcc_lo, ") + step_s + ", v75\n"
                 "  v_add_co_ci_u32_e32 v76, vcc_lo, 0, v76, vcc_lo\n").c_str());
            s += fbuf;
        }
    }
    s += "  s_endpgm\n.Lw128pq4_store_slow:\n";
    for (int sub_m = 0; sub_m < 4; ++sub_m) {
        const int c0_base = sub_m * 16;
        const int c1_base = sub_m * 16 + 8;
        for (int r = 0; r < 8; ++r) {
            std::string rlbl = pfx + "st_" + std::to_string(sub_m) + "_" + std::to_string(r);
            char sbuf[1536];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v72, %d, v70\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s12, v72\n"
                "  s_and_saveexec_b32 s40, vcc_lo\n"
                "  s_cbranch_execz %s_sk\n"
                "  v_mul_lo_u32     v73, v72, s15\n"
                "  v_mul_hi_u32     v74, v72, s15\n"
                "  v_add_co_u32     v75, vcc_lo, s8, v73\n"
                "  v_add_co_ci_u32_e32 v76, vcc_lo, s9, v74, vcc_lo\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v68\n"
                "  s_and_saveexec_b32 s41, vcc_lo\n"
                "  v_lshlrev_b32_e32 v73, 2, v68\n"
                "  v_add_co_u32     v77, vcc_lo, v75, v73\n"
                "  v_add_co_ci_u32_e32 v78, vcc_lo, 0, v76, vcc_lo\n"
                "  global_store_b32 v[77:78], v%d, off\n"
                "  s_mov_b32 exec_lo, s41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v69\n"
                "  s_and_saveexec_b32 s41, vcc_lo\n"
                "  v_lshlrev_b32_e32 v73, 2, v69\n"
                "  v_add_co_u32     v77, vcc_lo, v75, v73\n"
                "  v_add_co_ci_u32_e32 v78, vcc_lo, 0, v76, vcc_lo\n"
                "  global_store_b32 v[77:78], v%d, off\n"
                "  s_mov_b32 exec_lo, s41\n"
                "%s_sk:\n"
                "  s_mov_b32 exec_lo, s40\n",
                sub_m * 16 + (is_gfx12 ? r : r * 2), rlbl.c_str(), c0_base + r, c1_base + r, rlbl.c_str());
            s += sbuf;
        }
    }
    s += "  s_endpgm\n.end_kernel\n\n";
}


inline void append_mul_mat_id_wmma_pq4_1_t32_ext(std::string & s, const char * name, int mode = 0, bool is_gfx12 = false) {
    const bool fused_wsum = (mode == 1);
    const bool fused_glu  = (mode == 2);
    const std::string pfx = std::string(".L") + name + "_";
    char hbuf[256];
    std::snprintf(hbuf, sizeof(hbuf),
        "\n.kernel %s\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 88\n"
        "  .sgprs %d\n"
        "  .lds 15488\n"
        "  .kernarg_size %d\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 %d\n\n",
        name, fused_glu ? 64 : 60, fused_glu ? 96 : 80, fused_glu ? 96 : 80);
    s += hbuf;
    if (fused_glu) {
        s += R"ASM(  v_mov_b32_e32 v63, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va[8:9], up_va[10:11]
  s_load_b64  s[58:59], s[0:1], 0x10      ; src1 (F16 x_rot!)
  s_load_b64  s[12:13], s[0:1], 0x18      ; plan32_va
  s_load_b64  s[14:15], s[0:1], 0x20      ; dst
  s_load_b128 s[16:19], s[0:1], 0x28      ; K, N, n_expert, n_x(|skip_zero)
  s_load_b64  s[20:21], s[0:1], 0x38      ; nb_g1, nb_g2
  s_load_b64  s[44:45], s[0:1], 0x40      ; nb_u1, nb_u2
  s_load_b64  s[22:23], s[0:1], 0x48      ; nb11 (F16), nb12 (F16)
  s_load_b64  s[24:25], s[0:1], 0x50      ; ids_nb0, ids_nb1
  s_load_b64  s[26:27], s[0:1], 0x58      ; dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 5                 ; n_base = wg_x * 32
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 )ASM" + pfx + "exit\n";
    } else {
        s += R"ASM(  v_mov_b32_e32 v63, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (F16 x_rot!)
  s_load_b128 s[12:15], s[0:1], 0x10      ; plan32_va, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (elems, mult of 128), N, n_expert, n_x(|skip_zero)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11 (F16), nb12 (F16)
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 )ASM" + pfx + "exit\n";
    }
    s += R"ASM(
  ; task_base = plan32_va + wg_z * 136 -> s[12:13]
  s_mul_i32    s31, s4, 136
  s_mul_hi_u32 s32, s4, 136
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b64   s[28:29], s[12:13], 0x0    ; s28 = expert, s29 = cnt (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; Cache sh_pairs[0..cnt-1] into LDS 15360..15487
  v_cmp_gt_u32_e32 vcc_lo, s29, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(pairs_done
  v_lshlrev_b32_e32 v40, 2, v63
  v_add_nc_u32_e32  v41, 8, v40
  global_load_b32   v42, v41, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v40, v42 offset:15360
)ASM" + pfx + R"ASM(pairs_done:
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_lshr_b32   s37, s19, 31               ; skip_zero flag
  s_and_b32    s19, s19, 0x3fffffff       ; real n_x
  s_cmp_ge_u32 s28, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(eok
)ASM" + (fused_wsum ? ("  s_branch " + pfx + "exit\n") : ("  s_cmp_eq_u32 s37, 0\n  s_cbranch_scc1 " + pfx + "zero\n  s_branch " + pfx + "exit\n")) + pfx + R"ASM(eok:

  ; src0_exp = src0 + expert * nb02 -> s[8:9]
  s_mul_i32    s31, s28, s21
  s_mul_hi_u32 s32, s28, s21
  s_add_u32    s8,  s8,  s31
  s_addc_u32   s9,  s9,  s32
)ASM";
    if (fused_glu) {
        s += "  s_mul_i32    s31, s28, s45\n"
             "  s_mul_hi_u32 s32, s28, s45\n"
             "  s_add_u32    s10, s10, s31\n"
             "  s_addc_u32   s11, s11, s32\n";
    }
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced 32 rows x 4 lanes/row loader (BK=32, 2 W passes + 1 X pass)
  v_lshrrev_b32_e32 v40, 2, v63           ; load_row (0..31)
  v_and_b32_e32     v41, 3, v63           ; load_k8  (0..3)
  v_lshlrev_b32_e32 v48, 3, v41           ; lk * 8 (0, 8, 16, 24)
  v_lshlrev_b32_e32 v53, 4, v41           ; lk * 16 (F16 byte offset in X)

  ; W row pointers for p=0 and p=1
  v_add_nc_u32_e32  v58, s34, v40
  v_cmp_gt_u32_e32  vcc_lo, s17, v58
  s_mov_b32         s46, vcc_lo           ; w0_valid
  v_mul_lo_u32      v56, v58, s20
  v_mul_hi_u32      v57, v58, s20
  v_add_co_u32      v42, vcc_lo, s8, v56
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v57, vcc_lo
)ASM";
    if (fused_glu) {
        s += "  s_mov_b32         s47, s46\n"
             "  v_mul_lo_u32      v56, v58, s44\n"
             "  v_mul_hi_u32      v57, v58, s44\n"
             "  v_add_co_u32      v46, vcc_lo, s10, v56\n"
             "  v_add_co_ci_u32_e32 v47, vcc_lo, s11, v57, vcc_lo\n";
    } else {
        s += "  v_add_nc_u32_e32  v59, 32, v58\n"
             "  v_cmp_gt_u32_e32  vcc_lo, s17, v59\n"
             "  s_mov_b32         s47, vcc_lo\n"
             "  s_mul_i32         s30, s20, 32\n"
             "  s_mul_hi_u32      s31, s20, 32\n"
             "  v_add_co_u32      v46, vcc_lo, s30, v42\n"
             "  v_add_co_ci_u32_e32 v47, vcc_lo, s31, v43, vcc_lo\n";
    }
    s += R"ASM(
  ; LDS write offsets (80 B row stride, 7680 B/buf)
  v_mul_lo_u32      v49, v40, 80
  v_add_nc_u32_e32  v49, v49, v53
  v_add_nc_u32_e32  v50, 5120, v49

  ; Precompute x_ptr (t = load_row, 0..31) in v[44:45], x_valid in s48
)ASM";
    s += fused_glu ? "  v_mov_b32_e32     v44, s58\n  v_mov_b32_e32     v45, s59\n"
                   : "  v_mov_b32_e32     v44, s10\n  v_mov_b32_e32     v45, s11\n";
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s29, v40
  s_mov_b32         s48, vcc_lo
  s_and_saveexec_b32 s35, s48
  s_cbranch_execz )ASM" + pfx + R"ASM(xp_dn
  v_lshlrev_b32_e32 v55, 2, v40
  ds_load_b32       v55, v55 offset:15360
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v58, 255, v55
  v_mul_lo_u32      v59, v56, s23
  v_mul_hi_u32      v60, v56, s23
  v_add_co_u32      v44, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v60, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(xp_dn
  v_mul_lo_u32      v59, v58, s22
  v_mul_hi_u32      v60, v58, s22
  v_add_co_u32      v44, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v60, vcc_lo
)ASM" + pfx + R"ASM(xp_dn:
  s_mov_b32 exec_lo, s35

  ; Wave WMMA LDS read offsets (80 B row stride)
  v_and_b32_e32     v55, 15, v63
  v_lshrrev_b32_e32 v56, 5,  v63
)ASM";
    if (fused_glu) {
        s += "  v_and_b32_e32     v57, 1,  v56\n"
             "  v_lshrrev_b32_e32 v58, 1,  v56\n"
             "  v_lshlrev_b32_e32 v57, 4,  v57\n"
             "  v_add_nc_u32_e32  v57, v57, v55\n"
             "  v_mul_lo_u32      v51, v57, 80\n"
             "  v_lshlrev_b32_e32 v58, 4,  v58\n"
             "  v_add_nc_u32_e32  v58, v58, v55\n"
             "  v_mul_lo_u32      v52, v58, 80\n"
             "  v_add_nc_u32_e32  v52, 5120, v52\n";
    } else {
        s += "  v_lshlrev_b32_e32 v56, 4,  v56\n"
             "  v_add_nc_u32_e32  v56, v56, v55\n"
             "  v_mul_lo_u32      v51, v56, 80\n"
             "  v_mul_lo_u32      v52, v55, 80\n"
             "  v_add_nc_u32_e32  v52, 5120, v52\n";
    }
    if (is_gfx12) {
        s += "  v_bfe_u32         v59, v63, 4, 1\n"
             "  v_lshlrev_b32_e32 v59, 4,  v59\n"
             "  v_add_nc_u32_e32  v51, v51, v59\n"
             "  v_add_nc_u32_e32  v52, v52, v59\n";
    }
    s += "  v_mov_b32_e32 v54, 0x64006400\n"
         "  s_mov_b32     s50, 0x000f000f\n"
         "  s_mov_b32     s51, 0xe408e408\n"
         "  s_mov_b32     s53, 0x0c010c00\n"
         "  s_mov_b32     s54, 0x0c030c02\n"
         "  s_mov_b32     s32, 0\n"
         "  s_mov_b32     s33, 0\n"
         "  s_mov_b32     s38, 0\n"
         "  s_mov_b32     s39, 0\n"
         "  s_cmp_lt_u32  s32, s16\n"
         "  s_cbranch_scc0 " + pfx + "store\n";

    static const int kXSubOff[4] = { 0, 128, 64, 192 };

    auto emit_load_w = [&](const std::string & tag, int st) {
        if ((st & 1) != 0) return; // st=1,3 reuse cached dr + qs!
        const bool load_dr = (st == 0);
        const int qs_off = (st == 0) ? 2 : 34;
        for (int p = 0; p < 2; ++p) {
            const int sm   = (p == 0) ? 46 : 47;
            const int vp   = (p == 0) ? 42 : 46;
            const int vdr  = (p == 0) ? 64 : 68;
            const int vqs  = (p == 0) ? 72 : 74;
            char lbuf[768];
            std::snprintf(lbuf, sizeof(lbuf),
                "  s_and_saveexec_b32 s35, s%d\n"
                "  s_cbranch_execz %s%s_w%dsk\n"
                "  v_add_co_u32     v58, vcc_lo, s33, v%d\n"
                "  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v%d, vcc_lo\n"
                "%s"
                "  v_add_co_u32     v58, vcc_lo, v58, v48\n"
                "  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v59, vcc_lo\n"
                "  global_load_b64  v[%d:%d], v[58:59], off offset:%d\n"
                "%s%s_w%dsk:\n"
                "  s_mov_b32 exec_lo, s35\n",
                sm, pfx.c_str(), tag.c_str(), p, vp, vp + 1,
                load_dr ? (std::string("  global_load_u16  v") + std::to_string(vdr) + ", v[58:59], off\n").c_str() : "",
                vqs, vqs + 1, qs_off, pfx.c_str(), tag.c_str(), p);
            s += lbuf;
        }
    };

    auto emit_load_x = [&](const std::string & tag, int st) {
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v80, 0\n  v_mov_b32_e32 v81, 0\n  v_mov_b32_e32 v82, 0\n  v_mov_b32_e32 v83, 0\n"
            "  s_and_saveexec_b32 s35, s48\n"
            "  s_cbranch_execz %s%s_xsk\n"
            "  s_add_u32        s41, s38, %d\n"
            "  v_add_nc_u32_e32 v60, s41, v53\n"
            "  v_add_co_u32     v58, vcc_lo, v44, v60\n"
            "  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v45, vcc_lo\n"
            "  global_load_b128 v[80:83], v[58:59], off\n"
            "%s%s_xsk:\n"
            "  s_mov_b32 exec_lo, s35\n",
            pfx.c_str(), tag.c_str(), kXSubOff[st], pfx.c_str(), tag.c_str());
        s += buf;
    };

    auto emit_store_wx = [&](const std::string & tag, int st) {
        s += "  s_waitcnt vmcnt(0)\n"
             "  v_add_nc_u32_e32 v60, s39, v49\n";
        const int hi = st & 1;
        for (int p = 0; p < 2; ++p) {
            const int sm  = (p == 0) ? 46 : 47;
            const int vdr = (p == 0) ? 64 : 68;
            const int vqs = (p == 0) ? 72 : 74;
            char pre[512];
            std::snprintf(pre, sizeof(pre),
                "  v_mov_b32_e32 v28, 0\n  v_mov_b32_e32 v29, 0\n  v_mov_b32_e32 v30, 0\n  v_mov_b32_e32 v31, 0\n"
                "  s_and_saveexec_b32 s35, s%d\n"
                "  s_cbranch_execz %s%s_dq%d\n"
                "%s",
                sm, pfx.c_str(), tag.c_str(), p,
                (st == 0) ? (std::string("  v_lshl_or_b32 v") + std::to_string(vdr) + ", v" + std::to_string(vdr) + ", 16, v" + std::to_string(vdr) + "\n").c_str() : "");
            s += pre;
            for (int half = 0; half < 2; ++half) {
                const int rqs = vqs + half;
                const int vd  = 28 + half * 2;
                char qbuf[768];
                if (hi == 0) {
                    std::snprintf(qbuf, sizeof(qbuf),
                        "  v_perm_b32   v24, 0, v%d, s53\n"
                        "  v_perm_b32   v25, 0, v%d, s54\n"
                        "  v_and_or_b32 v24, v24, s50, v54\n"
                        "  v_and_or_b32 v25, v25, s50, v54\n"
                        "  v_pk_add_f16 v24, v24, s51\n"
                        "  v_pk_add_f16 v25, v25, s51\n"
                        "  v_pk_mul_f16 v%d, v24, v%d\n"
                        "  v_pk_mul_f16 v%d, v25, v%d\n",
                        rqs, rqs, vd, vdr, vd + 1, vdr);
                } else {
                    std::snprintf(qbuf, sizeof(qbuf),
                        "  v_lshrrev_b32_e32 v26, 4, v%d\n"
                        "  v_perm_b32   v24, 0, v26, s53\n"
                        "  v_perm_b32   v25, 0, v26, s54\n"
                        "  v_and_or_b32 v24, v24, s50, v54\n"
                        "  v_and_or_b32 v25, v25, s50, v54\n"
                        "  v_pk_add_f16 v24, v24, s51\n"
                        "  v_pk_add_f16 v25, v25, s51\n"
                        "  v_pk_mul_f16 v%d, v24, v%d\n"
                        "  v_pk_mul_f16 v%d, v25, v%d\n",
                        rqs, vd, vdr, vd + 1, vdr);
                }
                s += qbuf;
            }
            char dn[160];
            std::snprintf(dn, sizeof(dn),
                "%s%s_dq%d:\n"
                "  s_mov_b32 exec_lo, s35\n"
                "  ds_store_b128 v60, v[28:31] offset:%d\n",
                pfx.c_str(), tag.c_str(), p, p * 2560);
            s += dn;
        }
        s += "  v_add_nc_u32_e32 v60, s39, v50\n"
             "  ds_store_b128 v60, v[80:83] offset:0\n";
    };

    auto emit_wmma = [&](const std::string & tag) {
        for (int kk = 0; kk < 2; ++kk) {
            const int off = kk * 32;
            char wbuf[1024];
            if (fused_glu) {
                if (is_gfx12) {
                    std::snprintf(wbuf, sizeof(wbuf),
                        "  ds_load_b128 v[16:19], v51 offset:%d\n"
                        "  ds_load_b128 v[24:27], v52 offset:%d\n"
                        "  ds_load_b128 v[32:35], v51 offset:%d\n"
                        "  s_waitcnt lgkmcnt(1)\n"
                        "  v_wmma_f32_16x16x16_f16 v[0:7],  v[24:27], v[16:19], v[0:7]\n"
                        "  s_waitcnt lgkmcnt(0)\n"
                        "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:27], v[32:35], v[8:15]\n",
                        off, off, 2560 + off);
                } else {
                    std::snprintf(wbuf, sizeof(wbuf),
                        "  ds_load_b128 v[16:19], v51 offset:%d\n"
                        "  ds_load_b128 v[20:23], v51 offset:%d\n"
                        "  ds_load_b128 v[24:27], v52 offset:%d\n"
                        "  ds_load_b128 v[28:31], v52 offset:%d\n"
                        "  ds_load_b128 v[32:35], v51 offset:%d\n"
                        "  ds_load_b128 v[36:39], v51 offset:%d\n"
                        "  s_waitcnt lgkmcnt(2)\n"
                        "  v_wmma_f32_16x16x16_f16 v[0:7],  v[24:31], v[16:23], v[0:7]\n"
                        "  s_waitcnt lgkmcnt(0)\n"
                        "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:31], v[32:39], v[8:15]\n",
                        off, off + 16, off, off + 16, 2560 + off, 2560 + off + 16);
                }
            } else {
                if (is_gfx12) {
                    std::snprintf(wbuf, sizeof(wbuf),
                        "  ds_load_b128 v[16:19], v51 offset:%d\n"
                        "  ds_load_b128 v[24:27], v52 offset:%d\n"
                        "  s_cmp_gt_u32 s29, 16\n"
                        "  s_cbranch_scc0 %s%s_kk1_%d\n"
                        "  ds_load_b128 v[32:35], v52 offset:%d\n"
                        "  s_waitcnt lgkmcnt(1)\n"
                        "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                        "  s_waitcnt lgkmcnt(0)\n"
                        "  v_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[16:19], v[8:15]\n"
                        "  s_branch %s%s_kk_%d\n"
                        "%s%s_kk1_%d:\n"
                        "  s_waitcnt lgkmcnt(0)\n"
                        "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                        "%s%s_kk_%d:\n",
                        off, off, pfx.c_str(), tag.c_str(), kk,
                        1280 + off, pfx.c_str(), tag.c_str(), kk,
                        pfx.c_str(), tag.c_str(), kk, pfx.c_str(), tag.c_str(), kk);
                } else {
                    std::snprintf(wbuf, sizeof(wbuf),
                        "  ds_load_b128 v[16:19], v51 offset:%d\n"
                        "  ds_load_b128 v[20:23], v51 offset:%d\n"
                        "  ds_load_b128 v[24:27], v52 offset:%d\n"
                        "  ds_load_b128 v[28:31], v52 offset:%d\n"
                        "  s_cmp_gt_u32 s29, 16\n"
                        "  s_cbranch_scc0 %s%s_kk1_%d\n"
                        "  ds_load_b128 v[32:35], v52 offset:%d\n"
                        "  ds_load_b128 v[36:39], v52 offset:%d\n"
                        "  s_waitcnt lgkmcnt(2)\n"
                        "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n"
                        "  s_waitcnt lgkmcnt(0)\n"
                        "  v_wmma_f32_16x16x16_f16 v[8:15], v[32:39], v[16:23], v[8:15]\n"
                        "  s_branch %s%s_kk_%d\n"
                        "%s%s_kk1_%d:\n"
                        "  s_waitcnt lgkmcnt(0)\n"
                        "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n"
                        "%s%s_kk_%d:\n",
                        off, off + 16, off, off + 16, pfx.c_str(), tag.c_str(), kk,
                        1280 + off, 1280 + off + 16, pfx.c_str(), tag.c_str(), kk,
                        pfx.c_str(), tag.c_str(), kk, pfx.c_str(), tag.c_str(), kk);
                }
            }
            s += wbuf;
        }
    };

    auto emit_swap = [&]() {
        s += "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n"
             "  s_sub_u32        s39, 7680, s39\n"
             "  v_add_nc_u32_e32 v51, s40,  v51\n"
             "  v_add_nc_u32_e32 v52, s40,  v52\n"
             "  s_sub_i32        s40, 0,    s40\n";
    };

    // Prologue: load blk=0, st=0 into buf 0
    emit_load_w("p0", 0);
    emit_load_x("p0", 0);
    emit_store_wx("p0", 0);
    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n"
         "  s_mov_b32 s39, 7680\n"
         "  s_mov_b32 s40, 7680\n\n"
         + pfx + "kloop:\n";
    for (int st = 0; st < 3; ++st) {
        const std::string tag = "s" + std::to_string(st);
        emit_load_w(tag, st + 1);
        emit_load_x(tag, st + 1);
        emit_wmma(tag);
        emit_store_wx(tag, st + 1);
        emit_swap();
    }
    // Stage 3: advance to next PQ4_1 block (128 elems, 66 B weight, 256 B F16 X)
    s += "  s_add_u32    s32, s32, 128\n"
         "  s_add_u32    s33, s33, 66\n"
         "  s_add_u32    s38, s38, 256\n"
         "  s_cmp_lt_u32 s32, s16\n"
         "  s_cbranch_scc0 " + pfx + "s3_nopf\n";
    emit_load_w("s3", 0);
    emit_load_x("s3", 0);
    s += pfx + "s3_nopf:\n";
    emit_wmma("s3");
    s += "  s_cmp_lt_u32 s32, s16\n"
         "  s_cbranch_scc0 " + pfx + "store\n";
    emit_store_wx("s3", 0);
    emit_swap();
    s += "  s_branch " + pfx + "kloop\n\n"
         + pfx + "store:\n";
    if (fused_glu) {
        s += "  v_and_b32_e32     v40, 15, v63\n"
             "  v_lshrrev_b32_e32 v41, 5,  v63\n"
             "  v_and_b32_e32     v42, 1,  v41\n"
             "  v_lshrrev_b32_e32 v43, 1,  v41\n"
             "  v_lshlrev_b32_e32 v42, 4,  v42\n"
             "  v_add_nc_u32_e32  v40, v40, v42\n"
             "  v_add_nc_u32_e32  v40, s34, v40\n"
             "  v_bfe_u32         v41, v63, 4, 1\n"
             + std::string(is_gfx12 ? "  v_lshlrev_b32_e32 v41, 3,  v41\n" : "") +
             "  v_lshlrev_b32_e32 v43, 4,  v43\n"
             "  v_add_nc_u32_e32  v41, v41, v43\n";
    } else {
        s += "  v_and_b32_e32     v40, 15, v63\n"
             "  v_lshrrev_b32_e32 v41, 5,  v63\n"
             "  v_lshlrev_b32_e32 v41, 4,  v41\n"
             "  v_add_nc_u32_e32  v40, v40, v41\n"
             "  v_add_nc_u32_e32  v40, s34, v40\n"
             "  v_bfe_u32         v41, v63, 4, 1\n"
             + std::string(is_gfx12 ? "  v_lshlrev_b32_e32 v41, 3,  v41\n" : "");
    }
    s += "  v_cmp_gt_u32_e32 vcc_lo, s17, v40\n"
         "  s_and_saveexec_b32 s35, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n"
         "  v_lshlrev_b32_e32 v42, 2, v40\n";
    const int n_st_rows = fused_glu ? 8 : 16;
    for (int r = 0; r < n_st_rows; ++r) {
        const int r_off = is_gfx12 ? ((r / 8) * 16 + (r % 8)) : (r * 2);
        char sbuf[1536];
        if (fused_glu) {
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
                "  s_and_saveexec_b32 s36, vcc_lo\n"
                "  s_cbranch_execz %ssk_%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:15360\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  v_mul_lo_u32      v47, v45, s27\n"
                "  v_mul_hi_u32      v48, v45, s27\n"
                "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s26\n"
                "  v_mul_hi_u32      v48, v46, s26\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  v_mul_f32_e32     v53, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32     v53, v53\n"
                "  v_add_f32_e32     v53, 1.0, v53\n"
                "  v_rcp_f32_e32     v53, v53\n"
                "  v_mul_f32_e32     v53, v%d, v53\n"
                "  v_mul_f32_e32     v53, v53, v%d\n"
                "  global_store_b32  v[49:50], v53, off\n"
                "%ssk_%d:\n"
                "  s_mov_b32 exec_lo, s36\n",
                r_off, pfx.c_str(), r, r, r, 8 + r, pfx.c_str(), r);
        } else if (fused_wsum) {
            std::snprintf(sbuf, sizeof(sbuf),
                "%s"
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
                "  s_and_saveexec_b32 s36, vcc_lo\n"
                "  s_cbranch_execz %ssk_%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:15360\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  v_mul_lo_u32      v47, v45, s26\n"
                "  v_mul_hi_u32      v48, v45, s26\n"
                "  v_add_co_u32      v49, vcc_lo, s24, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s25, v48, vcc_lo\n"
                "  v_lshlrev_b32_e32 v46, 2, v46\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v46\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_load_b32   v53, v[49:50], off\n"
                "  v_mul_lo_u32      v47, v45, s27\n"
                "  v_mul_hi_u32      v48, v45, s27\n"
                "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_mul_f32_e32     v53, v53, v%d\n"
                "  global_atomic_add_f32 v[49:50], v53, off\n"
                "%ssk_%d:\n"
                "  s_mov_b32 exec_lo, s36\n",
                (r == 8) ? ("  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 " + pfx + "exit\n").c_str() : "",
                r_off, pfx.c_str(), r, r, pfx.c_str(), r);
        } else {
            std::snprintf(sbuf, sizeof(sbuf),
                "%s"
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
                "  s_and_saveexec_b32 s36, vcc_lo\n"
                "  s_cbranch_execz %ssk_%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:15360\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  v_mul_lo_u32      v47, v45, s27\n"
                "  v_mul_hi_u32      v48, v45, s27\n"
                "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s26\n"
                "  v_mul_hi_u32      v48, v46, s26\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_store_b32  v[49:50], v%d, off\n"
                "%ssk_%d:\n"
                "  s_mov_b32 exec_lo, s36\n",
                (r == 8) ? ("  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 " + pfx + "exit\n").c_str() : "",
                r_off, pfx.c_str(), r, r, pfx.c_str(), r);
        }
        s += sbuf;
    }
    s += "  s_endpgm\n\n"
         + pfx + "zero:\n"
         + (fused_glu ? "  v_cmp_gt_u32_e32 vcc_lo, 32, v63\n" : "  v_cmp_gt_u32_e32 vcc_lo, 64, v63\n")
         + R"ASM(  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_add_nc_u32_e32 v40, s34, v63
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s32, 0
)ASM" + pfx + R"ASM(zloop:
  s_cmp_lt_u32 s32, s29
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  s_lshl_b32    s33, s32, 2
  v_mov_b32_e32 v44, s33
  ds_load_b32   v44, v44 offset:15360
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32 s32, s32, 1
  s_branch )ASM" + pfx + R"ASM(zloop
)ASM" + pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}


inline void append_mul_mat_wmma_64x64_pq4_1(std::string & s, bool is_gfx12 = false) {
    const std::string pfx = ".Lw64pq4_";
    s += R"ASM(
.kernel mul_mat_wmma_64x64_pq4_1
  .workgroup_id x y z
  .vgprs 96
  .sgprs 52
  .lds 16384
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v93, v0                   ; save tid (0..127)
  s_mov_b32   s28, s4
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0(PQ4_1), src1(F16 x_rot)
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; K, N
  s_load_b128 s[12:15], s[0:1], 0x20      ; M, nb01, nb11, nb1
  s_load_b128 s[24:27], s[0:1], 0x30      ; nb02, nb12, nb2, ne2
  s_load_b128 s[36:39], s[0:1], 0x40      ; nb03, nb13, nb3, pad1
  s_waitcnt lgkmcnt(0)

  ; Grid { ceil(N/64), ceil(M/64), batch } -> wg_x=n_tile shares X across all N-tiles (4x less DRAM on hc_down!)
  s_lshl_b32   s16, s2, 6                 ; n_base = wg_x * 64
  s_lshl_b32   s17, s3, 6                 ; m_base = wg_y * 64
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zbuf[32];
        std::snprintf(zbuf, sizeof(zbuf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zbuf;
    }
    s += R"ASM(
  ; Fast 64x64 PQ4_1: v_pk_fma_f16 dequant + 4-thread-per-row coalesced B loads + fast interior store!
  v_lshrrev_b32_e32 v32, 1,  v93          ; lr_a (0..63)
  v_and_b32_e32     v33, 1,  v93          ; lk_a (0 or 1)
  v_and_b32_e32     v34, 1,  v32
  v_bfe_u32         v35, v32, 1, 2
  v_xor_b32_e32     v34, v34, v35         ; swiz(lr_a)
  v_lshlrev_b32_e32 v35, 1,  v33          ; lk_a * 2
  v_xor_b32_e32     v35, v35, v34
  v_lshlrev_b32_e32 v35, 4,  v35
  v_lshlrev_b32_e32 v34, 6,  v32          ; lr_a * 64
  v_add_nc_u32_e32  v84, v34, v35         ; lds_a_w0
  v_xor_b32_e32     v85, 16,  v84         ; lds_a_w1
  v_add_nc_u32_e32  v40, s16, v32
  v_cmp_gt_u32_e32  vcc_lo, s11, v40
  s_mov_b32         s32, vcc_lo           ; a_valid
  v_mul_lo_u32      v42, v40, s13
  v_mul_hi_u32      v43, v40, s13
  v_add_co_u32      v64, vcc_lo, s4, v42
  v_add_co_ci_u32_e32 v65, vcc_lo, s5, v43, vcc_lo

  ; Coalesced 4-thread-per-row B loads: pass0=lr_b (0..31), pass1=lr_b+32 (stride s44 = 32*nb11)
  v_lshrrev_b32_e32 v32, 2,  v93          ; lr_b (0..31)
  v_and_b32_e32     v33, 3,  v93          ; lk_b (0..3)
  v_and_b32_e32     v34, 1,  v32
  v_bfe_u32         v35, v32, 1, 2
  v_xor_b32_e32     v34, v34, v35
  v_xor_b32_e32     v34, v33, v34
  v_lshlrev_b32_e32 v34, 4,  v34
  v_lshlrev_b32_e32 v35, 6,  v32
  v_add_nc_u32_e32  v95, v35, v34         ; lds_b_w0 (pass0 @ +4096, pass1 @ +6144)
  v_add_nc_u32_e32  v41, s17, v32
  v_cmp_gt_u32_e32  vcc_lo, s12, v41
  s_mov_b32         s33, vcc_lo           ; b_valid_lo
  v_add_nc_u32_e32  v44, 32,  v41
  v_cmp_gt_u32_e32  vcc_lo, s12, v44
  s_mov_b32         s43, vcc_lo           ; b_valid_hi
  v_mul_lo_u32      v42, v41, s14
  v_mul_hi_u32      v43, v41, s14
  v_lshlrev_b32_e32 v33, 4,   v33         ; lk_b * 16
  v_add_co_u32      v66, vcc_lo, s6, v42
  v_add_co_ci_u32_e32 v67, vcc_lo, s7, v43, vcc_lo
  v_add_co_u32      v66, vcc_lo, v66, v33
  v_add_co_ci_u32_e32 v67, vcc_lo, 0,   v67, vcc_lo
  s_lshl_b32        s44, s14, 5           ; 32 * nb11

  ; Wave WMMA LDS read offsets
  v_lshrrev_b32_e32 v36, 5,  v93
  v_and_b32_e32     v37, 1,  v36
  v_lshrrev_b32_e32 v38, 1,  v36
  v_and_b32_e32     v39, 15, v93
  v_and_b32_e32     v34, 1,  v39
  v_bfe_u32         v35, v39, 1, 2
  v_xor_b32_e32     v34, v34, v35
  v_lshlrev_b32_e32 v34, 4,  v34
)ASM";
    if (is_gfx12) {
        s += "  v_bfe_u32         v35, v93, 4, 1\n"
             "  v_lshlrev_b32_e32 v35, 4,  v35\n"
             "  v_xor_b32_e32     v34, v34, v35\n";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v37, 5,  v37
  v_add_nc_u32_e32  v37, v37, v39
  v_lshlrev_b32_e32 v37, 6,  v37
  v_add_nc_u32_e32  v86, v37, v34
  v_xor_b32_e32     v87, 16,  v86
  v_xor_b32_e32     v88, 32,  v86
  v_xor_b32_e32     v89, 48,  v86
  v_lshlrev_b32_e32 v38, 5,  v38
  v_add_nc_u32_e32  v38, v38, v39
  v_lshlrev_b32_e32 v38, 6,  v38
  v_add_nc_u32_e32  v38, v38, v34
  v_add_nc_u32_e32  v90, 4096, v38
  v_xor_b32_e32     v91, 16,   v90
  v_xor_b32_e32     v92, 32,   v90
  v_xor_b32_e32     v94, 48,   v90

  s_mov_b32 s18, 0
  s_mov_b32 s19, 0
  s_mov_b32 s20, 0
  s_mov_b32 s22, 0
  s_mov_b32 s34, 0x000f000f
  s_mov_b32 s35, 0x0c010c00
  s_mov_b32 s36, 0x0c030c02
  s_mov_b32 s37, 0xe408e408
  s_cmp_lt_u32 s18, s10
  s_cbranch_scc0 .Lw64pq4_store
)ASM";

    static const int kBSubOff[4] = { 0, 128, 64, 192 };

    auto emit_load_a = [&](const std::string & tag, bool load_dr, int qs_off) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  s_and_saveexec_b32 s40, s32\n"
            "  s_cbranch_execz %s%s_ask\n"
            "  v_add_co_u32     v48, vcc_lo, s19, v64\n"
            "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v65, vcc_lo\n"
            "%s"
            "  v_and_b32_e32    v50, 1, v93\n"
            "  v_lshlrev_b32_e32 v50, 4, v50\n"
            "  v_add_co_u32     v48, vcc_lo, v48, v50\n"
            "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v49, vcc_lo\n"
            "  global_load_b128 v[72:75], v[48:49], off offset:%d\n"
            "%s%s_ask:\n"
            "  s_mov_b32 exec_lo, s40\n",
            pfx.c_str(), tag.c_str(),
            load_dr ? "  global_load_u16  v68, v[48:49], off\n" : "",
            qs_off, pfx.c_str(), tag.c_str());
        s += buf;
    };

    auto emit_load_b = [&](const std::string & tag, int st) {
        char buf[1536];
        std::snprintf(buf, sizeof(buf),
            "  s_add_u32        s42, s20, %d\n"
            "  s_cmp_eq_u32     s33, -1\n"
            "  s_cbranch_scc1   %s%s_b0f\n"
            "  v_mov_b32_e32 v76, 0\n  v_mov_b32_e32 v77, 0\n  v_mov_b32_e32 v78, 0\n  v_mov_b32_e32 v79, 0\n"
            "  s_and_saveexec_b32 s40, s33\n"
            "  s_cbranch_execz %s%s_b0sk\n"
            "  v_add_co_u32     v48, vcc_lo, s42, v66\n"
            "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v67, vcc_lo\n"
            "  global_load_b128 v[76:79], v[48:49], off\n"
            "%s%s_b0sk:\n"
            "  s_mov_b32 exec_lo, s40\n"
            "  s_branch %s%s_b1\n"
            "%s%s_b0f:\n"
            "  v_add_co_u32     v48, vcc_lo, s42, v66\n"
            "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v67, vcc_lo\n"
            "  global_load_b128 v[76:79], v[48:49], off\n"
            "%s%s_b1:\n"
            "  s_add_u32        s45, s42, s44\n"
            "  s_cmp_eq_u32     s43, -1\n"
            "  s_cbranch_scc1   %s%s_b1f\n"
            "  v_mov_b32_e32 v80, 0\n  v_mov_b32_e32 v81, 0\n  v_mov_b32_e32 v82, 0\n  v_mov_b32_e32 v83, 0\n"
            "  s_and_saveexec_b32 s40, s43\n"
            "  s_cbranch_execz %s%s_b1sk\n"
            "  v_add_co_u32     v48, vcc_lo, s45, v66\n"
            "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v67, vcc_lo\n"
            "  global_load_b128 v[80:83], v[48:49], off\n"
            "%s%s_b1sk:\n"
            "  s_mov_b32 exec_lo, s40\n"
            "  s_branch %s%s_bdn\n"
            "%s%s_b1f:\n"
            "  v_add_co_u32     v48, vcc_lo, s45, v66\n"
            "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v67, vcc_lo\n"
            "  global_load_b128 v[80:83], v[48:49], off\n"
            "%s%s_bdn:\n",
            kBSubOff[st],
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str());
        s += buf;
    };

    auto emit_store_a = [&](const std::string & tag, int st, bool wait_a) {
        if (wait_a) {
            char wbuf[384];
            std::snprintf(wbuf, sizeof(wbuf),
                "  s_and_b32 s40, s33, s43\n"
                "  s_cmp_eq_u32 s40, -1\n"
                "  s_cbranch_scc0 %s%s_aw0\n"
                "  s_waitcnt vmcnt(2)\n"
                "  s_branch %s%s_awdn\n"
                "%s%s_aw0:\n"
                "  s_waitcnt vmcnt(0)\n"
                "%s%s_awdn:\n",
                pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
                pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str());
            s += wbuf;
        }
        const int hi = st & 1;
        char pre[768];
        std::snprintf(pre, sizeof(pre),
            "  s_cmp_eq_u32 s32, -1\n"
            "  s_cbranch_scc1 %s%s_afull\n"
            "  v_mov_b32_e32 v32, 0\n  v_mov_b32_e32 v33, 0\n  v_mov_b32_e32 v34, 0\n  v_mov_b32_e32 v35, 0\n"
            "  v_mov_b32_e32 v36, 0\n  v_mov_b32_e32 v37, 0\n  v_mov_b32_e32 v38, 0\n  v_mov_b32_e32 v39, 0\n"
            "%s%s_afull:\n"
            "  s_and_saveexec_b32 s40, s32\n"
            "  s_cbranch_execz %s%s_adq\n"
            "%s"
            "  v_mov_b32_e32 v46, 0x64006400\n",
            pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(), pfx.c_str(), tag.c_str(),
            (st == 0) ? "  v_lshl_or_b32 v69, v68, 16, v68\n  v_pk_mul_f16 v70, s37, v69\n" : "");
        s += pre;
        for (int w = 0; w < 4; ++w) {
            const int vq = 72 + w;
            const int vd = 32 + w * 2;
            char qbuf[512];
            if (hi == 0) {
                std::snprintf(qbuf, sizeof(qbuf),
                    "  v_perm_b32   v42, 0, v%d, s35\n"
                    "  v_perm_b32   v43, 0, v%d, s36\n"
                    "  v_and_or_b32 v42, v42, s34, v46\n"
                    "  v_and_or_b32 v43, v43, s34, v46\n"
                    "  v_pk_fma_f16 v%d, v42, v69, v70\n"
                    "  v_pk_fma_f16 v%d, v43, v69, v70\n",
                    vq, vq, vd, vd + 1);
            } else {
                std::snprintf(qbuf, sizeof(qbuf),
                    "  v_lshrrev_b32_e32 v44, 4, v%d\n"
                    "  v_perm_b32   v42, 0, v44, s35\n"
                    "  v_perm_b32   v43, 0, v44, s36\n"
                    "  v_and_or_b32 v42, v42, s34, v46\n"
                    "  v_and_or_b32 v43, v43, s34, v46\n"
                    "  v_pk_fma_f16 v%d, v42, v69, v70\n"
                    "  v_pk_fma_f16 v%d, v43, v69, v70\n",
                    vq, vd, vd + 1);
            }
            s += qbuf;
        }
        char stbuf[256];
        std::snprintf(stbuf, sizeof(stbuf),
            "%s%s_adq:\n"
            "  s_mov_b32 exec_lo, s40\n"
            "  v_add_nc_u32_e32 v48, s22, v84\n"
            "  v_add_nc_u32_e32 v49, s22, v85\n"
            "  ds_store_b128    v48, v[32:35] offset:0\n"
            "  ds_store_b128    v49, v[36:39] offset:0\n",
            pfx.c_str(), tag.c_str());
        s += stbuf;
    };

    auto emit_store_b = [&]() {
        s += "  s_waitcnt vmcnt(0)\n"
             "  v_add_nc_u32_e32 v48, s22, v95\n"
             "  ds_store_b128    v48, v[76:79] offset:4096\n"
             "  ds_store_b128    v48, v[80:83] offset:6144\n";
    };

    auto emit_wmma_step = [&]() {
        for (int kk = 0; kk < 2; ++kk) {
            const int ar0 = (kk == 0) ? 86 : 88;
            const int ar1 = (kk == 0) ? 87 : 89;
            const int br0 = (kk == 0) ? 90 : 92;
            const int br1 = (kk == 0) ? 91 : 94;
            char wbuf[1024];
            if (is_gfx12) {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[32:35], v%d offset:0\n"
                    "  ds_load_b128 v[40:43], v%d offset:1024\n"
                    "  ds_load_b128 v[48:51], v%d offset:0\n"
                    "  ds_load_b128 v[56:59], v%d offset:1024\n"
                    "  s_waitcnt lgkmcnt(1)\n"
                    "  v_wmma_f32_16x16x16_f16 v[0:7],   v[48:51], v[32:35], v[0:7]\n"
                    "  v_wmma_f32_16x16x16_f16 v[8:15],  v[48:51], v[40:43], v[8:15]\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[16:23], v[56:59], v[32:35], v[16:23]\n"
                    "  v_wmma_f32_16x16x16_f16 v[24:31], v[56:59], v[40:43], v[24:31]\n",
                    ar0, ar0, br0, br0);
            } else {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[32:35], v%d offset:0\n"
                    "  ds_load_b128 v[36:39], v%d offset:0\n"
                    "  ds_load_b128 v[40:43], v%d offset:1024\n"
                    "  ds_load_b128 v[44:47], v%d offset:1024\n"
                    "  ds_load_b128 v[48:51], v%d offset:0\n"
                    "  ds_load_b128 v[52:55], v%d offset:0\n"
                    "  ds_load_b128 v[56:59], v%d offset:1024\n"
                    "  ds_load_b128 v[60:63], v%d offset:1024\n"
                    "  s_waitcnt lgkmcnt(2)\n"
                    "  v_wmma_f32_16x16x16_f16 v[0:7],   v[48:55], v[32:39], v[0:7]\n"
                    "  v_wmma_f32_16x16x16_f16 v[8:15],  v[48:55], v[40:47], v[8:15]\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[16:23], v[56:63], v[32:39], v[16:23]\n"
                    "  v_wmma_f32_16x16x16_f16 v[24:31], v[56:63], v[40:47], v[24:31]\n",
                    ar0, ar1, ar0, ar1, br0, br1, br0, br1);
            }
            s += wbuf;
        }
    };

    auto emit_swap = [&]() {
        s += "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n"
             "  s_xor_b32     s22, s22, s21\n"
             "  v_xor_b32_e32 v86, s21, v86\n"
             "  v_xor_b32_e32 v87, s21, v87\n"
             "  v_xor_b32_e32 v88, s21, v88\n"
             "  v_xor_b32_e32 v89, s21, v89\n"
             "  v_xor_b32_e32 v90, s21, v90\n"
             "  v_xor_b32_e32 v91, s21, v91\n"
             "  v_xor_b32_e32 v92, s21, v92\n"
             "  v_xor_b32_e32 v94, s21, v94\n";
    };

    emit_load_a("p0", true, 2);
    emit_load_b("p0", 0);
    emit_store_a("p0", 0, true);
    emit_store_b();
    s += R"ASM(
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s22, 8192
  s_mov_b32 s21, 8192

.Lw64pq4_kloop:
)ASM";
    for (int st = 0; st < 3; ++st) {
        const int next_st = st + 1;
        const std::string tag = "s" + std::to_string(st);
        const bool need_qs = (next_st == 2);
        if (need_qs) emit_load_a(tag, false, 34);
        emit_load_b(tag, next_st);
        emit_wmma_step();
        emit_store_a(tag, next_st, need_qs);
        emit_store_b();
        emit_swap();
    }
    s += "  s_add_u32    s18, s18, 128\n"
         "  s_add_u32    s19, s19, 66\n"
         "  s_add_u32    s20, s20, 256\n"
         "  s_cmp_lt_u32 s18, s10\n"
         "  s_cbranch_scc0 .Lw64pq4_s3_nopf\n";
    emit_load_a("s3", true, 2);
    emit_load_b("s3", 0);
    s += ".Lw64pq4_s3_nopf:\n";
    emit_wmma_step();
    s += "  s_cmp_lt_u32 s18, s10\n"
         "  s_cbranch_scc0 .Lw64pq4_store\n";
    emit_store_a("s3", 0, true);
    emit_store_b();
    emit_swap();
    s += "  s_branch .Lw64pq4_kloop\n\n"
         ".Lw64pq4_store:\n"
         "  v_and_b32_e32     v32, 15, v93\n"
         "  v_bfe_u32         v33, v93, 4, 1\n"
         + std::string(is_gfx12 ? "  v_lshlrev_b32_e32 v33, 3,  v33\n" : "") +
         "  v_lshrrev_b32_e32 v34, 5,  v93\n"
         "  v_and_b32_e32     v35, 1,  v34\n"
         "  v_lshrrev_b32_e32 v34, 1,  v34\n"
         "  v_lshlrev_b32_e32 v35, 5,  v35\n"
         "  v_add_nc_u32_e32  v35, s16, v35\n"
         "  v_add_nc_u32_e32  v36, v35, v32\n"
         "  v_add_nc_u32_e32  v37, 16,  v36\n"
         "  v_lshlrev_b32_e32 v34, 5,  v34\n"
         "  v_add_nc_u32_e32  v34, s17, v34\n"
         "  v_add_nc_u32_e32  v38, v34, v33\n";
    for (int sub_m = 0; sub_m < 2; ++sub_m) {
        const int c0_base = sub_m * 16;
        const int c1_base = sub_m * 16 + 8;
        for (int r = 0; r < 8; ++r) {
            std::string rlbl = pfx + "st_" + std::to_string(sub_m) + "_" + std::to_string(r);
            char sbuf[1536];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v40, %d, v38\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s12, v40\n"
                "  s_and_saveexec_b32 s40, vcc_lo\n"
                "  s_cbranch_execz %s_sk\n"
                "  v_mul_lo_u32     v41, v40, s15\n"
                "  v_mul_hi_u32     v42, v40, s15\n"
                "  v_add_co_u32     v43, vcc_lo, s8, v41\n"
                "  v_add_co_ci_u32_e32 v44, vcc_lo, s9, v42, vcc_lo\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v36\n"
                "  s_and_saveexec_b32 s41, vcc_lo\n"
                "  v_lshlrev_b32_e32 v41, 2, v36\n"
                "  v_add_co_u32     v45, vcc_lo, v43, v41\n"
                "  v_add_co_ci_u32_e32 v46, vcc_lo, 0, v44, vcc_lo\n"
                "  global_store_b32 v[45:46], v%d, off\n"
                "  s_mov_b32 exec_lo, s41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v37\n"
                "  s_and_saveexec_b32 s41, vcc_lo\n"
                "  v_lshlrev_b32_e32 v41, 2, v37\n"
                "  v_add_co_u32     v45, vcc_lo, v43, v41\n"
                "  v_add_co_ci_u32_e32 v46, vcc_lo, 0, v44, vcc_lo\n"
                "  global_store_b32 v[45:46], v%d, off\n"
                "  s_mov_b32 exec_lo, s41\n"
                "%s_sk:\n"
                "  s_mov_b32 exec_lo, s40\n",
                sub_m * 16 + (is_gfx12 ? r : r * 2), rlbl.c_str(), c0_base + r, c1_base + r, rlbl.c_str());
            s += sbuf;
        }
    }
    s += "  s_endpgm\n.end_kernel\n\n";
}


inline void append_mul_mat_vec_n8_pq4_1_f16(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec_n8_pq4_1_f16
  .workgroup_id x y
  .vgprs 48
  .sgprs 52
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0(PQ4_1), src1(F16 x_rot)
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; K, N
  s_load_b128 s[12:15], s[0:1], 0x20      ; M, nb01, nb11, nb1
  s_waitcnt lgkmcnt(0)

  ; m = wg_x (s2), n0 = wg_y * 8 (s16), nr = min(8, N - n0) -> s17
  s_lshl_b32   s16, s3, 3
  s_cmp_ge_u32 s2,  s12
  s_cbranch_scc1 .Lmvn8_exit
  s_cmp_ge_u32 s16, s11
  s_cbranch_scc1 .Lmvn8_exit
  s_sub_u32    s17, s11, s16
  s_min_u32    s17, s17, 8

  ; src1 += m * nb11, dst += m * nb1 + n0 * 4
  s_mul_i32    s20, s2,  s14
  s_mul_hi_u32 s21, s2,  s14
  s_add_u32    s6,  s6,  s20
  s_addc_u32   s7,  s7,  s21
  s_mul_i32    s20, s2,  s15
  s_mul_hi_u32 s21, s2,  s15
  s_add_u32    s8,  s8,  s20
  s_addc_u32   s9,  s9,  s21
  s_lshl_b32   s20, s16, 2
  s_lshr_b32   s21, s16, 30
  s_add_u32    s8,  s8,  s20
  s_addc_u32   s9,  s9,  s21

  ; Precompute clamped row pointers s[24:39] for r = 0..7
  s_sub_u32    s22, s11, 1
)ASM";
    for (int r = 0; r < 8; ++r) {
        char rb[256];
        std::snprintf(rb, sizeof(rb),
            "  s_add_u32    s18, s16, %d\n"
            "  s_min_u32    s18, s18, s22\n"
            "  s_mul_i32    s20, s18, s13\n"
            "  s_mul_hi_u32 s21, s18, s13\n"
            "  s_add_u32    s%d, s4,  s20\n"
            "  s_addc_u32   s%d, s5,  s21\n",
            r, 24 + r * 2, 25 + r * 2);
        s += rb;
    }
    s += R"ASM(
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  v_mov_b32_e32 v3,  0
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v13, 0x64006400           ; f16x2(1024.0, 1024.0)
  s_mov_b32     s40, 0x0c010c00           ; v_perm_b32 [b0, 0, b1, 0]
  s_mov_b32     s45, 0x0c030c02           ; v_perm_b32 [b2, 0, b3, 0]
  s_mov_b32     s41, 0x000f000f
  s_mov_b32     s42, 0xe408e408           ; f16x2(-1032.0, -1032.0)

  ; Fast 2-block-pair double-buffered path for nr <= 4 & (K % 256 == 0) & K >= 256 (100% of Qwen4 hc_inject!)
  s_cmp_le_u32  s17, 4
  s_cbranch_scc0 .Lmvn8_slow_init
  s_and_b32     s18, s10, 255
  s_cmp_eq_u32  s18, 0
  s_cbranch_scc0 .Lmvn8_slow_init
  s_lshr_b32    s18, s10, 8               ; n_pairs = K / 256
  s_cmp_eq_u32  s18, 0
  s_cbranch_scc1 .Lmvn8_reduce
  v_lshrrev_b32_e32 v14, 4,  v0           ; half (0 or 1 -> 2 blocks/step)
  v_and_b32_e32     v15, 15, v0           ; sub (0..15 -> 4 bytes qs, 4+4 F16 X)
  v_lshlrev_b32_e32 v10, 8,  v14          ; half * 256
  v_lshl_add_u32    v10, v15, 3, v10      ; x_off = half*256 + sub*8
  v_mul_lo_u32      v11, v14, 66          ; dr_off = half*66
  v_lshl_add_u32    v12, v15, 2, v11
  v_add_nc_u32_e32  v12, 2,   v12         ; qs_off = half*66 + 2 + sub*4
)ASM";
    auto emit_f4_load = [&](int buf) {
        const int xl = buf ? 28 : 16;
        const int xh = buf ? 30 : 18;
        const int qs = buf ? 32 : 20;
        const int dr = buf ? 36 : 24;
        char lb[1024];
        std::snprintf(lb, sizeof(lb),
            "  global_load_b64 v[%d:%d], v10, s[6:7] offset:0\n"
            "  global_load_b64 v[%d:%d], v10, s[6:7] offset:128\n"
            "  global_load_b32 v%d, v12, s[24:25]\n  global_load_u16 v%d, v11, s[24:25]\n"
            "  global_load_b32 v%d, v12, s[26:27]\n  global_load_u16 v%d, v11, s[26:27]\n"
            "  global_load_b32 v%d, v12, s[28:29]\n  global_load_u16 v%d, v11, s[28:29]\n"
            "  global_load_b32 v%d, v12, s[30:31]\n  global_load_u16 v%d, v11, s[30:31]\n"
            "  v_add_nc_u32_e32 v10, 512, v10\n"
            "  v_add_nc_u32_e32 v11, 132, v11\n"
            "  v_add_nc_u32_e32 v12, 132, v12\n",
            xl, xl + 1, xh, xh + 1,
            qs + 0, dr + 0, qs + 1, dr + 1, qs + 2, dr + 2, qs + 3, dr + 3);
        s += lb;
    };
    auto emit_f4_comp = [&](int buf) {
        const int xl = buf ? 28 : 16;
        const int xh = buf ? 30 : 18;
        const int qs = buf ? 32 : 20;
        const int dr = buf ? 36 : 24;
        for (int r = 0; r < 4; ++r) {
            char cb[1024];
            std::snprintf(cb, sizeof(cb),
                "  v_perm_b32        v40, 0, v%d, s40\n"
                "  v_perm_b32        v41, 0, v%d, s45\n"
                "  v_lshrrev_b32_e32 v42, 4, v40\n"
                "  v_lshrrev_b32_e32 v43, 4, v41\n"
                "  v_and_or_b32      v40, v40, s41, v13\n"
                "  v_and_or_b32      v41, v41, s41, v13\n"
                "  v_and_or_b32      v42, v42, s41, v13\n"
                "  v_and_or_b32      v43, v43, s41, v13\n"
                "  v_pk_add_f16      v40, v40, s42\n"
                "  v_pk_add_f16      v41, v41, s42\n"
                "  v_pk_add_f16      v42, v42, s42\n"
                "  v_pk_add_f16      v43, v43, s42\n"
                "  v_cvt_f32_f16_e32 v44, v%d\n"
                "  v_dot2_f32_f16    v45, v40, v%d, 0\n"
                "  v_dot2_f32_f16    v45, v41, v%d, v45\n"
                "  v_dot2_f32_f16    v45, v42, v%d, v45\n"
                "  v_dot2_f32_f16    v45, v43, v%d, v45\n"
                "  v_fmac_f32_e32    v%d, v44, v45\n",
                qs + r, qs + r, dr + r, xl, xl + 1, xh, xh + 1, 1 + r);
            s += cb;
        }
    };
    emit_f4_load(0);
    s += "  s_sub_u32 s18, s18, 1\n"
         ".Lmvn8_f4_lp:\n"
         "  s_cmp_eq_u32 s18, 0\n"
         "  s_cbranch_scc1 .Lmvn8_f4_end0\n";
    emit_f4_load(1);
    s += "  s_sub_u32 s18, s18, 1\n"
         "  s_waitcnt vmcnt(10)\n";
    emit_f4_comp(0);
    s += "  s_cmp_eq_u32 s18, 0\n"
         "  s_cbranch_scc1 .Lmvn8_f4_end1\n";
    emit_f4_load(0);
    s += "  s_sub_u32 s18, s18, 1\n"
         "  s_waitcnt vmcnt(10)\n";
    emit_f4_comp(1);
    s += "  s_branch .Lmvn8_f4_lp\n"
         ".Lmvn8_f4_end0:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_f4_comp(0);
    s += "  s_branch .Lmvn8_reduce\n"
         ".Lmvn8_f4_end1:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_f4_comp(1);
    s += "  s_branch .Lmvn8_reduce\n\n"
         ".Lmvn8_slow_init:\n"
         "  v_lshlrev_b32_e32 v10, 2, v0            ; lane * 4 (byte off in F16 X half)\n"
         "  v_lshlrev_b32_e32 v11, 1, v0            ; lane * 2 (byte off in 64B qs)\n"
         "  v_mov_b32_e32 v12, 0                    ; 0 offset for dr\n"
         "  s_lshr_b32    s18, s10, 7               ; n_blocks = K / 128\n"
         "  s_mov_b32     s19, 0                    ; b = 0\n"
         "  s_mov_b32     s43, 0                    ; x_off (step 256)\n"
         "  s_mov_b32     s44, 0                    ; w_off (step 66)\n\n"
         ".Lmvn8_loop:\n"
         "  s_cmp_lt_u32 s19, s18\n"
         "  s_cbranch_scc0 .Lmvn8_reduce\n"
         R"ASM(

  v_add_nc_u32_e32 v14, s43, v10
  global_load_b32  v16, v14, s[6:7] offset:0
  global_load_b32  v17, v14, s[6:7] offset:128
  v_add_nc_u32_e32 v15, s44, v11
  v_mov_b32_e32    v18, s44
  ; Load rows 0..3
  global_load_u16  v20, v15, s[24:25] offset:2
  global_load_u16  v24, v18, s[24:25] offset:0
  global_load_u16  v21, v15, s[26:27] offset:2
  global_load_u16  v25, v18, s[26:27] offset:0
  global_load_u16  v22, v15, s[28:29] offset:2
  global_load_u16  v26, v18, s[28:29] offset:0
  global_load_u16  v23, v15, s[30:31] offset:2
  global_load_u16  v27, v18, s[30:31] offset:0
  s_cmp_gt_u32 s17, 4
  s_cbranch_scc0 .Lmvn8_r03_wait
  global_load_u16  v28, v15, s[32:33] offset:2
  global_load_u16  v32, v18, s[32:33] offset:0
  global_load_u16  v29, v15, s[34:35] offset:2
  global_load_u16  v33, v18, s[34:35] offset:0
  global_load_u16  v30, v15, s[36:37] offset:2
  global_load_u16  v34, v18, s[36:37] offset:0
  global_load_u16  v31, v15, s[38:39] offset:2
  global_load_u16  v35, v18, s[38:39] offset:0
.Lmvn8_r03_wait:
  s_waitcnt vmcnt(0)
)ASM";
    for (int r = 0; r < 4; ++r) {
        char db[512];
        std::snprintf(db, sizeof(db),
            "  v_perm_b32      v36, 0, v%d, s40\n"
            "  v_lshrrev_b32_e32 v37, 4, v36\n"
            "  v_and_or_b32    v36, v36, s41, v13\n"
            "  v_and_or_b32    v37, v37, s41, v13\n"
            "  v_pk_add_f16    v36, v36, s42\n"
            "  v_pk_add_f16    v37, v37, s42\n"
            "  v_cvt_f32_f16_e32 v38, v%d\n"
            "  v_dot2_f32_f16  v39, v36, v16, 0\n"
            "  v_dot2_f32_f16  v39, v37, v17, v39\n"
            "  v_fmac_f32_e32  v%d, v38, v39\n",
            20 + r, 24 + r, 1 + r);
        s += db;
    }
    s += "  s_cmp_gt_u32 s17, 4\n  s_cbranch_scc0 .Lmvn8_next\n";
    for (int r = 4; r < 8; ++r) {
        char db[512];
        std::snprintf(db, sizeof(db),
            "  v_perm_b32      v36, 0, v%d, s40\n"
            "  v_lshrrev_b32_e32 v37, 4, v36\n"
            "  v_and_or_b32    v36, v36, s41, v13\n"
            "  v_and_or_b32    v37, v37, s41, v13\n"
            "  v_pk_add_f16    v36, v36, s42\n"
            "  v_pk_add_f16    v37, v37, s42\n"
            "  v_cvt_f32_f16_e32 v38, v%d\n"
            "  v_dot2_f32_f16  v39, v36, v16, 0\n"
            "  v_dot2_f32_f16  v39, v37, v17, v39\n"
            "  v_fmac_f32_e32  v%d, v38, v39\n",
            24 + r, 28 + r, 1 + r);
        s += db;
    }
    s += R"ASM(.Lmvn8_next:
  s_add_u32 s19, s19, 1
  s_add_u32 s43, s43, 256
  s_add_u32 s44, s44, 66
  s_branch .Lmvn8_loop

.Lmvn8_reduce:
)ASM";
    for (int r = 0; r < 8; ++r) {
        const int vr = 1 + r;
        char rb[512];
        if (r == 4) s += "  s_cmp_gt_u32 s17, 4\n  s_cbranch_scc0 .Lmvn8_store\n";
        std::snprintf(rb, sizeof(rb),
            "  ds_swizzle_b32 v36, v%d offset:0x401f\n  s_waitcnt lgkmcnt(0)\n  v_add_f32_e32 v%d, v%d, v36\n"
            "  ds_swizzle_b32 v36, v%d offset:0x201f\n  s_waitcnt lgkmcnt(0)\n  v_add_f32_e32 v%d, v%d, v36\n"
            "  ds_swizzle_b32 v36, v%d offset:0x101f\n  s_waitcnt lgkmcnt(0)\n  v_add_f32_e32 v%d, v%d, v36\n"
            "  ds_swizzle_b32 v36, v%d offset:0x081f\n  s_waitcnt lgkmcnt(0)\n  v_add_f32_e32 v%d, v%d, v36\n"
            "  ds_swizzle_b32 v36, v%d offset:0x041f\n  s_waitcnt lgkmcnt(0)\n  v_add_f32_e32 v%d, v%d, v36\n",
            vr, vr, vr, vr, vr, vr, vr, vr, vr, vr, vr, vr, vr, vr, vr);
        s += rb;
    }
    s += R"ASM(.Lmvn8_store:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s45, vcc_lo
  s_cbranch_execz .Lmvn8_exit
  v_mov_b32_e32 v12, 0
)ASM";
    for (int r = 0; r < 8; ++r) {
        char sb[128];
        std::snprintf(sb, sizeof(sb),
            "  s_cmp_gt_u32 s17, %d\n"
            "  s_cbranch_scc0 .Lmvn8_exit\n"
            "  global_store_b32 v12, v%d, s[8:9] offset:%d\n",
            r, 1 + r, r * 4);
        s += sb;
    }
    s += R"ASM(.Lmvn8_exit:
  s_endpgm
.end_kernel
)ASM";
}


inline void append_mul_mat_id_wsum_wmma_64x32_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_64x32_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 92
  .sgprs 72
  .lds 14592
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq128)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks32), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert(0=dense), n_x(M if dense)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqwiu8_exit

  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqwiu8_dense_hdr

  ; MoE mode: task = tasks32_va + wg_z * 136
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqwiu8_exit
  s_min_u32    s47, s47, 32
  s_branch .Lpqwiu8_hdr_done

.Lpqwiu8_dense_hdr:
  s_mov_b32    s46, 0
  s_lshl_b32   s49, s4, 5                 ; tok_base = wg_z * 32
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lpqwiu8_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 32               ; count = min(32, M - tok_base)

.Lpqwiu8_hdr_done:
  ; Cache sh_pairs[0..count-1] in LDS @ 14336
  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqwiu8_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v56
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqwiu8_dense_pairs
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  s_branch .Lpqwiu8_pairs_st
.Lpqwiu8_dense_pairs:
  v_add_nc_u32_e32  v34, s49, v56
  v_lshlrev_b32_e32 v34, 8, v34
.Lpqwiu8_pairs_st:
  ds_store_b32      v32, v34 offset:14336
.Lpqwiu8_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert check (MoE only)
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lpqwiu8_exp_ok
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lpqwiu8_zero
  s_mul_i32    s48, s46, s21              ; e * nb02
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lpqwiu8_exp_ok
  s_mov_b32    s22, 0
.Lpqwiu8_exp_ok:

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f (converts neg8q = -2*d*sum -> -8*d*sum)
  s_lshr_b32 s49, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 128 threads = 64 rows x 2 lanes/row (lr=tid>>1, lh=tid&1)
  v_lshrrev_b32_e32 v32, 1, v56           ; lr (0..63)
  v_and_b32_e32     v33, 1, v56           ; lh (0..1)
  v_add_nc_u32_e32  v34, s28, v32         ; n_global = n_base + lr
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo           ; w_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo           ; lh == 0
  s_and_b32         s61, s60, s64         ; w_dr_valid = w_valid && lh==0

  ; w_row_ptr = src0_exp + n_global * nb01 -> v[57:58]
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v57, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s9, v36, vcc_lo

  ; lds_w_wr = lr * 144 + lh * 32 -> v61; lds_dr_wr = lr * 4 -> v69; w_q_off = 2 + lh * 32 -> v67
  v_mul_lo_u32      v61, v32, 144
  v_lshlrev_b32_e32 v67, 5, v33           ; lh * 32
  v_add_nc_u32_e32  v61, v61, v67
  v_add_nc_u32_e32  v67, 2,   v67
  v_lshlrev_b32_e32 v69, 2,   v32

  ; X loader: 128 threads = 32 tokens x 4 lanes/token (xr=tid>>2, xl=tid&3)
  v_lshrrev_b32_e32 v32, 2, v56           ; xr (0..31)
  v_and_b32_e32     v33, 3, v56           ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo           ; x_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo           ; xl == 0
  s_and_b32         s63, s62, s65         ; x_d_valid = x_valid && xl==0

  ; lds_x_wr = 9216 + xr * 144 + xl * 32 -> v62; x_q_off = xl * 32 -> v68; lds_dx_wr = xr * 4 -> v70
  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v68, 5, v33           ; xl * 32
  v_add_nc_u32_e32  v62, v62, v68
  v_add_nc_u32_e32  v62, 9216, v62
  v_lshlrev_b32_e32 v70, 2, v32

  ; x_row_ptr = src1 + tok(xr)*nb12 + slot(xr)*nb11 -> v[59:60]
  v_mov_b32_e32 v59, s10
  v_mov_b32_e32 v60, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqwiu8_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:14336
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35         ; tok
  v_and_b32_e32     v37, 255, v35         ; slot
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s22
  v_mul_hi_u32      v39, v37, s22
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
.Lpqwiu8_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA read offsets: wave = tid >> 5 (0..3), lane16 = tid & 15, half = (tid >> 4) & 1
  v_and_b32_e32     v32, 15, v56          ; lane16
  v_lshrrev_b32_e32 v33, 5,  v56          ; wave
  v_lshlrev_b32_e32 v33, 4,  v33          ; wave * 16
  v_add_nc_u32_e32  v33, v33, v32         ; n_local = wave*16 + lane16
  v_mul_lo_u32      v63, v33, 144         ; w_rd (sh_W @ 0)
  v_lshlrev_b32_e32 v65, 2,   v33         ; dr_rd (sh_dr @ 13824)
  v_mul_lo_u32      v64, v32, 144
  v_add_nc_u32_e32  v64, 9216, v64        ; x0_rd (x1_rd is +2304)
  v_bfe_u32         v66, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v34, 3, v66           ; half * 8\n"
             "  v_add_nc_u32_e32  v63, v63, v34\n"
             "  v_add_nc_u32_e32  v64, v64, v34\n"
             "  v_lshlrev_b32_e32 v66, 5, v66           ; half * 32\n";
    } else {
        s += "  v_lshlrev_b32_e32 v66, 2, v66           ; half * 4\n";
    }
    s += R"ASM(
  ; --- Main PQ4_1 INT8 WMMA loop: 128 K-elements (8x iu8 WMMAs) per iteration! ---
  s_mov_b32 s48, 0                        ; blk = 0
)ASM";
    emit_pq4_iu8_64x32_kloop_prefetched(s, ".Lpqwiu8", ".Lpqwiu8_store", is_gfx12);
    s += R"ASM(.Lpqwiu8_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s28, v40         ; n_out
  v_bfe_u32         v41, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41           ; half * 8\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqwiu8_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    // Batched zero-stall WSUM epilogue: 1 lgkmcnt + 1 vmcnt per h, then 8 back-to-back atomics!
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lpqwiu8_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  v_cndmask_b32_e32 v43, 0, v43, vcc_lo\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v%d, v44 offset:14336\n",
                t_off, 16 + r);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            char wb[640];
            std::snprintf(wb, sizeof(wb),
                "  v_lshrrev_b32_e32 v%d, 8, v%d\n"
                "  v_and_b32_e32     v46, 255, v%d\n"
                "  v_mul_lo_u32      v47, v%d, s26\n"
                "  v_mul_hi_u32      v48, v%d, s26\n"
                "  v_add_co_u32      v49, vcc_lo, s24, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s25, v48, vcc_lo\n"
                "  v_lshlrev_b32_e32 v47, 2, v46\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_load_b32   v%d, v[49:50], off\n",
                24 + r, 16 + r, 16 + r, 24 + r, 24 + r, 32 + r);
            s += wb;
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            char ab[640];
            std::snprintf(ab, sizeof(ab),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lpqwiu8_st_sk_%d\n"
                "  v_mul_lo_u32      v47, v%d, s27\n"
                "  v_mul_hi_u32      v48, v%d, s27\n"
                "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  v_mul_f32_e32     v52, v%d, v%d\n"
                "  global_atomic_add_f32 v[49:50], v52, off\n"
                ".Lpqwiu8_st_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, 24 + r, 24 + r, acc, 32 + r, acc);
            s += ab;
        }
    }
    s += R"ASM(.Lpqwiu8_zero:
.Lpqwiu8_exit:
  s_endpgm
.end_kernel
)ASM";
}


// 17c. mul_mat_id_glu_wmma_32x32_pq4_1_iu8: ka_mul_mat_id_glu_t (96 B)
//      Fused MoE Gate + Up + SiLU using 118.8 TOPS GFX1151 INT8 WMMA (PQ4_1 x Q8_PQ128)!
//      grid = { div_ceil(N, 32), 1, max_tasks32 }, wg = { 128, 1, 1 }, lds = 14592 B.
//      Waves 0..1 compute gate[n0..n0+31], Waves 2..3 compute up[n0..n0+31], sharing X in LDS!
inline void append_mul_mat_id_glu_wmma_32x32_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_wmma_32x32_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 92
  .sgprs 76
  .lds 14592
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128), ids_va[14:15](tasks32)
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va[16:17], K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), dst_nb1(30), dst_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 5                 ; n_base = wg_x * 32
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lpqgiu8_exit

  ; MoE task = tasks32_va + wg_z * 136
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqgiu8_exit
  s_min_u32    s47, s47, 32

  ; Cache sh_pairs[0..count-1] in LDS @ 14336
  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgiu8_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v56
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:14336
.Lpqgiu8_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert check -> exit (caller zeroed dst if neg ids possible)
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lpqgiu8_exit
  ; Advance gate_va += e * nb_g2, up_va += e * nb_u2
  s_mul_i32    s48, s46, s23
  s_mul_hi_u32 s49, s46, s23
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s25
  s_mul_hi_u32 s49, s46, s25
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_and_b32    s21, s21, 0x7fffffff
  s_cmp_gt_u32 s21, 1
  s_cbranch_scc1 .Lpqgiu8_nx_ok
  s_mov_b32    s26, 0                     ; nb11 = 0 when n_x == 1
.Lpqgiu8_nx_ok:

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f
  s_lshr_b32 s49, s18, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: lr = tid >> 1 (0..63), lh = tid & 1
  ;   lr < 32  -> gate_va + (n_base + lr) * nb_g1
  ;   lr >= 32 -> up_va   + (n_base + lr - 32) * nb_u1
  v_lshrrev_b32_e32 v32, 1, v56           ; lr (0..63)
  v_and_b32_e32     v33, 1, v56           ; lh (0..1)
  v_and_b32_e32     v38, 31, v32          ; lr32 (0..31)
  v_add_nc_u32_e32  v34, s32, v38         ; n_global = n_base + lr32
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo           ; w_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo           ; lh == 0
  s_and_b32         s61, s60, s64         ; w_dr_valid

  ; Gate row ptr -> v[57:58], then overwrite with Up row ptr if lr >= 32!
  v_mul_lo_u32      v35, v34, s22
  v_mul_hi_u32      v36, v34, s22
  v_add_co_u32      v57, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s9, v36, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, 32, v32       ; lr >= 32 (is_up)
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgiu8_wptr_dn
  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v57, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s11, v36, vcc_lo
.Lpqgiu8_wptr_dn:
  s_mov_b32 exec_lo, s50

  v_mul_lo_u32      v61, v32, 144
  v_lshlrev_b32_e32 v67, 5, v33
  v_add_nc_u32_e32  v61, v61, v67
  v_add_nc_u32_e32  v67, 2,   v67
  v_lshlrev_b32_e32 v69, 2,   v32

  ; X loader: 128 threads = 32 tokens x 4 lanes/token
  v_lshrrev_b32_e32 v32, 2, v56
  v_and_b32_e32     v33, 3, v56
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65

  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v68, 5, v33
  v_add_nc_u32_e32  v62, v62, v68
  v_add_nc_u32_e32  v62, 9216, v62
  v_lshlrev_b32_e32 v70, 2, v32

  ; x_row_ptr = src1 + tok(xr)*nb12 + slot(xr)*nb11 -> v[59:60]
  v_mov_b32_e32 v59, s12
  v_mov_b32_e32 v60, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqgiu8_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:14336
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s27
  v_mul_hi_u32      v39, v36, s27
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s26
  v_mul_hi_u32      v39, v37, s26
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
.Lpqgiu8_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA read offsets (identical: waves 0..1 read sh_W[0..31]=gate, waves 2..3 read sh_W[32..63]=up!)
  v_and_b32_e32     v32, 15, v56
  v_lshrrev_b32_e32 v33, 5,  v56
  v_lshlrev_b32_e32 v33, 4,  v33
  v_add_nc_u32_e32  v33, v33, v32
  v_mul_lo_u32      v63, v33, 144
  v_lshlrev_b32_e32 v65, 2,   v33
  v_mul_lo_u32      v64, v32, 144
  v_add_nc_u32_e32  v64, 9216, v64
  v_bfe_u32         v66, v56, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v34, 3, v66\n"
             "  v_add_nc_u32_e32  v63, v63, v34\n"
             "  v_add_nc_u32_e32  v64, v64, v34\n"
             "  v_lshlrev_b32_e32 v66, 5, v66\n";
    } else {
        s += "  v_lshlrev_b32_e32 v66, 2, v66\n";
    }
    s += R"ASM(
  s_mov_b32 s48, 0
)ASM";
    emit_pq4_iu8_64x32_kloop_prefetched(s, ".Lpqgiu8", ".Lpqgiu8_epilogue", is_gfx12);
    s += R"ASM(.Lpqgiu8_epilogue:
  ; Wait for all waves to finish reading sh_W in the final K-block before Waves 2..3 overwrite sh_W[0..4095]!
  s_barrier
  ; Waves 2..3 stage up[0..31, 0..31] into sh_W[0..4095], then Waves 0..1 compute silu(gate)*up & store!
  v_and_b32_e32     v40, 15, v56          ; lane16
  v_lshrrev_b32_e32 v39, 5,  v56          ; wave (0..3)
  v_readfirstlane_b32 s52, v39
  v_and_b32_e32     v38, 1,  v39          ; wave & 1
  v_lshlrev_b32_e32 v38, 4,  v38          ; (wave & 1) * 16
  v_add_nc_u32_e32  v38, v38, v40         ; n_loc (0..31)
  v_bfe_u32         v41, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41           ; half * 8\n";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v54, 7, v38           ; n_loc * 128
  v_lshlrev_b32_e32 v55, 2, v41           ; half * 4
  v_add_nc_u32_e32  v54, v54, v55         ; lds_up_base = n_loc * 128 + half * 4

  s_cmp_ge_u32 s52, 2
  s_cbranch_scc0 .Lpqgiu8_up_wait
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lpqgiu8_up_wait\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int off = (h * 16 + (is_gfx12 ? r : r * 2)) * 4;
            char ub[96];
            std::snprintf(ub, sizeof(ub), "  ds_store_b32 v54, v%d offset:%d\n", acc, off);
            s += ub;
        }
    }
    s += R"ASM(.Lpqgiu8_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc1 .Lpqgiu8_exit

  ; Waves 0..1 compute silu(gate) * up and store to dst_va + tok*dst_nb2 + slot*dst_nb1 + n_out*4
  v_add_nc_u32_e32  v40, s32, v38         ; n_out = n_base + n_loc
  v_cmp_gt_u32_e32  vcc_lo, s19, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgiu8_exit
  v_lshlrev_b32_e32 v42, 2, v40           ; n_out * 4
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lpqgiu8_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            const int up_off = t_off * 4;
            char sbuf[2048];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lpqgiu8_st_sk_%d\n"
                "  ds_load_b32      v52, v54 offset:%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:14336\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_mul_f32_e32    v53, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32    v53, v53\n"
                "  v_add_f32_e32    v53, 1.0, v53\n"
                "  v_rcp_f32_e32    v53, v53\n"
                "  v_mul_f32_e32    v53, v%d, v53\n"
                "  v_mul_f32_e32    v53, v53, v52\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  v_mul_lo_u32      v47, v45, s31\n"
                "  v_mul_hi_u32      v48, v45, s31\n"
                "  v_add_co_u32      v49, vcc_lo, s16, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s17, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s30\n"
                "  v_mul_hi_u32      v48, v46, s30\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_store_b32  v[49:50], v53, off\n"
                ".Lpqgiu8_st_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, up_off, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(.Lpqgiu8_exit:
  s_endpgm
.end_kernel
)ASM";
}


// 17e. mul_mat_id_wsum_wmma_128x64_pq4_1_iu8: ka_mul_mat_id_t (80 B)
//      128x64 GFX1151 INT8 WMMA MoE weighted-sum (moe_plan_t64, 264 B/task, wg=256, lds=28928 B).
//      4x fewer WGs + 2x less hot-expert W traffic vs 64x32!
inline void append_mul_mat_id_wsum_wmma_128x64_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_128x64_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 72
  .lds 28928
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0                   ; save tid (0..255)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq128)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks64), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; w_va_lo, w_va_hi, w_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqw128_exit

  ; MoE task = tasks64_va + wg_z * 264
  s_mul_i32    s48, s4, 264
  s_mul_hi_u32 s49, s4, 264
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0    ; s46 = expert, s47 = count (0..64)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqw128_exit
  s_min_u32    s47, s47, 64

  ; Cache sh_pairs[0..count-1] in LDS @ 28672
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqw128_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:28672
.Lpqw128_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert check
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lpqw128_exit
  s_mul_i32    s48, s46, s21              ; e * nb02
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lpqw128_exp_ok
  s_mov_b32    s22, 0
.Lpqw128_exp_ok:

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f
  s_lshr_b32 s46, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 256 threads = 128 rows x 2 lanes/row (lr=tid>>1, lh=tid&1)
  v_lshrrev_b32_e32 v32, 1, v80
  v_and_b32_e32     v33, 1, v80
  v_add_nc_u32_e32  v34, s28, v32
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo

  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v87, 5, v33
  v_add_nc_u32_e32  v85, v85, v87
  v_add_nc_u32_e32  v87, 2, v87

  ; X loader: 256 threads = 64 tokens x 4 lanes/token (xr=tid>>2, xl=tid&3)
  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65

  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 5, v33
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 18432, v86

  ; x_row_ptr = src1 + tok(xr)*nb12 + slot(xr)*nb11 -> v[83:84]
  v_mov_b32_e32 v83, s10
  v_mov_b32_e32 v84, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqw128_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:28672
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s22
  v_mul_hi_u32      v39, v37, s22
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
.Lpqw128_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA layout
  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v91, v36, 144
  v_lshlrev_b32_e32 v93, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35            ; w_m_off (0 or 32)
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0           ; m_wave_cnt (0..32)

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v92, v37, 144
  v_add_nc_u32_e32  v92, 18432, v92

  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v38, 3,   v38\n"
             "  v_add_nc_u32_e32  v91, v91, v38\n"
             "  v_add_nc_u32_e32  v92, v92, v38\n"
             "  v_add_nc_u32_e32  v39, v35, v38\n"
             "  v_lshlrev_b32_e32 v94, 3,   v39\n";
    } else {
        s += "  v_lshlrev_b32_e32 v94, 2,   v35         ; w_m * 128\n"
             "  v_lshlrev_b32_e32 v39, 5,   v38         ; half * 32\n"
             "  v_add_nc_u32_e32  v94, v94, v39         ; dx0_rd (b128 even/odd layout)\n";
    }
    s += R"ASM(
  s_mov_b32 s48, 0
)ASM";
    emit_pq4_iu8_128x64_kloop_prefetched(s, ".Lpqw128", ".Lpqw128_store", is_gfx12, true);
    s += R"ASM(.Lpqw128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqw128_exit
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_and_b32_e32     v98, 3,  v98
  v_lshlrev_b32_e32 v98, 5,  v98
  v_add_nc_u32_e32  v97, v98, v97
  v_add_nc_u32_e32  v95, s28, v97         ; n_out0
  v_bfe_u32         v96, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96           ; half * 8\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v95
  s_mov_b32         s50, vcc_lo           ; nh0_mask
  v_add_nc_u32_e32  v97, 16, v95
  v_cmp_gt_u32_e32  vcc_lo, s17, v97
  s_mov_b32         s51, vcc_lo           ; nh1_mask
  v_lshlrev_b32_e32 v98, 2,  v95          ; nh0_byte_off
  v_lshlrev_b32_e32 v99, 2,  v97          ; nh1_byte_off
)ASM";
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) {
            s += "  s_cmp_le_u32 s59, 16\n"
                 "  s_cbranch_scc1 .Lpqw128_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v100, %d, v96\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v100\n"
                "  v_cndmask_b32_e32 v100, 0, v100, vcc_lo\n"
                "  v_add_nc_u32_e32 v100, s58, v100\n"
                "  v_lshlrev_b32_e32 v100, 2, v100\n"
                "  ds_load_b32      v%d, v100 offset:28672\n",
                t_off, 32 + r);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            char wb[768];
            std::snprintf(wb, sizeof(wb),
                "  v_lshrrev_b32_e32 v%d, 8,   v%d\n"
                "  v_and_b32_e32     v102, 255, v%d\n"
                "  v_mul_lo_u32      v103, v%d, s26\n"
                "  v_mul_hi_u32      v104, v%d, s26\n"
                "  v_add_co_u32      v105, vcc_lo, s24, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, s25, v104, vcc_lo\n"
                "  v_lshlrev_b32_e32 v103, 2, v102\n"
                "  v_add_co_u32      v105, vcc_lo, v105, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                "  global_load_b32   v%d, v[105:106], off\n",
                40 + r, 32 + r, 32 + r, 40 + r, 40 + r, 48 + r);
            s += wb;
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            const int acc0  = 0  + mh * 8 + r;
            const int acc1  = 16 + mh * 8 + r;
            char ab[1024];
            std::snprintf(ab, sizeof(ab),
                "  v_add_nc_u32_e32 v100, %d, v96\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v100\n"
                "  s_mov_b32        s52, vcc_lo\n"
                "  s_cmp_eq_u32     s52, 0\n"
                "  s_cbranch_scc1   .Lpqw128_st_%d_%d\n"
                "  v_mul_lo_u32     v103, v%d, s27\n"
                "  v_mul_hi_u32     v104, v%d, s27\n"
                "  v_add_co_u32     v105, vcc_lo, s14, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                "  s_and_b32        s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lpqw128_nh0_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v98\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lpqw128_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32        s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lpqw128_nh1_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v99\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lpqw128_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lpqw128_st_%d_%d:\n",
                t_off, mh, r,
                40 + r, 40 + r,
                mh, r, acc0, 48 + r, mh, r,
                mh, r, acc1, 48 + r, mh, r,
                mh, r);
            s += ab;
        }
    }
    s += R"ASM(.Lpqw128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 17f. mul_mat_id_glu_wmma_64x64_pq4_1_iu8: ka_mul_mat_id_glu_t (96 B)
//      Fused MoE Gate + Up + SiLU using 128x64 GFX1151 INT8 WMMA (moe_plan_t64, 264 B/task, wg=256, lds=28928 B)!
//      Waves w_n in {0,1} compute gate[n0..n0+63], Waves w_n in {2,3} compute up[n0..n0+63], sharing X in LDS!
inline void append_mul_mat_id_glu_wmma_64x64_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_wmma_64x64_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 76
  .lds 28928
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v80, v0                   ; save tid (0..255)
  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128), ids_va[14:15](tasks64)
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va[16:17], K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), dst_nb1(30), dst_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lpqgiu864_exit

  ; MoE task = tasks64_va + wg_z * 264
  s_mul_i32    s48, s4, 264
  s_mul_hi_u32 s49, s4, 264
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0    ; s46 = expert, s47 = count (0..64)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqgiu864_exit
  s_min_u32    s47, s47, 64

  ; Cache sh_pairs[0..count-1] in LDS @ 28672
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgiu864_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:28672
.Lpqgiu864_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert check
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lpqgiu864_exit
  s_mul_i32    s48, s46, s23
  s_mul_hi_u32 s49, s46, s23
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s25
  s_mul_hi_u32 s49, s46, s25
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_and_b32    s21, s21, 0x7fffffff
  s_cmp_gt_u32 s21, 1
  s_cbranch_scc1 .Lpqgiu864_nx_ok
  s_mov_b32    s26, 0
.Lpqgiu864_nx_ok:

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000
  s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: lr = tid >> 1 (0..127), lh = tid & 1
  ;   lr < 64  -> gate_va + (n_base + lr) * nb_g1
  ;   lr >= 64 -> up_va   + (n_base + lr - 64) * nb_u1
  v_lshrrev_b32_e32 v32, 1, v80           ; lr (0..127)
  v_and_b32_e32     v33, 1, v80           ; lh (0..1)
  v_and_b32_e32     v38, 63, v32          ; lr64 (0..63)
  v_add_nc_u32_e32  v34, s32, v38         ; n_global = n_base + lr64
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  v_mul_lo_u32      v35, v34, s22
  v_mul_hi_u32      v36, v34, s22
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, 64, v32       ; lr >= 64 (is_up)
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgiu864_wptr_dn
  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v81, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s11, v36, vcc_lo
.Lpqgiu864_wptr_dn:
  s_mov_b32 exec_lo, s50

  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v87, 5, v33
  v_add_nc_u32_e32  v85, v85, v87
  v_add_nc_u32_e32  v87, 2, v87

  ; X loader: 256 threads = 64 tokens x 4 lanes/token
  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65

  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 5, v33
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 18432, v86

  v_mov_b32_e32 v83, s12
  v_mov_b32_e32 v84, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqgiu864_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:28672
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s27
  v_mul_hi_u32      v39, v36, s27
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s26
  v_mul_hi_u32      v39, v37, s26
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
.Lpqgiu864_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA layout (w_n in {0,1}=Gate, w_n in {2,3}=Up; w_m in {0,1}=tokens 0..31 / 32..63)
  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v91, v36, 144
  v_lshlrev_b32_e32 v93, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35            ; w_m_off (0 or 32)
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v92, v37, 144
  v_add_nc_u32_e32  v92, 18432, v92

  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v38, 3,   v38\n"
             "  v_add_nc_u32_e32  v91, v91, v38\n"
             "  v_add_nc_u32_e32  v92, v92, v38\n"
             "  v_add_nc_u32_e32  v39, v35, v38\n"
             "  v_lshlrev_b32_e32 v94, 3,   v39\n";
    } else {
        s += "  v_lshlrev_b32_e32 v94, 2,   v35         ; w_m * 128\n"
             "  v_lshlrev_b32_e32 v39, 5,   v38         ; half * 32\n"
             "  v_add_nc_u32_e32  v94, v94, v39         ; dx0_rd (b128 even/odd layout)\n";
    }
    s += R"ASM(
  s_mov_b32 s48, 0
)ASM";
    emit_pq4_iu8_128x64_kloop_prefetched(s, ".Lpqgiu864", ".Lpqgiu864_epilogue", is_gfx12, true);
    s += R"ASM(.Lpqgiu864_epilogue:
  ; ALL 8 waves wait before w_n>=2 overwrites sh_W[0..16383]!
  s_barrier
  v_and_b32_e32     v97, 15, v80          ; lane16
  v_lshrrev_b32_e32 v98, 5,  v80          ; wave (0..7)
  v_and_b32_e32     v99, 3,  v98          ; w_n (0..3)
  v_readfirstlane_b32 s52, v99            ; uniform w_n (0..3)
  v_and_b32_e32     v99, 1,  v99          ; w_n & 1
  v_lshlrev_b32_e32 v99, 5,  v99          ; (w_n & 1) * 32
  v_add_nc_u32_e32  v99, v99, v97         ; n_loc0 (0..15 or 32..47)
  v_bfe_u32         v96, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96           ; half * 8\n";
    }
    s += R"ASM(  ; lds_up0 = n_loc0 * 256 + w_m_off * 4 + half * 4 -> v105 (nh=1 is +4096)
  v_lshlrev_b32_e32 v105, 8, v99
  v_add_nc_u32_e32  v106, s58, v96
  v_lshlrev_b32_e32 v106, 2, v106
  v_add_nc_u32_e32  v105, v105, v106

  s_cmp_ge_u32 s52, 2
  s_cbranch_scc0 .Lpqgiu864_up_wait
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqgiu864_up_wait
)ASM";
    for (int nh = 0; nh < 2; ++nh) {
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lpqgiu864_up_nh_%d\n",
                    nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 16 + mh * 8 + r;
                const int off = nh * 4096 + (mh * 16 + (is_gfx12 ? r : r * 2)) * 4;
                char ub[96];
                std::snprintf(ub, sizeof(ub), "  ds_store_b32 v105, v%d offset:%d\n", acc, off);
                s += ub;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lpqgiu864_up_nh_%d:\n", nh);
        s += nend;
    }
    s += R"ASM(.Lpqgiu864_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc1 .Lpqgiu864_exit
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqgiu864_exit

  ; Waves w_n in {0,1} compute silu(gate) * up and store to dst_va + tok*dst_nb2 + slot*dst_nb1 + n_out*4
  v_add_nc_u32_e32  v95, s32, v99         ; n_out0 = n_base + n_loc0
)ASM";
    if (is_gfx12) {
        for (int nh = 0; nh < 2; ++nh) {
            char nbuf[384];
            std::snprintf(nbuf, sizeof(nbuf),
                "  v_add_nc_u32_e32 v97, %d, v95\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s19, v97\n"
                "  s_and_saveexec_b32 s50, vcc_lo\n"
                "  s_cbranch_execz .Lpqgiu864_nh_sk_%d\n"
                "  v_lshlrev_b32_e32 v98, 2, v97\n",
                nh * 16, nh);
            s += nbuf;
            for (int mh = 0; mh < 2; ++mh) {
                if (mh == 1) {
                    char msk[96];
                    std::snprintf(msk, sizeof(msk),
                        "  s_cmp_le_u32 s59, 16\n"
                        "  s_cbranch_scc1 .Lpqgiu864_nh_sk_%d\n",
                        nh);
                    s += msk;
                }
                for (int r = 0; r < 8; ++r) {
                    const int acc    = nh * 16 + mh * 8 + r;
                    const int t_off  = mh * 16 + r;
                    const int up_off = nh * 4096 + t_off * 4;
                    char sbuf[1792];
                    std::snprintf(sbuf, sizeof(sbuf),
                        "  v_add_nc_u32_e32 v99, %d, v96\n"
                        "  v_cmp_gt_u32_e32 vcc_lo, s59, v99\n"
                        "  s_and_saveexec_b32 s51, vcc_lo\n"
                        "  s_cbranch_execz .Lpqgiu864_st_%d\n"
                        "  ds_load_b32      v106, v105 offset:%d\n"
                        "  v_add_nc_u32_e32 v100, s58, v99\n"
                        "  v_lshlrev_b32_e32 v100, 2, v100\n"
                        "  ds_load_b32      v100, v100 offset:28672\n"
                        "  s_waitcnt lgkmcnt(0)\n"
                        "  v_mul_f32_e32    v107, 0xbfb8aa3b, v%d\n"
                        "  v_exp_f32_e32    v107, v107\n"
                        "  v_add_f32_e32    v107, 1.0, v107\n"
                        "  v_rcp_f32_e32    v107, v107\n"
                        "  v_mul_f32_e32    v107, v%d, v107\n"
                        "  v_mul_f32_e32    v107, v107, v106\n"
                        "  v_lshrrev_b32_e32 v101, 8, v100\n"
                        "  v_and_b32_e32     v102, 255, v100\n"
                        "  v_mul_lo_u32      v103, v101, s31\n"
                        "  v_mul_hi_u32      v104, v101, s31\n"
                        "  v_add_co_u32      v108, vcc_lo, s16, v103\n"
                        "  v_add_co_ci_u32_e32 v109, vcc_lo, s17, v104, vcc_lo\n"
                        "  v_mul_lo_u32      v103, v102, s30\n"
                        "  v_mul_hi_u32      v104, v102, s30\n"
                        "  v_add_co_u32      v108, vcc_lo, v108, v103\n"
                        "  v_add_co_ci_u32_e32 v109, vcc_lo, v109, v104, vcc_lo\n"
                        "  v_add_co_u32      v108, vcc_lo, v108, v98\n"
                        "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v109, vcc_lo\n"
                        "  global_store_b32  v[108:109], v107, off\n"
                        ".Lpqgiu864_st_%d:\n"
                        "  s_mov_b32 exec_lo, s51\n",
                        t_off, acc, up_off, acc, acc, acc);
                    s += sbuf;
                }
            }
            char nend[96];
            std::snprintf(nend, sizeof(nend),
                ".Lpqgiu864_nh_sk_%d:\n"
                "  s_mov_b32 exec_lo, s50\n",
                nh);
            s += nend;
        }
    } else {
        s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s19, v95
  s_mov_b32         s50, vcc_lo           ; nh0_mask
  v_add_nc_u32_e32  v97, 16, v95
  v_cmp_gt_u32_e32  vcc_lo, s19, v97
  s_mov_b32         s51, vcc_lo           ; nh1_mask
  v_lshlrev_b32_e32 v98, 2,  v95          ; nh0_byte_off
  v_lshlrev_b32_e32 v99, 2,  v97          ; nh1_byte_off
)ASM";
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                s += "  s_cmp_le_u32 s59, 16\n"
                     "  s_cbranch_scc1 .Lpqgiu864_exit\n";
            }
            for (int r = 0; r < 8; ++r) {
                const int t_off = mh * 16 + r * 2;
                char lb[320];
                std::snprintf(lb, sizeof(lb),
                    "  v_add_nc_u32_e32 v100, %d, v96\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v100\n"
                    "  v_cndmask_b32_e32 v100, 0, v100, vcc_lo\n"
                    "  v_add_nc_u32_e32 v100, s58, v100\n"
                    "  v_lshlrev_b32_e32 v100, 2, v100\n"
                    "  ds_load_b32      v%d, v100 offset:28672\n"
                    "  ds_load_b32      v%d, v105 offset:%d\n"
                    "  ds_load_b32      v%d, v105 offset:%d\n",
                    t_off,
                    32 + r,
                    40 + r, t_off * 4,
                    48 + r, 4096 + t_off * 4);
                s += lb;
            }
            s += "  s_waitcnt lgkmcnt(0)\n";
            for (int r = 0; r < 8; ++r) {
                const int t_off = mh * 16 + r * 2;
                const int acc0  = 0  + mh * 8 + r;
                const int acc1  = 16 + mh * 8 + r;
                char sb[2048];
                std::snprintf(sb, sizeof(sb),
                    "  v_add_nc_u32_e32 v100, %d, v96\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v100\n"
                    "  s_mov_b32        s52, vcc_lo\n"
                    "  s_cmp_eq_u32     s52, 0\n"
                    "  s_cbranch_scc1   .Lpqgiu864_st_%d_%d\n"
                    "  v_lshrrev_b32_e32 v101, 8,   v%d\n"
                    "  v_and_b32_e32     v102, 255, v%d\n"
                    "  v_mul_lo_u32      v103, v101, s31\n"
                    "  v_mul_hi_u32      v104, v101, s31\n"
                    "  v_add_co_u32      v108, vcc_lo, s16, v103\n"
                    "  v_add_co_ci_u32_e32 v109, vcc_lo, s17, v104, vcc_lo\n"
                    "  v_mul_lo_u32      v103, v102, s30\n"
                    "  v_mul_hi_u32      v104, v102, s30\n"
                    "  v_add_co_u32      v108, vcc_lo, v108, v103\n"
                    "  v_add_co_ci_u32_e32 v109, vcc_lo, v109, v104, vcc_lo\n"
                    "  v_mul_f32_e32     v106, 0xbfb8aa3b, v%d\n"
                    "  v_mul_f32_e32     v107, 0xbfb8aa3b, v%d\n"
                    "  v_exp_f32_e32     v106, v106\n"
                    "  v_exp_f32_e32     v107, v107\n"
                    "  v_add_f32_e32     v106, 1.0, v106\n"
                    "  v_add_f32_e32     v107, 1.0, v107\n"
                    "  v_rcp_f32_e32     v106, v106\n"
                    "  v_rcp_f32_e32     v107, v107\n"
                    "  v_mul_f32_e32     v106, v%d, v106\n"
                    "  v_mul_f32_e32     v107, v%d, v107\n"
                    "  v_mul_f32_e32     v106, v106, v%d\n"
                    "  v_mul_f32_e32     v107, v107, v%d\n"
                    "  s_and_b32         s53, s52, s50\n"
                    "  s_and_saveexec_b32 s54, s53\n"
                    "  s_cbranch_execz   .Lpqgiu864_nh0_%d_%d\n"
                    "  v_add_co_u32      v110, vcc_lo, v108, v98\n"
                    "  v_add_co_ci_u32_e32 v111, vcc_lo, 0, v109, vcc_lo\n"
                    "  global_store_b32  v[110:111], v106, off\n"
                    ".Lpqgiu864_nh0_%d_%d:\n"
                    "  s_mov_b32 exec_lo, s54\n"
                    "  s_and_b32         s53, s52, s51\n"
                    "  s_and_saveexec_b32 s54, s53\n"
                    "  s_cbranch_execz   .Lpqgiu864_nh1_%d_%d\n"
                    "  v_add_co_u32      v110, vcc_lo, v108, v99\n"
                    "  v_add_co_ci_u32_e32 v111, vcc_lo, 0, v109, vcc_lo\n"
                    "  global_store_b32  v[110:111], v107, off\n"
                    ".Lpqgiu864_nh1_%d_%d:\n"
                    "  s_mov_b32 exec_lo, s54\n"
                    ".Lpqgiu864_st_%d_%d:\n",
                    t_off, mh, r,
                    32 + r, 32 + r,
                    acc0, acc1, acc0, acc1, 40 + r, 48 + r,
                    mh, r, mh, r,
                    mh, r, mh, r,
                    mh, r);
                s += sb;
            }
        }
    }
    s += R"ASM(.Lpqgiu864_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 20. rms_norm_gated_sig_q8_pq128_w32_f32: ka_rms_norm_fused_q8_16_t (wg=32, gx=ne1, gy=ne2)
//     Zero-LDS wave32 RMS_NORM(ne0==128) * w * sigmoid(gate) -> F32 dst + in-register FWHT-128 -> q8_pq128!
//     Eliminates all 30 Qwen4 GDN ssm_out quantize_f32_to_q8_pq128 launches + barriers per graph!
inline void append_rms_norm_gated_sig_q8_pq128_w32_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel rms_norm_gated_sig_q8_pq128_w32_f32
  .workgroup_id x y
  .vgprs 24
  .sgprs 36
  .lds 0
  .kernarg_size 104
  .max_workgroup_size 32
  .arg by_value 0 104

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, gate_va (res_va)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va (unused), w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0 (128), nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b64  s[20:21], s[0:1], 0x40      ; gate_nb1 (nb_r1), gate_nb2 (nb_r2)
  s_load_b128 s[24:27], s[0:1], 0x50      ; nb_w1, nb_w2, q8_va_lo, q8_va_hi
  s_load_b64  s[30:31], s[0:1], 0x60      ; q8_nb1, q8_nb2
  s_waitcnt lgkmcnt(0)

  ; q8_blk_va -> s[22:23] = q8_va + s3*q8_nb2 + s2*q8_nb1
  s_mul_i32    s28, s3, s31
  s_mul_hi_u32 s29, s3, s31
  s_add_u32    s22, s26, s28
  s_addc_u32   s23, s27, s29
  s_mul_i32    s28, s2, s30
  s_mul_hi_u32 s29, s2, s30
  s_add_u32    s22, s22, s28
  s_addc_u32   s23, s23, s29

  ; src += s3*nb02 + s2*nb01
  s_mul_i32    s28, s3, s18
  s_mul_hi_u32 s29, s3, s18
  s_add_u32    s4,  s4, s28
  s_addc_u32   s5,  s5, s29
  s_mul_i32    s28, s2, s15
  s_mul_hi_u32 s29, s2, s15
  s_add_u32    s4,  s4, s28
  s_addc_u32   s5,  s5, s29

  ; gate += s3*gate_nb2 + s2*gate_nb1
  s_mul_i32    s28, s3, s21
  s_mul_hi_u32 s29, s3, s21
  s_add_u32    s6,  s6, s28
  s_addc_u32   s7,  s7, s29
  s_mul_i32    s28, s2, s20
  s_mul_hi_u32 s29, s2, s20
  s_add_u32    s6,  s6, s28
  s_addc_u32   s7,  s7, s29

  ; dst += s3*nb2 + s2*nb1
  s_mul_i32    s28, s3, s19
  s_mul_hi_u32 s29, s3, s19
  s_add_u32    s12, s12, s28
  s_addc_u32   s13, s13, s29
  s_mul_i32    s28, s2, s16
  s_mul_hi_u32 s29, s2, s16
  s_add_u32    s12, s12, s28
  s_addc_u32   s13, s13, s29

  ; w += s3*nb_w2 + s2*nb_w1
  s_mul_i32    s28, s3, s25
  s_mul_hi_u32 s29, s3, s25
  s_add_u32    s10, s10, s28
  s_addc_u32   s11, s11, s29
  s_mul_i32    s28, s2, s24
  s_mul_hi_u32 s29, s2, s24
  s_add_u32    s10, s10, s28
  s_addc_u32   s11, s11, s29

  v_lshlrev_b32_e32 v3,  4, v0            ; lane * 16
  v_lshlrev_b32_e32 v20, 2, v0            ; lane * 4
  global_load_b128 v[4:7],   v3, s[4:5]
  global_load_b128 v[16:19], v3, s[10:11]
  global_load_b128 v[12:15], v3, s[6:7]
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_mul_f32_e32 v1, 0x3c000000, v1        ; 1/128
  v_add_f32_e32 v1, s17, v1
  v_rsq_f32_e32 v1, v1
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v12, 0xbfb8aa3b, v12
  v_mul_f32_e32 v13, 0xbfb8aa3b, v13
  v_mul_f32_e32 v14, 0xbfb8aa3b, v14
  v_mul_f32_e32 v15, 0xbfb8aa3b, v15
  v_exp_f32_e32 v12, v12
  v_exp_f32_e32 v13, v13
  v_exp_f32_e32 v14, v14
  v_exp_f32_e32 v15, v15
  v_add_f32_e32 v12, 1.0, v12
  v_add_f32_e32 v13, 1.0, v13
  v_add_f32_e32 v14, 1.0, v14
  v_add_f32_e32 v15, 1.0, v15
  v_rcp_f32_e32 v12, v12
  v_rcp_f32_e32 v13, v13
  v_rcp_f32_e32 v14, v14
  v_rcp_f32_e32 v15, v15
  v_mul_f32_e32 v4, v4, v1
  v_mul_f32_e32 v5, v5, v1
  v_mul_f32_e32 v6, v6, v1
  v_mul_f32_e32 v7, v7, v1
  v_mul_f32_e32 v4, v4, v16
  v_mul_f32_e32 v5, v5, v17
  v_mul_f32_e32 v6, v6, v18
  v_mul_f32_e32 v7, v7, v19
  v_mul_f32_e32 v4, v4, v12
  v_mul_f32_e32 v5, v5, v13
  v_mul_f32_e32 v6, v6, v14
  v_mul_f32_e32 v7, v7, v15
  s_or_b32     s28, s12, s13
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrgs_skip_f32
  global_store_b128 v3, v[4:7], s[12:13] slc
.Lrgs_skip_f32:
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 8, 20, 0, 22, 26, is_pq4_2);
    s += R"ASM(  s_endpgm
.end_kernel
)ASM";
}

// 21. mul_sigmoid_q8_pq128_f32: 64 B kernarg (wg=32, gx=(ne0/128)*ne1, gy=ne2)
//     Zero-LDS wave32 dst = x * sigmoid(gate) + in-register FWHT-128 -> q8_pq128!
//     Eliminates all 10 Qwen4 QSA wo SIGMOID + MUL + quantize_f32_to_q8_pq128 launches + barriers per graph!
inline void append_mul_sigmoid_q8_pq128_f32(std::string & s, bool is_pq4_2 = false) {
    s += R"ASM(
.kernel mul_sigmoid_q8_pq128_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 28
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va(4:5), gate_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), q8_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_blk_h_log2(12), nb_x1(13), nb_x2(14), nb_g1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb_g2(16), nb_d1(17), nb_d2(18), q8_nb2(19)
  s_waitcnt lgkmcnt(0)

  ; head = s2 >> log2, sub_bytes = (s2 & ((1<<log2)-1)) << 9
  s_lshr_b32   s20, s2, s12               ; head
  s_lshl_b32   s21, 1,  s12
  s_sub_u32    s21, s21, 1
  s_and_b32    s21, s2, s21               ; sub (0..(ne0/128)-1)
  s_lshl_b32   s22, s21, 9                ; sub * 512 B

  ; x_va += s3*nb_x2 + head*nb_x1 + sub_bytes
  s_mul_i32    s24, s3, s14
  s_mul_hi_u32 s25, s3, s14
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25
  s_mul_i32    s24, s20, s13
  s_mul_hi_u32 s25, s20, s13
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, 0

  ; gate_va += s3*nb_g2 + head*nb_g1 + sub_bytes
  s_mul_i32    s24, s3, s16
  s_mul_hi_u32 s25, s3, s16
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25
  s_mul_i32    s24, s20, s15
  s_mul_hi_u32 s25, s20, s15
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25
  s_add_u32    s6,  s6, s22
  s_addc_u32   s7,  s7, 0

  ; dst_va += s3*nb_d2 + head*nb_d1 + sub_bytes (skip if dst_va == 0: dead F32 store elision!)
  s_or_b32     s24, s8, s9
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lms_dst_addr_skip
  s_mul_i32    s24, s3, s18
  s_mul_hi_u32 s25, s3, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s20, s17
  s_mul_hi_u32 s25, s20, s17
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, 0
.Lms_dst_addr_skip:

  ; q8_va += s3*q8_nb2 + s2*144
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25
  s_mul_i32    s24, s2, 144
  s_mul_hi_u32 s25, s2, 144
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  v_lshlrev_b32_e32 v1, 4, v0             ; lane * 16
  v_lshlrev_b32_e32 v2, 2, v0             ; lane * 4
  global_load_b128  v[4:7],  v1, s[4:5]
  global_load_b128  v[8:11], v1, s[6:7]
  s_waitcnt vmcnt(0)

  v_mul_f32_e32 v8,  0xbfb8aa3b, v8
  v_mul_f32_e32 v9,  0xbfb8aa3b, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v8,  1.0, v8
  v_add_f32_e32 v9,  1.0, v9
  v_add_f32_e32 v10, 1.0, v10
  v_add_f32_e32 v11, 1.0, v11
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
  s_or_b32     s24, s8, s9
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lms_skip_f32
  global_store_b128 v1, v[4:7], s[8:9]
.Lms_skip_f32:
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 8, 2, 0, 10, 20, is_pq4_2);
    s += R"ASM(  s_endpgm
.end_kernel
)ASM";
}

// 20. hc_up_pre_wmma_128x64_pq4_1_iu8: ka_hc_up_pre_pq4_wmma_t (wg=256, gx=n_embd/128, gy=1, gz=div_ceil(nt,64))
//     Fused Qwen4 mHC up-proj (PQ4_1 x q8_pq128 INT8 WMMA) + sigmoid + 4-stream DSV4_HC_PRE + inline FWHT-128 q8_pq128!
//     Eliminates 80x 64MB gate DRAM writes + 80x 64MB gate DRAM reads (= 10.24 GB!) + 80x quantize launches per Qwen4 pp2048!
inline void append_hc_up_pre_wmma_128x64_pq4_1_iu8(std::string & s, bool is_gfx12 = false, bool f16_xn = false) {
    const std::string kname = f16_xn ? "hc_up_pre_wmma_128x64_pq4_1_iu8_f16x"
                                     : "hc_up_pre_wmma_128x64_pq4_1_iu8";
    s += "\n.kernel " + kname + "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 160
  .sgprs 80
  .lds 28672
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0                   ; save tid (0..255)
  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_va[8:9], lo_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_va[16:17], K(18), n_embd(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nt(20), w_nb1(21), lo_nb1(22), xn_nb1(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; xn_nb2(24), dst_nb1(25), q8_nb1(26), scale(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s28, s19
  s_cbranch_scc1 .Lhcu128_exit

  s_lshl_b32   s49, s4, 6                 ; tok_base = wg_z * 64
  s_cmp_ge_u32 s49, s20
  s_cbranch_scc1 .Lhcu128_exit
  s_sub_u32    s47, s20, s49
  s_min_u32    s47, s47, 64               ; m_count = min(64, nt - tok_base)

  s_mov_b32  s56, 0x0f0f0f0f              ; nibble mask
  s_mov_b32  s57, 0x40800000              ; 4.0f (neg8q)
  s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128

  ; Stream stride in w_va: n_embd * w_nb1 -> s[68:69]
  s_mul_i32    s68, s19, s21
  s_mul_hi_u32 s69, s19, s21

  ; W loader: 256 threads = 128 rows x 2 lanes/row (lr=tid>>1, lh=tid&1)
  v_lshrrev_b32_e32 v32, 1, v80           ; lr (0..127)
  v_and_b32_e32     v33, 1, v80           ; lh (0..1)
  v_add_nc_u32_e32  v34, s28, v32         ; n_global = n_base + lr
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo           ; w_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo           ; lh == 0
  s_and_b32         s61, s60, s64         ; w_dr_valid

  ; w_row_ptr = w_va + n_global * w_nb1 -> v[81:82] (advanced per stream s=0..3!)
  v_mul_lo_u32      v35, v34, s21
  v_mul_hi_u32      v36, v34, s21
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo

  ; lds_w_wr = lr*144 + lh*32 -> v85; w_q_off = 2 + lh*32 -> v87
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v87, 5, v33
  v_add_nc_u32_e32  v85, v85, v87
  v_add_nc_u32_e32  v87, 2, v87

  ; X loader: 256 threads = 64 tokens x 4 lanes/token (xr=tid>>2, xl=tid&3)
  v_lshrrev_b32_e32 v32, 2, v80           ; xr (0..63)
  v_and_b32_e32     v33, 3, v80           ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo           ; x_valid
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo           ; xl == 0
  s_and_b32         s63, s62, s65         ; x_d_valid

  ; lds_x_wr = 18432 + xr*144 + xl*32 -> v86; x_q_off = xl*32 -> v95
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 5, v33
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 18432, v86

  ; x_row_ptr = lo_va + (tok_base + xr) * lo_nb1 -> v[83:84]
  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s22
  v_mul_hi_u32      v37, v35, s22
  v_add_co_u32      v83, vcc_lo, s10, v36
  v_add_co_ci_u32_e32 v84, vcc_lo, s11, v37, vcc_lo

  ; Wave WMMA layout: wave = tid >> 5 (0..7), w_n = wave & 3 (0..3), w_m = wave >> 2 (0..1)
  v_and_b32_e32     v32, 15, v80          ; lane16 (0..15)
  v_lshrrev_b32_e32 v33, 5,  v80          ; wave (0..7)
  v_and_b32_e32     v34, 3,  v33          ; w_n (0..3)
  v_lshrrev_b32_e32 v35, 2,  v33          ; w_m (0..1)
  v_lshlrev_b32_e32 v34, 5,  v34          ; w_n * 32
  v_add_nc_u32_e32  v36, v34, v32         ; n_local0 = w_n*32 + lane16 (0..127)
  v_mul_lo_u32      v91, v36, 144         ; w0_rd (sh_W @ 0)
  v_lshlrev_b32_e32 v93, 2,   v36         ; dr0_rd (sh_dr @ 27648)

  v_lshlrev_b32_e32 v35, 5,  v35          ; w_m * 32
  v_readfirstlane_b32 s58, v35            ; uniform w_m_off (0 or 32)
  s_add_u32         s66, s49, s58         ; uniform m_base_wave = tok_base + w_m_off
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0           ; uniform m_wave_cnt (0..32)

  v_add_nc_u32_e32  v37, v35, v32         ; m_local0 = w_m*32 + lane16
  v_mul_lo_u32      v92, v37, 144
  v_add_nc_u32_e32  v92, 18432, v92       ; x0_rd

  v_bfe_u32         v38, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v38, 3,   v38         ; half * 8\n"
             "  v_add_nc_u32_e32  v91, v91, v38         ; w0_rd += half * 8\n"
             "  v_add_nc_u32_e32  v92, v92, v38         ; x0_rd += half * 8\n"
             "  v_add_nc_u32_e32  v39, v35, v38         ; w_m*32 + half*8\n"
             "  v_lshlrev_b32_e32 v94, 3,   v39         ; dx0_rd\n";
    } else {
        s += "  v_lshlrev_b32_e32 v94, 2,   v35         ; w_m * 128\n"
             "  v_lshlrev_b32_e32 v39, 5,   v38         ; half * 32\n"
             "  v_add_nc_u32_e32  v94, v94, v39         ; dx0_rd (b128 even/odd layout)\n";
    }
    s += R"ASM(
  ; Zero 32-element mix accumulator v[128:159]
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", 128 + i);
        s += zb;
    }
    s += "  s_mov_b32 s67, 0                        ; stream s = 0..3\n"
         ".Lhcu128_sloop:\n";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += "  s_mov_b32 s48, 0                        ; blk = 0\n";
    emit_pq4_iu8_128x64_kloop_prefetched(s, ".Lhcu128", ".Lhcu128_acc", is_gfx12);
    s += R"ASM(.Lhcu128_acc:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lhcu128_nexts
  ; xn_s_va = xn_va + s67 * xn_nb1 -> s[70:71]
  s_mul_i32    s50, s67, s23
  s_mul_hi_u32 s51, s67, s23
  s_add_u32    s70, s12, s50
  s_addc_u32   s71, s13, s51

  v_and_b32_e32     v96, 15, v80          ; lane16
  v_lshrrev_b32_e32 v97, 5,  v80          ; wave (0..7)
  v_and_b32_e32     v97, 3,  v97          ; w_n (0..3)
  v_lshlrev_b32_e32 v97, 5,  v97          ; w_n * 32
  v_add_nc_u32_e32  v96, v97, v96         ; n_local0 (0..127)
  v_add_nc_u32_e32  v97, s28, v96         ; n_out0
  v_bfe_u32         v98, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v98, 3, v98           ; half * 8\n";
    } else {
        s += R"ASM(  ; Branchless fast-path for full 32x128 tile
  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lhcu128_acc_slow
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s19
  s_cbranch_scc1 .Lhcu128_acc_slow
  v_add_nc_u32_e32 v102, s66, v98
  v_mul_lo_u32     v103, v102, s24
  v_mul_hi_u32     v104, v102, s24
)ASM";
        s += f16_xn ? "  v_lshlrev_b32_e32 v100, 1, v97\n"
                    : "  v_lshlrev_b32_e32 v100, 2, v97\n";
        s += R"ASM(  v_add_co_u32     v105, vcc_lo, s70, v103
  v_add_co_ci_u32_e32 v106, vcc_lo, s71, v104, vcc_lo
  v_add_co_u32     v105, vcc_lo, v105, v100
  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo
  s_lshl_b32       s52, s24, 1
  s_lshr_b32       s53, s24, 31
)ASM";
        for (int mh = 0; mh < 2; ++mh) {
            for (int r = 0; r < 8; ++r) {
                char lb[256];
                if (f16_xn) {
                    std::snprintf(lb, sizeof(lb),
                        "  global_load_u16 v%d, v[105:106], off slc\n"
                        "  global_load_u16 v%d, v[105:106], off offset:32 slc\n",
                        32 + r, 40 + r);
                } else {
                    std::snprintf(lb, sizeof(lb),
                        "  global_load_b32 v%d, v[105:106], off slc\n"
                        "  global_load_b32 v%d, v[105:106], off offset:64 slc\n",
                        32 + r, 40 + r);
                }
                s += lb;
                if (!(mh == 1 && r == 7)) {
                    s += "  v_add_co_u32     v105, vcc_lo, s52, v105\n"
                         "  v_add_co_ci_u32_e32 v106, vcc_lo, s53, v106, vcc_lo\n";
                }
            }
            for (int nh = 0; nh < 2; ++nh) {
                for (int r = 0; r < 8; ++r) {
                    const int acc = nh * 16 + mh * 8 + r;
                    char sbuf[256];
                    std::snprintf(sbuf, sizeof(sbuf),
                        "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
                        "  v_exp_f32_e32 v%d, v%d\n"
                        "  v_add_f32_e32 v%d, 0x3f800000, v%d\n"
                        "  v_rcp_f32_e32 v%d, v%d\n",
                        acc, acc, acc, acc, acc, acc, acc, acc);
                    s += sbuf;
                }
            }
            s += "  s_waitcnt vmcnt(0)\n";
            for (int r = 0; r < 8; ++r) {
                const int acc0 = 0  + mh * 8 + r;
                const int acc1 = 16 + mh * 8 + r;
                char fbuf[256];
                if (f16_xn) {
                    std::snprintf(fbuf, sizeof(fbuf),
                        "  v_cvt_f32_f16_e32 v%d, v%d\n"
                        "  v_cvt_f32_f16_e32 v%d, v%d\n"
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                        32 + r, 32 + r, 40 + r, 40 + r,
                        128 + acc0, 32 + r, acc0,
                        128 + acc1, 40 + r, acc1);
                } else {
                    std::snprintf(fbuf, sizeof(fbuf),
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                        128 + acc0, 32 + r, acc0,
                        128 + acc1, 40 + r, acc1);
                }
                s += fbuf;
            }
        }
        s += "  s_branch .Lhcu128_nexts\n.Lhcu128_acc_slow:\n";
    }
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v99, %d, v97\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s19, v99\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lhcu128_nh_sk_%d\n"
            "  v_lshlrev_b32_e32 v100, %d, v99\n",
            nh * 16, nh, f16_xn ? 1 : 2);
        s += nbuf;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lhcu128_nh_sk_%d\n",
                    nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char lbuf[1024];
                std::snprintf(lbuf, sizeof(lbuf),
                    "  v_mov_b32_e32 v%d, 0\n"
                    "  v_add_nc_u32_e32 v101, %d, v98\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v101\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lhcu128_xld_%d_%d_%d\n"
                    "  v_add_nc_u32_e32 v102, s66, v101\n"
                    "  v_mul_lo_u32     v103, v102, s24\n"
                    "  v_mul_hi_u32     v104, v102, s24\n"
                    "  v_add_co_u32     v105, vcc_lo, s70, v103\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, s71, v104, vcc_lo\n"
                    "  v_add_co_u32     v105, vcc_lo, v105, v100\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                    "  %s  v%d, v[105:106], off\n"
                    ".Lhcu128_xld_%d_%d_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    32 + r, t_off, nh, mh, r, f16_xn ? "global_load_u16" : "global_load_b32", 32 + r, nh, mh, r);
                s += lbuf;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 16 + mh * 8 + r;
                char sbuf[256];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
                    "  v_exp_f32_e32 v%d, v%d\n"
                    "  v_add_f32_e32 v%d, 0x3f800000, v%d\n"
                    "  v_rcp_f32_e32 v%d, v%d\n",
                    acc, acc, acc, acc, acc, acc, acc, acc);
                s += sbuf;
            }
            s += "  s_waitcnt vmcnt(0)\n";
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 16 + mh * 8 + r;
                char fbuf[160];
                if (f16_xn) {
                    std::snprintf(fbuf, sizeof(fbuf),
                        "  v_cvt_f32_f16_e32 v%d, v%d\n"
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                        32 + r, 32 + r, 128 + acc, 32 + r, acc);
                } else {
                    std::snprintf(fbuf, sizeof(fbuf),
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                        128 + acc, 32 + r, acc);
                }
                s += fbuf;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lhcu128_nh_sk_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += nend;
    }

    s += R"ASM(.Lhcu128_nexts:
  v_add_co_u32        v81, vcc_lo, s68, v81
  v_add_co_ci_u32_e32 v82, vcc_lo, s69, v82, vcc_lo
  s_add_u32           s67, s67, 1
  s_cmp_lt_u32        s67, 4
  s_cbranch_scc0      .Lhcu128_epi
  s_barrier
  s_branch            .Lhcu128_sloop

.Lhcu128_epi:
)ASM";
    for (int i = 0; i < 32; ++i) {
        char mb[64];
        std::snprintf(mb, sizeof(mb), "  v_mul_f32_e32 v%d, s27, v%d\n", 128 + i, 128 + i);
        s += mb;
    }
    s += R"ASM(  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lhcu128_q8chk
  s_or_b32     s50, s14, s15
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc1 .Lhcu128_q8chk
  v_and_b32_e32     v96, 15, v80          ; lane16
  v_lshrrev_b32_e32 v97, 5,  v80          ; wave (0..7)
  v_and_b32_e32     v97, 3,  v97          ; w_n (0..3)
  v_lshlrev_b32_e32 v97, 5,  v97          ; w_n * 32
  v_add_nc_u32_e32  v96, v97, v96         ; n_local0 (0..127)
  v_add_nc_u32_e32  v97, s28, v96         ; n_out0
  v_bfe_u32         v98, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v98, 3, v98           ; half * 8\n";
    } else {
        s += R"ASM(  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lhcu128_epi_slow
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s19
  s_cbranch_scc1 .Lhcu128_epi_slow
  v_add_nc_u32_e32 v102, s66, v98
  v_mul_lo_u32     v103, v102, s25
  v_mul_hi_u32     v104, v102, s25
  v_lshlrev_b32_e32 v100, 2, v97
  v_add_co_u32     v105, vcc_lo, s14, v103
  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo
  v_add_co_u32     v105, vcc_lo, v105, v100
  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo
  s_lshl_b32       s52, s25, 1
  s_lshr_b32       s53, s25, 31
)ASM";
        for (int mh = 0; mh < 2; ++mh) {
            for (int r = 0; r < 8; ++r) {
                const int acc0 = 0  + mh * 8 + r;
                const int acc1 = 16 + mh * 8 + r;
                char fb[256];
                std::snprintf(fb, sizeof(fb),
                    "  global_store_b32 v[105:106], v%d, off slc\n"
                    "  global_store_b32 v[105:106], v%d, off offset:64 slc\n",
                    128 + acc0, 128 + acc1);
                s += fb;
                if (!(mh == 1 && r == 7)) {
                    s += "  v_add_co_u32     v105, vcc_lo, s52, v105\n"
                         "  v_add_co_ci_u32_e32 v106, vcc_lo, s53, v106, vcc_lo\n";
                }
            }
        }
        s += "  s_branch .Lhcu128_q8chk\n.Lhcu128_epi_slow:\n";
    }
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v99, %d, v97\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s19, v99\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lhcu128_st_nh_%d\n"
            "  v_lshlrev_b32_e32 v100, 2, v99\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lhcu128_st_nh_%d\n",
                    nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 16 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sbuf[1024];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_add_nc_u32_e32 v101, %d, v98\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v101\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lhcu128_st_%d\n"
                    "  v_add_nc_u32_e32 v102, s66, v101\n"
                    "  v_mul_lo_u32     v103, v102, s25\n"
                    "  v_mul_hi_u32     v104, v102, s25\n"
                    "  v_add_co_u32     v105, vcc_lo, s14, v103\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                    "  v_add_co_u32     v105, vcc_lo, v105, v100\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                    "  global_store_b32 v[105:106], v%d, off\n"
                    ".Lhcu128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, 128 + acc, acc);
                s += sbuf;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lhcu128_st_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += nend;
    }

    // Optional inline FWHT-128 -> q8_pq128 via LDS (0..16383 = 32 tokens x 128 F32 per half!)
    s += R"ASM(.Lhcu128_q8chk:
  s_or_b32 s50, s16, s17
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc1 .Lhcu128_exit

  s_barrier
  s_mul_i32    s50, s2, 144
  s_mul_hi_u32 s51, s2, 144
  s_add_u32    s16, s16, s50
  s_addc_u32   s17, s17, s51

  v_lshrrev_b32_e32 v99,  5,  v80         ; wave (0..7)
  v_readfirstlane_b32 s72, v99            ; wave_u (0..7)
  s_lshr_b32        s73, s72, 2           ; w_m_u (0 or 1)
  v_and_b32_e32     v100, 31, v80         ; lane (0..31)
  v_lshlrev_b32_e32 v101, 2,  v100        ; lane * 4 (q8 byte off)
  v_lshlrev_b32_e32 v102, 4,  v100        ; lane * 16 (LDS b128 col off)
  v_and_b32_e32     v96, 15, v80
  v_and_b32_e32     v97, 3,  v99
  v_lshlrev_b32_e32 v97, 5,  v97
  v_add_nc_u32_e32  v96, v97, v96         ; n_local0 (0..127)
  v_bfe_u32         v98, v80, 4, 1        ; half (0 or 1)
)ASM";
    s += is_gfx12 ? "  v_lshlrev_b32_e32 v103, 12, v98         ; half * 4096\n"
                  : "  v_lshlrev_b32_e32 v103, 9, v98          ; half * 512\n";
    s += R"ASM(  v_lshlrev_b32_e32 v104, 2, v96          ; n_local0 * 4
  v_add_nc_u32_e32  v103, v103, v104      ; lds_st0 = half*512 + n_local0*4
)ASM";
    for (int mhalf = 0; mhalf < 2; ++mhalf) {
        char mb[1024];
        std::snprintf(mb, sizeof(mb),
            "  s_cmp_eq_u32 s73, %d\n"
            "  s_cbranch_scc0 .Lhcu128_q8w_%d\n",
            mhalf, mhalf);
        s += mb;
        for (int mh = 0; mh < 2; ++mh) {
            for (int r = 0; r < 8; ++r) {
                const int row_off = (mh * 16 + (is_gfx12 ? r : r * 2)) * 512;
                const int a0 = 128 + 0 * 16 + mh * 8 + r;
                const int a1 = 128 + 1 * 16 + mh * 8 + r;
                std::snprintf(mb, sizeof(mb),
                    "  ds_store_b32 v103, v%d offset:%d\n"
                    "  ds_store_b32 v103, v%d offset:%d\n",
                    a0, row_off, a1, row_off + 64);
                s += mb;
            }
        }
        std::snprintf(mb, sizeof(mb),
            ".Lhcu128_q8w_%d:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n",
            mhalf);
        s += mb;
        for (int tr = 0; tr < 4; ++tr) {
            std::snprintf(mb, sizeof(mb),
                "  s_lshl_b32 s74, s72, 2\n"
                "  s_add_u32  s74, s74, %d\n"
                "  s_add_u32  s75, s74, %d\n"
                "  s_cmp_lt_u32 s75, s47\n"
                "  s_cbranch_scc0 .Lhcu128_q8r_%d_%d\n"
                "  s_lshl_b32 s78, s74, 9\n"
                "  v_add_nc_u32_e32 v105, s78, v102\n"
                "  ds_load_b128 v[4:7], v105 offset:0\n"
                "  s_add_u32    s78, s49, s75\n"
                "  s_mul_i32    s76, s78, s26\n"
                "  s_mul_hi_u32 s77, s78, s26\n"
                "  s_add_u32    s76, s16, s76\n"
                "  s_addc_u32   s77, s17, s77\n"
                "  s_waitcnt lgkmcnt(0)\n",
                tr, mhalf * 32, mhalf, tr);
            s += mb;
            emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 12, 101, 100, 76, 50);
            std::snprintf(mb, sizeof(mb), ".Lhcu128_q8r_%d_%d:\n", mhalf, tr);
            s += mb;
        }
        if (mhalf == 0) {
            s += "  s_barrier\n";
        }
    }
    s += R"ASM(.Lhcu128_exit:
  s_endpgm
.end_kernel
)ASM";
}


// =============================================================================
// 21. 128x128 GFX1151 INT8 WMMA PQ4_1 x Q8_PQ128 (2x4 tiles/wave = 64 WMMAs/wave/K-block!)
//     224 VGPRs (4 waves/SIMD * 224 = 896 <= 1536 -> full 8 waves/CU!), 38.4 KiB LDS (< 64 KiB)
//     Cuts W DRAM reads, W nibble unpack, sh_W stores/loads by 2.0x and total LDS/WMMA by 25%!
//     Paired with moe_plan_t128, reduces Qwen4-256E pp2048 MoE weight rereads from ~1.56x -> ~1.01x!
// =============================================================================
inline void append_moe_plan_t128(std::string & s) {
    s += R"ASM(
.kernel moe_plan_t128
  .workgroup_id x
  .vgprs 24
  .sgprs 48
  .lds 12352
  .kernarg_size 40
  .max_workgroup_size 256
  .arg by_value 0 40

  s_load_b128 s[8:11],  s[0:1], 0x0       ; ids_va, tasks_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; n_used, n_tok, n_expert(|0x80000000=skip_inv), max_tasks
  s_load_b64  s[16:17], s[0:1], 0x20      ; ids_nb0, ids_nb1
  s_waitcnt lgkmcnt(0)

  s_mov_b32     s34, 520                  ; task stride = 8 + 128*4 = 520 B
  s_lshr_b32    s35, s14, 31              ; skip_invalid flag
  s_and_b32     s14, s14, 0x7fffffff      ; real n_expert
  s_sub_u32     s19, 1, s35
  s_add_u32     s19, s14, s19             ; n_buckets (<= 1025)

  ; Phase 0b: zero sh_cnt (@0) and sh_pos (@8208)
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Lm128_zlds:
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm128_zlds_dn
  v_lshlrev_b32_e32 v3, 2, v1
  ds_store_b32      v3, v2 offset:0
  ds_store_b32      v3, v2 offset:8208
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Lm128_zlds
.Lm128_zlds_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier

  ; Pass 1: histogram sh_cnt[e] via ds_add_u32
  v_mov_b32_e32 v6,  1
  v_mov_b32_e32 v17, s14
  v_mov_b32_e32 v18, -1
  v_mov_b32_e32 v5,  v0
.Lm128_p1_tlp:
  v_cmp_gt_u32_e32 vcc_lo, s13, v5
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm128_p1_dn
  v_mul_lo_u32  v7, v5, s17
  s_mov_b32     s20, 0
.Lm128_p1_slp:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lm128_p1_tnx
  s_mul_i32         s21, s20, s16
  v_add_nc_u32_e32  v8,  s21, v7
  global_load_b32   v9,  v8,  s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32  s35, 0
  s_cbranch_scc0 .Lm128_p1_skipinv
  v_cmp_le_u32_e32  vcc_lo, s14, v9
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo
  v_lshlrev_b32_e32 v10, 2, v9
  ds_add_u32        v10, v6 offset:0
  s_branch .Lm128_p1_snx
.Lm128_p1_skipinv:
  v_cmp_gt_u32_e32  vcc_lo, s14, v9
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lm128_p1_skdn
  v_lshlrev_b32_e32 v10, 2, v9
  ds_add_u32        v10, v6 offset:0
.Lm128_p1_skdn:
  s_mov_b32 exec_lo, s22
.Lm128_p1_snx:
  s_add_u32 s20, s20, 1
  s_branch .Lm128_p1_slp
.Lm128_p1_tnx:
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32 v5, 256, v5
  s_branch .Lm128_p1_tlp
.Lm128_p1_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Step 2: exclusive prefix sum of ceil(sh_cnt[e]/128) -> sh_base[e] (@4104)
  v_and_b32_e32     v19, 31, v0
  v_lshrrev_b32_e32 v20, 5,  v0
  v_readfirstlane_b32 s26, v20
  s_mov_b32 s20, 0
  s_mov_b32 s21, 0
.Lm128_ps_lp:
  s_cmp_lt_u32 s20, s19
  s_cbranch_scc0 .Lm128_ps_dn
  v_add_nc_u32_e32  v1, s20, v0
  v_mov_b32_e32     v7, 0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm128_ps_lddn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2 offset:0
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v7, 127, v3
  v_lshrrev_b32_e32 v7, 7,   v7
.Lm128_ps_lddn:
  s_mov_b32 exec_lo, s18
  v_mov_b32_e32     v8, v7
)ASM";
    for (int st = 0; st < 5; ++st) {
        const int delta = 1 << st;
        char psb[512];
        std::snprintf(psb, sizeof(psb),
            "  v_subrev_nc_u32_e32 v2, %d, v19\n"
            "  v_and_b32_e32       v2, 31, v2\n"
            "  v_lshlrev_b32_e32   v2, 2,  v2\n"
            "  ds_bpermute_b32     v3, v2, v8\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_le_u32_e32    vcc_lo, %d, v19\n"
            "  v_cndmask_b32_e32   v3, 0, v3, vcc_lo\n"
            "  v_add_nc_u32_e32    v8, v8, v3\n",
            delta, delta);
        s += psb;
    }
    s += R"ASM(  v_sub_nc_u32_e32  v9, v8, v7
  v_cmp_eq_u32_e32  vcc_lo, 31, v19
  s_and_saveexec_b32 s18, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v20
  ds_store_b32      v2, v8 offset:12320
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mov_b32 s22, 0
  s_mov_b32 s27, 0
.Lm128_ws_lp:
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc0 .Lm128_ws_dn
  s_lshl_b32    s28, s27, 2
  v_mov_b32_e32 v2,  s28
  ds_load_b32   v3,  v2 offset:12320
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s29, v3
  s_add_u32 s22, s22, s29
  s_cmp_lt_u32 s27, s26
  s_cbranch_scc0 .Lm128_ws_nx
  v_add_nc_u32_e32 v9, v9, v3
.Lm128_ws_nx:
  s_add_u32 s27, s27, 1
  s_branch .Lm128_ws_lp
.Lm128_ws_dn:
  v_add_nc_u32_e32 v9, s21, v9
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm128_ps_stdn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_store_b32      v2, v9 offset:4104
.Lm128_ps_stdn:
  s_mov_b32 exec_lo, s18
  s_add_u32 s21, s21, s22
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_add_u32 s20, s20, 256
  s_branch .Lm128_ps_lp
.Lm128_ps_dn:
  ; Zero only unused tail tasks [carry..max_tasks-1].count (disjoint from Pass 2 [0..carry-1]!)
  v_add_nc_u32_e32 v1, s21, v0
  v_mov_b32_e32    v2, 0
.Lm128_zlp:
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm128_zdn
  v_mul_lo_u32      v3, v1, s34
  v_add_nc_u32_e32  v3, 4,  v3
  global_store_b32  v3, v2, s[10:11]
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Lm128_zlp
.Lm128_zdn:
  s_mov_b32 exec_lo, s18

  ; Pass 2: scatter pairs via ds_add_rtn_u32 on sh_pos
  v_mov_b32_e32 v5, v0
.Lm128_p2_tlp:
  v_cmp_gt_u32_e32 vcc_lo, s13, v5
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm128_exit
  v_mul_lo_u32  v7, v5, s17
  s_mov_b32     s20, 0
.Lm128_p2_slp:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lm128_p2_tnx
  s_mul_i32         s21, s20, s16
  v_add_nc_u32_e32  v8,  s21, v7
  global_load_b32   v9,  v8,  s[8:9]
  s_waitcnt vmcnt(0)
  s_mov_b32         s22, exec_lo
  s_cmp_eq_u32      s35, 0
  s_cbranch_scc0    .Lm128_p2_skipinv
  v_cmp_le_u32_e32  vcc_lo, s14, v9
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo
  s_branch .Lm128_p2_do
.Lm128_p2_skipinv:
  v_cmp_gt_u32_e32  vcc_lo, s14, v9
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz   .Lm128_p2_snx
.Lm128_p2_do:
  v_lshlrev_b32_e32 v10, 2, v9
  ds_add_rtn_u32    v11, v10, v6 offset:8208
  ds_load_b32       v12, v10 offset:4104
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v13, 7, v11           ; pos >> 7
  v_add_nc_u32_e32  v13, v12, v13         ; task_id = task_base + (pos >> 7)
  v_cmp_gt_u32_e32  vcc_lo, s15, v13
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz   .Lm128_p2_ov
  v_mul_lo_u32      v14, v13, s34         ; task_id * 520
  v_and_b32_e32     v15, 127, v11         ; sub = pos & 127
  v_lshlrev_b32_e32 v16, 2,   v15
  v_add_nc_u32_e32  v16, 8,   v16
  v_add_nc_u32_e32  v16, v14, v16
  v_lshlrev_b32_e32 v21, 8,   v5
  v_or_b32_e32      v21, s20, v21
  global_store_b32  v16, v21, s[10:11]
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz   .Lm128_p2_nh
  ds_load_b32       v23, v10 offset:0
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e32  vcc_lo, s14, v9
  v_cndmask_b32_e32 v22, v18, v9, vcc_lo
  v_sub_nc_u32_e32  v23, v23, v11
  v_min_u32_e32     v23, 128, v23
  global_store_b64  v14, v[22:23], s[10:11]
.Lm128_p2_nh:
  s_mov_b32 exec_lo, s24
.Lm128_p2_ov:
  s_mov_b32 exec_lo, s23
.Lm128_p2_snx:
  s_mov_b32 exec_lo, s22
  s_add_u32 s20, s20, 1
  s_branch .Lm128_p2_slp
.Lm128_p2_tnx:
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32 v5, 256, v5
  s_branch .Lm128_p2_tlp
.Lm128_exit:
  s_mov_b32 exec_lo, s18
  s_endpgm
.end_kernel
)ASM";
}

// Shared zero-stall register-prefetched 128x128 INT8 WMMA K-loop (.vgprs 224, .lds >= 38400).
// Each wave computes 32 N x 64 M = 2x4 = 8 tiles (64 INT8 WMMAs per K-block)!
// Contract:
//   v[0:63]    FP32 accumulators (nh=0: 0..31, nh=1: 32..63; mh=0..3 at +0,+8,+16,+24)
//   v[64:127]  INT32 accumulators (64 + fp32_idx)
//   v[128:175] Double-buffered WMMA operands (even: 128..151, odd: 152..175)
//   v[176:203] Prefetch regs (W: 176..183, dr: 184, dx/n8: 186..187, X: 188..203)
//   v208 tid, v[209:210] w_row_ptr, v[211:212] x_row_ptr
//   v213 lds_w_wr, v214 lds_x_wr, v215 w_q_off, v216 x_q_off
//   v217 w0_rd, v218 x0_rd, v219 dr0_rd, v220 dx0_rd
//   s46 blk_end, s48 blk_start, s56 0x0f0f0f0f, s57 4.0f, s59 m_wave_cnt (0..64)
//   s60..s64 w_valid, w_dr_valid, x_valid, x_d_valid, lh==0 (== xl==0!)
inline void emit_pq4_iu8_128x128_kloop_prefetched(std::string & s, const char * pfx, const char * done_label, bool slc_w = false, bool is_gfx12 = false) {
    const char * wslc = (slc_w && !is_gfx12) ? " slc" : "";
    const char * ds_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    vr    = is_gfx12 ? 1 : 3;
    auto emit_loads = [&](const char * tag, bool step_ptrs) {
        if (step_ptrs) {
            s += "  s_mov_b32         s51, 66\n"
                 "  s_mov_b32         s52, 144\n"
                 "  v_add_co_u32      v209, vcc_lo, s51, v209\n"
                 "  v_add_co_ci_u32_e32 v210, vcc_lo, 0, v210, vcc_lo\n"
                 "  v_add_co_u32      v204, vcc_lo, s51, v204\n"
                 "  v_add_co_ci_u32_e32 v205, vcc_lo, 0, v205, vcc_lo\n"
                 "  v_add_co_u32      v211, vcc_lo, s52, v211\n"
                 "  v_add_co_ci_u32_e32 v212, vcc_lo, 0, v212, vcc_lo\n"
                 "  v_add_co_u32      v206, vcc_lo, s52, v206\n"
                 "  v_add_co_ci_u32_e32 v207, vcc_lo, 0, v207, vcc_lo\n";
        }
        char lb[2560];
        std::snprintf(lb, sizeof(lb),
            "  s_and_b32         s50, s60, s62\n"
            "  s_cmp_eq_u32      s50, -1\n"
            "  s_cbranch_scc0    %s_%s_slow\n"
            "  s_and_saveexec_b32 s50, s64\n"
            "  global_load_u16   v184, v[209:210], off%s\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  global_load_b128  v[176:179], v[204:205], off offset:0%s\n"
            "  global_load_b128  v[180:183], v[204:205], off offset:16%s\n"
            "  s_and_saveexec_b32 s50, s64\n"
            "  global_load_b64   v[186:187], v[211:212], off offset:128\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  global_load_b128  v[188:191], v[206:207], off offset:0\n"
            "  global_load_b128  v[192:195], v[206:207], off offset:16\n"
            "  global_load_b128  v[196:199], v[206:207], off offset:32\n"
            "  global_load_b128  v[200:203], v[206:207], off offset:48\n"
            "  s_branch          %s_%s_lddn\n"
            "%s_%s_slow:\n"
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz %s_%s_dr\n"
            "  global_load_u16   v184, v[209:210], off%s\n"
            "%s_%s_dr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  global_load_b128  v[176:179], v[204:205], off offset:0%s\n"
            "  global_load_b128  v[180:183], v[204:205], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_xd\n"
            "  global_load_b64   v[186:187], v[211:212], off offset:128\n"
            "%s_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_xld\n"
            "  global_load_b128  v[188:191], v[206:207], off offset:0\n"
            "  global_load_b128  v[192:195], v[206:207], off offset:16\n"
            "  global_load_b128  v[196:199], v[206:207], off offset:32\n"
            "  global_load_b128  v[200:203], v[206:207], off offset:48\n"
            "%s_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_lddn:\n",
            pfx, tag, wslc, wslc, wslc, pfx, tag,
            pfx, tag, pfx, tag, wslc, pfx, tag,
            pfx, tag, wslc, wslc, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag);
        s += lb;
    };

    char ent[96];
    std::snprintf(ent, sizeof(ent), "%s_kentry:\n", pfx);
    s += ent;
    for (int v = 176; v <= 203; ++v) {
        if (v == 185) continue;
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    char hdr[160];
    std::snprintf(hdr, sizeof(hdr),
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += hdr;
    // Hoist loop-invariant sh_dr (v221), sh_dx/n8 (v222), and stepped W/X q-ptrs (v[204:207]) once!
    s += "  s_mul_i32         s51, s48, 66\n"
         "  v_add_co_u32      v209, vcc_lo, s51, v209\n"
         "  v_add_co_ci_u32_e32 v210, vcc_lo, 0, v210, vcc_lo\n"
         "  v_add_co_u32      v204, vcc_lo, v209, v215\n"
         "  v_add_co_ci_u32_e32 v205, vcc_lo, 0, v210, vcc_lo\n"
         "  s_mul_i32         s52, s48, 144\n"
         "  v_add_co_u32      v211, vcc_lo, s52, v211\n"
         "  v_add_co_ci_u32_e32 v212, vcc_lo, 0, v212, vcc_lo\n"
         "  v_add_co_u32      v206, vcc_lo, v211, v216\n"
         "  v_add_co_ci_u32_e32 v207, vcc_lo, 0, v212, vcc_lo\n"
         "  v_lshlrev_b32_e32 v221, 1,    v208\n";
    if (is_gfx12) {
        s += "  v_mov_b32_e32     v222, v221\n";
    } else {
        s += "  v_and_b32_e32     v128, 0xe0, v208\n"
             "  v_lshlrev_b32_e32 v128, 1,    v128\n"
             "  v_and_b32_e32     v129, 2,    v208\n"
             "  v_lshlrev_b32_e32 v129, 4,    v129\n"
             "  v_and_b32_e32     v130, 0x1c, v208\n"
             "  v_or_b32_e32      v222, v128, v129\n"
             "  v_or_b32_e32      v222, v222, v130\n";
    }
    emit_loads("pre", false);

    // Split vmcnt(4) overlap on full-wave tiles: unpack Half-0 W (K=0..63) + store sh_dr while 4 X loads finish!
    // Half-K LDS layout (22016 B total -> 2 WGs/WGP!):
    //   sh_W  [0..10239]     (128 rows x 80 B)
    //   sh_X  [10240..20479] (128 toks x 80 B)
    //   sh_dr [20480..20991], sh_dx [20992..21503], sh_n8 [21504..22015]
    char kl[320];
    std::snprintf(kl, sizeof(kl),
        "%s_kloop:\n"
        "  s_and_b32         s50, s60, s62\n"
        "  s_cmp_eq_u32      s50, -1\n"
        "  s_cbranch_scc0    %s_w_all\n"
        "  s_waitcnt         vmcnt(4)\n"
        "  s_branch          %s_w_rdy\n"
        "%s_w_all:\n"
        "  s_waitcnt         vmcnt(0)\n"
        "%s_w_rdy:\n",
        pfx, pfx, pfx, pfx, pfx);
    s += kl;

    // Half 0 (K=0..63): unpack low nibbles of W + store sh_dr, then wait X & store xl==0 sh_X + sh_dx/sh_n8
    s += "  s_and_saveexec_b32 s50, s64\n"
         "  v_cvt_f32_f16_e64 v132, v184\n"
         "  ds_store_b32      v221, v132 offset:20480\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  v_and_b32_e32     v128, s56, v176\n"
         "  v_and_b32_e32     v129, s56, v177\n"
         "  v_and_b32_e32     v130, s56, v178\n"
         "  v_and_b32_e32     v131, s56, v179\n"
         "  ds_store_b128     v213, v[128:131] offset:0\n"
         "  v_and_b32_e32     v132, s56, v180\n"
         "  v_and_b32_e32     v133, s56, v181\n"
         "  v_and_b32_e32     v134, s56, v182\n"
         "  v_and_b32_e32     v135, s56, v183\n"
         "  ds_store_b128     v213, v[132:135] offset:16\n"
         "  s_waitcnt         vmcnt(0)\n"
         "  s_and_saveexec_b32 s50, s64\n"
         "  ds_store_b128     v214, v[188:191] offset:0\n"
         "  ds_store_b128     v214, v[192:195] offset:16\n"
         "  ds_store_b128     v214, v[196:199] offset:32\n"
         "  ds_store_b128     v214, v[200:203] offset:48\n"
         "  v_mul_f32_e32     v131, s57,  v187\n"
         "  ds_store_b32      v222, v186 offset:20992\n"
         "  ds_store_b32      v222, v131 offset:21504\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n";

    // Half 0 WMMA (kk = 0..3): init v[64:127] with kFloatBias (0x4b400000) via VOPD hidden behind first 6 LDS loads!
    char h0_go[512];
    std::snprintf(h0_go, sizeof(h0_go),
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %s_h1_enter\n"
        "  s_cmp_gt_u32 s59, 32\n"
        "  s_cbranch_scc0 %s_h0_m32\n"
        "  %s v[128:%d], v217 offset:0\n"
        "  %s v[132:%d], v217 offset:1280\n"
        "  %s v[136:%d], v218 offset:0\n"
        "  %s v[140:%d], v218 offset:1280\n"
        "  %s v[144:%d], v218 offset:2560\n"
        "  %s v[148:%d], v218 offset:3840\n"
        "  s_mov_b32 s51, 0x4b400000\n",
        pfx, pfx,
        ds_ld, 128 + vr, ds_ld, 132 + vr, ds_ld, 136 + vr,
        ds_ld, 140 + vr, ds_ld, 144 + vr, ds_ld, 148 + vr);
    s += h0_go;
    for (int i = 64; i < 128; i += 2) {
        char zb[64];
        std::snprintf(zb, sizeof(zb), "  v_dual_mov_b32 v%d, s51 :: v_dual_mov_b32 v%d, s51\n", i, i + 1);
        s += zb;
    }
    for (int kk = 0; kk < 4; ++kk) {
        const int cb = (kk & 1) ? 152 : 128;
        const int nb = (kk & 1) ? 128 : 152;
        char wbuf[1536];
        if (kk < 3) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  s_waitcnt lgkmcnt(6)\n",
                ds_ld, nb + 0, nb + vr, noff,
                ds_ld, nb + 4, nb + 4 + vr, 1280 + noff,
                ds_ld, nb + 8, nb + 8 + vr, noff,
                ds_ld, nb + 12, nb + 12 + vr, 1280 + noff,
                ds_ld, nb + 16, nb + 16 + vr, 2560 + noff,
                ds_ld, nb + 20, nb + 20 + vr, 3840 + noff);
            s += wbuf;
        } else {
            s += "  s_waitcnt lgkmcnt(0)\n";
        }
        std::snprintf(wbuf, sizeof(wbuf),
            "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[80:87],   v[%d:%d], v[%d:%d], v[80:87]   neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[112:119], v[%d:%d], v[%d:%d], v[112:119] neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[88:95],   v[%d:%d], v[%d:%d], v[88:95]   neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[120:127], v[%d:%d], v[%d:%d], v[120:127] neg_lo:[1,0,0]\n",
            cb + 8, cb + 8 + vr, cb + 0, cb + vr,
            cb + 8, cb + 8 + vr, cb + 4, cb + 4 + vr,
            cb + 12, cb + 12 + vr, cb + 0, cb + vr,
            cb + 12, cb + 12 + vr, cb + 4, cb + 4 + vr,
            cb + 16, cb + 16 + vr, cb + 0, cb + vr,
            cb + 16, cb + 16 + vr, cb + 4, cb + 4 + vr,
            cb + 20, cb + 20 + vr, cb + 0, cb + vr,
            cb + 20, cb + 20 + vr, cb + 4, cb + 4 + vr);
        s += wbuf;
    }
    char h0_m32[384];
    std::snprintf(h0_m32, sizeof(h0_m32),
        "  s_branch %s_h1_enter\n"
        "%s_h0_m32:\n"
        "  %s v[128:%d], v217 offset:0\n"
        "  %s v[132:%d], v217 offset:1280\n"
        "  %s v[136:%d], v218 offset:0\n"
        "  %s v[140:%d], v218 offset:1280\n"
        "  s_mov_b32 s51, 0x4b400000\n",
        pfx, pfx,
        ds_ld, 128 + vr, ds_ld, 132 + vr, ds_ld, 136 + vr, ds_ld, 140 + vr);
    s += h0_m32;
    for (int i = 64; i < 80; i += 2) {
        char zb[128];
        std::snprintf(zb, sizeof(zb),
            "  v_dual_mov_b32 v%d, s51 :: v_dual_mov_b32 v%d, s51\n"
            "  v_dual_mov_b32 v%d, s51 :: v_dual_mov_b32 v%d, s51\n",
            i, i + 1, i + 32, i + 33);
        s += zb;
    }
    for (int kk = 0; kk < 4; ++kk) {
        const int cb = (kk & 1) ? 152 : 128;
        const int nb = (kk & 1) ? 128 : 152;
        char wbuf[1024];
        if (kk < 3) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  s_waitcnt lgkmcnt(4)\n",
                ds_ld, nb + 0, nb + vr, noff,
                ds_ld, nb + 4, nb + 4 + vr, 1280 + noff,
                ds_ld, nb + 8, nb + 8 + vr, noff,
                ds_ld, nb + 12, nb + 12 + vr, 1280 + noff);
            s += wbuf;
        } else {
            s += "  s_waitcnt lgkmcnt(0)\n";
        }
        std::snprintf(wbuf, sizeof(wbuf),
            "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,0,0]\n"
            "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,0,0]\n",
            cb + 8, cb + 8 + vr, cb + 0, cb + vr,
            cb + 8, cb + 8 + vr, cb + 4, cb + 4 + vr,
            cb + 12, cb + 12 + vr, cb + 0, cb + vr,
            cb + 12, cb + 12 + vr, cb + 4, cb + 4 + vr);
        s += wbuf;
    }

    // Half 1 (K=64..127): unpack high nibbles of W + store xl==1 sh_X, then immediately prefetch next K-block!
    char h1_hdr[128];
    std::snprintf(h1_hdr, sizeof(h1_hdr), "%s_h1_enter:\n  s_barrier\n", pfx);
    s += h1_hdr;
    s += "  v_lshrrev_b32_e32 v128, 4, v176\n"
         "  v_lshrrev_b32_e32 v129, 4, v177\n"
         "  v_lshrrev_b32_e32 v130, 4, v178\n"
         "  v_lshrrev_b32_e32 v131, 4, v179\n"
         "  v_and_b32_e32     v128, s56, v128\n"
         "  v_and_b32_e32     v129, s56, v129\n"
         "  v_and_b32_e32     v130, s56, v130\n"
         "  v_and_b32_e32     v131, s56, v131\n"
         "  ds_store_b128     v213, v[128:131] offset:0\n"
         "  v_lshrrev_b32_e32 v132, 4, v180\n"
         "  v_lshrrev_b32_e32 v133, 4, v181\n"
         "  v_lshrrev_b32_e32 v134, 4, v182\n"
         "  v_lshrrev_b32_e32 v135, 4, v183\n"
         "  v_and_b32_e32     v132, s56, v132\n"
         "  v_and_b32_e32     v133, s56, v133\n"
         "  v_and_b32_e32     v134, s56, v134\n"
         "  v_and_b32_e32     v135, s56, v135\n"
         "  ds_store_b128     v213, v[132:135] offset:16\n"
         "  s_xor_b32         s51, s64, -1\n"
         "  s_and_saveexec_b32 s50, s51\n"
         "  ds_store_b128     v214, v[188:191] offset:0\n"
         "  ds_store_b128     v214, v[192:195] offset:16\n"
         "  ds_store_b128     v214, v[196:199] offset:32\n"
         "  ds_store_b128     v214, v[200:203] offset:48\n"
         "  s_mov_b32 exec_lo, s50\n";
    char pf_hdr[256];
    std::snprintf(pf_hdr, sizeof(pf_hdr),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += pf_hdr;
    emit_loads("pf", true);
    char pf_go[512];
    std::snprintf(pf_go, sizeof(pf_go),
        "%s_skip_pf:\n"
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %s_knext\n"
        "  s_cmp_gt_u32 s59, 32\n"
        "  s_cbranch_scc0 %s_m32\n"
        "  %s v[128:%d], v217 offset:0\n"
        "  %s v[132:%d], v217 offset:1280\n"
        "  %s v[136:%d], v218 offset:0\n"
        "  %s v[140:%d], v218 offset:1280\n"
        "  %s v[144:%d], v218 offset:2560\n"
        "  %s v[148:%d], v218 offset:3840\n",
        pfx, pfx, pfx,
        ds_ld, 128 + vr, ds_ld, 132 + vr, ds_ld, 136 + vr,
        ds_ld, 140 + vr, ds_ld, 144 + vr, ds_ld, 148 + vr);
    s += pf_go;

    auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base, int n8_base) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = p * 2;
            const int r1 = p * 2 + 1;
            const int d0 = (acc0_base - 64) + r0;
            const int d1 = (acc1_base - 64) + r0;
            char sc[768];
            std::snprintf(sc, sizeof(sc),
                "  v_dual_add_f32  v168, s51, v%d :: v_dual_add_f32  v169, s51, v%d\n"
                "  v_dual_add_f32  v170, s51, v%d :: v_dual_add_f32  v171, s51, v%d\n"
                "  v_fma_f32       v168, v168, v%d, v%d\n"
                "  v_fma_f32       v170, v170, v%d, v%d\n"
                "  v_fma_f32       v169, v169, v%d, v%d\n"
                "  v_fma_f32       v171, v171, v%d, v%d\n"
                "  v_dual_fmac_f32 v%d,  v128, v168 :: v_dual_fmac_f32 v%d,  v129, v171\n"
                "  v_dual_fmac_f32 v%d,  v129, v170 :: v_dual_fmac_f32 v%d,  v128, v169\n",
                acc0_base + r0, acc0_base + r1,
                acc1_base + r0, acc1_base + r1,
                dx_base + r0, n8_base + r0, dx_base + r0, n8_base + r0,
                dx_base + r1, n8_base + r1, dx_base + r1, n8_base + r1,
                d0, d1 + 1,
                d1, d0 + 1);
            s += sc;
        }
    };

    // Half 1 WMMA (kk = 4..7): fast path (s59 > 32)
    for (int kk = 0; kk < 4; ++kk) {
        const int cb = (kk & 1) ? 152 : 128;
        const int nb = (kk & 1) ? 128 : 152;
        char wbuf[1536];
        if (kk < 3) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  s_waitcnt lgkmcnt(6)\n"
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[80:87],   v[%d:%d], v[%d:%d], v[80:87]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[112:119], v[%d:%d], v[%d:%d], v[112:119] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[88:95],   v[%d:%d], v[%d:%d], v[88:95]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[120:127], v[%d:%d], v[%d:%d], v[120:127] neg_lo:[1,0,0]\n",
                ds_ld, nb + 0, nb + vr, noff,
                ds_ld, nb + 4, nb + 4 + vr, 1280 + noff,
                ds_ld, nb + 8, nb + 8 + vr, noff,
                ds_ld, nb + 12, nb + 12 + vr, 1280 + noff,
                ds_ld, nb + 16, nb + 16 + vr, 2560 + noff,
                ds_ld, nb + 20, nb + 20 + vr, 3840 + noff,
                cb + 8, cb + 8 + vr, cb + 0, cb + vr,
                cb + 8, cb + 8 + vr, cb + 4, cb + 4 + vr,
                cb + 12, cb + 12 + vr, cb + 0, cb + vr,
                cb + 12, cb + 12 + vr, cb + 4, cb + 4 + vr,
                cb + 16, cb + 16 + vr, cb + 0, cb + vr,
                cb + 16, cb + 16 + vr, cb + 4, cb + 4 + vr,
                cb + 20, cb + 20 + vr, cb + 0, cb + vr,
                cb + 20, cb + 20 + vr, cb + 4, cb + 4 + vr);
            s += wbuf;
        } else {
            s += "  ds_load_b32  v128,      v219 offset:20480\n"
                 "  ds_load_b32  v129,      v219 offset:20544\n"
                 "  ds_load_b128 v[132:135], v220 offset:20992\n"
                 "  ds_load_b128 v[136:139], v220 offset:21008\n"
                 "  ds_load_b128 v[140:143], v220 offset:21504\n"
                 "  ds_load_b128 v[144:147], v220 offset:21520\n"
                 "  s_waitcnt lgkmcnt(6)\n";
            std::snprintf(wbuf, sizeof(wbuf),
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[80:87],   v[%d:%d], v[%d:%d], v[80:87]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[112:119], v[%d:%d], v[%d:%d], v[112:119] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[88:95],   v[%d:%d], v[%d:%d], v[88:95]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[120:127], v[%d:%d], v[%d:%d], v[120:127] neg_lo:[1,0,0]\n",
                cb + 8, cb + 8 + vr, cb + 0, cb + vr,
                cb + 8, cb + 8 + vr, cb + 4, cb + 4 + vr,
                cb + 12, cb + 12 + vr, cb + 0, cb + vr,
                cb + 12, cb + 12 + vr, cb + 4, cb + 4 + vr,
                cb + 16, cb + 16 + vr, cb + 0, cb + vr,
                cb + 16, cb + 16 + vr, cb + 4, cb + 4 + vr,
                cb + 20, cb + 20 + vr, cb + 0, cb + vr,
                cb + 20, cb + 20 + vr, cb + 4, cb + 4 + vr);
            s += wbuf;
        }
    }
    s += "  s_mov_b32 s51, 0xcb400000\n"
         "  ds_load_b128 v[152:155], v220 offset:21056\n"
         "  ds_load_b128 v[156:159], v220 offset:21072\n"
         "  ds_load_b128 v[160:163], v220 offset:21568\n"
         "  ds_load_b128 v[164:167], v220 offset:21584\n"
         "  s_waitcnt lgkmcnt(4)\n";
    emit_scale_4(64, 96, 132, 140);
    emit_scale_4(68, 100, 136, 144);
    s += "  ds_load_b128 v[132:135], v220 offset:21120\n"
         "  ds_load_b128 v[136:139], v220 offset:21136\n"
         "  ds_load_b128 v[140:143], v220 offset:21632\n"
         "  ds_load_b128 v[144:147], v220 offset:21648\n"
         "  s_waitcnt lgkmcnt(4)\n";
    emit_scale_4(72, 104, 152, 160);
    emit_scale_4(76, 108, 156, 164);
    s += "  ds_load_b128 v[152:155], v220 offset:21184\n"
         "  ds_load_b128 v[156:159], v220 offset:21200\n"
         "  ds_load_b128 v[160:163], v220 offset:21696\n"
         "  ds_load_b128 v[164:167], v220 offset:21712\n"
         "  s_waitcnt lgkmcnt(4)\n";
    emit_scale_4(80, 112, 132, 140);
    emit_scale_4(84, 116, 136, 144);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(88, 120, 152, 160);
    emit_scale_4(92, 124, 156, 164);

    // Half 1 WMMA (kk = 4..7): medium path (1 <= s59 <= 32)
    char m32_hdr[384];
    std::snprintf(m32_hdr, sizeof(m32_hdr),
        "  s_branch %s_knext\n"
        "%s_m32:\n"
        "  %s v[128:%d], v217 offset:0\n"
        "  %s v[132:%d], v217 offset:1280\n"
        "  %s v[136:%d], v218 offset:0\n"
        "  %s v[140:%d], v218 offset:1280\n",
        pfx, pfx,
        ds_ld, 128 + vr, ds_ld, 132 + vr, ds_ld, 136 + vr, ds_ld, 140 + vr);
    s += m32_hdr;
    for (int kk = 0; kk < 4; ++kk) {
        const int cb = (kk & 1) ? 152 : 128;
        const int nb = (kk & 1) ? 128 : 152;
        char wbuf[1024];
        if (kk < 3) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v217 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  %s v[%d:%d], v218 offset:%d\n"
                "  s_waitcnt lgkmcnt(4)\n"
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,0,0]\n",
                ds_ld, nb + 0, nb + vr, noff,
                ds_ld, nb + 4, nb + 4 + vr, 1280 + noff,
                ds_ld, nb + 8, nb + 8 + vr, noff,
                ds_ld, nb + 12, nb + 12 + vr, 1280 + noff,
                cb + 8, cb + 8 + vr, cb + 0, cb + vr,
                cb + 8, cb + 8 + vr, cb + 4, cb + 4 + vr,
                cb + 12, cb + 12 + vr, cb + 0, cb + vr,
                cb + 12, cb + 12 + vr, cb + 4, cb + 4 + vr);
            s += wbuf;
        } else {
            s += "  ds_load_b32  v128,      v219 offset:20480\n"
                 "  ds_load_b32  v129,      v219 offset:20544\n"
                 "  ds_load_b128 v[132:135], v220 offset:20992\n"
                 "  ds_load_b128 v[136:139], v220 offset:21008\n"
                 "  ds_load_b128 v[140:143], v220 offset:21504\n"
                 "  ds_load_b128 v[144:147], v220 offset:21520\n"
                 "  s_waitcnt lgkmcnt(6)\n";
            std::snprintf(wbuf, sizeof(wbuf),
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,0,0]\n",
                cb + 8, cb + 8 + vr, cb + 0, cb + vr,
                cb + 8, cb + 8 + vr, cb + 4, cb + 4 + vr,
                cb + 12, cb + 12 + vr, cb + 0, cb + vr,
                cb + 12, cb + 12 + vr, cb + 4, cb + 4 + vr);
            s += wbuf;
        }
    }
    s += "  s_mov_b32 s51, 0xcb400000\n"
         "  ds_load_b128 v[152:155], v220 offset:21056\n"
         "  ds_load_b128 v[156:159], v220 offset:21072\n"
         "  ds_load_b128 v[160:163], v220 offset:21568\n"
         "  ds_load_b128 v[164:167], v220 offset:21584\n"
         "  s_waitcnt lgkmcnt(4)\n";
    emit_scale_4(64, 96, 132, 140);
    emit_scale_4(68, 100, 136, 144);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(72, 104, 152, 160);
    emit_scale_4(76, 108, 156, 164);

    char tail[192];
    std::snprintf(tail, sizeof(tail),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
    s += tail;
}

// 21a. mul_mat_wmma_128x128_pq4_1_iu8: ka_mul_mat_id_t (wg=256, gx=div_ceil(N,128), gy=1, gz=div_ceil(M,128))
inline void append_mul_mat_wmma_128x128_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_wmma_128x128_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 72
  .lds 22016
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v208, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq128)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(0=dense, else GRIFFIN idx), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert(0), M
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12(q8_st)
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2(op_nb1)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s4, 7                 ; n_base = wg_z * 128 (M-inner for 4x W L2 reuse!)
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpq128x128_exit

  s_lshl_b32   s49, s2, 7                 ; tok_base = wg_x * 128
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lpq128x128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 128

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000
  s_lshr_b32 s46, s16, 7
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W & X share 256 threads = 128 rows x 2 lanes/row (lr=xr=tid>>1, lh=xl=tid&1)
  v_lshrrev_b32_e32 v128, 1, v208
  v_and_b32_e32     v129, 1, v208
  v_add_nc_u32_e32  v130, s28, v128
  v_cmp_gt_u32_e32  vcc_lo, s17, v130
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v129
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  s_or_b32          s50, s12, s13
  s_cmp_eq_u32      s50, 0
  s_cbranch_scc1    .Lpq128x128_noidx
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz   .Lpq128x128_idx_sk
  v_lshlrev_b32_e32 v131, 2, v130
  global_load_b32   v130, v131, s[12:13]
  s_waitcnt         vmcnt(0)
.Lpq128x128_idx_sk:
  s_mov_b32         exec_lo, s50
.Lpq128x128_noidx:

  v_mul_lo_u32      v131, v130, s20
  v_mul_hi_u32      v132, v130, s20
  v_add_co_u32      v209, vcc_lo, s8, v131
  v_add_co_ci_u32_e32 v210, vcc_lo, s9, v132, vcc_lo

  v_mul_lo_u32      v213, v128, 80
  v_lshlrev_b32_e32 v215, 5, v129
  v_add_nc_u32_e32  v213, v213, v215
  v_add_nc_u32_e32  v215, 2, v215

  v_cmp_gt_u32_e32  vcc_lo, s47, v128
  s_mov_b32         s62, vcc_lo
  s_and_b32         s63, s62, s64

  v_mul_lo_u32      v214, v128, 80
  v_lshlrev_b32_e32 v216, 6, v129         ; xl * 64
  v_add_nc_u32_e32  v214, 10240, v214

  v_add_nc_u32_e32  v131, s49, v128
  v_mul_lo_u32      v132, v131, s23
  v_mul_hi_u32      v133, v131, s23
  v_add_co_u32      v211, vcc_lo, s10, v132
  v_add_co_ci_u32_e32 v212, vcc_lo, s11, v133, vcc_lo

  v_and_b32_e32     v128, 15, v208
  v_lshrrev_b32_e32 v129, 5,  v208
  v_and_b32_e32     v130, 3,  v129
  v_lshrrev_b32_e32 v131, 2,  v129
  v_lshlrev_b32_e32 v130, 5,  v130
  v_add_nc_u32_e32  v132, v130, v128
  v_mul_lo_u32      v217, v132, 80
  v_lshlrev_b32_e32 v219, 2,    v132

  v_lshlrev_b32_e32 v131, 6, v131         ; w_m * 64 (0 or 64)
  v_readfirstlane_b32 s58, v131
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s66, s49, s58
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0           ; m_wave_cnt (0..64)
  v_readfirstlane_b32 s50, v130
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s50, s28, s50
  s_cmp_lt_u32      s50, s17
  s_cselect_b32     s59, s59, 0           ; skip OOB w_n waves (e.g. N=260 tail!)

  v_add_nc_u32_e32  v133, v131, v128
  v_mul_lo_u32      v218, v133, 80
  v_add_nc_u32_e32  v218, 10240, v218

  v_bfe_u32         v134, v208, 4, 1
  v_lshlrev_b32_e32 v220, 2,   v131       ; w_m * 256
  v_lshlrev_b32_e32 v135, 5,   v134       ; half * 32
  v_add_nc_u32_e32  v220, v220, v135
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v135, 3,   v134\n"
             "  v_add_nc_u32_e32  v217, v217, v135\n"
             "  v_add_nc_u32_e32  v218, v218, v135\n";
    }
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_iu8_128x128_kloop_prefetched(s, ".Lpq128x128", ".Lpq128x128_store", false, is_gfx12);
    s += R"ASM(.Lpq128x128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpq128x128_exit
  v_and_b32_e32     v128, 15, v208
  v_lshrrev_b32_e32 v129, 5,  v208
  v_and_b32_e32     v129, 3,  v129
  v_lshlrev_b32_e32 v129, 5,  v129
  v_add_nc_u32_e32  v128, v129, v128
  v_add_nc_u32_e32  v128, s28, v128       ; n_out0
  v_bfe_u32         v129, v208, 4, 1      ; half
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v129, 3, v129\n";
    }
    s += R"ASM(  s_cmp_lt_u32 s59, 64
  s_cbranch_scc1 .Lpq128x128_slow
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lpq128x128_slow
  v_add_nc_u32_e32 v130, s66, v129
  v_mul_lo_u32     v131, v130, s27
  v_mul_hi_u32     v132, v130, s27
  v_lshlrev_b32_e32 v133, 2, v128
  v_add_co_u32     v134, vcc_lo, s14, v131
  v_add_co_ci_u32_e32 v135, vcc_lo, s15, v132, vcc_lo
  v_add_co_u32     v134, vcc_lo, v134, v133
  v_add_co_ci_u32_e32 v135, vcc_lo, 0, v135, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32        s52, s27\n"
             "  s_mov_b32        s53, 0\n"
             "  s_mul_i32        s54, s27, 9\n"
             "  s_mul_hi_u32     s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32       s52, s27, 1\n"
             "  s_lshr_b32       s53, s27, 31\n";
    }
    for (int mh = 0; mh < 4; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int acc0 = mh * 8 + r;
            const int acc1 = 32 + mh * 8 + r;
            char fb[256];
            std::snprintf(fb, sizeof(fb),
                "  global_store_b32 v[134:135], v%d, off\n"
                "  global_store_b32 v[134:135], v%d, off offset:64\n",
                acc0, acc1);
            s += fb;
            if (!(mh == 3 && r == 7)) {
                if (is_gfx12 && r == 7) {
                    s += "  v_add_co_u32     v134, vcc_lo, s54, v134\n"
                         "  v_add_co_ci_u32_e32 v135, vcc_lo, s55, v135, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v134, vcc_lo, s52, v134\n"
                         "  v_add_co_ci_u32_e32 v135, vcc_lo, s53, v135, vcc_lo\n";
                }
            }
        }
    }
    s += "  s_branch .Lpq128x128_exit\n.Lpq128x128_slow:\n";
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v130, %d, v128\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v130\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lpq128x128_nh_%d\n"
            "  v_lshlrev_b32_e32 v131, 2, v130\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 4; ++mh) {
            if (mh > 0) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, %d\n"
                    "  s_cbranch_scc1 .Lpq128x128_nh_%d\n",
                    mh * 16, nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 32 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sbuf[1024];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_add_nc_u32_e32 v132, %d, v129\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v132\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lpq128x128_st_%d\n"
                    "  v_add_nc_u32_e32 v133, s66, v132\n"
                    "  v_mul_lo_u32     v134, v133, s27\n"
                    "  v_mul_hi_u32     v135, v133, s27\n"
                    "  v_add_co_u32     v136, vcc_lo, s14, v134\n"
                    "  v_add_co_ci_u32_e32 v137, vcc_lo, s15, v135, vcc_lo\n"
                    "  v_add_co_u32     v136, vcc_lo, v136, v131\n"
                    "  v_add_co_ci_u32_e32 v137, vcc_lo, 0, v137, vcc_lo\n"
                    "  global_store_b32 v[136:137], v%d, off\n"
                    ".Lpq128x128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc);
                s += sbuf;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lpq128x128_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += nend;
    }
    s += ".Lpq128x128_exit:\n  s_endpgm\n.end_kernel\n";
}

// 21b. mul_mat_qkv4_wmma_128x128_pq4_1_iu8: ka_mul_mat_qkv4_m8_t (wg=256, gx=g0+g1+g2+g3, gy=div_ceil(M,128), gz=ks)
inline void append_mul_mat_qkv4_wmma_128x128_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_wmma_128x128_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 80
  .lds 22016
  .kernarg_size 128
  .max_workgroup_size 256
  .arg by_value 0 128

  s_mov_b32     s67, s4
  v_mov_b32_e32 v208, v0
  s_load_b128 s[4:7],   s[0:1], 0x00
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
  s_load_b128 s[52:55], s[0:1], 0x50
  s_load_b128 s[56:59], s[0:1], 0x60
  s_load_b64  s[60:61], s[0:1], 0x70
  s_waitcnt lgkmcnt(0)

  s_add_u32  s64, s23, 127
  s_lshr_b32 s64, s64, 7
  s_add_u32  s65, s52, 127
  s_lshr_b32 s65, s65, 7
  s_add_u32  s65, s64, s65
  s_add_u32  s66, s53, 127
  s_lshr_b32 s66, s66, 7
  s_add_u32  s66, s65, s66

  s_cmp_lt_u32 s3, s64
  s_cbranch_scc1 .Lpqkv128x128_sel0
  s_cmp_lt_u32 s3, s65
  s_cbranch_scc1 .Lpqkv128x128_sel1
  s_cmp_lt_u32 s3, s66
  s_cbranch_scc1 .Lpqkv128x128_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s27,      s61
  s_sub_u32  s28,      s3, s66
  s_branch   .Lpqkv128x128_go
.Lpqkv128x128_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s27,      s58
  s_mov_b32  s28,      s3
  s_branch   .Lpqkv128x128_go
.Lpqkv128x128_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s27,      s59
  s_sub_u32  s28,      s3, s64
  s_branch   .Lpqkv128x128_go
.Lpqkv128x128_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s27,      s60
  s_sub_u32  s28,      s3, s65

.Lpqkv128x128_go:
  s_mov_b64    s[10:11], s[12:13]
  s_lshr_b32   s68, s22, 16
  s_and_b32    s46, s22, 0xffff
  s_mov_b32    s20, s55
  s_mov_b32    s23, s56
  s_mov_b32    s19, s57
  s_lshl_b32   s28, s28, 7
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqkv128x128_exit

  s_lshl_b32   s49, s2, 7                 ; tok_base = wg_x * 128 (M-inner for 4x W L2 reuse!)
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lpqkv128x128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 128

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v128, 1, v208
  v_and_b32_e32     v129, 1, v208
  v_add_nc_u32_e32  v130, s28, v128
  v_cmp_gt_u32_e32  vcc_lo, s17, v130
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v129
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  v_mul_lo_u32      v131, v130, s20
  v_mul_hi_u32      v132, v130, s20
  v_add_co_u32      v209, vcc_lo, s8, v131
  v_add_co_ci_u32_e32 v210, vcc_lo, s9, v132, vcc_lo

  v_mul_lo_u32      v213, v128, 80
  v_lshlrev_b32_e32 v215, 5, v129
  v_add_nc_u32_e32  v213, v213, v215
  v_add_nc_u32_e32  v215, 2, v215

  v_cmp_gt_u32_e32  vcc_lo, s47, v128
  s_mov_b32         s62, vcc_lo
  s_and_b32         s63, s62, s64

  v_mul_lo_u32      v214, v128, 80
  v_lshlrev_b32_e32 v216, 6, v129
  v_add_nc_u32_e32  v214, 10240, v214

  v_add_nc_u32_e32  v131, s49, v128
  v_mul_lo_u32      v132, v131, s23
  v_mul_hi_u32      v133, v131, s23
  v_add_co_u32      v211, vcc_lo, s10, v132
  v_add_co_ci_u32_e32 v212, vcc_lo, s11, v133, vcc_lo

  v_and_b32_e32     v128, 15, v208
  v_lshrrev_b32_e32 v129, 5,  v208
  v_and_b32_e32     v130, 3,  v129
  v_lshrrev_b32_e32 v131, 2,  v129
  v_lshlrev_b32_e32 v130, 5,  v130
  v_add_nc_u32_e32  v132, v130, v128
  v_mul_lo_u32      v217, v132, 80
  v_lshlrev_b32_e32 v219, 2,    v132

  v_lshlrev_b32_e32 v131, 6, v131
  v_readfirstlane_b32 s58, v131
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s66, s49, s58
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0
  v_readfirstlane_b32 s50, v130
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s50, s28, s50
  s_cmp_lt_u32      s50, s17
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v133, v131, v128
  v_mul_lo_u32      v218, v133, 80
  v_add_nc_u32_e32  v218, 10240, v218

  v_bfe_u32         v134, v208, 4, 1
  v_lshlrev_b32_e32 v220, 2,   v131
  v_lshlrev_b32_e32 v135, 5,   v134
  v_add_nc_u32_e32  v220, v220, v135
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v135, 3,   v134\n"
             "  v_add_nc_u32_e32  v217, v217, v135\n"
             "  v_add_nc_u32_e32  v218, v218, v135\n";
    }
    s += R"ASM(  s_mov_b32 s48, 0
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lpqkv128x128_kentry
  s_mul_i32    s48, s67, s68
  s_cmp_ge_u32 s48, s46
  s_cbranch_scc1 .Lpqkv128x128_exit
  s_add_u32    s50, s48, s68
  s_min_u32    s46, s46, s50
)ASM";
    emit_pq4_iu8_128x128_kloop_prefetched(s, ".Lpqkv128x128", ".Lpqkv128x128_store", false, is_gfx12);
    s += R"ASM(.Lpqkv128x128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqkv128x128_exit
  v_and_b32_e32     v128, 15, v208
  v_lshrrev_b32_e32 v129, 5,  v208
  v_and_b32_e32     v129, 3,  v129
  v_lshlrev_b32_e32 v129, 5,  v129
  v_add_nc_u32_e32  v128, v129, v128
  v_add_nc_u32_e32  v128, s28, v128
  v_bfe_u32         v129, v208, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v129, 3, v129\n";
    }
    s += R"ASM(  s_cmp_lg_u32 s68, 0
  s_cbranch_scc1 .Lpqkv128x128_slow
  s_cmp_lt_u32 s59, 64
  s_cbranch_scc1 .Lpqkv128x128_slow
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lpqkv128x128_slow
  v_add_nc_u32_e32 v130, s66, v129
  v_mul_lo_u32     v131, v130, s27
  v_mul_hi_u32     v132, v130, s27
  v_lshlrev_b32_e32 v133, 2, v128
  v_add_co_u32     v134, vcc_lo, s14, v131
  v_add_co_ci_u32_e32 v135, vcc_lo, s15, v132, vcc_lo
  v_add_co_u32     v134, vcc_lo, v134, v133
  v_add_co_ci_u32_e32 v135, vcc_lo, 0, v135, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32        s52, s27\n"
             "  s_mov_b32        s53, 0\n"
             "  s_mul_i32        s54, s27, 9\n"
             "  s_mul_hi_u32     s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32       s52, s27, 1\n"
             "  s_lshr_b32       s53, s27, 31\n";
    }
    for (int mh = 0; mh < 4; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int acc0 = mh * 8 + r;
            const int acc1 = 32 + mh * 8 + r;
            char fb[256];
            std::snprintf(fb, sizeof(fb),
                "  global_store_b32 v[134:135], v%d, off\n"
                "  global_store_b32 v[134:135], v%d, off offset:64\n",
                acc0, acc1);
            s += fb;
            if (!(mh == 3 && r == 7)) {
                if (is_gfx12 && r == 7) {
                    s += "  v_add_co_u32     v134, vcc_lo, s54, v134\n"
                         "  v_add_co_ci_u32_e32 v135, vcc_lo, s55, v135, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v134, vcc_lo, s52, v134\n"
                         "  v_add_co_ci_u32_e32 v135, vcc_lo, s53, v135, vcc_lo\n";
                }
            }
        }
    }
    s += "  s_branch .Lpqkv128x128_exit\n.Lpqkv128x128_slow:\n";
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v130, %d, v128\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v130\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lpqkv128x128_nh_%d\n"
            "  v_lshlrev_b32_e32 v131, 2, v130\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 4; ++mh) {
            if (mh > 0) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, %d\n"
                    "  s_cbranch_scc1 .Lpqkv128x128_nh_%d\n",
                    mh * 16, nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 32 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sbuf[1024];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_add_nc_u32_e32 v132, %d, v129\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v132\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lpqkv128x128_st_%d\n"
                    "  v_add_nc_u32_e32 v133, s66, v132\n"
                    "  v_mul_lo_u32     v134, v133, s27\n"
                    "  v_mul_hi_u32     v135, v133, s27\n"
                    "  v_add_co_u32     v136, vcc_lo, s14, v134\n"
                    "  v_add_co_ci_u32_e32 v137, vcc_lo, s15, v135, vcc_lo\n"
                    "  v_add_co_u32     v136, vcc_lo, v136, v131\n"
                    "  v_add_co_ci_u32_e32 v137, vcc_lo, 0, v137, vcc_lo\n"
                    "  s_cmp_eq_u32 s68, 0\n"
                    "  s_cbranch_scc1 .Lpqkv128x128_wr_%d\n"
                    "  global_atomic_add_f32 v[136:137], v%d, off\n"
                    "  s_branch .Lpqkv128x128_st_%d\n"
                    ".Lpqkv128x128_wr_%d:\n"
                    "  global_store_b32 v[136:137], v%d, off\n"
                    ".Lpqkv128x128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc, acc, acc, acc, acc);
                s += sbuf;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lpqkv128x128_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += nend;
    }
    s += ".Lpqkv128x128_exit:\n  s_endpgm\n.end_kernel\n";
}

// 21c. mul_mat_id_wsum_wmma_128x128_pq4_1_iu8: ka_mul_mat_id_t (moe_plan_t128, 520 B/task, wg=256, lds=38912 B)
inline void append_mul_mat_id_wsum_wmma_128x128_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_128x128_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 72
  .lds 22528
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v208, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq128)
  s_load_b128 s[12:15], s[0:1], 0x10      ; tasks128_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; weights_va_lo, weights_va_hi, weights_nb1, dst_nb1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqw128x128_exit

  s_mov_b32    s50, 520
  s_mul_i32    s48, s4, s50
  s_mul_hi_u32 s49, s4, s50
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0    ; s46 = expert, s47 = count (0..128)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqw128x128_exit
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lpqw128x128_exit
  s_min_u32    s47, s47, 128

  ; Cache sh_pairs[0..count-1] in LDS @ 22016
  v_cmp_gt_u32_e32 vcc_lo, s47, v208
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqw128x128_pr_dn
  v_lshlrev_b32_e32 v128, 2, v208
  v_add_nc_u32_e32  v129, 8, v128
  global_load_b32   v130, v129, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v128, v130 offset:22016
.Lpqw128x128_pr_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lpqw128x128_nxok
  s_mov_b32    s22, 0
.Lpqw128x128_nxok:

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000
  s_lshr_b32 s46, s16, 7
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v128, 1, v208
  v_and_b32_e32     v129, 1, v208
  v_add_nc_u32_e32  v130, s28, v128
  v_cmp_gt_u32_e32  vcc_lo, s17, v130
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v129
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  v_mul_lo_u32      v131, v130, s20
  v_mul_hi_u32      v132, v130, s20
  v_add_co_u32      v209, vcc_lo, s8, v131
  v_add_co_ci_u32_e32 v210, vcc_lo, s9, v132, vcc_lo

  v_mul_lo_u32      v213, v128, 80
  v_lshlrev_b32_e32 v215, 5, v129
  v_add_nc_u32_e32  v213, v213, v215
  v_add_nc_u32_e32  v215, 2, v215

  v_cmp_gt_u32_e32  vcc_lo, s47, v128
  s_mov_b32         s62, vcc_lo
  s_and_b32         s63, s62, s64

  v_mul_lo_u32      v214, v128, 80
  v_lshlrev_b32_e32 v216, 6, v129
  v_add_nc_u32_e32  v214, 10240, v214

  v_mov_b32_e32 v211, s10
  v_mov_b32_e32 v212, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqw128x128_xp_dn
  v_lshlrev_b32_e32 v131, 2, v128
  ds_load_b32       v131, v131 offset:22016
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v132, 8,   v131
  v_and_b32_e32     v133, 255, v131
  v_mul_lo_u32      v134, v132, s23
  v_mul_hi_u32      v135, v132, s23
  v_add_co_u32      v211, vcc_lo, v211, v134
  v_add_co_ci_u32_e32 v212, vcc_lo, v212, v135, vcc_lo
  v_mul_lo_u32      v134, v133, s22
  v_mul_hi_u32      v135, v133, s22
  v_add_co_u32      v211, vcc_lo, v211, v134
  v_add_co_ci_u32_e32 v212, vcc_lo, v212, v135, vcc_lo
.Lpqw128x128_xp_dn:
  s_mov_b32 exec_lo, s50

  v_and_b32_e32     v128, 15, v208
  v_lshrrev_b32_e32 v129, 5,  v208
  v_and_b32_e32     v130, 3,  v129
  v_lshrrev_b32_e32 v131, 2,  v129
  v_lshlrev_b32_e32 v130, 5,  v130
  v_add_nc_u32_e32  v132, v130, v128
  v_mul_lo_u32      v217, v132, 80
  v_lshlrev_b32_e32 v219, 2,    v132

  v_lshlrev_b32_e32 v131, 6, v131
  v_readfirstlane_b32 s58, v131
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0
  v_readfirstlane_b32 s50, v130
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s50, s28, s50
  s_cmp_lt_u32      s50, s17
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v133, v131, v128
  v_mul_lo_u32      v218, v133, 80
  v_add_nc_u32_e32  v218, 10240, v218

  v_bfe_u32         v134, v208, 4, 1
  v_lshlrev_b32_e32 v220, 2,   v131
  v_lshlrev_b32_e32 v135, 5,   v134
  v_add_nc_u32_e32  v220, v220, v135
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v135, 3,   v134\n"
             "  v_add_nc_u32_e32  v217, v217, v135\n"
             "  v_add_nc_u32_e32  v218, v218, v135\n";
    }
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_iu8_128x128_kloop_prefetched(s, ".Lpqw128x128", ".Lpqw128x128_store", true, is_gfx12);
    s += R"ASM(.Lpqw128x128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqw128x128_exit
  v_and_b32_e32     v128, 15, v208
  v_lshrrev_b32_e32 v129, 5,  v208
  v_and_b32_e32     v129, 3,  v129
  v_lshlrev_b32_e32 v129, 5,  v129
  v_add_nc_u32_e32  v128, v129, v128
  v_add_nc_u32_e32  v128, s28, v128       ; n_out0
  v_bfe_u32         v129, v208, 4, 1      ; half
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v129, 3, v129\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v128
  s_mov_b32         s50, vcc_lo
  v_add_nc_u32_e32  v130, 16, v128
  v_cmp_gt_u32_e32  vcc_lo, s17, v130
  s_mov_b32         s51, vcc_lo
  v_lshlrev_b32_e32 v131, 2,  v128        ; nh0_byte_off
  v_lshlrev_b32_e32 v132, 2,  v130        ; nh1_byte_off
)ASM";
    for (int mh = 0; mh < 4; ++mh) {
        if (mh > 0) {
            char msk[96];
            std::snprintf(msk, sizeof(msk),
                "  s_cmp_le_u32 s59, %d\n"
                "  s_cbranch_scc1 .Lpqw128x128_exit\n",
                mh * 16);
            s += msk;
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v133, %d, v129\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v133\n"
                "  v_cndmask_b32_e32 v133, 0, v133, vcc_lo\n"
                "  v_add_nc_u32_e32 v133, s58, v133\n"
                "  v_lshlrev_b32_e32 v133, 2, v133\n"
                "  ds_load_b32      v%d, v133 offset:22016\n",
                t_off, 64 + r);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            char wb[768];
            std::snprintf(wb, sizeof(wb),
                "  v_lshrrev_b32_e32 v%d, 8,   v%d\n"
                "  v_and_b32_e32     v134, 255, v%d\n"
                "  v_mul_lo_u32      v135, v%d, s26\n"
                "  v_mul_hi_u32      v136, v%d, s26\n"
                "  v_add_co_u32      v137, vcc_lo, s24, v135\n"
                "  v_add_co_ci_u32_e32 v138, vcc_lo, s25, v136, vcc_lo\n"
                "  v_lshlrev_b32_e32 v135, 2, v134\n"
                "  v_add_co_u32      v137, vcc_lo, v137, v135\n"
                "  v_add_co_ci_u32_e32 v138, vcc_lo, 0, v138, vcc_lo\n"
                "  global_load_b32   v%d, v[137:138], off\n",
                72 + r, 64 + r, 64 + r, 72 + r, 72 + r, 80 + r);
            s += wb;
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            const int acc0  = mh * 8 + r;
            const int acc1  = 32 + mh * 8 + r;
            char ab[1280];
            std::snprintf(ab, sizeof(ab),
                "  v_add_nc_u32_e32 v133, %d, v129\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v133\n"
                "  s_mov_b32        s52, vcc_lo\n"
                "  s_cmp_eq_u32     s52, 0\n"
                "  s_cbranch_scc1   .Lpqw128x128_st_%d_%d\n"
                "  v_mul_lo_u32     v135, v%d, s27\n"
                "  v_mul_hi_u32     v136, v%d, s27\n"
                "  v_add_co_u32     v137, vcc_lo, s14, v135\n"
                "  v_add_co_ci_u32_e32 v138, vcc_lo, s15, v136, vcc_lo\n"
                "  s_and_b32        s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lpqw128x128_nh0_%d_%d\n"
                "  v_add_co_u32     v140, vcc_lo, v137, v131\n"
                "  v_add_co_ci_u32_e32 v141, vcc_lo, 0, v138, vcc_lo\n"
                "  v_mul_f32_e32    v139, v%d, v%d\n"
                "  global_atomic_add_f32 v[140:141], v139, off\n"
                ".Lpqw128x128_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32        s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lpqw128x128_nh1_%d_%d\n"
                "  v_add_co_u32     v140, vcc_lo, v137, v132\n"
                "  v_add_co_ci_u32_e32 v141, vcc_lo, 0, v138, vcc_lo\n"
                "  v_mul_f32_e32    v139, v%d, v%d\n"
                "  global_atomic_add_f32 v[140:141], v139, off\n"
                ".Lpqw128x128_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lpqw128x128_st_%d_%d:\n",
                t_off, mh, r,
                72 + r, 72 + r,
                mh, r, acc0, 80 + r, mh, r,
                mh, r, acc1, 80 + r, mh, r,
                mh, r);
            s += ab;
        }
    }
    s += ".Lpqw128x128_exit:\n  s_endpgm\n.end_kernel\n";
}

// 21d. mul_mat_id_glu_wmma_64x128_pq4_1_iu8: ka_mul_mat_id_glu_t (moe_plan_t128, 520 B/task, wg=256, lds=38912 B)
//      Waves w_n in {0,1} compute gate[n0..n0+63], Waves w_n in {2,3} compute up[n0..n0+63], sharing 128-tok X in LDS!
inline void append_mul_mat_id_glu_wmma_64x128_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_wmma_64x128_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 76
  .lds 38912
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v208, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_gate, w_up
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1(q8_pq128), tasks128_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va, K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb01(22), nb02(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nbu1(24), nbu2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0, ids_nb1, dst_nb1(30), dst_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lpqgiu8128_exit

  s_mov_b32    s50, 520
  s_mul_i32    s48, s4, s50
  s_mul_hi_u32 s49, s4, s50
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqgiu8128_exit
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lpqgiu8128_exit
  s_min_u32    s47, s47, 128

  ; Cache sh_pairs[0..count-1] in LDS @ 38400
  v_cmp_gt_u32_e32 vcc_lo, s47, v208
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgiu8128_pr_dn
  v_lshlrev_b32_e32 v128, 2, v208
  v_add_nc_u32_e32  v129, 8, v128
  global_load_b32   v130, v129, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v128, v130 offset:38400
.Lpqgiu8128_pr_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mul_i32    s48, s46, s23
  s_mul_hi_u32 s49, s46, s23
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s25
  s_mul_hi_u32 s49, s46, s25
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49

  s_and_b32    s21, s21, 0x7fffffff
  s_cmp_gt_u32 s21, 1
  s_cbranch_scc1 .Lpqgiu8128_nxok
  s_mov_b32    s26, 0
.Lpqgiu8128_nxok:

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000
  s_lshr_b32 s46, s18, 7
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: lr in 0..63 = gate, 64..127 = up!
  v_lshrrev_b32_e32 v128, 1, v208         ; lr (0..127)
  v_and_b32_e32     v129, 1, v208         ; lh (0..1)
  v_and_b32_e32     v130, 63, v128        ; row_in_mat (0..63)
  v_add_nc_u32_e32  v131, s32, v130       ; n_global
  v_cmp_gt_u32_e32  vcc_lo, s19, v131
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v129
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  v_mul_lo_u32      v132, v131, s22
  v_mul_hi_u32      v133, v131, s22
  v_add_co_u32      v209, vcc_lo, s8, v132
  v_add_co_ci_u32_e32 v210, vcc_lo, s9, v133, vcc_lo

  v_mul_lo_u32      v134, v131, s24
  v_mul_hi_u32      v135, v131, s24
  v_add_co_u32      v136, vcc_lo, s10, v134
  v_add_co_ci_u32_e32 v137, vcc_lo, s11, v135, vcc_lo

  v_cmp_le_u32_e32  vcc_lo, 64, v128
  v_cndmask_b32_e32 v209, v209, v136, vcc_lo
  v_cndmask_b32_e32 v210, v210, v137, vcc_lo

  v_mul_lo_u32      v213, v128, 80
  v_lshlrev_b32_e32 v215, 5, v129
  v_add_nc_u32_e32  v213, v213, v215
  v_add_nc_u32_e32  v215, 2, v215

  v_cmp_gt_u32_e32  vcc_lo, s47, v128
  s_mov_b32         s62, vcc_lo
  s_and_b32         s63, s62, s64

  v_mul_lo_u32      v214, v128, 80
  v_lshlrev_b32_e32 v216, 6, v129
  v_add_nc_u32_e32  v214, 10240, v214

  v_mov_b32_e32 v211, s12
  v_mov_b32_e32 v212, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqgiu8128_xp_dn
  v_lshlrev_b32_e32 v131, 2, v128
  ds_load_b32       v131, v131 offset:38400
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v132, 8,   v131
  v_and_b32_e32     v133, 255, v131
  v_mul_lo_u32      v134, v132, s27
  v_mul_hi_u32      v135, v132, s27
  v_add_co_u32      v211, vcc_lo, v211, v134
  v_add_co_ci_u32_e32 v212, vcc_lo, v212, v135, vcc_lo
  v_mul_lo_u32      v134, v133, s26
  v_mul_hi_u32      v135, v133, s26
  v_add_co_u32      v211, vcc_lo, v211, v134
  v_add_co_ci_u32_e32 v212, vcc_lo, v212, v135, vcc_lo
.Lpqgiu8128_xp_dn:
  s_mov_b32 exec_lo, s50

  v_and_b32_e32     v128, 15, v208
  v_lshrrev_b32_e32 v129, 5,  v208
  v_and_b32_e32     v130, 3,  v129        ; w_n (0..3)
  v_lshrrev_b32_e32 v131, 2,  v129        ; w_m (0..1)
  v_lshlrev_b32_e32 v130, 5,  v130
  v_add_nc_u32_e32  v132, v130, v128
  v_mul_lo_u32      v217, v132, 80
  v_lshlrev_b32_e32 v219, 2,    v132

  v_lshlrev_b32_e32 v131, 6, v131
  v_readfirstlane_b32 s58, v131
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v133, v131, v128
  v_mul_lo_u32      v218, v133, 80
  v_add_nc_u32_e32  v218, 10240, v218

  v_bfe_u32         v134, v208, 4, 1
  v_lshlrev_b32_e32 v220, 2,   v131
  v_lshlrev_b32_e32 v135, 5,   v134
  v_add_nc_u32_e32  v220, v220, v135
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v135, 3,   v134\n"
             "  v_add_nc_u32_e32  v217, v217, v135\n"
             "  v_add_nc_u32_e32  v218, v218, v135\n";
    }
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_iu8_128x128_kloop_prefetched(s, ".Lpqgiu8128", ".Lpqgiu8128_epi", true, is_gfx12);
    s += R"ASM(.Lpqgiu8128_epi:
  s_barrier
  ; Up staging in LDS[0..32767]: row * 256 + slot_col * 4 (0 bank conflicts, disjoint from sh_pairs @ 38400!)
  v_and_b32_e32     v128, 15, v208        ; lane16
  v_lshrrev_b32_e32 v129, 5,  v208        ; wave (0..7)
  v_and_b32_e32     v130, 3,  v129        ; w_n (0..3)
  v_readfirstlane_b32 s52, v130           ; uniform w_n (0..3)
  v_and_b32_e32     v131, 1,  v130        ; w_n & 1
  v_lshlrev_b32_e32 v131, 5,  v131        ; (w_n & 1) * 32
  v_add_nc_u32_e32  v131, v131, v128      ; n_loc0 (0..63)
  v_bfe_u32         v132, v208, 4, 1      ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v132, 3, v132         ; half * 8 (GFX12)\n";
    }
    s += R"ASM(  v_add_nc_u32_e32  v133, s58, v132       ; w_m*64 + half(*8)
  v_lshlrev_b32_e32 v133, 8,   v133       ; (w_m*64 + half(*8)) * 256
  v_lshlrev_b32_e32 v134, 2,   v131       ; n_loc0 * 4
  v_add_nc_u32_e32  v135, v133, v134      ; up_lds_base (nh=0: +0, nh=1: +64, row +k: +k*256)

  s_cmp_lt_u32 s52, 2
  s_cbranch_scc1 .Lpqgiu8128_up_wait
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqgiu8128_up_wait
)ASM";
    for (int nh = 0; nh < 2; ++nh) {
        for (int mh = 0; mh < 4; ++mh) {
            if (mh > 0) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, %d\n"
                    "  s_cbranch_scc1 .Lpqgiu8128_up_nh_%d\n",
                    mh * 16, nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 32 + mh * 8 + r;
                const int off = (mh * 16 + (is_gfx12 ? r : r * 2)) * 256 + nh * 64;
                char ub[96];
                std::snprintf(ub, sizeof(ub), "  ds_store_b32 v135, v%d offset:%d\n", acc, off);
                s += ub;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lpqgiu8128_up_nh_%d:\n", nh);
        s += nend;
    }
    s += R"ASM(.Lpqgiu8128_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc1 .Lpqgiu8128_exit
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqgiu8128_exit

  v_add_nc_u32_e32  v136, s32, v131       ; n_out0
  v_cmp_gt_u32_e32  vcc_lo, s19, v136
  s_mov_b32         s50, vcc_lo
  v_add_nc_u32_e32  v137, 16, v136
  v_cmp_gt_u32_e32  vcc_lo, s19, v137
  s_mov_b32         s51, vcc_lo
  v_lshlrev_b32_e32 v138, 2, v136         ; nh0_byte_off
  v_lshlrev_b32_e32 v139, 2, v137         ; nh1_byte_off
)ASM";
    for (int mh = 0; mh < 4; ++mh) {
        if (mh > 0) {
            char msk[96];
            std::snprintf(msk, sizeof(msk),
                "  s_cmp_le_u32 s59, %d\n"
                "  s_cbranch_scc1 .Lpqgiu8128_exit\n",
                mh * 16);
            s += msk;
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            char lb[384];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v140, %d, v132\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v140\n"
                "  v_cndmask_b32_e32 v140, 0, v140, vcc_lo\n"
                "  v_add_nc_u32_e32 v140, s58, v140\n"
                "  v_lshlrev_b32_e32 v140, 2, v140\n"
                "  ds_load_b32      v%d, v140 offset:38400\n"
                "  ds_load_b32      v%d, v135 offset:%d\n"
                "  ds_load_b32      v%d, v135 offset:%d\n",
                t_off,
                64 + r,
                72 + r, t_off * 256,
                80 + r, t_off * 256 + 64);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            const int acc0  = mh * 8 + r;
            const int acc1  = 32 + mh * 8 + r;
            char sb[2048];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v140, %d, v132\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v140\n"
                "  s_mov_b32        s52, vcc_lo\n"
                "  s_cmp_eq_u32     s52, 0\n"
                "  s_cbranch_scc1   .Lpqgiu8128_st_%d_%d\n"
                "  v_lshrrev_b32_e32 v141, 8,   v%d\n"
                "  v_and_b32_e32     v142, 255, v%d\n"
                "  v_mul_lo_u32      v143, v141, s31\n"
                "  v_mul_hi_u32      v144, v141, s31\n"
                "  v_add_co_u32      v148, vcc_lo, s16, v143\n"
                "  v_add_co_ci_u32_e32 v149, vcc_lo, s17, v144, vcc_lo\n"
                "  v_mul_lo_u32      v143, v142, s30\n"
                "  v_mul_hi_u32      v144, v142, s30\n"
                "  v_add_co_u32      v148, vcc_lo, v148, v143\n"
                "  v_add_co_ci_u32_e32 v149, vcc_lo, v149, v144, vcc_lo\n"
                "  v_mul_f32_e32     v146, 0xbfb8aa3b, v%d\n"
                "  v_mul_f32_e32     v147, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32     v146, v146\n"
                "  v_exp_f32_e32     v147, v147\n"
                "  v_add_f32_e32     v146, 1.0, v146\n"
                "  v_add_f32_e32     v147, 1.0, v147\n"
                "  v_rcp_f32_e32     v146, v146\n"
                "  v_rcp_f32_e32     v147, v147\n"
                "  v_mul_f32_e32     v146, v%d, v146\n"
                "  v_mul_f32_e32     v147, v%d, v147\n"
                "  v_mul_f32_e32     v146, v146, v%d\n"
                "  v_mul_f32_e32     v147, v147, v%d\n"
                "  s_and_b32         s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz   .Lpqgiu8128_nh0_%d_%d\n"
                "  v_add_co_u32      v150, vcc_lo, v148, v138\n"
                "  v_add_co_ci_u32_e32 v151, vcc_lo, 0, v149, vcc_lo\n"
                "  global_store_b32  v[150:151], v146, off\n"
                ".Lpqgiu8128_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32         s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz   .Lpqgiu8128_nh1_%d_%d\n"
                "  v_add_co_u32      v150, vcc_lo, v148, v139\n"
                "  v_add_co_ci_u32_e32 v151, vcc_lo, 0, v149, vcc_lo\n"
                "  global_store_b32  v[150:151], v147, off\n"
                ".Lpqgiu8128_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lpqgiu8128_st_%d_%d:\n",
                t_off, mh, r,
                64 + r, 64 + r,
                acc0, acc1, acc0, acc1, 72 + r, 80 + r,
                mh, r, mh, r,
                mh, r, mh, r,
                mh, r);
            s += sb;
        }
    }
    s += ".Lpqgiu8128_exit:\n  s_endpgm\n.end_kernel\n";
}


// ============================================================================
// Shared 256x32 INT8 WMMA PQ4_1 x Q8_PQ128 register-prefetched K-loop (wg=256, .vgprs 144, .lds 43008).
// ALL 8 waves (w_n=0..7) stay 100% active on every expert with count <= 32 (99.99% of ub=512 MoE experts!):
//   sh_W[0..36863]     : 256 rows x 144 B (1 thread/row, 4x b128 + u16 slc streaming loads)
//   sh_X[36864..41471] : 32 tokens x 144 B (8 lanes/token, 1x coalesced 128B b128 load/thread)
//   sh_dr[41472..42495]: 256 F32 weight scales (dr_pf in v90 < 128 -> GFX11 True16 safe!)
//   sh_dx[42496..42623]: 32 F32 de-interleaved X scales
//   sh_n8[42624..42751]: 32 F32 de-interleaved -8*d*sum terms
//   sh_pairs[42752..42879]: 32 uint32 (tok<<8 | slot)
// ============================================================================
inline void emit_pq4_iu8_256x32_kloop_prefetched(std::string & s, const char * pfx, const char * done_label, bool slc_w = true, bool is_gfx12 = false) {
    const char * wslc  = slc_w ? pq4_1_nt_hint(is_gfx12) : "";
    const char * ds_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    vr    = is_gfx12 ? 1 : 3;
    auto emit_loads = [&](const char * tag) {
        char lb[1536];
        std::snprintf(lb, sizeof(lb),
            "  s_mul_i32         s51, s48, 66\n"
            "  v_add_co_u32      v64, vcc_lo, s51, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  global_load_u16   v90,        v[64:65], off%s\n"
            "  global_load_b128  v[112:115], v[64:65], off offset:2%s\n"
            "  global_load_b128  v[116:119], v[64:65], off offset:18%s\n"
            "  global_load_b128  v[120:123], v[64:65], off offset:34%s\n"
            "  global_load_b128  v[124:127], v[64:65], off offset:50%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_mul_i32         s52, s48, 144\n"
            "  v_add_co_u32      v64, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_xd\n"
            "  global_load_b64   v[88:89], v[64:65], off offset:128\n"
            "%s_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_xld\n"
            "  global_load_b128  v[128:131], v[66:67], off\n"
            "%s_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, wslc, wslc, wslc, wslc, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    char ent[96];
    std::snprintf(ent, sizeof(ent), "%s_kentry:\n", pfx);
    s += ent;
    s += "  v_mov_b32_e32 v88, 0\n"
         "  v_mov_b32_e32 v89, 0\n"
         "  v_mov_b32_e32 v90, 0\n";
    for (int v = 112; v <= 131; ++v) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    char hdr[160];
    std::snprintf(hdr, sizeof(hdr),
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += hdr;
    emit_loads("pre");

    char kl[128];
    std::snprintf(kl, sizeof(kl), "%s_kloop:\n  s_waitcnt vmcnt(0)\n", pfx);
    s += kl;

    // Store sh_X + (de-interleaved on GFX11, linear on GFX12) sh_dx/sh_n8 + sh_dr + unpacked 256-row sh_W
    s += "  ds_store_b128     v86, v[128:131]\n"
         "  s_and_saveexec_b32 s50, s65\n"
         "  v_mul_f32_e32     v35, s57, v89\n"
         "  v_lshrrev_b32_e32 v33, 3,   v80\n";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v33, 2,   v33\n";
    } else {
        s += "  v_and_b32_e32     v36, 16,  v33\n"
             "  v_lshlrev_b32_e32 v36, 2,   v36\n"
             "  v_and_b32_e32     v37, 1,   v33\n"
             "  v_lshlrev_b32_e32 v37, 5,   v37\n"
             "  v_and_b32_e32     v38, 14,  v33\n"
             "  v_lshlrev_b32_e32 v38, 1,   v38\n"
             "  v_or_b32_e32      v33, v36, v37\n"
             "  v_or_b32_e32      v33, v33, v38\n";
    }
    s += "  ds_store_b32      v33, v88 offset:42496\n"
         "  ds_store_b32      v33, v35 offset:42624\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  v_cvt_f32_f16_e32 v32, v90\n"
         "  ds_store_b32      v87, v32 offset:41472\n";
    for (int g = 0; g < 4; ++g) {
        const int src_b = 112 + g * 4;
        const int dst_b = (g & 1) ? 36 : 32;
        char ub[512];
        std::snprintf(ub, sizeof(ub),
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  ds_store_b128     v85, v[%d:%d] offset:%d\n",
            dst_b + 0, src_b + 0, dst_b + 1, src_b + 1,
            dst_b + 2, src_b + 2, dst_b + 3, src_b + 3,
            dst_b, dst_b + 3, g * 16);
        s += ub;
    }
    for (int g = 0; g < 4; ++g) {
        const int src_b = 112 + g * 4;
        const int dst_b = (g & 1) ? 36 : 32;
        char ub[640];
        std::snprintf(ub, sizeof(ub),
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  v_and_b32_e32     v%d, s56, v%d\n"
            "  ds_store_b128     v85, v[%d:%d] offset:%d\n",
            dst_b + 0, src_b + 0, dst_b + 1, src_b + 1,
            dst_b + 2, src_b + 2, dst_b + 3, src_b + 3,
            dst_b + 0, dst_b + 0, dst_b + 1, dst_b + 1,
            dst_b + 2, dst_b + 2, dst_b + 3, dst_b + 3,
            dst_b, dst_b + 3, 64 + g * 16);
        s += ub;
    }
    for (int i = 32; i < 64; ++i) {
        char zb[40];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    char pf_hdr[256];
    std::snprintf(pf_hdr, sizeof(pf_hdr),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += pf_hdr;
    emit_loads("pf");
    char pf_end[320];
    std::snprintf(pf_end, sizeof(pf_end),
        "%s_skip_pf:\n"
        "  s_cmp_gt_u32 s47, 16\n"
        "  s_cbranch_scc0 %s_m16\n"
        "  %s v[64:%d], v91 offset:0\n"
        "  %s v[68:%d], v91 offset:2304\n"
        "  %s v[72:%d], v92 offset:0\n"
        "  %s v[76:%d], v92 offset:2304\n",
        pfx, pfx, ds_ld, 64 + vr, ds_ld, 68 + vr, ds_ld, 72 + vr, ds_ld, 76 + vr);
    s += pf_end;

    auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base, int n8_base) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = p * 2;
            const int r1 = p * 2 + 1;
            char sc[768];
            std::snprintf(sc, sizeof(sc),
                "  v_cvt_f32_i32_e32 v66,  v%d\n"
                "  v_cvt_f32_i32_e32 v67,  v%d\n"
                "  v_cvt_f32_i32_e32 v108, v%d\n"
                "  v_cvt_f32_i32_e32 v109, v%d\n"
                "  v_fma_f32         v66,  v66,  v%d, v%d\n"
                "  v_fma_f32         v67,  v67,  v%d, v%d\n"
                "  v_fma_f32         v108, v108, v%d, v%d\n"
                "  v_fma_f32         v109, v109, v%d, v%d\n"
                "  v_fmac_f32_e32    v%d,  v64,  v66\n"
                "  v_fmac_f32_e32    v%d,  v65,  v67\n"
                "  v_fmac_f32_e32    v%d,  v64,  v108\n"
                "  v_fmac_f32_e32    v%d,  v65,  v109\n",
                acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                dx_base + r0, n8_base + r0, dx_base + r0, n8_base + r0,
                dx_base + r1, n8_base + r1, dx_base + r1, n8_base + r1,
                (acc0_base - 32) + r0, (acc1_base - 32) + r0,
                (acc0_base - 32) + r1, (acc1_base - 32) + r1);
            s += sc;
        }
    };

    // Fast path (count > 16): 32x INT8 WMMA per wave + overlapped b128 scale pipeline
    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 96  : 64;
        const int cw1 = (kk & 1) ? 100 : 68;
        const int cx0 = (kk & 1) ? 104 : 72;
        const int cx1 = (kk & 1) ? 108 : 76;
        const int nw0 = (kk & 1) ? 64  : 96;
        const int nw1 = (kk & 1) ? 68  : 100;
        const int nx0 = (kk & 1) ? 72  : 104;
        const int nx1 = (kk & 1) ? 76  : 108;
        char wbuf[1024];
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  s_waitcnt lgkmcnt(4)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                ds_ld, nw0, nw0 + vr, noff,
                ds_ld, nw1, nw1 + vr, 2304 + noff,
                ds_ld, nx0, nx0 + vr, noff,
                ds_ld, nx1, nx1 + vr, 2304 + noff,
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr,
                cx1, cx1 + vr, cw0, cw0 + vr,
                cx1, cx1 + vr, cw1, cw1 + vr);
            s += wbuf;
        } else {
            s += "  ds_load_b32  v64,     v93 offset:41472\n"
                 "  ds_load_b32  v65,     v93 offset:41536\n"
                 "  ds_load_b128 v[68:71], v94 offset:42496\n"
                 "  ds_load_b128 v[72:75], v94 offset:42512\n"
                 "  ds_load_b128 v[76:79], v94 offset:42624\n"
                 "  s_waitcnt lgkmcnt(5)\n";
            std::snprintf(wbuf, sizeof(wbuf),
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr,
                cx1, cx1 + vr, cw0, cw0 + vr,
                cx1, cx1 + vr, cw1, cw1 + vr);
            s += wbuf;
        }
    }
    s += "  ds_load_b128 v[96:99],   v94 offset:42640\n"
         "  ds_load_b128 v[100:103], v94 offset:42560\n"
         "  ds_load_b128 v[104:107], v94 offset:42576\n"
         "  s_waitcnt lgkmcnt(3)\n";
    emit_scale_4(32, 48, 68, 76);
    s += "  ds_load_b128 v[68:71], v94 offset:42688\n"
         "  ds_load_b128 v[76:79], v94 offset:42704\n"
         "  s_waitcnt lgkmcnt(2)\n";
    emit_scale_4(36, 52, 72, 96);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(40, 56, 100, 68);
    emit_scale_4(44, 60, 104, 76);

    // Compact M<=16 path (55% of ub=512 experts!): 16x WMMA (-50% WMMA & LDS!)
    char m16_hdr[320];
    std::snprintf(m16_hdr, sizeof(m16_hdr),
        "  s_branch %s_knext\n"
        "%s_m16:\n"
        "  %s v[64:%d], v91 offset:0\n"
        "  %s v[68:%d], v91 offset:2304\n"
        "  %s v[72:%d], v92 offset:0\n",
        pfx, pfx, ds_ld, 64 + vr, ds_ld, 68 + vr, ds_ld, 72 + vr);
    s += m16_hdr;
    // Hide 16x INT32 accumulator zeroing behind first 3 LDS loads!
    for (int i = 32; i < 40; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    for (int i = 48; i < 56; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 96  : 64;
        const int cw1 = (kk & 1) ? 100 : 68;
        const int cx0 = (kk & 1) ? 104 : 72;
        const int nw0 = (kk & 1) ? 64  : 96;
        const int nw1 = (kk & 1) ? 68  : 100;
        const int nx0 = (kk & 1) ? 72  : 104;
        char wbuf[768];
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(wbuf, sizeof(wbuf),
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v91 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                ds_ld, nw0, nw0 + vr, noff,
                ds_ld, nw1, nw1 + vr, 2304 + noff,
                ds_ld, nx0, nx0 + vr, noff,
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr);
            s += wbuf;
        } else {
            s += "  ds_load_b32  v64,     v93 offset:41472\n"
                 "  ds_load_b32  v65,     v93 offset:41536\n"
                 "  ds_load_b128 v[68:71], v94 offset:42496\n"
                 "  ds_load_b128 v[72:75], v94 offset:42512\n"
                 "  ds_load_b128 v[76:79], v94 offset:42624\n"
                 "  s_waitcnt lgkmcnt(5)\n";
            std::snprintf(wbuf, sizeof(wbuf),
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr);
            s += wbuf;
        }
    }
    s += "  ds_load_b128 v[96:99], v94 offset:42640\n"
         "  s_waitcnt lgkmcnt(1)\n";
    emit_scale_4(32, 48, 68, 76);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(36, 52, 72, 96);

    char tail[192];
    std::snprintf(tail, sizeof(tail),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
    s += tail;
}

// 22a. mul_mat_id_glu_q8_wmma_128x32_pq4_1_iu8: ka_mul_mat_id_glu_t (96 B, wg=256, gx=N/128, gz=max_tasks32)
//      Fused MoE Gate + Up + SiLU + in-register FWHT-128 -> q8_pq128 directly (ZERO F32 glu_out, ZERO quantize launch!)
//      Requires (N % 128) == 0; dst_va = q8_out_va, dst_nb1 = slot_stride ((N/128)*144), dst_nb2 = tok_stride (top_k*dst_nb1).
inline void append_mul_mat_id_glu_q8_wmma_128x32_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_q8_wmma_128x32_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 144
  .sgprs 76
  .lds 43008
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128), ids_va[14:15](tasks32)
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_dst_va[16:17], K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), q8_nb1(30), q8_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lpqgq8_exit

  ; MoE task = tasks32_va + wg_z * 136
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqgq8_exit
  s_min_u32    s47, s47, 32

  ; Cache sh_pairs[0..count-1] in LDS @ 42752
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgq8_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:42752
.Lpqgq8_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lpqgq8_exit
  s_mul_i32    s48, s46, s23
  s_mul_hi_u32 s49, s46, s23
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s25
  s_mul_hi_u32 s49, s46, s25
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_and_b32    s21, s21, 0x7fffffff
  s_cmp_gt_u32 s21, 1
  s_cbranch_scc1 .Lpqgq8_nx_ok
  s_mov_b32    s26, 0
.Lpqgq8_nx_ok:

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000
  s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 256 threads = 128 gate rows (tid<128) + 128 up rows (tid>=128)
  v_and_b32_e32     v38, 127, v80         ; lr128 (0..127)
  v_add_nc_u32_e32  v34, s32, v38         ; n_global
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo           ; w_valid

  v_mul_lo_u32      v35, v34, s22
  v_mul_hi_u32      v36, v34, s22
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, 128, v80      ; tid >= 128 (is_up)
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgq8_wptr_dn
  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v81, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s11, v36, vcc_lo
.Lpqgq8_wptr_dn:
  s_mov_b32 exec_lo, s50

  v_mul_lo_u32      v85, v80, 144         ; lds_w_wr
  v_lshlrev_b32_e32 v87, 2,   v80         ; w_dr_lds

  ; X loader: 256 threads = 32 tokens x 8 lanes/token
  v_lshrrev_b32_e32 v32, 3, v80           ; xr (0..31)
  v_and_b32_e32     v33, 7, v80           ; xl (0..7)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65

  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 4,   v33         ; xl * 16
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 36864, v86

  v_mov_b32_e32 v83, s12
  v_mov_b32_e32 v84, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqgq8_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:42752
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s27
  v_mul_hi_u32      v39, v36, s27
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s26
  v_mul_hi_u32      v39, v37, s26
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
.Lpqgq8_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA layout: wave 0..3 = Gate[0..127], wave 4..7 = Up[0..127], ALL 8 waves x 32 tokens!
  v_and_b32_e32     v32, 15, v80          ; lane16
  v_lshrrev_b32_e32 v33, 5,  v80          ; wave (0..7)
  v_lshlrev_b32_e32 v34, 5,  v33          ; wave * 32
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v91, v36, 144         ; w0_rd
  v_lshlrev_b32_e32 v93, 2,   v36         ; dr0_rd
  v_mul_lo_u32      v92, v32, 144
  v_add_nc_u32_e32  v92, 36864, v92       ; x0_rd
  v_bfe_u32         v38, v80, 4, 1        ; half (0 or 1)
  v_lshlrev_b32_e32 v94, 5,   v38         ; dx0_rd = half * 32
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v91, v91, v39\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n";
    }
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_iu8_256x32_kloop_prefetched(s, ".Lpqgq8", ".Lpqgq8_epi", true, is_gfx12);
    s += R"ASM(.Lpqgq8_epi:
  s_barrier
  v_and_b32_e32     v97, 15, v80          ; lane16
  v_lshrrev_b32_e32 v98, 5,  v80          ; wave (0..7)
  v_readfirstlane_b32 s52, v98            ; uniform wave (0..7)
  v_and_b32_e32     v99, 3,  v98          ; wave & 3
  v_lshlrev_b32_e32 v99, 5,  v99          ; (wave & 3) * 32
  v_add_nc_u32_e32  v99, v99, v97         ; n_loc0 (0..127)
  v_bfe_u32         v96, v80, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96           ; half * 8 (GFX12)\n";
    }
    s += R"ASM(  ; lds_up = n_loc0 * 128 + half(*8) * 4 -> v105 (nh=1 is +2048)
  v_lshlrev_b32_e32 v105, 7, v99
  v_lshlrev_b32_e32 v106, 2, v96
  v_add_nc_u32_e32  v105, v105, v106

  s_cmp_ge_u32 s52, 4
  s_cbranch_scc0 .Lpqgq8_up_wait
)ASM";
    for (int nh = 0; nh < 2; ++nh) {
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s47, 16\n"
                    "  s_cbranch_scc1 .Lpqgq8_up_nh_%d\n", nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 16 + mh * 8 + r;
                const int off = nh * 2048 + (mh * 16 + (is_gfx12 ? r : r * 2)) * 4;
                char ub[96];
                std::snprintf(ub, sizeof(ub), "  ds_store_b32 v105, v%d offset:%d\n", acc, off);
                s += ub;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lpqgq8_up_nh_%d:\n", nh);
        s += nend;
    }
    s += R"ASM(.Lpqgq8_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 4
  s_cbranch_scc1 .Lpqgq8_fwht_wait

  ; Waves 0..3 compute silu(gate) * up and transpose into LDS [16384..32767] as [tok][n_loc]
  ; lds_val = 16384 + half(*8)*512 + n_loc0*4 -> v107
  v_lshlrev_b32_e32 v107, 9, v96          ; half(*8) * 512
  v_lshlrev_b32_e32 v108, 2, v99          ; n_loc0 * 4
  v_add_nc_u32_e32  v107, v107, v108
  v_add_nc_u32_e32  v107, 16384, v107
)ASM";
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) {
            s += "  s_cmp_le_u32 s47, 16\n"
                 "  s_cbranch_scc1 .Lpqgq8_fwht_wait\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int off = (mh * 16 + (is_gfx12 ? r : r * 2)) * 4;
            char lb[192];
            std::snprintf(lb, sizeof(lb),
                "  ds_load_b32 v%d, v105 offset:%d\n"
                "  ds_load_b32 v%d, v105 offset:%d\n",
                40 + r, off, 48 + r, 2048 + off);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int acc0 = 0  + mh * 8 + r;
            const int acc1 = 16 + mh * 8 + r;
            const int voff = (mh * 16 + (is_gfx12 ? r : r * 2)) * 512;
            char sb[640];
            std::snprintf(sb, sizeof(sb),
                "  v_mul_f32_e32 v100, 0xbfb8aa3b, v%d\n"
                "  v_mul_f32_e32 v101, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v100, v100\n"
                "  v_exp_f32_e32 v101, v101\n"
                "  v_add_f32_e32 v100, 1.0, v100\n"
                "  v_add_f32_e32 v101, 1.0, v101\n"
                "  v_rcp_f32_e32 v100, v100\n"
                "  v_rcp_f32_e32 v101, v101\n"
                "  v_mul_f32_e32 v100, v%d, v100\n"
                "  v_mul_f32_e32 v101, v%d, v101\n"
                "  v_mul_f32_e32 v100, v100, v%d\n"
                "  v_mul_f32_e32 v101, v101, v%d\n"
                "  ds_store_b32  v107, v100 offset:%d\n"
                "  ds_store_b32  v107, v101 offset:%d\n",
                acc0, acc1, acc0, acc1, 40 + r, 48 + r, voff, voff + 64);
            s += sb;
        }
    }
    s += R"ASM(.Lpqgq8_fwht_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; ALL 8 waves run in-register FWHT-128 -> q8_pq128 for tok_idx = wave, wave+8, wave+16, wave+24!
  v_and_b32_e32     v2,  31, v80          ; lane (0..31)
  v_lshlrev_b32_e32 v22, 2,  v2           ; lane * 4
  v_lshlrev_b32_e32 v23, 4,  v2           ; lane * 16
  s_mul_i32         s54, s2, 144          ; wg_x * 144 (block byte offset in row)
  s_mov_b32         s53, s52              ; tok_idx = wave (0..7)
.Lpqgq8_fwht_lp:
  s_cmp_lt_u32 s53, s47
  s_cbranch_scc0 .Lpqgq8_exit
  s_lshl_b32        s55, s53, 2
  v_mov_b32_e32     v32, s55
  ds_load_b32       v32, v32 offset:42752 ; pair = sh_pairs[tok_idx]
  s_lshl_b32        s55, s53, 9           ; tok_idx * 512
  v_add_nc_u32_e32  v34, s55, v23         ; tok_idx * 512 + lane * 16
  ds_load_b128      v[4:7], v34 offset:16384
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s48, v32
  s_lshr_b32        s49, s48, 8           ; tok
  s_and_b32         s48, s48, 255         ; slot
  s_mul_i32         s62, s49, s31
  s_mul_hi_u32      s63, s49, s31
  s_add_u32         s50, s16, s62
  s_addc_u32        s51, s17, s63
  s_mul_i32         s62, s48, s30
  s_mul_hi_u32      s63, s48, s30
  s_add_u32         s50, s50, s62
  s_addc_u32        s51, s51, s63
  s_add_u32         s50, s50, s54
  s_addc_u32        s51, s51, 0
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 12, 22, 2, 50, 56, false);
    s += R"ASM(  s_add_u32 s53, s53, 8
  s_branch .Lpqgq8_fwht_lp
.Lpqgq8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 22b. mul_mat_id_wsum_wmma_256x32_pq4_1_iu8: ka_mul_mat_id_t (80 B, wg=256, gx=div_ceil(N,256), gz=max_tasks32)
//      256x32 MoE down-projection sharing moe_plan_t32 with glu_q8_128x32 (2x fewer WGs, 2x less X BW, 8/8 waves active!)
inline void append_mul_mat_id_wsum_wmma_256x32_pq4_1_iu8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_256x32_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 144
  .sgprs 76
  .lds 43008
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_1), src1(q8_pq128)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks32), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; w_va_lo, w_va_hi, w_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 8                 ; n_base = wg_x * 256
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqw256_exit

  ; MoE task = tasks32_va + wg_z * 136
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqw256_exit
  s_min_u32    s47, s47, 32

  ; Cache sh_pairs[0..count-1] in LDS @ 42752
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqw256_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:42752
.Lpqw256_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lpqw256_exit
  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lpqw256_exp_ok
  s_mov_b32    s22, 0
.Lpqw256_exp_ok:

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000
  s_lshr_b32 s46, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 256 threads = 256 rows (1 thread/row!)
  v_add_nc_u32_e32  v34, s28, v80
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo
  v_mul_lo_u32      v85, v80, 144
  v_lshlrev_b32_e32 v87, 2,   v80

  ; X loader: 256 threads = 32 tokens x 8 lanes/token
  v_lshrrev_b32_e32 v32, 3, v80
  v_and_b32_e32     v33, 7, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65

  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 4,   v33
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 36864, v86

  v_mov_b32_e32 v83, s10
  v_mov_b32_e32 v84, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqw256_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:42752
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s22
  v_mul_hi_u32      v39, v37, s22
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
.Lpqw256_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA layout: wave 0..7 = 256 N-rows x 32 tokens (ALL 8 waves active!)
  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_lshlrev_b32_e32 v34, 5,  v33
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v91, v36, 144
  v_lshlrev_b32_e32 v93, 2,   v36
  v_mul_lo_u32      v92, v32, 144
  v_add_nc_u32_e32  v92, 36864, v92
  v_bfe_u32         v38, v80, 4, 1
  v_lshlrev_b32_e32 v94, 5,   v38

  s_mov_b32 s48, 0
)ASM";
    emit_pq4_iu8_256x32_kloop_prefetched(s, ".Lpqw256", ".Lpqw256_store", true);
    s += R"ASM(.Lpqw256_store:
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_lshlrev_b32_e32 v98, 5,  v98
  v_add_nc_u32_e32  v97, v98, v97
  v_add_nc_u32_e32  v95, s28, v97         ; n_out0
  v_bfe_u32         v96, v80, 4, 1        ; half
  v_cmp_gt_u32_e32  vcc_lo, s17, v95
  s_mov_b32         s50, vcc_lo           ; nh0_mask
  v_add_nc_u32_e32  v97, 16, v95
  v_cmp_gt_u32_e32  vcc_lo, s17, v97
  s_mov_b32         s51, vcc_lo           ; nh1_mask
  v_lshlrev_b32_e32 v98, 2,  v95
  v_lshlrev_b32_e32 v99, 2,  v97
)ASM";
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) {
            s += "  s_cmp_le_u32 s47, 16\n"
                 "  s_cbranch_scc1 .Lpqw256_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + r * 2;
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v100, %d, v96\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v100\n"
                "  v_cndmask_b32_e32 v100, 0, v100, vcc_lo\n"
                "  v_lshlrev_b32_e32 v100, 2, v100\n"
                "  ds_load_b32      v%d, v100 offset:42752\n",
                t_off, 32 + r);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            char wb[768];
            std::snprintf(wb, sizeof(wb),
                "  v_lshrrev_b32_e32 v%d, 8,   v%d\n"
                "  v_and_b32_e32     v102, 255, v%d\n"
                "  v_mul_lo_u32      v103, v%d, s26\n"
                "  v_mul_hi_u32      v104, v%d, s26\n"
                "  v_add_co_u32      v105, vcc_lo, s24, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, s25, v104, vcc_lo\n"
                "  v_lshlrev_b32_e32 v103, 2, v102\n"
                "  v_add_co_u32      v105, vcc_lo, v105, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                "  global_load_b32   v%d, v[105:106], off\n",
                40 + r, 32 + r, 32 + r, 40 + r, 40 + r, 48 + r);
            s += wb;
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + r * 2;
            const int acc0  = 0  + mh * 8 + r;
            const int acc1  = 16 + mh * 8 + r;
            char ab[1024];
            std::snprintf(ab, sizeof(ab),
                "  v_add_nc_u32_e32 v100, %d, v96\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v100\n"
                "  s_mov_b32        s52, vcc_lo\n"
                "  s_cmp_eq_u32     s52, 0\n"
                "  s_cbranch_scc1   .Lpqw256_st_%d_%d\n"
                "  v_mul_lo_u32     v103, v%d, s27\n"
                "  v_mul_hi_u32     v104, v%d, s27\n"
                "  v_add_co_u32     v105, vcc_lo, s14, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                "  s_and_b32        s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lpqw256_nh0_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v98\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lpqw256_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32        s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lpqw256_nh1_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v99\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lpqw256_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lpqw256_st_%d_%d:\n",
                t_off, mh, r,
                40 + r, 40 + r,
                mh, r, acc0, 48 + r, mh, r,
                mh, r, acc1, 48 + r, mh, r,
                mh, r);
            s += ab;
        }
    }
    s += R"ASM(.Lpqw256_exit:
  s_endpgm
.end_kernel
)ASM";
}


template <typename Fn>
inline void append_pq4_2_producer(std::string & s, Fn && fn) {
    std::string tmp;
    fn(tmp, true);
    auto replace_all = [](std::string & str, const char * from, const char * to) {
        const size_t flen = std::strlen(from);
        const size_t tlen = std::strlen(to);
        size_t pos = 0;
        while ((pos = str.find(from, pos)) != std::string::npos) {
            str.replace(pos, flen, to);
            pos += tlen;
        }
    };
    replace_all(tmp, "q8_pq128", "q8_pq128r");
    replace_all(tmp, ".L", ".Lp2_");
    s += tmp;
}

// 28b. emit_pq4_iu8_256x64_kloop_prefetched:
//      256 rows x 64 tokens (two 32-token halves sharing ONE sh_W load + unpack per K-block!).
//      LDS = 48,128 B: sh_W[0..36863], sh_X0[36864..41471], sh_X1[41472..46079],
//      sh_dr[46080..47103], sh_dx0[47104..47231], sh_dx1[47232..47359],
//      sh_n8_0[47360..47487], sh_n8_1[47488..47615], sh_pairs[47616..47871].
//      mhalf=0 FP32 accs in v[0:31]; mhalf=1 FP32 accs in v[144:175].
inline void emit_pq4_iu8_256x64_kloop_prefetched(std::string & s, const char * pfx, const char * done_label, bool slc_w = true, bool is_gfx12 = false) {
    (void) is_gfx12;
    const char * wslc = slc_w ? " slc" : "";
    auto emit_loads = [&](const char * tag) {
        char lb[2560];
        std::snprintf(lb, sizeof(lb),
            "  s_mul_i32         s51, s48, 66\n"
            "  v_add_co_u32      v64, vcc_lo, s51, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v187\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  v_add_co_u32      v188, vcc_lo, s51, v184\n"
            "  v_add_co_ci_u32_e32 v189, vcc_lo, 0, v185, vcc_lo\n"
            "  v_add_co_u32      v190, vcc_lo, v188, v187\n"
            "  v_add_co_ci_u32_e32 v191, vcc_lo, 0, v189, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s70\n"
            "  s_cbranch_execz %s_%s_dr\n"
            "  global_load_u16   v90,  v[64:65],   off%s\n"
            "  global_load_u16   v186, v[188:189], off%s\n"
            "%s_%s_dr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  global_load_b128  v[112:115], v[66:67],   off offset:0%s\n"
            "  global_load_b128  v[116:119], v[66:67],   off offset:16%s\n"
            "  global_load_b128  v[120:123], v[190:191], off offset:0%s\n"
            "  global_load_b128  v[124:127], v[190:191], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_mul_i32         s52, s48, 144\n"
            "  v_add_co_u32      v64, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_x0d\n"
            "  global_load_b64   v[88:89], v[64:65], off offset:128\n"
            "%s_%s_x0d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_x0ld\n"
            "  global_load_b128  v[128:131], v[66:67], off\n"
            "%s_%s_x0ld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_cmp_gt_u32 s47, 32\n"
            "  s_cbranch_scc0 %s_%s_x1skip\n"
            "  v_add_co_u32      v64, vcc_lo, s52, v176\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v177, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s67\n"
            "  s_cbranch_execz %s_%s_x1d\n"
            "  global_load_b64   v[178:179], v[64:65], off offset:128\n"
            "%s_%s_x1d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s66\n"
            "  s_cbranch_execz %s_%s_x1ld\n"
            "  global_load_b128  v[180:183], v[66:67], off\n"
            "%s_%s_x1ld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_x1skip:\n",
            pfx, tag, wslc, wslc, pfx, tag,
            pfx, tag, wslc, wslc, wslc, wslc, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag);
        s += lb;
    };

    char ent[96];
    std::snprintf(ent, sizeof(ent), "%s_kentry:\n", pfx);
    s += ent;
    s += "  v_mov_b32_e32 v88, 0\n"
         "  v_mov_b32_e32 v89, 0\n"
         "  v_mov_b32_e32 v90, 0\n"
         "  v_mov_b32_e32 v186, 0\n"
         "  v_mov_b32_e32 v178, 0\n"
         "  v_mov_b32_e32 v179, 0\n";
    for (int v = 112; v <= 131; ++v) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    for (int v = 180; v <= 183; ++v) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    char hdr[160];
    std::snprintf(hdr, sizeof(hdr),
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += hdr;
    emit_loads("pre");

    // Half-K LDS layout (28160 B total -> 2 WGs/WGP, double occupancy vs 48128 B!):
    //   sh_Wg    [0..10239]     (128 rows x 80 B)
    //   sh_Wu    [10240..20479] (128 rows x 80 B)
    //   sh_X0    [20480..23039] (32 toks x 80 B)
    //   sh_X1    [23040..25599] (32 toks x 80 B)
    //   sh_dr    [25600..26623] (dr_g @ 25600, dr_u @ 26112)
    //   sh_dx    [26624..26879] (dx0 @ 26624, dx1 @ 26752)
    //   sh_n8    [26880..27135] (n8_0 @ 26880, n8_1 @ 27008)
    //   sh_pairs [27648..27903] (64 pairs x 4 B)
    char kl[128];
    std::snprintf(kl, sizeof(kl), "%s_kloop:\n  s_waitcnt vmcnt(0)\n", pfx);
    s += kl;

    // Half 0 (K=0..63): store xl<4 sh_X0/X1 + scales + dr + low-nibble sh_Wg/sh_Wu
    s += "  s_and_saveexec_b32 s50, s72\n"
         "  ds_store_b128     v86, v[128:131]\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  s_and_saveexec_b32 s50, s65\n"
         "  v_mul_f32_e32     v35, s57, v89\n"
         "  v_lshrrev_b32_e32 v33, 3,   v80\n"
         "  v_and_b32_e32     v36, 16,  v33\n"
         "  v_lshlrev_b32_e32 v36, 2,   v36\n"
         "  v_and_b32_e32     v37, 1,   v33\n"
         "  v_lshlrev_b32_e32 v37, 5,   v37\n"
         "  v_and_b32_e32     v38, 14,  v33\n"
         "  v_lshlrev_b32_e32 v38, 1,   v38\n"
         "  v_or_b32_e32      v33, v36, v37\n"
         "  v_or_b32_e32      v33, v33, v38\n"
         "  ds_store_b32      v33, v88 offset:26624\n"
         "  ds_store_b32      v33, v35 offset:26880\n"
         "  s_mov_b32 exec_lo, s50\n";
    char x1st0[512];
    std::snprintf(x1st0, sizeof(x1st0),
        "  s_cmp_gt_u32 s47, 32\n"
        "  s_cbranch_scc0 %s_x1st0_dn\n"
        "  s_and_saveexec_b32 s50, s72\n"
        "  ds_store_b128     v86, v[180:183] offset:2560\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_and_saveexec_b32 s50, s65\n"
        "  v_mul_f32_e32     v35, s57, v179\n"
        "  ds_store_b32      v33, v178 offset:26752\n"
        "  ds_store_b32      v33, v35  offset:27008\n"
        "  s_mov_b32 exec_lo, s50\n"
        "%s_x1st0_dn:\n", pfx, pfx);
    s += x1st0;
    s += "  s_and_saveexec_b32 s50, s71\n"
         "  v_cvt_f32_f16_e32 v32, v90\n"
         "  v_cvt_f32_f16_e64 v33, v186\n"
         "  ds_store_b32      v87, v32 offset:25600\n"
         "  ds_store_b32      v87, v33 offset:26112\n"
         "  s_mov_b32 exec_lo, s50\n";
    for (int p = 0; p < 2; ++p) {
        const int base_off = p * 10240;
        for (int g = 0; g < 2; ++g) {
            const int src_b = 112 + p * 8 + g * 4;
            const int dst_b = (g & 1) ? 36 : 32;
            char ub[512];
            std::snprintf(ub, sizeof(ub),
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  ds_store_b128     v85, v[%d:%d] offset:%d\n",
                dst_b + 0, src_b + 0, dst_b + 1, src_b + 1,
                dst_b + 2, src_b + 2, dst_b + 3, src_b + 3,
                dst_b, dst_b + 3, base_off + g * 16);
            s += ub;
        }
    }
    s += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";

    auto emit_half_wmma = [&](int h, int hk, int fp32_base, const char * cnt_sreg, int x_off, int dx_off, int n8_off) {
        auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base, int n8_base) {
            for (int p = 0; p < 2; ++p) {
                const int r0 = p * 2;
                const int r1 = p * 2 + 1;
                const int d0 = fp32_base + (acc0_base - 32) + r0;
                const int d1 = fp32_base + (acc1_base - 32) + r0;
                char sc[768];
                if (hk == 0) {
                    std::snprintf(sc, sizeof(sc),
                        "  v_dual_add_f32  v66,  s51, v%d :: v_dual_add_f32  v109, s51, v%d\n"
                        "  v_dual_add_f32  v108, s51, v%d :: v_dual_add_f32  v67,  s51, v%d\n"
                        "  v_mul_f32_e32   v66,  v66,  v%d\n"
                        "  v_mul_f32_e32   v108, v108, v%d\n"
                        "  v_mul_f32_e32   v109, v109, v%d\n"
                        "  v_mul_f32_e32   v67,  v67,  v%d\n"
                        "  v_dual_fmac_f32 v%d,  v64, v66  :: v_dual_fmac_f32 v%d,  v65, v67\n"
                        "  v_dual_fmac_f32 v%d,  v65, v108 :: v_dual_fmac_f32 v%d,  v64, v109\n",
                        acc0_base + r0, acc0_base + r1,
                        acc1_base + r0, acc1_base + r1,
                        dx_base + r0, dx_base + r0,
                        dx_base + r1, dx_base + r1,
                        d0, d1 + 1,
                        d1, d0 + 1);
                } else {
                    std::snprintf(sc, sizeof(sc),
                        "  v_dual_add_f32  v66,  s51, v%d :: v_dual_add_f32  v109, s51, v%d\n"
                        "  v_dual_add_f32  v108, s51, v%d :: v_dual_add_f32  v67,  s51, v%d\n"
                        "  v_fma_f32       v66,  v66,  v%d, v%d\n"
                        "  v_fma_f32       v108, v108, v%d, v%d\n"
                        "  v_fma_f32       v109, v109, v%d, v%d\n"
                        "  v_fma_f32       v67,  v67,  v%d, v%d\n"
                        "  v_dual_fmac_f32 v%d,  v64, v66  :: v_dual_fmac_f32 v%d,  v65, v67\n"
                        "  v_dual_fmac_f32 v%d,  v65, v108 :: v_dual_fmac_f32 v%d,  v64, v109\n",
                        acc0_base + r0, acc0_base + r1,
                        acc1_base + r0, acc1_base + r1,
                        dx_base + r0, n8_base + r0, dx_base + r0, n8_base + r0,
                        dx_base + r1, n8_base + r1, dx_base + r1, n8_base + r1,
                        d0, d1 + 1,
                        d1, d0 + 1);
                }
                s += sc;
            }
        };
        s += "  s_mov_b32 s51, 0x4b400000\n";
        for (int i = 32; i < 64; i += 2) {
            char zb[64];
            std::snprintf(zb, sizeof(zb), "  v_dual_mov_b32 v%d, s51 :: v_dual_mov_b32 v%d, s51\n", i, i + 1);
            s += zb;
        }
        char mchk[384];
        std::snprintf(mchk, sizeof(mchk),
            "  s_cmp_gt_u32 %s, 16\n"
            "  s_cbranch_scc0 %s_k%d_h%d_m16\n"
            "  ds_load_b128 v[64:67], v91 offset:0\n"
            "  ds_load_b128 v[68:71], v91 offset:1280\n"
            "  ds_load_b128 v[72:75], v92 offset:%d\n"
            "  ds_load_b128 v[76:79], v92 offset:%d\n",
            cnt_sreg, pfx, hk, h, x_off, x_off + 1280);
        s += mchk;
        for (int kk = 0; kk < 4; ++kk) {
            const int cw0 = (kk & 1) ? 96  : 64;
            const int cw1 = (kk & 1) ? 100 : 68;
            const int cx0 = (kk & 1) ? 104 : 72;
            const int cx1 = (kk & 1) ? 108 : 76;
            const int nw0 = (kk & 1) ? 64  : 96;
            const int nw1 = (kk & 1) ? 68  : 100;
            const int nx0 = (kk & 1) ? 72  : 104;
            const int nx1 = (kk & 1) ? 76  : 108;
            char wbuf[1024];
            if (kk < 3) {
                const int noff = (kk + 1) * 16;
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v92 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v92 offset:%d\n"
                    "  s_waitcnt lgkmcnt(4)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                    nw0, nw0 + 3, noff,
                    nw1, nw1 + 3, 1280 + noff,
                    nx0, nx0 + 3, x_off + noff,
                    nx1, nx1 + 3, x_off + 1280 + noff,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3,
                    cx1, cx1 + 3, cw0, cw0 + 3,
                    cx1, cx1 + 3, cw1, cw1 + 3);
                s += wbuf;
            } else {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b32  v64,     v93 offset:25600\n"
                    "  ds_load_b32  v65,     v93 offset:25664\n"
                    "  ds_load_b128 v[68:71], v94 offset:%d\n"
                    "  ds_load_b128 v[72:75], v94 offset:%d\n"
                    "  ds_load_b128 v[76:79], v94 offset:%d\n"
                    "  s_waitcnt lgkmcnt(5)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                    dx_off, dx_off + 16, n8_off,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3,
                    cx1, cx1 + 3, cw0, cw0 + 3,
                    cx1, cx1 + 3, cw1, cw1 + 3);
                s += wbuf;
            }
        }
        char sc1[256];
        std::snprintf(sc1, sizeof(sc1),
            "  s_mov_b32 s51, 0xcb400000\n"
            "  ds_load_b128 v[96:99],   v94 offset:%d\n"
            "  ds_load_b128 v[100:103], v94 offset:%d\n"
            "  ds_load_b128 v[104:107], v94 offset:%d\n"
            "  s_waitcnt lgkmcnt(3)\n",
            n8_off + 16, dx_off + 64, dx_off + 80);
        s += sc1;
        emit_scale_4(32, 48, 68, 76);
        char sc2[256];
        std::snprintf(sc2, sizeof(sc2),
            "  ds_load_b128 v[68:71], v94 offset:%d\n"
            "  ds_load_b128 v[76:79], v94 offset:%d\n"
            "  s_waitcnt lgkmcnt(2)\n",
            n8_off + 64, n8_off + 80);
        s += sc2;
        emit_scale_4(36, 52, 72, 96);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(40, 56, 100, 68);
        emit_scale_4(44, 60, 104, 76);
        char br[384];
        std::snprintf(br, sizeof(br),
            "  s_branch %s_k%d_h%d_done\n"
            "%s_k%d_h%d_m16:\n"
            "  ds_load_b128 v[64:67], v91 offset:0\n"
            "  ds_load_b128 v[68:71], v91 offset:1280\n"
            "  ds_load_b128 v[72:75], v92 offset:%d\n",
            pfx, hk, h, pfx, hk, h, x_off);
        s += br;
        for (int kk = 0; kk < 4; ++kk) {
            const int cw0 = (kk & 1) ? 96  : 64;
            const int cw1 = (kk & 1) ? 100 : 68;
            const int cx0 = (kk & 1) ? 104 : 72;
            const int nw0 = (kk & 1) ? 64  : 96;
            const int nw1 = (kk & 1) ? 68  : 100;
            const int nx0 = (kk & 1) ? 72  : 104;
            char wbuf[768];
            if (kk < 3) {
                const int noff = (kk + 1) * 16;
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v92 offset:%d\n"
                    "  s_waitcnt lgkmcnt(3)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                    nw0, nw0 + 3, noff,
                    nw1, nw1 + 3, 1280 + noff,
                    nx0, nx0 + 3, x_off + noff,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3);
                s += wbuf;
            } else {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b32  v64,     v93 offset:25600\n"
                    "  ds_load_b32  v65,     v93 offset:25664\n"
                    "  ds_load_b128 v[68:71], v94 offset:%d\n"
                    "  ds_load_b128 v[72:75], v94 offset:%d\n"
                    "  ds_load_b128 v[76:79], v94 offset:%d\n"
                    "  s_waitcnt lgkmcnt(5)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                    "  ds_load_b128 v[96:99], v94 offset:%d\n"
                    "  s_waitcnt lgkmcnt(1)\n",
                    dx_off, dx_off + 16, n8_off,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3,
                    n8_off + 16);
                s += wbuf;
            }
        }
        s += "  s_mov_b32 s51, 0xcb400000\n";
        emit_scale_4(32, 48, 68, 76);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(36, 52, 72, 96);
        char hd[64];
        std::snprintf(hd, sizeof(hd), "%s_k%d_h%d_done:\n", pfx, hk, h);
        s += hd;
    };

    // Half 0 WMMA
    emit_half_wmma(0, 0, 0, "s68", 0, 26624, 26880);
    char h0chk[128];
    std::snprintf(h0chk, sizeof(h0chk),
        "  s_cmp_gt_u32 s47, 32\n"
        "  s_cbranch_scc0 %s_k1_enter\n", pfx);
    s += h0chk;
    emit_half_wmma(1, 0, 144, "s69", 2560, 26752, 27008);

    // Half 1 (K=64..127): store xl>=4 sh_X0/X1 + high-nibble sh_Wg/sh_Wu, then prefetch next K-block!
    char k1_hdr[512];
    std::snprintf(k1_hdr, sizeof(k1_hdr),
        "%s_k1_enter:\n"
        "  s_barrier\n"
        "  s_xor_b32 s51, s72, -1\n"
        "  s_and_saveexec_b32 s50, s51\n"
        "  ds_store_b128 v86, v[128:131]\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_cmp_gt_u32 s47, 32\n"
        "  s_cbranch_scc0 %s_x1st1_dn\n"
        "  s_and_saveexec_b32 s50, s51\n"
        "  ds_store_b128 v86, v[180:183] offset:2560\n"
        "  s_mov_b32 exec_lo, s50\n"
        "%s_x1st1_dn:\n", pfx, pfx, pfx);
    s += k1_hdr;
    for (int p = 0; p < 2; ++p) {
        const int base_off = p * 10240;
        for (int g = 0; g < 2; ++g) {
            const int src_b = 112 + p * 8 + g * 4;
            const int dst_b = (g & 1) ? 36 : 32;
            char ub[640];
            std::snprintf(ub, sizeof(ub),
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  v_and_b32_e32     v%d, s56, v%d\n"
                "  ds_store_b128     v85, v[%d:%d] offset:%d\n",
                dst_b + 0, src_b + 0, dst_b + 1, src_b + 1,
                dst_b + 2, src_b + 2, dst_b + 3, src_b + 3,
                dst_b + 0, dst_b + 0, dst_b + 1, dst_b + 1,
                dst_b + 2, dst_b + 2, dst_b + 3, dst_b + 3,
                dst_b, dst_b + 3, base_off + g * 16);
            s += ub;
        }
    }
    char pf_hdr[256];
    std::snprintf(pf_hdr, sizeof(pf_hdr),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += pf_hdr;
    emit_loads("pf");
    char pf_end[128];
    std::snprintf(pf_end, sizeof(pf_end), "%s_skip_pf:\n", pfx);
    s += pf_end;

    // Half 1 WMMA (adds n8 bias once!)
    emit_half_wmma(0, 1, 0, "s68", 0, 26624, 26880);
    char h1chk[128];
    std::snprintf(h1chk, sizeof(h1chk),
        "  s_cmp_gt_u32 s47, 32\n"
        "  s_cbranch_scc0 %s_knext\n", pfx);
    s += h1chk;
    emit_half_wmma(1, 1, 144, "s69", 2560, 26752, 27008);

    char tail[192];
    std::snprintf(tail, sizeof(tail),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
    s += tail;
}

// 29b. mul_mat_id_glu_q8_wmma_128x64_pq4_1_iu8: ka_mul_mat_id_glu_t (96 B, wg=256, gx=N/128, gz=max_tasks64)
//      2-Phase 28,928 B LDS (2 WGs/CU = DOUBLE OCCUPANCY on RDNA3/4!) fused PQ4_1 Gate+Up+SiLU+FWHT-128 -> q8_pq128!
//      Shares sh_X[64,144] across Phase G (gate -> v[0:31]) and Phase U (up -> v[128:159]);
//      100% overlapped prefetch (W_up behind Gate WMMA, W_gate+X behind Up WMMA) + ZERO cross-wave epilogue exchange!
inline void append_mul_mat_id_glu_q8_wmma_128x64_pq4_1_iu8(std::string & s, bool is_gfx12 = false) {
    if (!is_gfx12) {
        s += R"ASM(
    .kernel mul_mat_id_glu_q8_wmma_128x64_pq4_1_iu8
      .workgroup_id x y z
      .vgprs 192
      .sgprs 80
      .lds 28160
      .kernarg_size 96
      .max_workgroup_size 256
      .arg by_value 0 96

      v_mov_b32_e32 v80, v0
      s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
      s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128), ids_va[14:15](tasks64)
      s_load_b128 s[16:19], s[0:1], 0x20      ; q8_dst_va[16:17], K_elem(18), N(19)
      s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
      s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
      s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), q8_nb1(30), q8_nb2(31)
      s_waitcnt lgkmcnt(0)

      s_lshl_b32   s32, s2, 7                 ; n_base = wg_x * 128
      s_cmp_ge_u32 s32, s19
      s_cbranch_scc1 .Lpqgq864_exit

      ; MoE task = tasks64_va + wg_z * 264
      s_mul_i32    s48, s4, 264
      s_mul_hi_u32 s49, s4, 264
      s_add_u32    s14, s14, s48
      s_addc_u32   s15, s15, s49
      s_load_b64   s[46:47], s[14:15], 0x0    ; s46 = expert, s47 = count (0..64)
      s_waitcnt lgkmcnt(0)
      s_cmp_eq_u32 s47, 0
      s_cbranch_scc1 .Lpqgq864_exit
      s_min_u32    s47, s47, 64
      s_min_u32    s68, s47, 32               ; m0_cnt (1..32)
      s_sub_u32    s69, s47, 32               ; m1_cnt (valid when s47 > 32)

      ; Cache sh_pairs[0..count-1] in LDS @ 27648
      v_cmp_gt_u32_e32 vcc_lo, s47, v80
      s_and_saveexec_b32 s50, vcc_lo
      s_cbranch_execz .Lpqgq864_pairs_dn
      v_lshlrev_b32_e32 v32, 2, v80
      v_add_nc_u32_e32  v33, 8, v32
      global_load_b32   v34, v33, s[14:15]
      s_waitcnt vmcnt(0)
      ds_store_b32      v32, v34 offset:27648
    .Lpqgq864_pairs_dn:
      s_mov_b32 exec_lo, s50
      s_waitcnt lgkmcnt(0)
      s_barrier

      s_cmp_ge_u32 s46, s20
      s_cbranch_scc1 .Lpqgq864_exit
      s_mul_i32    s48, s46, s23
      s_mul_hi_u32 s49, s46, s23
      s_add_u32    s8,  s8,  s48
      s_addc_u32   s9,  s9,  s49
      s_mul_i32    s48, s46, s25
      s_mul_hi_u32 s49, s46, s25
      s_add_u32    s10, s10, s48
      s_addc_u32   s11, s11, s49
      s_and_b32    s21, s21, 0x7fffffff
      s_cmp_gt_u32 s21, 1
      s_cbranch_scc1 .Lpqgq864_nx_ok
      s_mov_b32    s26, 0
    .Lpqgq864_nx_ok:

      s_mov_b32  s56, 0x0f0f0f0f
      s_mov_b32  s57, 0x40800000
      s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128
    )ASM";
        for (int i = 0; i < 32; ++i) {
            char zb[64];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n", i, 144 + i);
            s += zb;
        }
        s += R"ASM(
      ; W loader: 2-phase 2-threads/row coalesced (16 rows/wave instead of 32!)
      ; row_in_phase = v80 >> 1 (0..127), lh = v80 & 1 (0..1)
      v_lshrrev_b32_e32 v38, 1, v80
      v_and_b32_e32     v39, 1, v80
      v_add_nc_u32_e32  v34, s32, v38
      v_cmp_gt_u32_e32  vcc_lo, s19, v34
      s_mov_b32         s60, vcc_lo
      v_cmp_eq_u32_e32  vcc_lo, 0, v39
      s_mov_b32         s71, vcc_lo
      s_and_b32         s70, s60, s71

      v_mul_lo_u32      v35, v34, s22
      v_mul_hi_u32      v36, v34, s22
      v_add_co_u32      v81, vcc_lo, s8, v35
      v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo

      v_mul_lo_u32      v35, v34, s24
      v_mul_hi_u32      v36, v34, s24
      v_add_co_u32      v184, vcc_lo, s10, v35
      v_add_co_ci_u32_e32 v185, vcc_lo, s11, v36, vcc_lo

      v_lshlrev_b32_e32 v187, 5, v39
      v_mul_lo_u32      v85, v38, 80
      v_add_nc_u32_e32  v85, v85, v187
      v_add_nc_u32_e32  v187, 2, v187
      v_lshlrev_b32_e32 v87, 2,   v38

      ; X0 (0..31) & X1 (32..63) loaders
      v_lshrrev_b32_e32 v32, 3, v80           ; xr (0..31)
      v_and_b32_e32     v33, 7, v80           ; xl (0..7)
      v_and_b32_e32     v41, 4, v80           ; half-K bit (0 -> K=0..63, 4 -> K=64..127)
      v_cmp_eq_u32_e32  vcc_lo, 0, v41
      s_mov_b32         s72, vcc_lo
      v_cmp_gt_u32_e32  vcc_lo, s68, v32
      s_mov_b32         s62, vcc_lo
      v_cmp_eq_u32_e32  vcc_lo, 0, v33
      s_mov_b32         s65, vcc_lo
      s_and_b32         s63, s62, s65

      v_add_nc_u32_e32  v40, 32, v32          ; xr + 32 (32..63)
      v_cmp_gt_u32_e32  vcc_lo, s47, v40
      s_mov_b32         s66, vcc_lo
      s_and_b32         s67, s66, s65

      v_mul_lo_u32      v86, v32, 80
      v_lshlrev_b32_e32 v95, 4,   v33         ; global X offset (xl*16, 0..112)
      v_and_b32_e32     v41, 3,   v33
      v_lshlrev_b32_e32 v41, 4,   v41         ; LDS half-K X offset ((xl&3)*16, 0..48)
      v_add_nc_u32_e32  v86, v86, v41
      v_add_nc_u32_e32  v86, 20480, v86

      v_mov_b32_e32 v83, s12
      v_mov_b32_e32 v84, s13
      s_and_saveexec_b32 s50, s62
      s_cbranch_execz .Lpqgq864_x0ptr_dn
      v_lshlrev_b32_e32 v35, 2, v32
      ds_load_b32       v35, v35 offset:27648
      s_waitcnt lgkmcnt(0)
      v_lshrrev_b32_e32 v36, 8,   v35
      v_and_b32_e32     v37, 255, v35
      v_mul_lo_u32      v38, v36, s27
      v_mul_hi_u32      v39, v36, s27
      v_add_co_u32      v83, vcc_lo, v83, v38
      v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
      v_mul_lo_u32      v38, v37, s26
      v_mul_hi_u32      v39, v37, s26
      v_add_co_u32      v83, vcc_lo, v83, v38
      v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
    .Lpqgq864_x0ptr_dn:
      s_mov_b32 exec_lo, s50

      v_mov_b32_e32 v176, s12
      v_mov_b32_e32 v177, s13
      s_and_saveexec_b32 s50, s66
      s_cbranch_execz .Lpqgq864_x1ptr_dn
      v_lshlrev_b32_e32 v35, 2, v40
      ds_load_b32       v35, v35 offset:27648
      s_waitcnt lgkmcnt(0)
      v_lshrrev_b32_e32 v36, 8,   v35
      v_and_b32_e32     v37, 255, v35
      v_mul_lo_u32      v38, v36, s27
      v_mul_hi_u32      v39, v36, s27
      v_add_co_u32      v176, vcc_lo, v176, v38
      v_add_co_ci_u32_e32 v177, vcc_lo, v177, v39, vcc_lo
      v_mul_lo_u32      v38, v37, s26
      v_mul_hi_u32      v39, v37, s26
      v_add_co_u32      v176, vcc_lo, v176, v38
      v_add_co_ci_u32_e32 v177, vcc_lo, v177, v39, vcc_lo
    .Lpqgq864_x1ptr_dn:
      s_mov_b32 exec_lo, s50

      v_and_b32_e32     v32, 15, v80
      v_lshrrev_b32_e32 v33, 5,  v80
      v_lshlrev_b32_e32 v34, 5,  v33
      v_add_nc_u32_e32  v36, v34, v32
      v_mul_lo_u32      v91, v36, 80
      v_lshlrev_b32_e32 v93, 2,   v36
      v_mul_lo_u32      v92, v32, 80
      v_add_nc_u32_e32  v92, 20480, v92
      v_bfe_u32         v38, v80, 4, 1
      v_lshlrev_b32_e32 v94, 5,   v38

      s_mov_b32 s48, 0
    )ASM";
        emit_pq4_iu8_256x64_kloop_prefetched(s, ".Lpqgq864", ".Lpqgq864_epi", true);
        s += R"ASM(.Lpqgq864_epi:
      s_barrier
      v_and_b32_e32     v97, 15, v80
      v_lshrrev_b32_e32 v98, 5,  v80
      v_readfirstlane_b32 s52, v98
      v_and_b32_e32     v99, 3,  v98
      v_lshlrev_b32_e32 v99, 5,  v99
      v_add_nc_u32_e32  v99, v99, v97
      v_bfe_u32         v96, v80, 4, 1
      v_lshlrev_b32_e32 v105, 7, v99
      v_lshlrev_b32_e32 v106, 2, v96
      v_add_nc_u32_e32  v105, v105, v106
      v_lshlrev_b32_e32 v107, 9, v96
      v_lshlrev_b32_e32 v108, 2, v99
      v_add_nc_u32_e32  v107, v107, v108
      v_add_nc_u32_e32  v107, 16384, v107
      v_and_b32_e32     v110, 31, v80
      v_lshlrev_b32_e32 v111, 2,  v110
      v_lshlrev_b32_e32 v112, 4,  v110
      s_mul_i32         s54, s2, 144
    )ASM";
        auto emit_half_epi = [&](int h, int acc_base, const char * cnt_sreg, int pair_off, const char * next_lbl) {
            char p1[160];
            std::snprintf(p1, sizeof(p1),
                "  s_cmp_ge_u32 s52, 4\n"
                "  s_cbranch_scc0 .Lpqgq864_e%d_upw\n", h);
            s += p1;
            for (int nh = 0; nh < 2; ++nh) {
                for (int mh = 0; mh < 2; ++mh) {
                    if (mh == 1) {
                        char msk[96];
                        std::snprintf(msk, sizeof(msk),
                            "  s_cmp_le_u32 %s, 16\n"
                            "  s_cbranch_scc1 .Lpqgq864_e%d_upnh_%d\n", cnt_sreg, h, nh);
                        s += msk;
                    }
                    for (int r = 0; r < 8; ++r) {
                        const int acc = acc_base + nh * 16 + mh * 8 + r;
                        const int off = nh * 2048 + (mh * 16 + r * 2) * 4;
                        char ub[96];
                        std::snprintf(ub, sizeof(ub), "  ds_store_b32 v105, v%d offset:%d\n", acc, off);
                        s += ub;
                    }
                }
                char nend[64];
                std::snprintf(nend, sizeof(nend), ".Lpqgq864_e%d_upnh_%d:\n", h, nh);
                s += nend;
            }
            char p2[160];
            std::snprintf(p2, sizeof(p2),
                ".Lpqgq864_e%d_upw:\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_barrier\n", h);
            s += p2;
            // Split SiLU*Up staging into two 16-token chunks ([16384..24575], 8 KB!) so sh_pairs @ 27648 is untouched!
            for (int mh = 0; mh < 2; ++mh) {
                if (mh == 1) {
                    char msk[128];
                    std::snprintf(msk, sizeof(msk),
                        "  s_cmp_le_u32 %s, 16\n"
                        "  s_cbranch_scc1 %s\n"
                        "  s_barrier\n", cnt_sreg, next_lbl);
                    s += msk;
                }
                char c_hdr[128];
                std::snprintf(c_hdr, sizeof(c_hdr),
                    "  s_cmp_ge_u32 s52, 4\n"
                    "  s_cbranch_scc1 .Lpqgq864_e%d_m%d_fw\n", h, mh);
                s += c_hdr;
                for (int r = 0; r < 8; ++r) {
                    const int off = (mh * 16 + r * 2) * 4;
                    char lb[192];
                    std::snprintf(lb, sizeof(lb),
                        "  ds_load_b32 v%d, v105 offset:%d\n"
                        "  ds_load_b32 v%d, v105 offset:%d\n",
                        40 + r, off, 48 + r, 2048 + off);
                    s += lb;
                }
                s += "  s_waitcnt lgkmcnt(0)\n";
                for (int r = 0; r < 8; ++r) {
                    const int acc0 = acc_base + 0  + mh * 8 + r;
                    const int acc1 = acc_base + 16 + mh * 8 + r;
                    const int voff = (r * 2) * 512;
                    char sb[640];
                    std::snprintf(sb, sizeof(sb),
                        "  v_mul_f32_e32 v100, 0xbfb8aa3b, v%d\n"
                        "  v_mul_f32_e32 v101, 0xbfb8aa3b, v%d\n"
                        "  v_exp_f32_e32 v100, v100\n"
                        "  v_exp_f32_e32 v101, v101\n"
                        "  v_add_f32_e32 v100, 1.0, v100\n"
                        "  v_add_f32_e32 v101, 1.0, v101\n"
                        "  v_rcp_f32_e32 v100, v100\n"
                        "  v_rcp_f32_e32 v101, v101\n"
                        "  v_mul_f32_e32 v100, v%d, v100\n"
                        "  v_mul_f32_e32 v101, v%d, v101\n"
                        "  v_mul_f32_e32 v100, v100, v%d\n"
                        "  v_mul_f32_e32 v101, v101, v%d\n"
                        "  ds_store_b32  v107, v100 offset:%d\n"
                        "  ds_store_b32  v107, v101 offset:%d\n",
                        acc0, acc1, acc0, acc1, 40 + r, 48 + r, voff, voff + 64);
                    s += sb;
                }
                const char * chunk_done = (mh == 0) ? (h == 0 ? ".Lpqgq864_e0_m1_chk" : ".Lpqgq864_e1_m1_chk") : next_lbl;
                char fw[1280];
                std::snprintf(fw, sizeof(fw),
                    ".Lpqgq864_e%d_m%d_fw:\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  s_barrier\n"
                    "  %s\n"
                    "  s_mov_b32 s53, s52\n"
                    ".Lpqgq864_e%d_m%d_lp:\n"
                    "  s_cmp_lt_u32 s53, s73\n"
                    "  s_cbranch_scc0 %s\n"
                    "  s_lshl_b32        s55, s53, 2\n"
                    "  v_mov_b32_e32     v32, s55\n"
                    "  ds_load_b32       v32, v32 offset:%d\n"
                    "  s_lshl_b32        s55, s53, 9\n"
                    "  v_add_nc_u32_e32  v34, s55, v112\n"
                    "  ds_load_b128      v[4:7], v34 offset:16384\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_readfirstlane_b32 s48, v32\n  s_waitcnt_depctr  depctr_va_sdst(0)\n"
                    "  s_lshr_b32        s49, s48, 8\n"
                    "  s_and_b32         s50, s48, 255\n"
                    "  s_mul_i32         s55, s49, s31\n"
                    "  s_mul_hi_u32      s56, s49, s31\n"
                    "  s_add_u32         s58, s16, s55\n"
                    "  s_addc_u32        s59, s17, s56\n"
                    "  s_mul_i32         s55, s50, s30\n"
                    "  s_mul_hi_u32      s56, s50, s30\n"
                    "  s_add_u32         s58, s58, s55\n"
                    "  s_addc_u32        s59, s59, s56\n"
                    "  s_add_u32         s58, s58, s54\n"
                    "  s_addc_u32        s59, s59, 0\n",
                    h, mh,
                    (mh == 0) ? (std::string("s_min_u32 s73, ") + cnt_sreg + ", 16").c_str()
                              : (std::string("s_sub_u32 s73, ") + cnt_sreg + ", 16").c_str(),
                    h, mh, chunk_done, pair_off + mh * 64);
                s += fw;
                emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 16, 111, 110, 58, 60);
                char nxt[128];
                std::snprintf(nxt, sizeof(nxt),
                    "  s_add_u32 s53, s53, 8\n"
                    "  s_branch .Lpqgq864_e%d_m%d_lp\n%s",
                    h, mh, (mh == 0) ? (h == 0 ? ".Lpqgq864_e0_m1_chk:\n" : ".Lpqgq864_e1_m1_chk:\n") : "");
                s += nxt;
            }
        };
        emit_half_epi(0, 0, "s68", 27648, ".Lpqgq864_e1_chk");
        s += R"ASM(.Lpqgq864_e1_chk:
      s_cmp_gt_u32 s47, 32
      s_cbranch_scc0 .Lpqgq864_exit
      s_barrier
    )ASM";
        emit_half_epi(1, 144, "s69", 27776, ".Lpqgq864_exit");
        s += R"ASM(.Lpqgq864_exit:
      s_endpgm
    .end_kernel
    )ASM";
        return;
    }
    const char * wslc  = is_gfx12 ? "" : " slc";
    const char * ds_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    vr    = is_gfx12 ? 1 : 3;
    auto emit_w_loads = [&](const char * tag, int ptr_lo, int dr_reg) {
        char lb[1536];
        std::snprintf(lb, sizeof(lb),
            "  s_mul_i32         s54, s48, 66\n"
            "  v_add_co_u32      v180, vcc_lo, s54, v%d\n"
            "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v%d, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz .Lpqgq864_%s_dr\n"
            "  global_load_u16   v%d, v[180:181], off%s\n"
            ".Lpqgq864_%s_dr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz .Lpqgq864_%s_wld\n"
            "  v_add_co_u32      v182, vcc_lo, v180, v89\n"
            "  v_add_co_ci_u32_e32 v183, vcc_lo, 0, v181, vcc_lo\n"
            "  global_load_b128  v[104:107], v[182:183], off offset:0%s\n"
            "  global_load_b128  v[108:111], v[182:183], off offset:16%s\n"
            ".Lpqgq864_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            ptr_lo, ptr_lo + 1, tag, dr_reg, wslc, tag, tag, wslc, wslc, tag);
        s += lb;
    };
    auto emit_x_loads = [&](const char * tag) {
        char lb[1024];
        std::snprintf(lb, sizeof(lb),
            "  s_mul_i32         s52, s48, 144\n"
            "  v_add_co_u32      v180, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v84, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz .Lpqgq864_%s_xd\n"
            "  global_load_b64   v[120:121], v[180:181], off offset:128\n"
            ".Lpqgq864_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz .Lpqgq864_%s_xld\n"
            "  v_add_co_u32      v182, vcc_lo, v180, v90\n"
            "  v_add_co_ci_u32_e32 v183, vcc_lo, 0, v181, vcc_lo\n"
            "  global_load_b128  v[112:115], v[182:183], off offset:0\n"
            "  global_load_b128  v[116:119], v[182:183], off offset:16\n"
            ".Lpqgq864_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            tag, tag, tag, tag);
        s += lb;
    };
    auto emit_unpack_w = [&](int dr_reg, bool also_store_x) {
        if (also_store_x) {
            s += "  ds_store_b128     v86, v[112:115] offset:0\n"
                 "  ds_store_b128     v86, v[116:119] offset:16\n"
                 "  s_and_saveexec_b32 s50, s65\n"
                 "  v_mul_f32_e32     v67, s57, v121\n"
                 "  ds_store_b32      v91, v120 offset:28160\n"
                 "  ds_store_b32      v91, v67  offset:28416\n"
                 "  s_mov_b32 exec_lo, s50\n";
        }
        char drb[256];
        std::snprintf(drb, sizeof(drb),
            "  s_and_saveexec_b32 s50, s64\n"
            "  v_cvt_f32_f16_e32 v64, v%d\n"
            "  v_lshlrev_b32_e32 v66, 1, v80\n"
            "  ds_store_b32      v66, v64 offset:27648\n"
            "  s_mov_b32 exec_lo, s50\n",
            dr_reg);
        s += drb;
        s += "  v_and_b32_e32     v40, s56, v104\n"
             "  v_and_b32_e32     v41, s56, v105\n"
             "  v_and_b32_e32     v42, s56, v106\n"
             "  v_and_b32_e32     v43, s56, v107\n"
             "  ds_store_b128     v85, v[40:43] offset:0\n"
             "  v_and_b32_e32     v44, s56, v108\n"
             "  v_and_b32_e32     v45, s56, v109\n"
             "  v_and_b32_e32     v46, s56, v110\n"
             "  v_and_b32_e32     v47, s56, v111\n"
             "  ds_store_b128     v85, v[44:47] offset:16\n"
             "  v_lshrrev_b32_e32 v40, 4,   v104\n"
             "  v_lshrrev_b32_e32 v41, 4,   v105\n"
             "  v_lshrrev_b32_e32 v42, 4,   v106\n"
             "  v_lshrrev_b32_e32 v43, 4,   v107\n"
             "  v_and_b32_e32     v40, s56, v40\n"
             "  v_and_b32_e32     v41, s56, v41\n"
             "  v_and_b32_e32     v42, s56, v42\n"
             "  v_and_b32_e32     v43, s56, v43\n"
             "  ds_store_b128     v85, v[40:43] offset:64\n"
             "  v_lshrrev_b32_e32 v44, 4,   v108\n"
             "  v_lshrrev_b32_e32 v45, 4,   v109\n"
             "  v_lshrrev_b32_e32 v46, 4,   v110\n"
             "  v_lshrrev_b32_e32 v47, 4,   v111\n"
             "  v_and_b32_e32     v44, s56, v44\n"
             "  v_and_b32_e32     v45, s56, v45\n"
             "  v_and_b32_e32     v46, s56, v46\n"
             "  v_and_b32_e32     v47, s56, v47\n"
             "  ds_store_b128     v85, v[44:47] offset:80\n";
    };
    auto emit_wmma_phase = [&](const char * ptag, int fp32_base) {
        auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base, int n8_base) {
            for (int p = 0; p < 2; ++p) {
                const int r0 = p * 2;
                const int r1 = p * 2 + 1;
                char sc[640];
                std::snprintf(sc, sizeof(sc),
                    "  v_cvt_f32_i32_e32 v66,  v%d\n"
                    "  v_cvt_f32_i32_e32 v67,  v%d\n"
                    "  v_cvt_f32_i32_e32 v184, v%d\n"
                    "  v_cvt_f32_i32_e32 v185, v%d\n"
                    "  v_fma_f32         v66,  v66,  v%d, v%d\n"
                    "  v_fma_f32         v67,  v67,  v%d, v%d\n"
                    "  v_fma_f32         v184, v184, v%d, v%d\n"
                    "  v_fma_f32         v185, v185, v%d, v%d\n"
                    "  v_fmac_f32_e32    v%d,  v64,  v66\n"
                    "  v_fmac_f32_e32    v%d,  v65,  v67\n"
                    "  v_fmac_f32_e32    v%d,  v64,  v184\n"
                    "  v_fmac_f32_e32    v%d,  v65,  v185\n",
                    acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                    dx_base + r0, n8_base + r0, dx_base + r0, n8_base + r0,
                    dx_base + r1, n8_base + r1, dx_base + r1, n8_base + r1,
                    fp32_base + (acc0_base - 32) + r0, fp32_base + (acc1_base - 32) + r0,
                    fp32_base + (acc0_base - 32) + r1, fp32_base + (acc1_base - 32) + r1);
                s += sc;
            }
        };
        char wb[512];
        std::snprintf(wb, sizeof(wb),
            "  s_cmp_eq_u32 s59, 0\n"
            "  s_cbranch_scc1 .Lpqgq864_%s_dn\n"
            "  s_cmp_gt_u32 s59, 16\n"
            "  s_cbranch_scc0 .Lpqgq864_%s_m16\n"
            "  %s v[64:%d], v92 offset:0\n"
            "  %s v[68:%d], v92 offset:2304\n"
            "  %s v[72:%d], v93 offset:0\n"
            "  %s v[76:%d], v93 offset:2304\n",
            ptag, ptag, ds_ld, 64 + vr, ds_ld, 68 + vr, ds_ld, 72 + vr, ds_ld, 76 + vr);
        s += wb;
        for (int i = 32; i < 64; ++i) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
            s += zb;
        }
        for (int kk = 0; kk < 8; ++kk) {
            const int cw0 = (kk & 1) ? 160 : 64;
            const int cw1 = (kk & 1) ? 164 : 68;
            const int cx0 = (kk & 1) ? 168 : 72;
            const int cx1 = (kk & 1) ? 172 : 76;
            const int nw0 = (kk & 1) ? 64  : 160;
            const int nw1 = (kk & 1) ? 68  : 164;
            const int nx0 = (kk & 1) ? 72  : 168;
            const int nx1 = (kk & 1) ? 76  : 172;
            if (kk < 7) {
                const int noff = (kk + 1) * 16;
                char kb[768];
                std::snprintf(kb, sizeof(kb),
                    "  %s v[%d:%d], v92 offset:%d\n"
                    "  %s v[%d:%d], v92 offset:%d\n"
                    "  %s v[%d:%d], v93 offset:%d\n"
                    "  %s v[%d:%d], v93 offset:%d\n"
                    "  s_waitcnt lgkmcnt(4)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                    ds_ld, nw0, nw0 + vr, noff, ds_ld, nw1, nw1 + vr, 2304 + noff,
                    ds_ld, nx0, nx0 + vr, noff, ds_ld, nx1, nx1 + vr, 2304 + noff,
                    cx0, cx0 + vr, cw0, cw0 + vr,
                    cx0, cx0 + vr, cw1, cw1 + vr,
                    cx1, cx1 + vr, cw0, cw0 + vr,
                    cx1, cx1 + vr, cw1, cw1 + vr);
                s += kb;
            } else {
                char kb[768];
                std::snprintf(kb, sizeof(kb),
                    "  ds_load_b32  v64,      v94 offset:27648\n"
                    "  ds_load_b32  v65,      v94 offset:27712\n"
                    "  ds_load_b128 v[68:71], v95 offset:28160\n"
                    "  ds_load_b128 v[72:75], v95 offset:28176\n"
                    "  ds_load_b128 v[76:79], v95 offset:28416\n"
                    "  s_waitcnt lgkmcnt(5)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                    cx0, cx0 + vr, cw0, cw0 + vr,
                    cx0, cx0 + vr, cw1, cw1 + vr,
                    cx1, cx1 + vr, cw0, cw0 + vr,
                    cx1, cx1 + vr, cw1, cw1 + vr);
                s += kb;
            }
        }
        s += "  ds_load_b128 v[160:163], v95 offset:28432\n"
             "  ds_load_b128 v[164:167], v95 offset:28224\n"
             "  ds_load_b128 v[168:171], v95 offset:28240\n"
             "  s_waitcnt lgkmcnt(3)\n";
        emit_scale_4(32, 48, 68, 76);
        s += "  ds_load_b128 v[68:71],   v95 offset:28480\n"
             "  ds_load_b128 v[76:79],   v95 offset:28496\n"
             "  s_waitcnt lgkmcnt(4)\n";
        emit_scale_4(36, 52, 72, 160);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(40, 56, 164, 68);
        emit_scale_4(44, 60, 168, 76);
        std::snprintf(wb, sizeof(wb),
            "  s_branch .Lpqgq864_%s_dn\n"
            ".Lpqgq864_%s_m16:\n"
            "  %s v[64:%d], v92 offset:0\n"
            "  %s v[68:%d], v92 offset:2304\n"
            "  %s v[72:%d], v93 offset:0\n",
            ptag, ptag, ds_ld, 64 + vr, ds_ld, 68 + vr, ds_ld, 72 + vr);
        s += wb;
        for (int i = 32; i < 40; ++i) {
            char zb[64];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n", i, i + 16);
            s += zb;
        }
        for (int kk = 0; kk < 8; ++kk) {
            const int cw0 = (kk & 1) ? 160 : 64;
            const int cw1 = (kk & 1) ? 164 : 68;
            const int cx0 = (kk & 1) ? 168 : 72;
            const int nw0 = (kk & 1) ? 64  : 160;
            const int nw1 = (kk & 1) ? 68  : 164;
            const int nx0 = (kk & 1) ? 72  : 168;
            if (kk < 7) {
                const int noff = (kk + 1) * 16;
                char kb[512];
                std::snprintf(kb, sizeof(kb),
                    "  %s v[%d:%d], v92 offset:%d\n"
                    "  %s v[%d:%d], v92 offset:%d\n"
                    "  %s v[%d:%d], v93 offset:%d\n"
                    "  s_waitcnt lgkmcnt(3)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                    ds_ld, nw0, nw0 + vr, noff, ds_ld, nw1, nw1 + vr, 2304 + noff, ds_ld, nx0, nx0 + vr, noff,
                    cx0, cx0 + vr, cw0, cw0 + vr,
                    cx0, cx0 + vr, cw1, cw1 + vr);
                s += kb;
            } else {
                char kb[512];
                std::snprintf(kb, sizeof(kb),
                    "  ds_load_b32  v64,      v94 offset:27648\n"
                    "  ds_load_b32  v65,      v94 offset:27712\n"
                    "  ds_load_b128 v[68:71], v95 offset:28160\n"
                    "  ds_load_b128 v[72:75], v95 offset:28176\n"
                    "  ds_load_b128 v[76:79], v95 offset:28416\n"
                    "  s_waitcnt lgkmcnt(5)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,0,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n",
                    cx0, cx0 + vr, cw0, cw0 + vr,
                    cx0, cx0 + vr, cw1, cw1 + vr);
                s += kb;
            }
        }
        s += "  ds_load_b128 v[160:163], v95 offset:28432\n"
             "  s_waitcnt lgkmcnt(1)\n";
        emit_scale_4(32, 48, 68, 76);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(36, 52, 72, 160);
        std::snprintf(wb, sizeof(wb), ".Lpqgq864_%s_dn:\n", ptag);
        s += wb;
    };

    s += R"ASM(
.kernel mul_mat_id_glu_q8_wmma_128x64_pq4_1_iu8
  .workgroup_id x y z
  .vgprs 192
  .sgprs 80
  .lds 28928
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128), ids_va[14:15](tasks64)
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_dst_va[16:17], K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), q8_nb1(30), q8_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lpqgq864_exit

  s_mul_i32    s48, s4, 264
  s_mul_hi_u32 s49, s4, 264
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0    ; s46 = expert, s47 = count (0..64)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqgq864_exit
  s_min_u32    s47, s47, 64
  s_min_u32    s68, s47, 32
  s_sub_u32    s69, s47, 32
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lpqgq864_exit

  ; Load pairs[0..count-1] into LDS offset 28672..28927
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqgq864_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:28672
.Lpqgq864_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mul_i32    s48, s46, s23
  s_mul_hi_u32 s49, s46, s23
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s25
  s_mul_hi_u32 s49, s46, s25
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_and_b32    s21, s21, 0x7fffffff
  s_cmp_gt_u32 s21, 1
  s_cbranch_scc1 .Lpqgq864_nx_ok
  s_mov_b32    s26, 0
.Lpqgq864_nx_ok:

  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x40800000              ; 4.0f
  s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[64];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n", i, 128 + i);
        s += zb;
    }
    for (int i = 96; i <= 121; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader: 2 threads/row coalesced (row = tid >> 1, lh = tid & 1)
  v_lshrrev_b32_e32 v38, 1, v80
  v_and_b32_e32     v39, 1, v80
  v_add_nc_u32_e32  v34, s32, v38
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v39
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64

  v_mul_lo_u32      v35, v34, s22
  v_mul_hi_u32      v36, v34, s22
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo

  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v87, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v88, vcc_lo, s11, v36, vcc_lo

  v_lshlrev_b32_e32 v89, 5,   v39         ; lh * 32
  v_mul_lo_u32      v85, v38, 144
  v_add_nc_u32_e32  v85, v85, v89         ; lds_w_wr = row*144 + lh*32
  v_add_nc_u32_e32  v89, 2,   v89         ; w_q_off  = 2 + lh*32

  ; X loader: 4 threads/token coalesced (tok = tid >> 2, xq = tid & 3)
  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65

  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v90, 5,   v33         ; x_q_off = xq * 32
  v_add_nc_u32_e32  v86, v86, v90
  v_add_nc_u32_e32  v86, 18432, v86
)ASM";
    if (is_gfx12) {
        s += "  v_and_b32_e32     v91, 0xfc, v80\n";
    } else {
        s += "  v_and_b32_e32     v35, 0xc0, v80\n"
             "  v_and_b32_e32     v36, 4,    v80\n"
             "  v_lshlrev_b32_e32 v36, 3,    v36\n"
             "  v_and_b32_e32     v37, 0x38, v80\n"
             "  v_lshrrev_b32_e32 v37, 1,    v37\n"
             "  v_or_b32_e32      v91, v35,  v36\n"
             "  v_or_b32_e32      v91, v91,  v37\n";
    }
    s += R"ASM(
  v_mov_b32_e32 v83, s12
  v_mov_b32_e32 v84, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqgq864_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:28672
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8,   v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s27
  v_mul_hi_u32      v39, v36, s27
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s26
  v_mul_hi_u32      v39, v37, s26
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
.Lpqgq864_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA geometry: nw = wave & 3 (0..3 -> 32 rows), mw = wave >> 2 (0..1 -> 32 tokens)
  v_and_b32_e32     v32, 15, v80          ; lane16
  v_lshrrev_b32_e32 v33, 5,  v80          ; wave (0..7)
  v_readfirstlane_b32 s70, v33
  s_waitcnt_depctr  depctr_va_sdst(0)
  v_and_b32_e32     v34, 3,  v33          ; nw (0..3)
  v_lshrrev_b32_e32 v35, 2,  v33          ; mw (0..1)
  v_readfirstlane_b32 s71, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  v_lshlrev_b32_e32 v34, 5,  v34          ; nw * 32
  v_add_nc_u32_e32  v36, v34, v32         ; col_local
  v_mul_lo_u32      v92, v36, 144         ; w_wmma_rd
  v_lshlrev_b32_e32 v94, 2,   v36         ; dw_wmma_rd

  v_lshlrev_b32_e32 v35, 5,  v35          ; mw * 32
  v_readfirstlane_b32 s58, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32         ; mw*32 + lane16
  v_mul_lo_u32      v93, v37, 144
  v_add_nc_u32_e32  v93, 18432, v93       ; x_wmma_rd
  v_bfe_u32         v38, v80, 4, 1        ; half
  v_lshlrev_b32_e32 v95, 2,   v35
  v_lshlrev_b32_e32 v39, 5,   v38
  v_add_nc_u32_e32  v95, v95, v39         ; dx_wmma_rd
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n"
             "  v_add_nc_u32_e32  v93, v93, v39\n";
    }
    s += R"ASM(
  s_mov_b32 s48, 0
  s_cmp_lt_u32 s48, s46
  s_cbranch_scc0 .Lpqgq864_epi
)ASM";
    emit_w_loads("pre_g", 81, 96);
    emit_x_loads("pre_x");

    s += ".Lpqgq864_kloop:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_unpack_w(96, true);
    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n";
    emit_w_loads("pf_u", 87, 100);
    emit_wmma_phase("ph_g", 0);
    s += "  s_barrier\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_unpack_w(100, false);
    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n"
         "  s_add_u32 s48, s48, 1\n"
         "  s_cmp_lt_u32 s48, s46\n"
         "  s_cbranch_scc0 .Lpqgq864_skip_pf_g\n";
    emit_w_loads("pf_g", 81, 96);
    emit_x_loads("pf_x");
    s += ".Lpqgq864_skip_pf_g:\n";
    emit_wmma_phase("ph_u", 128);
    s += "  s_cmp_lt_u32 s48, s46\n"
         "  s_cbranch_scc0 .Lpqgq864_epi\n"
         "  s_barrier\n"
         "  s_branch .Lpqgq864_kloop\n\n"
         ".Lpqgq864_epi:\n"
         "  s_barrier\n"
         "  v_and_b32_e32     v97, 15, v80\n"
         "  v_lshrrev_b32_e32 v98, 5,  v80\n"
         "  v_and_b32_e32     v99, 3,  v98\n"
         "  v_lshlrev_b32_e32 v99, 5,  v99\n"
         "  v_add_nc_u32_e32  v99, v99, v97\n"
         "  v_bfe_u32         v96, v80, 4, 1\n"
         + std::string(is_gfx12 ? "  v_lshlrev_b32_e32 v96, 3, v96\n" : "") +
         "  v_lshlrev_b32_e32 v107, 9, v96\n"
         "  v_lshlrev_b32_e32 v108, 2, v99\n"
         "  v_add_nc_u32_e32  v107, v107, v108\n"
         "  v_and_b32_e32     v110, 31, v80\n"
         "  v_lshlrev_b32_e32 v111, 2,  v110\n"
         "  v_lshlrev_b32_e32 v112, 4,  v110\n"
         "  s_mul_i32         s54, s2, 144\n";
    auto emit_half_epi = [&](int h, const char * cnt_sreg, int pair_off, const char * next_lbl) {
        char p1[160];
        std::snprintf(p1, sizeof(p1),
            "  s_cmp_eq_u32 s71, %d\n"
            "  s_cbranch_scc0 .Lpqgq864_e%d_fw\n", h, h);
        s += p1;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 %s, 16\n"
                    "  s_cbranch_scc1 .Lpqgq864_e%d_fw\n", cnt_sreg, h);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int g0 = 0  + mh * 8 + r;
                const int g1 = 16 + mh * 8 + r;
                const int u0 = 128 + g0;
                const int u1 = 128 + g1;
                const int voff = (mh * 16 + (is_gfx12 ? r : r * 2)) * 512;
                char sb[640];
                std::snprintf(sb, sizeof(sb),
                    "  v_mul_f32_e32 v100, 0xbfb8aa3b, v%d\n"
                    "  v_mul_f32_e32 v101, 0xbfb8aa3b, v%d\n"
                    "  v_exp_f32_e32 v100, v100\n"
                    "  v_exp_f32_e32 v101, v101\n"
                    "  v_add_f32_e32 v100, 1.0, v100\n"
                    "  v_add_f32_e32 v101, 1.0, v101\n"
                    "  v_rcp_f32_e32 v100, v100\n"
                    "  v_rcp_f32_e32 v101, v101\n"
                    "  v_mul_f32_e32 v100, v%d, v100\n"
                    "  v_mul_f32_e32 v101, v%d, v101\n"
                    "  v_mul_f32_e32 v100, v100, v%d\n"
                    "  v_mul_f32_e32 v101, v101, v%d\n"
                    "  ds_store_b32  v107, v100 offset:%d\n"
                    "  ds_store_b32  v107, v101 offset:%d\n",
                    g0, g1, g0, g1, u0, u1, voff, voff + 64);
                s += sb;
            }
        }
        char fw[1024];
        std::snprintf(fw, sizeof(fw),
            ".Lpqgq864_e%d_fw:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  s_mov_b32 s53, s70\n"
            ".Lpqgq864_e%d_lp:\n"
            "  s_cmp_lt_u32 s53, %s\n"
            "  s_cbranch_scc0 %s\n"
            "  s_lshl_b32        s55, s53, 2\n"
            "  v_mov_b32_e32     v36, s55\n"
            "  ds_load_b32       v36, v36 offset:%d\n"
            "  s_lshl_b32        s55, s53, 9\n"
            "  v_add_nc_u32_e32  v37, s55, v112\n"
            "  ds_load_b128      v[32:35], v37 offset:0\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_readfirstlane_b32 s48, v36\n"
            "  s_waitcnt_depctr  depctr_va_sdst(0)\n"
            "  s_lshr_b32        s49, s48, 8\n"
            "  s_and_b32         s50, s48, 255\n"
            "  s_mul_i32         s55, s49, s31\n"
            "  s_mul_hi_u32      s56, s49, s31\n"
            "  s_add_u32         s58, s16, s55\n"
            "  s_addc_u32        s59, s17, s56\n"
            "  s_mul_i32         s55, s50, s30\n"
            "  s_mul_hi_u32      s56, s50, s30\n"
            "  s_add_u32         s58, s58, s55\n"
            "  s_addc_u32        s59, s59, s56\n"
            "  s_add_u32         s58, s58, s54\n"
            "  s_addc_u32        s59, s59, 0\n",
            h, h, cnt_sreg, next_lbl, pair_off);
        s += fw;
        emit_fwht128_q8_pq_contig(s, 32, 33, 34, 35, 40, 111, 110, 58, 60, false);
        char nxt[128];
        std::snprintf(nxt, sizeof(nxt),
            "  s_add_u32 s53, s53, 8\n"
            "  s_branch .Lpqgq864_e%d_lp\n", h);
        s += nxt;
    };
    emit_half_epi(0, "s68", 28672, ".Lpqgq864_e1_chk");
    s += R"ASM(.Lpqgq864_e1_chk:
  s_cmp_gt_u32 s47, 32
  s_cbranch_scc0 .Lpqgq864_exit
  s_barrier
)ASM";
    emit_half_epi(1, "s69", 28800, ".Lpqgq864_exit");
    s += R"ASM(.Lpqgq864_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 31. shexp_gate_mul_add_q8_0: ka_shexp_gate_mul_add_t (72 B, wg=256, gx=nt, lds=32)
//     Fuses Qwen4 MUL_MAT(Q8_0 [K, 1], cur) + SIGMOID + MUL(sh) + ADD(moe) into 1 launch!
inline void append_shexp_gate_mul_add_q8_0(std::string & s) {
    s += R"ASM(
.kernel shexp_gate_mul_add_q8_0
  .workgroup_id x
  .vgprs 24
  .sgprs 32
  .lds 32
  .kernarg_size 72
  .max_workgroup_size 256
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x0       ; wg_q8_va[4:5], cur_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; sh_va[8:9], moe_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va[12:13], K(14), cur_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; sh_nb1(16), moe_nb1(17), dst_nb1(18), pad0(19)
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s20, s2, s15
  s_mul_hi_u32 s21, s2, s15
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_mul_i32    s20, s2, s16
  s_mul_hi_u32 s21, s2, s16
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
  s_mul_i32    s20, s2, s17
  s_mul_hi_u32 s21, s2, s17
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21
  s_mul_i32    s20, s2, s18
  s_mul_hi_u32 s21, s2, s18
  s_add_u32    s12, s12, s20
  s_addc_u32   s13, s13, s21

  ; Phase 1: Q8_0 dot(wg, cur) across WG=256 (1024 elems = 32 Q8_0 blocks / iter)
  v_mov_b32_e32     v1,  0
  v_lshlrev_b32_e32 v2,  2, v0            ; elem = tid * 4
  v_lshlrev_b32_e32 v3,  4, v0            ; cur byte_off = tid * 16
  v_lshrrev_b32_e32 v18, 3, v0            ; blk = tid >> 3 (0..31)
  v_and_b32_e32     v19, 7, v0            ; q   = tid & 7  (0..7)
  v_mul_lo_u32      v18, v18, 34          ; d_off = blk * 34
  v_lshl_add_u32    v19, v19, 2, v18
  v_add_nc_u32_e32  v19, 2, v19           ; q_off = blk * 34 + 2 + q * 4
  s_mov_b32         s22, 0
.Lsgmaq8_dot:
  s_cmp_lt_u32 s22, s14
  s_cbranch_scc0 .Lsgmaq8_red
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmaq8_dnext
  global_load_u16  v4,      v18, s[4:5]   ; f16 d
  global_load_b32  v5,      v19, s[4:5]   ; 4x int8 qs
  global_load_b128 v[8:11], v3,  s[6:7]   ; 4x f32 cur
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  v_bfe_i32        v12, v5, 0,  8
  v_bfe_i32        v13, v5, 8,  8
  v_bfe_i32        v14, v5, 16, 8
  v_bfe_i32        v15, v5, 24, 8
  v_cvt_f32_i32_e32 v12, v12
  v_cvt_f32_i32_e32 v13, v13
  v_cvt_f32_i32_e32 v14, v14
  v_cvt_f32_i32_e32 v15, v15
  v_mul_f32_e32    v16, v12, v8
  v_fmac_f32_e32   v16, v13, v9
  v_fmac_f32_e32   v16, v14, v10
  v_fmac_f32_e32   v16, v15, v11
  v_fmac_f32_e32   v1,  v4,  v16
.Lsgmaq8_dnext:
  s_mov_b32        exec_lo, s23
  v_add_nc_u32_e32 v2,  1024, v2
  v_add_nc_u32_e32 v3,  4096, v3
  v_add_nc_u32_e32 v18, 1088, v18
  v_add_nc_u32_e32 v19, 1088, v19
  s_add_u32        s22, s22, 1024
  s_branch .Lsgmaq8_dot

.Lsgmaq8_red:
  ds_swizzle_b32 v4, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4

  v_and_b32_e32     v4, 31, v0
  v_lshrrev_b32_e32 v5, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v4
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmaq8_wskip
  v_lshlrev_b32_e32 v5, 2, v5
  ds_store_b32 v5, v1
.Lsgmaq8_wskip:
  s_mov_b32 exec_lo, s23
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmaq8_sskip
  v_mov_b32_e32 v5, 0
  ds_load_b128  v[4:7],  v5
  ds_load_b128  v[8:11], v5 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v4, v4, v8
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v4, v4
  v_mov_b32_e32 v5, 0
  ds_store_b32  v5, v4
.Lsgmaq8_sskip:
  s_mov_b32 exec_lo, s23
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v5, 0
  ds_load_b32   v15, v5
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v2, 2, v0
  v_lshlrev_b32_e32 v3, 4, v0
  s_mov_b32         s22, 0
.Lsgmaq8_fma:
  s_cmp_lt_u32 s22, s14
  s_cbranch_scc0 .Lsgmaq8_done
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmaq8_fnext
  global_load_b128 v[4:7],  v3, s[8:9]
  global_load_b128 v[8:11], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8,  v15, v4
  v_fmac_f32_e32 v9,  v15, v5
  v_fmac_f32_e32 v10, v15, v6
  v_fmac_f32_e32 v11, v15, v7
  global_store_b128 v3, v[8:11], s[12:13]
.Lsgmaq8_fnext:
  s_mov_b32        exec_lo, s23
  v_add_nc_u32_e32 v2, 1024, v2
  v_add_nc_u32_e32 v3, 4096, v3
  s_add_u32        s22, s22, 1024
  s_branch .Lsgmaq8_fma
.Lsgmaq8_done:
  s_endpgm
.end_kernel
)ASM";
}

// 31b. shexp_gate_mul_add_bf16: ka_shexp_gate_mul_add_t (72 B, wg=256, gx=nt, lds=32)
//      Fuses Qwen4 MUL_MAT(BF16 [K, 1], cur) + SIGMOID + MUL(sh) + ADD(moe) into 1 launch!
inline void append_shexp_gate_mul_add_bf16(std::string & s) {
    s += R"ASM(
.kernel shexp_gate_mul_add_bf16
  .workgroup_id x
  .vgprs 24
  .sgprs 32
  .lds 32
  .kernarg_size 72
  .max_workgroup_size 256
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x0       ; wg_bf16_va[4:5], cur_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; sh_va[8:9], moe_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va[12:13], K(14), cur_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; sh_nb1(16), moe_nb1(17), dst_nb1(18), pad0(19)
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s20, s2, s15
  s_mul_hi_u32 s21, s2, s15
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_mul_i32    s20, s2, s16
  s_mul_hi_u32 s21, s2, s16
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
  s_mul_i32    s20, s2, s17
  s_mul_hi_u32 s21, s2, s17
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21
  s_mul_i32    s20, s2, s18
  s_mul_hi_u32 s21, s2, s18
  s_add_u32    s12, s12, s20
  s_addc_u32   s13, s13, s21

  ; Phase 1: BF16 dot(wg, cur) across WG=256 (1024 elems / iter, 4 elems / thread)
  v_mov_b32_e32     v1,  0
  v_lshlrev_b32_e32 v2,  2, v0            ; elem = tid * 4
  v_lshlrev_b32_e32 v3,  4, v0            ; cur byte_off = tid * 16
  v_lshlrev_b32_e32 v18, 3, v0            ; wg  byte_off = tid * 8
  s_mov_b32         s22, 0
.Lsgmabf_dot:
  s_cmp_lt_u32 s22, s14
  s_cbranch_scc0 .Lsgmabf_red
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmabf_dnext
  global_load_b64  v[4:5],  v18, s[4:5]   ; 4x bf16 wg
  global_load_b128 v[8:11], v3,  s[6:7]   ; 4x f32 cur
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v12, 16, v4
  v_and_b32_e32     v13, 0xffff0000, v4
  v_lshlrev_b32_e32 v14, 16, v5
  v_and_b32_e32     v15, 0xffff0000, v5
  v_fmac_f32_e32    v1,  v12, v8
  v_fmac_f32_e32    v1,  v13, v9
  v_fmac_f32_e32    v1,  v14, v10
  v_fmac_f32_e32    v1,  v15, v11
.Lsgmabf_dnext:
  s_mov_b32        exec_lo, s23
  v_add_nc_u32_e32 v2,  1024, v2
  v_add_nc_u32_e32 v3,  4096, v3
  v_add_nc_u32_e32 v18, 2048, v18
  s_add_u32        s22, s22, 1024
  s_branch .Lsgmabf_dot

.Lsgmabf_red:
  ds_swizzle_b32 v4, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4

  v_and_b32_e32     v4, 31, v0
  v_lshrrev_b32_e32 v5, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v4
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmabf_wskip
  v_lshlrev_b32_e32 v5, 2, v5
  ds_store_b32 v5, v1
.Lsgmabf_wskip:
  s_mov_b32 exec_lo, s23
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmabf_sskip
  v_mov_b32_e32 v14, 0
  ds_load_b128  v[4:7],  v14
  ds_load_b128  v[8:11], v14 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v4, v4, v8
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v4, v4
  v_mov_b32_e32 v5, 0
  ds_store_b32  v5, v4
.Lsgmabf_sskip:
  s_mov_b32 exec_lo, s23
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v5, 0
  ds_load_b32   v15, v5
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v2, 2, v0
  v_lshlrev_b32_e32 v3, 4, v0
  s_mov_b32         s22, 0
.Lsgmabf_fma:
  s_cmp_lt_u32 s22, s14
  s_cbranch_scc0 .Lsgmabf_done
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgmabf_fnext
  global_load_b128 v[4:7],  v3, s[8:9]
  global_load_b128 v[8:11], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8,  v15, v4
  v_fmac_f32_e32 v9,  v15, v5
  v_fmac_f32_e32 v10, v15, v6
  v_fmac_f32_e32 v11, v15, v7
  global_store_b128 v3, v[8:11], s[12:13]
.Lsgmabf_fnext:
  s_mov_b32        exec_lo, s23
  v_add_nc_u32_e32 v2, 1024, v2
  v_add_nc_u32_e32 v3, 4096, v3
  s_add_u32        s22, s22, 1024
  s_branch .Lsgmabf_fma
.Lsgmabf_done:
  s_endpgm
.end_kernel
)ASM";
}

// 31. hc_down_inject_silu_pq4_1_q8_r2_w1: ka_hc_down_inject_pq4_t (wg=32, gx=dn_wgs+div_ceil(N_inj,2), gy=nt)
//     Fuses hc_down (+scale+silu+hc_lo_bo mirror) and hc_inject on shared q8_pq128 into 1 launch!
inline void append_hc_down_inject_silu_pq4_1_q8_r2_w1(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel hc_down_inject_silu_pq4_1_q8_r2_w1
  .workgroup_id x y
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 96
  .max_workgroup_size 32
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_dn_va, x_va
  s_load_b64  s[14:15], s[0:1], 0x10      ; lo_dst_va
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N_dn
  s_load_b128 s[20:23], s[0:1], 0x20      ; w_dn_nb1, x_nb1, lo_nb1, scale_bits
  s_load_b64  s[42:43], s[0:1], 0x30      ; alt_dst_va[42:43]
  s_load_b64  s[44:45], s[0:1], 0x38      ; w_inj_va[44:45]
  s_load_b64  s[46:47], s[0:1], 0x40      ; inj_dst_va
  s_load_b128 s[48:51], s[0:1], 0x48      ; N_inj(48), w_inj_nb1(49), inj_nb1(50), dn_wgs(51)
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s2, s51
  s_cbranch_scc1 .Lhcdipq1_dn
  s_sub_u32    s28, s2, s51
  s_lshl_b32   s28, s28, 1
  s_mov_b32    s8,  s44
  s_mov_b32    s9,  s45
  s_mov_b32    s14, s46
  s_mov_b32    s15, s47
  s_mov_b32    s17, s48
  s_mov_b32    s20, s49
  s_mov_b32    s22, s50
  s_mov_b32    s23, 0
  s_mov_b32    s42, 0
  s_mov_b32    s43, 0
  s_branch     .Lhcdipq1_go
.Lhcdipq1_dn:
  s_lshl_b32   s28, s2, 1
.Lhcdipq1_go:
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lhcdipq1_exit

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
    emit_pq4_1_q8_r2_body(s, ".Lhcdipq1_", false, true, is_gfx12);
}

// 31d. hc_down_inject_silu_pq4_1_q8_sk4: ka_hc_down_inject_pq4_t (wg=128, gx=N_dn+N_inj, gy=nt, lds=16)
//      4-wave Split-K (1 row/WG): 260 WGs x 4 waves = 1,040 waves across 160 SIMDs (6.5 waves/SIMD vs 0.8 in r2_w1!)
//      Lifts hc_down_inject from 88 GB/s (~1000 us/g) to ~200 GB/s (~460 us/g) on Strix Halo!
inline void append_hc_down_inject_silu_pq4_1_q8_sk4(std::string & s, bool is_gfx12 = false) {
    const std::string nt(pq4_1_nt_hint(is_gfx12));
    s += R"ASM(
.kernel hc_down_inject_silu_pq4_1_q8_sk4
  .workgroup_id x y
  .vgprs 72
  .sgprs 72
  .lds 16
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_dn_va, x_va
  s_load_b64  s[14:15], s[0:1], 0x10      ; lo_dst_va
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N_dn
  s_load_b128 s[20:23], s[0:1], 0x20      ; w_dn_nb1, x_nb1, lo_nb1, scale_bits
  s_load_b64  s[42:43], s[0:1], 0x30      ; alt_dst_va[42:43]
  s_load_b64  s[44:45], s[0:1], 0x38      ; w_inj_va[44:45]
  s_load_b64  s[46:47], s[0:1], 0x40      ; inj_dst_va
  s_load_b128 s[48:51], s[0:1], 0x48      ; N_inj(48), w_inj_nb1(49), inj_nb1(50), dn_wgs(51 = N_dn)
  v_lshrrev_b32_e32 v2, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v2
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s2, s51
  s_cbranch_scc1 .Lhcdisk4_dn
  s_sub_u32    s28, s2, s51
  s_mov_b32    s8,  s44
  s_mov_b32    s9,  s45
  s_mov_b32    s14, s46
  s_mov_b32    s15, s47
  s_mov_b32    s17, s48
  s_mov_b32    s20, s49
  s_mov_b32    s22, s50
  s_mov_b32    s23, 0
  s_mov_b32    s42, 0
  s_mov_b32    s43, 0
  s_branch     .Lhcdisk4_go
.Lhcdisk4_dn:
  s_mov_b32    s28, s2
.Lhcdisk4_go:
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lhcdisk4_exit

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

  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; Each wave starts at block wave*8, steps by 32 blocks (w += 2112, x += 4608)
  s_lshl_b32   s68, s29, 3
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
  s_cbranch_scc1 .Lhcdisk4_tail

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
)ASM";
    s += "  global_load_b128 v[32:35], v7, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v6, s[8:9]" + nt + "\n";
    s += R"ASM(  s_waitcnt vmcnt(0)

.Lhcdisk4_loop:
  s_add_u32 s68, s68, 32
  s_add_u32 s69, s68, 8
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lhcdisk4_epi_A
  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0
)ASM";
    s += "  global_load_b128 v[48:51], v7, s[8:9]" + nt + "\n"
         "  global_load_u16  v52,      v6, s[8:9]" + nt + "\n";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)

  s_add_u32 s68, s68, 32
  s_add_u32 s69, s68, 8
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lhcdisk4_epi_B
  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0
)ASM";
    s += "  global_load_b128 v[32:35], v7, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v6, s[8:9]" + nt + "\n";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)
  s_branch .Lhcdisk4_loop

.Lhcdisk4_epi_A:
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0
  s_branch .Lhcdisk4_tail

.Lhcdisk4_epi_B:
)ASM";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0

.Lhcdisk4_tail:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lhcdisk4_red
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

.Lhcdisk4_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v64, v1 offset:0x401f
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
  s_cbranch_scc0 .Lhcdisk4_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lhcdisk4_exit
  ds_load_b128 v[64:67], v10
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v64, v64, v65
  v_add_f32_e32 v66, v66, v67
  v_add_f32_e32 v64, v64, v66
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lhcdisk4_st
  v_mul_f32_e32 v64, s23, v64
  v_mul_f32_e32 v65, 0xbfb8aa3b, v64
  v_exp_f32_e32 v65, v65
  v_add_f32_e32 v65, 0x3f800000, v65
  v_rcp_f32_e32 v65, v65
  v_mul_f32_e32 v64, v64, v65
.Lhcdisk4_st:
  global_store_b32 v10, v64, s[30:31]
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lhcdisk4_exit
  s_or_b32      s32, s42, s43
  s_cmp_eq_u32  s32, 0
  s_cbranch_scc1 .Lhcdisk4_exit
  s_lshl_b32    s32, s17, 2
  s_mul_i32     s33, s3, s32
  s_lshl_b32    s32, s28, 2
  s_add_u32     s32, s32, s33
  s_add_u32     s42, s42, s32
  s_addc_u32    s43, s43, 0
  global_store_b32 v10, v64, s[42:43]
.Lhcdisk4_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 31e. hc_mix_fused_pq4_1: ka_hc_mix_fused_pq4_t (wg=128, gx=65, lds=288 B, vgprs=72, sgprs=96)
//      One-launch M=1 Qwen4 mHC mixer for PQ4_1: fuses hc_down_inject(PQ4_1) + scale + SiLU +
//      FWHT-128 -> LDS q8_pq128 + hc_up(PQ4_1) + sigmoid + hc_pre + inline q8_pq128 output!
//      Kills 80 kernel launches + 80 GPU barriers/token!
inline void append_hc_mix_fused_pq4_1(std::string & s, bool is_gfx12 = false) {
    if (is_gfx12) return;
    const std::string nt(pq4_1_nt_hint(is_gfx12));
    auto emit_stream_acc = [&](int q0, int dreg, int s_w, int v_xn, bool first) {
        char sb[1024];
        s += "  v_mov_b32_e32 v2, 0\n";
        emit_pq4_1_q8_row(s, q0, dreg, 2);
        std::snprintf(sb, sizeof(sb),
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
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
.kernel hc_mix_fused_pq4_1
  .workgroup_id x
  .vgprs 72
  .sgprs 96
  .lds 288
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[72:75], s[0:1], 0x00      ; w_dn_va[72:73], x_q8_va[74:75]
  s_load_b128 s[76:79], s[0:1], 0x10      ; w_inj_va[76:77], w_up_va[78:79]
  s_load_b128 s[80:83], s[0:1], 0x20      ; xn_f32_va[80:81], inj_dst_va[82:83]
  s_load_b128 s[84:87], s[0:1], 0x30      ; pre_dst_va[84:85], q8_out_va[86:87]
  s_load_b128 s[88:91], s[0:1], 0x40      ; ws_va[88:89], silu_dst_va[90:91]
  s_load_b128 s[4:7],   s[0:1], 0x50      ; K_blk(4), N_dn(5), N_inj(6), n_embd(7)
  s_load_b128 s[16:19], s[0:1], 0x60      ; w_dn_nb1(16), w_inj_nb1(17), w_up_nb1(18), scale_dn(19)
  s_load_b128 s[20:23], s[0:1], 0x70      ; scale_up(20), grid_x(21), n_dn_tiles(22), n_up_units(23)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  ; Precompute Phase 1 PQ4_1 / q8_pq128 offsets (8 blocks/iter = 1024 elems)
  v_lshrrev_b32_e32 v3, 2, v0             ; blk (0..7)
  v_and_b32_e32     v4, 3, v0             ; sub (0..3)
  v_mul_lo_u32      v6, v3, 66            ; d_off
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7            ; qs_off
  v_mul_lo_u32      v8, v3, 144           ; x_d_off
  v_lshlrev_b32_e32 v9, 4, v4
  v_add_nc_u32_e32  v9, v8, v9            ; x_q_off
  s_mov_b32         s60, 0x0f0f0f0f
  s_add_u32         s65, s5, s6           ; N_tot = N_dn + N_inj

  ; ================= PHASE 1: Static strided hc_down_inject (4 rows/tile, 0 atomics!) =================
  s_mov_b32    s32, s2                    ; tile = wg_id
.Lhcmfp1_p1_lp:
  s_cmp_ge_u32 s32, s22
  s_cbranch_scc1 .Lhcmfp1_p1_finish
  s_lshl_b32   s33, s32, 2
  s_add_u32    s33, s33, s29              ; row = tile*4 + wave_id
  s_cmp_ge_u32 s33, s65
  s_cbranch_scc1 .Lhcmfp1_p1_next

  s_cmp_lt_u32 s33, s5
  s_cbranch_scc1 .Lhcmfp1_p1_dn
  s_sub_u32    s36, s33, s5               ; inj_row = row - N_dn
  s_mul_i32    s24, s36, s17
  s_mul_hi_u32 s25, s36, s17
  s_add_u32    s8,  s76, s24
  s_addc_u32   s9,  s77, s25
  s_mov_b32    s37, 0                     ; is_dn = 0
  s_branch     .Lhcmfp1_p1_go
.Lhcmfp1_p1_dn:
  s_mov_b32    s36, s33
  s_mul_i32    s24, s33, s16
  s_mul_hi_u32 s25, s33, s16
  s_add_u32    s8,  s72, s24
  s_addc_u32   s9,  s73, s25
  s_mov_b32    s37, 1                     ; is_dn = 1
.Lhcmfp1_p1_go:
  s_mov_b64    s[34:35], s[74:75]         ; x_q8_va
  v_mov_b32_e32 v1, 0
  s_mov_b32    s26, 0

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  global_load_b128 v[32:35], v7, s[8:9] slc
  global_load_u16  v36,      v6, s[8:9] slc
  s_waitcnt vmcnt(0)
.Lhcmfp1_p1_k:
  s_add_u32    s26, s26, 8
  s_cmp_ge_u32 s26, s4
  s_cbranch_scc1 .Lhcmfp1_p1_lastA
  s_add_u32    s8,  s8,  528
  s_addc_u32   s9,  s9,  0
  s_add_u32    s34, s34, 1152
  s_addc_u32   s35, s35, 0
  global_load_b128 v[48:51], v7, s[8:9] slc
  global_load_u16  v52,      v6, s[8:9] slc
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)

  s_add_u32    s26, s26, 8
  s_cmp_ge_u32 s26, s4
  s_cbranch_scc1 .Lhcmfp1_p1_lastB
  s_add_u32    s8,  s8,  528
  s_addc_u32   s9,  s9,  0
  s_add_u32    s34, s34, 1152
  s_addc_u32   s35, s35, 0
  global_load_b128 v[32:35], v7, s[8:9] slc
  global_load_u16  v36,      v6, s[8:9] slc
)ASM";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)
  s_branch .Lhcmfp1_p1_k
.Lhcmfp1_p1_lastA:
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += "  s_branch .Lhcmfp1_p1_red\n.Lhcmfp1_p1_lastB:\n";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    s += R"ASM(.Lhcmfp1_p1_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v64, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lhcmfp1_p1_st_sk
  s_lshl_b32    s24, s36, 2
  v_mov_b32_e32 v10, s24
  s_cmp_eq_u32  s37, 0
  s_cbranch_scc1 .Lhcmfp1_p1_inj
  v_mul_f32_e32 v1, s19, v1               ; scaled = scale_dn * dot
  v_mul_f32_e32 v11, 0xbfb8aa3b, v1
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v11, 0x3f800000, v11
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v1,  v1,  v11             ; silu(scaled)
  global_store_b32 v10, v1, s[88:89] glc dlc
  s_or_b32      s25, s90, s91
  s_cmp_eq_u32  s25, 0
  s_cbranch_scc1 .Lhcmfp1_p1_st_sk
  global_store_b32 v10, v1, s[90:91]
  s_branch .Lhcmfp1_p1_st_sk
.Lhcmfp1_p1_inj:
  global_store_b32 v10, v1, s[82:83] glc dlc
.Lhcmfp1_p1_st_sk:
  s_mov_b32 exec_lo, s38
.Lhcmfp1_p1_next:
  s_add_u32 s32, s32, s21
  s_branch .Lhcmfp1_p1_lp

  ; ================= PHASE 1 -> PHASE 2 GLOBAL BARRIER (1 atomic/WG!) =================
.Lhcmfp1_p1_finish:
  s_waitcnt_vscnt null, 0
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lhcmfp1_p1_sync
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lhcmfp1_p1_wsk
  v_mov_b32_e32 v54, 1028
  v_mov_b32_e32 v53, 1
  global_atomic_add_u32 v52, v54, v53, s[88:89] glc
  s_waitcnt vmcnt(0)
.Lhcmfp1_p1_spin:
  global_load_b32 v52, v54, s[88:89] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s32, v52
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_lt_u32 s32, s21
  s_cbranch_scc0 .Lhcmfp1_p1_wsk
  s_nop 15
  s_branch .Lhcmfp1_p1_spin
.Lhcmfp1_p1_wsk:
  s_mov_b32 exec_lo, s38
.Lhcmfp1_p1_sync:
  s_barrier

  ; ================= QUANTIZE lo[0..255] -> LDS[0..287] (Waves 0 & 1 in parallel!) =================
  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lhcmfp1_after_q
  s_lshl_b32   s40, s29, 9                ; wave * 512 B
  s_add_u32    s34, s88, s40
  s_addc_u32   s35, s89, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v3, v2, s[34:35] glc
  global_load_b32 v4, v2, s[34:35] offset:128 glc
  global_load_b32 v5, v2, s[34:35] offset:256 glc
  global_load_b32 v6, v2, s[34:35] offset:384 glc
  s_waitcnt vmcnt(0)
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
.Lhcmfp1_after_q:
  s_barrier

  ; Precompute Phase 2 lane offsets (identical to hc_up_gate_mean_pq4_1_q8_q8out_gx64)
  v_lshrrev_b32_e32 v59, 3, v0            ; j_in_pass (0..3)
  v_and_b32_e32     v60, 7, v0            ; sub8 (0..7)
  v_lshrrev_b32_e32 v61, 2, v60           ; blk (0..1)
  v_and_b32_e32     v62, 3, v60           ; sub4 (0..3)
  v_mul_lo_u32      v57, v59, s18         ; j * w_up_nb1
  v_mul_lo_u32      v63, v61, 66
  v_add_nc_u32_e32  v57, v57, v63         ; w_d_off
  v_lshlrev_b32_e32 v58, 4, v62
  v_add_nc_u32_e32  v58, 2, v58
  v_add_nc_u32_e32  v58, v57, v58         ; w_q_off
  v_lshlrev_b32_e32 v62, 2, v59           ; j * 4
  v_lshrrev_b32_e32 v14, 2, v60           ; lds blk (0..1)
  v_and_b32_e32     v15, 3, v60           ; lds sub4 (0..3)
  v_mul_lo_u32      v14, v14, 144
  v_lshlrev_b32_e32 v15, 4, v15
  v_add_nc_u32_e32  v15, v14, v15
  s_lshl_b32        s39, s7,  2           ; n_embd * 4 (xn stream stride)
  s_mul_i32         s38, s7,  s18         ; n_embd * w_up_nb1 (w_up stream stride)
  s_lshl_b32        s46, s18, 2           ; 4 * w_up_nb1 (pass 0 -> pass 1)

  ; ================= PHASE 2: Static strided hc_up_pre + inline q8_pq128 (32 cols/unit!) =================
  s_mov_b32    s68, s2                    ; unit = wg_id
.Lhcmfp1_p2_lp:
  s_cmp_ge_u32 s68, s23
  s_cbranch_scc1 .Lhcmfp1_exit_sync

  ds_load_b128 v[16:19], v15
  ds_load_b128 v[20:23], v15 offset:64
  ds_load_b64  v[24:25], v14 offset:128
  s_mov_b32    s60, 0x0f0f0f0f

  s_lshl_b32   s28, s68, 5                ; unit * 32
  s_lshl_b32   s36, s29, 3                ; wave * 8
  s_add_u32    s28, s28, s36              ; j0

  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s24, s80, s32
  s_addc_u32   s25, s81, s33              ; xn stream 0
  s_add_u32    s62, s24, s39
  s_addc_u32   s63, s25, 0                ; xn stream 1
  s_add_u32    s64, s62, s39
  s_addc_u32   s65, s63, 0                ; xn stream 2
  s_add_u32    s66, s64, s39
  s_addc_u32   s67, s65, 0                ; xn stream 3

  s_add_u32    s30, s84, s32
  s_addc_u32   s31, s85, s33              ; pre_dst + j0*4

  s_mul_i32    s32, s28, s18
  s_mul_hi_u32 s33, s28, s18
  s_add_u32    s8,  s78, s32
  s_addc_u32   s9,  s79, s33              ; w_up stream 0
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  0                ; w_up stream 1
  s_add_u32    s48, s10, s38
  s_addc_u32   s49, s11, 0                ; w_up stream 2
  s_add_u32    s50, s48, s38
  s_addc_u32   s51, s49, 0                ; w_up stream 3

  global_load_b32  v26, v62, s[24:25]
  global_load_b32  v27, v62, s[62:63]
  global_load_b32  v28, v62, s[64:65]
  global_load_b32  v29, v62, s[66:67]
)ASM";
    s += "  global_load_b128 v[32:35], v58, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[8:9]" + nt + "\n"
         "  global_load_b128 v[40:43], v58, s[10:11]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[10:11]" + nt + "\n"
         "  global_load_b128 v[48:51], v58, s[48:49]" + nt + "\n"
         "  global_load_u16  v52,      v57, s[48:49]" + nt + "\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(32, 36, 20, 26, true);
    s += "  global_load_b128 v[32:35], v58, s[50:51]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[50:51]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(40, 44, 20, 27, false);
    s += R"ASM(  s_add_u32  s8,  s8,  s46
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s46
  s_addc_u32 s11, s11, 0
  s_add_u32  s48, s48, s46
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, s46
  s_addc_u32 s51, s51, 0
)ASM";
    s += "  global_load_b128 v[40:43], v58, s[8:9]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[8:9]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(48, 52, 20, 28, false);
    s += "  global_load_b128 v[48:51], v58, s[10:11]" + nt + "\n"
         "  global_load_u16  v52,      v57, s[10:11]" + nt + "\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(32, 36, 20, 29, false);
    s += R"ASM(  global_load_b32  v26, v62, s[24:25] offset:16
  global_load_b32  v27, v62, s[62:63] offset:16
  global_load_b32  v28, v62, s[64:65] offset:16
  global_load_b32  v29, v62, s[66:67] offset:16
)ASM";
    s += "  global_load_b128 v[32:35], v58, s[48:49]" + nt + "\n"
         "  global_load_u16  v36,      v57, s[48:49]" + nt + "\n";
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31] glc
  s_mov_b32 exec_lo, s42

  ; ---- Pass 1: j4..j7 ----
  s_waitcnt vmcnt(2)
)ASM";
    emit_stream_acc(40, 44, 20, 26, true);
    s += "  global_load_b128 v[40:43], v58, s[50:51]" + nt + "\n"
         "  global_load_u16  v44,      v57, s[50:51]" + nt + "\n";
    emit_stream_acc(48, 52, 20, 27, false);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_stream_acc(32, 36, 20, 28, false);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_stream_acc(40, 44, 20, 29, false);

    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31] offset:16 glc dlc
  s_mov_b32 exec_lo, s42
  s_waitcnt_vscnt null, 0
  s_barrier

  s_or_b32     s44, s86, s87
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcmfp1_p2_next
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lhcmfp1_p2_next

  ; Wave 0: atomic_add on ws_va + 1040 + (unit >> 2) * 4
  s_lshr_b32   s57, s68, 2                ; blk_128 = unit >> 2
  s_lshl_b32   s58, s57, 2
  s_add_u32    s58, s58, 1040
  v_mov_b32_e32 v1, s58
  v_mov_b32_e32 v2, 1
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  global_atomic_add_u32 v3, v1, v2, s[88:89] glc
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s42
  v_readfirstlane_b32 s59, v3
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32 s59, 3
  s_cbranch_scc0 .Lhcmfp1_p2_next

  ; 4th WG of this 128-col block: reset counter to 0 and emit q8_pq128 from GL2!
  v_mov_b32_e32 v2, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v1, v2, s[88:89] glc dlc
  s_waitcnt_vscnt null, 0
  s_mov_b32 exec_lo, s42

  s_lshl_b32   s58, s57, 9                ; blk_128 * 512 B in pre_dst
  s_add_u32    s30, s84, s58
  s_addc_u32   s31, s85, 0
  s_mul_i32    s44, s57, 144
  s_mul_hi_u32 s45, s57, 144
  s_add_u32    s46, s86, s44
  s_addc_u32   s47, s87, s45

  v_lshlrev_b32_e32 v1,  4, v0
  v_lshlrev_b32_e32 v12, 2, v0
  global_load_b128  v[4:7], v1, s[30:31] glc dlc
  s_waitcnt vmcnt(0)
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 16, 12, 0, 46, 54);
    s += R"ASM(  s_lshl_b32 s46, s18, 2                  ; restore 4*w_up_nb1 if looping
.Lhcmfp1_p2_next:
  s_add_u32 s68, s68, s21
  s_branch .Lhcmfp1_p2_lp

  ; ================= SELF-ZEROING EXIT BARRIER =================
.Lhcmfp1_exit_sync:
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lhcmfp1_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lhcmfp1_exit
  v_mov_b32_e32 v1, 1032
  v_mov_b32_e32 v2, 1
  global_atomic_add_u32 v3, v1, v2, s[88:89] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s32, v3
  s_waitcnt_depctr depctr_va_sdst(0)
  s_sub_u32 s33, s21, 1
  s_cmp_eq_u32 s32, s33
  s_cbranch_scc0 .Lhcmfp1_exit
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v4, 1028
  global_store_b32 v4, v2, s[88:89] glc dlc
  global_store_b32 v1, v2, s[88:89] glc dlc
  s_waitcnt_vscnt null, 0
.Lhcmfp1_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 32. mul_mat_id_wsum_pq4_1_k512_r8_lds: ka_mul_mat_id_wsum_k512_t (wg=128, gx=div_ceil(N,32), gy=1, gz=1, lds=576 B)
//     Fuses M=1 MoE down_exps (K=512, PQ4_1) + weighted sum over n_used experts into 1 launch!
inline void append_mul_mat_id_wsum_pq4_1_k512_r8_lds(std::string & s, bool is_gfx12 = false) {
    const std::string nt(pq4_1_nt_hint(is_gfx12));
    s += R"ASM(
.kernel mul_mat_id_wsum_pq4_1_k512_r8_lds
  .workgroup_id x
  .vgprs 88
  .sgprs 80
  .lds 576
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[56:59], s[0:1], 0x00      ; src0_va[56:57], src1_va[58:59]
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va[12:13], w_va[14:15]
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va[30:31]
  s_load_b128 s[16:19], s[0:1], 0x28      ; N(16), n_expert(17), n_used(18), nb01(19)
  s_load_b128 s[20:23], s[0:1], 0x38      ; nb02(20), nb11(21), ids_nb0(22), w_nb0(23)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s48, v1             ; wave_id (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  5                ; wg_x * 32
  s_lshl_b32   s32, s48, 3                ; wave_id * 8
  s_add_u32    s28, s28, s32              ; r0 = wg_x*32 + wave*8
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33              ; dst_va + r0*4

  s_mul_i32    s32, s28, s19
  s_mul_hi_u32 s33, s28, s19
  s_add_u32    s56, s56, s32
  s_addc_u32   s57, s57, s33              ; base src0_va + r0*nb01

  s_lshl_b32   s49, s48, 9                ; wave_id * 512 bytes (x_f32 wave offset)
  s_mul_i32    s41, s48, 144
  v_add_nc_u32_e32 v68, s41, v0           ; LDS base + lane
  v_lshlrev_b32_e32 v71, 2, v0            ; lane * 4 (for x_f32 loads)

  v_lshrrev_b32_e32 v14, 2, v0            ; 0..7
  v_and_b32_e32     v13, 3, v0            ; sub (0..3)
  v_and_b32_e32     v11, 3, v14           ; sub_blk (0..3)
  v_lshrrev_b32_e32 v12, 2, v14           ; row_half (0..1)
  v_mul_lo_u32      v69, v11, 66
  v_mul_lo_u32      v12, v12, s19
  v_add_nc_u32_e32  v69, v69, v12         ; dr_off
  v_lshlrev_b32_e32 v70, 4, v13
  v_add_nc_u32_e32  v70, 2, v70
  v_add_nc_u32_e32  v70, v69, v70         ; qs_off

  v_mov_b32_e32 v72, 0
  v_mov_b32_e32 v73, 0
  v_mov_b32_e32 v74, 0
  v_mov_b32_e32 v75, 0
  v_mov_b32_e32 v76, 0
  v_mov_b32_e32 v77, 0
  v_mov_b32_e32 v78, 0
  v_mov_b32_e32 v79, 0

  s_mov_b32 s46, 0                        ; slot = 0
.Lmmidwsk5p1_loop:
  s_cmp_lt_u32 s46, s18
  s_cbranch_scc0 .Lmmidwsk5p1_store

  ; Load ids[slot] -> s29 and w[slot] -> s47
  s_mul_i32    s32, s46, s22
  s_load_b32   s29, s[12:13], s32
  s_mul_i32    s33, s46, s23
  s_load_b32   s47, s[14:15], s33

  ; Issue x_f32[slot, wave*128 .. +127] loads into v[40:43]
  s_mul_i32    s32, s46, s21
  s_mul_hi_u32 s33, s46, s21
  s_add_u32    s34, s58, s32
  s_addc_u32   s35, s59, s33
  s_add_u32    s34, s34, s49
  s_addc_u32   s35, s35, 0
  global_load_b32 v40, v71, s[34:35]
  global_load_b32 v41, v71, s[34:35] offset:128
  global_load_b32 v42, v71, s[34:35] offset:256
  global_load_b32 v43, v71, s[34:35] offset:384
  s_waitcnt lgkmcnt(0)

  ; Clamp invalid expert to e=0, ew=0.0f so all 4 waves stay convergent across s_barrier
  s_cmp_lt_u32 s29, s17
  s_cbranch_scc1 .Lmmidwsk5p1_eok
  s_mov_b32    s29, 0
  s_mov_b32    s47, 0
.Lmmidwsk5p1_eok:
  s_mul_i32    s32, s29, s20
  s_mul_hi_u32 s33, s29, s20
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33              ; pair 0
  s_lshl_b32   s32, s19, 1
  s_add_u32    s10, s8,  s32              ; pair 1
  s_addc_u32   s11, s9,  0
  s_add_u32    s70, s10, s32              ; pair 2
  s_addc_u32   s71, s11, 0
  s_add_u32    s72, s70, s32              ; pair 3
  s_addc_u32   s73, s71, 0

  s_waitcnt vmcnt(0)                      ; x_f32 ready from L2!
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lmmidwsk5p1_skw1
)ASM";
    s += "  global_load_b128 v[32:35], v70, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v69, s[8:9]" + nt + "\n"
         "  global_load_b128 v[48:51], v70, s[10:11]" + nt + "\n"
         "  global_load_u16  v52,      v69, s[10:11]" + nt + "\n"
         "  global_load_b128 v[56:59], v70, s[70:71]" + nt + "\n"
         "  global_load_u16  v60,      v69, s[70:71]" + nt + "\n";
    s += R"ASM(.Lmmidwsk5p1_skw1:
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
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lmmidwsk5p1_skw2
)ASM";
    s += "  global_load_b128 v[40:43], v70, s[72:73]" + nt + "\n"
         "  global_load_u16  v44,      v69, s[72:73]" + nt + "\n";
    s += R"ASM(.Lmmidwsk5p1_skw2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lmmidwsk5p1_next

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

    static const char * kSwWs1[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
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
            kSwWs1[st], kSwWs1[st], kSwWs1[st], kSwWs1[st]);
        s += sb;
    }
    s += R"ASM(  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  ds_swizzle_b32 v34, v3 offset:0x401f
  ds_swizzle_b32 v35, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v72, s47, v1
  v_fmac_f32_e32 v73, s47, v32
  v_fmac_f32_e32 v74, s47, v2
  v_fmac_f32_e32 v75, s47, v33
  v_fmac_f32_e32 v76, s47, v3
  v_fmac_f32_e32 v77, s47, v34
  v_fmac_f32_e32 v78, s47, v4
  v_fmac_f32_e32 v79, s47, v35

.Lmmidwsk5p1_next:
  s_barrier
  s_add_u32 s46, s46, 1
  s_branch  .Lmmidwsk5p1_loop

.Lmmidwsk5p1_store:
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lmmidwsk5p1_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidwsk5p1_exit
  v_mov_b32_e32 v14, 0
  global_store_b128 v14, v[72:75], s[30:31]
  global_store_b128 v14, v[76:79], s[30:31] offset:16
.Lmmidwsk5p1_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 32b. mul_mat_id_wsum_pq4_1_k512_r4_lds: ka_mul_mat_id_wsum_k512_t (wg=128, gx=div_ceil(N,16), gy=1, lds=1152 B)
//      4 rows/wave (16 rows/WG -> gx=128 WGs for N=2048 = 3.2 WGs/CU!), 64 VGPRs, double-buffered LDS (1 barrier/expert!), DPP reduce!
inline void append_mul_mat_id_wsum_pq4_1_k512_r4_lds(std::string & s, bool is_gfx12 = false) {
    static const bool no_moe_slc = (std::getenv("GGML_KILN_NO_MOE_W_SLC") != nullptr);
    const std::string nt(!no_moe_slc ? pq4_1_nt_hint(is_gfx12) : "");
    s += R"ASM(
.kernel mul_mat_id_wsum_pq4_1_k512_r4_lds
  .workgroup_id x
  .vgprs 72
  .sgprs 72
  .lds 1152
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[56:59], s[0:1], 0x00      ; src0_va[56:57], src1_va[58:59]
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va[12:13], w_va[14:15]
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va[30:31]
  s_load_b128 s[16:19], s[0:1], 0x28      ; N(16), n_expert(17), n_used(18), nb01(19)
  s_load_b128 s[20:23], s[0:1], 0x38      ; nb02(20), nb11(21), ids_nb0(22), w_nb0(23)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s48, v1             ; wave_id (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s32, s48, 2                ; wave_id * 4
  s_add_u32    s28, s28, s32              ; r0 = wg_x*16 + wave*4
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33              ; dst_va + r0*4

  s_mul_i32    s32, s28, s19
  s_mul_hi_u32 s33, s28, s19
  s_add_u32    s56, s56, s32
  s_addc_u32   s57, s57, s33              ; base src0_va + r0*nb01

  s_lshl_b32   s49, s48, 9                ; wave_id * 512 bytes (x_f32 wave offset)
  s_mul_i32    s41, s48, 144
  v_add_nc_u32_e32 v55, s41, v0           ; LDS base + lane
  v_lshlrev_b32_e32 v52, 2, v0            ; lane * 4 (for x_f32 loads)

  v_lshrrev_b32_e32 v14, 2, v0            ; 0..7
  v_and_b32_e32     v13, 3, v0            ; sub (0..3)
  v_and_b32_e32     v11, 3, v14           ; sub_blk (0..3)
  v_lshrrev_b32_e32 v12, 2, v14           ; row_half (0..1)
  v_mul_lo_u32      v53, v11, 66
  v_mul_lo_u32      v12, v12, s19
  v_add_nc_u32_e32  v53, v53, v12         ; dr_off
  v_lshlrev_b32_e32 v54, 4, v13
  v_add_nc_u32_e32  v54, 2, v54
  v_add_nc_u32_e32  v54, v53, v54         ; qs_off

  v_mov_b32_e32 v56, 0
  v_mov_b32_e32 v57, 0
  v_mov_b32_e32 v58, 0
  v_mov_b32_e32 v59, 0

  s_mov_b32 s46, 0                        ; slot = 0
.Lmmidwsk5r4_loop:
  s_cmp_lt_u32 s46, s18
  s_cbranch_scc0 .Lmmidwsk5r4_store

  s_mul_i32    s32, s46, s22
  s_load_b32   s29, s[12:13], s32         ; e = ids[slot]
  s_mul_i32    s33, s46, s23
  s_load_b32   s47, s[14:15], s33         ; ew = w[slot]

  s_mul_i32    s32, s46, s21
  s_mul_hi_u32 s33, s46, s21
  s_add_u32    s34, s58, s32
  s_addc_u32   s35, s59, s33
  s_add_u32    s34, s34, s49
  s_addc_u32   s35, s35, 0
  global_load_b32 v48, v52, s[34:35]
  global_load_b32 v49, v52, s[34:35] offset:128
  global_load_b32 v50, v52, s[34:35] offset:256
  global_load_b32 v51, v52, s[34:35] offset:384
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s29, s17
  s_cbranch_scc1 .Lmmidwsk5r4_eok
  s_mov_b32    s29, 0
  s_mov_b32    s47, 0
.Lmmidwsk5r4_eok:
  s_mul_i32    s32, s29, s20
  s_mul_hi_u32 s33, s29, s20
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33              ; pair 0 (r0, r0+1)
  s_lshl_b32   s32, s19, 1
  s_add_u32    s10, s8,  s32              ; pair 1 (r0+2, r0+3)
  s_addc_u32   s11, s9,  0

  s_waitcnt vmcnt(0)                      ; x_f32 ready from L2!
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lmmidwsk5r4_skw
)ASM";
    s += "  global_load_b128 v[32:35], v54, s[8:9]" + nt + "\n"
         "  global_load_u16  v36,      v53, s[8:9]" + nt + "\n"
         "  global_load_b128 v[40:43], v54, s[10:11]" + nt + "\n"
         "  global_load_u16  v44,      v53, s[10:11]" + nt + "\n";
    s += R"ASM(.Lmmidwsk5r4_skw:
  ; Double-buffered LDS half: (slot & 1) * 576 -> eliminates 2nd s_barrier per expert!
  s_and_b32    s50, s46, 1
  s_mul_i32    s50, s50, 576
  v_add_nc_u32_e32 v60, s50, v55
)ASM";
    emit_fwht128_wave32(s, 48, 49, 50, 51, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
)ASM";
    emit_q8_pq128_store_lds(s, 48, 49, 50, 51, 60, 1, 42);
    s += R"ASM(  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lmmidwsk5r4_next

  v_mul_lo_u32      v8, v11, 144
  v_add_nc_u32_e32  v8, s50, v8
  v_lshlrev_b32_e32 v9, 4, v13
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v9 offset:64
  ds_load_b64  v[24:25], v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += R"ASM(  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v56, s47, v1
  v_fmac_f32_e32 v57, s47, v32
  v_fmac_f32_e32 v58, s47, v2
  v_fmac_f32_e32 v59, s47, v33

.Lmmidwsk5r4_next:
  s_add_u32 s46, s46, 1
  s_branch  .Lmmidwsk5r4_loop

.Lmmidwsk5r4_store:
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lmmidwsk5r4_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidwsk5r4_exit
  v_mov_b32_e32 v14, 0
  global_store_b128 v14, v[56:59], s[30:31]
.Lmmidwsk5r4_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 33. dsv4_moe_wsum_2048_t1_f32: ka_dsv4_moe_wsum_t (wg=256, gx=1, gy=1, lds=0)
//     Single-WG M=1 ne0==2048 weighted sum: loads ALL x and w into VGPRs/SGPRs + s_barrier BEFORE writing dst,
//     so 100% alias-safe with x or w at ANY arbitrary gallocr offset!
inline void append_dsv4_moe_wsum_2048_t1_f32(std::string & s) {
    s += R"ASM(
.kernel dsv4_moe_wsum_2048_t1_f32
  .workgroup_id x
  .vgprs 24
  .sgprs 32
  .lds 0
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], w_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va[8:9], ne(10), n_used(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; x_nb1(12), x_nb2(13), w_nb1(14), dst_nb1(15)
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v16, 4, v0            ; tid * 16 (0..4080)
  v_add_nc_u32_e32  v17, 4096, v16        ; tid * 16 + 4096
  v_mov_b32_e32 v0, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0

  s_mov_b32 s16, 0
.Lws2kt1_lp:
  s_cmp_lt_u32 s16, s11
  s_cbranch_scc0 .Lws2kt1_st
  s_lshl_b32   s17, s16, 2
  s_load_b32   s18, s[6:7], s17
  global_load_b128 v[8:11],  v16, s[4:5]
  global_load_b128 v[12:15], v17, s[4:5]
  s_add_u32    s4,  s4,  s12
  s_addc_u32   s5,  s5,  0
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32 v0, s18, v8
  v_fmac_f32_e32 v1, s18, v9
  v_fmac_f32_e32 v2, s18, v10
  v_fmac_f32_e32 v3, s18, v11
  v_fmac_f32_e32 v4, s18, v12
  v_fmac_f32_e32 v5, s18, v13
  v_fmac_f32_e32 v6, s18, v14
  v_fmac_f32_e32 v7, s18, v15
  s_add_u32    s16, s16, 1
  s_branch     .Lws2kt1_lp

.Lws2kt1_st:
  s_barrier
  global_store_b128 v16, v[0:3], s[8:9]
  global_store_b128 v17, v[4:7], s[8:9]
  s_endpgm
.end_kernel
)ASM";
}

// 34. mul_mat_w32_bf16_r2_w1: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=M, gz=ne2, lds=0)
//     1-wave/WG double-buffered b128 BF16 matvec (zero LDS, zero s_barrier) for N >= 32, K % 8 == 0!
inline void append_mul_mat_w32_bf16_r2_w1(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_bf16_r2_w1
  .workgroup_id x y z
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(BF16), src1(F32)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmw32bf_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmw32bf_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmw32bf_zd
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmw32bf_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmw32bf_zd
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmw32bf_zdiv
.Lmmw32bf_zd:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmw32bf_noz:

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
  s_add_u32    s10, s8,  s32              ; w1
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32              ; w0
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; w_off = lane * 16 (8 bf16)
  v_lshlrev_b32_e32 v6, 5, v0             ; x_off = lane * 32 (8 f32)

  ; 32 lanes * 8 elems = 256 elems/step; double-buffered = 512 elems/iter!
  s_and_b32    s18, s16, 0xfffffe00       ; K & ~511
  s_mov_b32    s19, 0
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lmmw32bf_tail

  global_load_b128 v[8:11],  v6, s[34:35]
  global_load_b128 v[12:15], v6, s[34:35] offset:16
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
.Lmmw32bf_lp:
  s_add_u32  s34, s34, 1024
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  512
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 512
  s_addc_u32 s11, s11, 0
  global_load_b128 v[24:27], v6, s[34:35]
  global_load_b128 v[28:31], v6, s[34:35] offset:16
  global_load_b128 v[32:35], v5, s[8:9]
  global_load_b128 v[36:39], v5, s[10:11]
  s_waitcnt vmcnt(4)
  v_lshlrev_b32_e32 v40, 16, v16
  v_and_b32_e32     v41, 0xffff0000, v16
  v_lshlrev_b32_e32 v42, 16, v17
  v_and_b32_e32     v43, 0xffff0000, v17
  v_fmac_f32_e32 v1, v40, v8
  v_fmac_f32_e32 v2, v41, v9
  v_fmac_f32_e32 v1, v42, v10
  v_fmac_f32_e32 v2, v43, v11
  v_lshlrev_b32_e32 v40, 16, v18
  v_and_b32_e32     v41, 0xffff0000, v18
  v_lshlrev_b32_e32 v42, 16, v19
  v_and_b32_e32     v43, 0xffff0000, v19
  v_fmac_f32_e32 v1, v40, v12
  v_fmac_f32_e32 v2, v41, v13
  v_fmac_f32_e32 v1, v42, v14
  v_fmac_f32_e32 v2, v43, v15
  v_lshlrev_b32_e32 v40, 16, v20
  v_and_b32_e32     v41, 0xffff0000, v20
  v_lshlrev_b32_e32 v42, 16, v21
  v_and_b32_e32     v43, 0xffff0000, v21
  v_fmac_f32_e32 v3, v40, v8
  v_fmac_f32_e32 v4, v41, v9
  v_fmac_f32_e32 v3, v42, v10
  v_fmac_f32_e32 v4, v43, v11
  v_lshlrev_b32_e32 v40, 16, v22
  v_and_b32_e32     v41, 0xffff0000, v22
  v_lshlrev_b32_e32 v42, 16, v23
  v_and_b32_e32     v43, 0xffff0000, v23
  v_fmac_f32_e32 v3, v40, v12
  v_fmac_f32_e32 v4, v41, v13
  v_fmac_f32_e32 v3, v42, v14
  v_fmac_f32_e32 v4, v43, v15

  s_add_u32  s19, s19, 512
  s_add_u32  s34, s34, 1024
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  512
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 512
  s_addc_u32 s11, s11, 0
  s_cmp_lt_u32 s19, s18
  s_cbranch_scc0 .Lmmw32bf_epi_b
  global_load_b128 v[8:11],  v6, s[34:35]
  global_load_b128 v[12:15], v6, s[34:35] offset:16
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
  s_waitcnt vmcnt(4)
  v_lshlrev_b32_e32 v40, 16, v32
  v_and_b32_e32     v41, 0xffff0000, v32
  v_lshlrev_b32_e32 v42, 16, v33
  v_and_b32_e32     v43, 0xffff0000, v33
  v_fmac_f32_e32 v1, v40, v24
  v_fmac_f32_e32 v2, v41, v25
  v_fmac_f32_e32 v1, v42, v26
  v_fmac_f32_e32 v2, v43, v27
  v_lshlrev_b32_e32 v40, 16, v34
  v_and_b32_e32     v41, 0xffff0000, v34
  v_lshlrev_b32_e32 v42, 16, v35
  v_and_b32_e32     v43, 0xffff0000, v35
  v_fmac_f32_e32 v1, v40, v28
  v_fmac_f32_e32 v2, v41, v29
  v_fmac_f32_e32 v1, v42, v30
  v_fmac_f32_e32 v2, v43, v31
  v_lshlrev_b32_e32 v40, 16, v36
  v_and_b32_e32     v41, 0xffff0000, v36
  v_lshlrev_b32_e32 v42, 16, v37
  v_and_b32_e32     v43, 0xffff0000, v37
  v_fmac_f32_e32 v3, v40, v24
  v_fmac_f32_e32 v4, v41, v25
  v_fmac_f32_e32 v3, v42, v26
  v_fmac_f32_e32 v4, v43, v27
  v_lshlrev_b32_e32 v40, 16, v38
  v_and_b32_e32     v41, 0xffff0000, v38
  v_lshlrev_b32_e32 v42, 16, v39
  v_and_b32_e32     v43, 0xffff0000, v39
  v_fmac_f32_e32 v3, v40, v28
  v_fmac_f32_e32 v4, v41, v29
  v_fmac_f32_e32 v3, v42, v30
  v_fmac_f32_e32 v4, v43, v31
  s_branch .Lmmw32bf_lp

.Lmmw32bf_epi_b:
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v40, 16, v32
  v_and_b32_e32     v41, 0xffff0000, v32
  v_lshlrev_b32_e32 v42, 16, v33
  v_and_b32_e32     v43, 0xffff0000, v33
  v_fmac_f32_e32 v1, v40, v24
  v_fmac_f32_e32 v2, v41, v25
  v_fmac_f32_e32 v1, v42, v26
  v_fmac_f32_e32 v2, v43, v27
  v_lshlrev_b32_e32 v40, 16, v34
  v_and_b32_e32     v41, 0xffff0000, v34
  v_lshlrev_b32_e32 v42, 16, v35
  v_and_b32_e32     v43, 0xffff0000, v35
  v_fmac_f32_e32 v1, v40, v28
  v_fmac_f32_e32 v2, v41, v29
  v_fmac_f32_e32 v1, v42, v30
  v_fmac_f32_e32 v2, v43, v31
  v_lshlrev_b32_e32 v40, 16, v36
  v_and_b32_e32     v41, 0xffff0000, v36
  v_lshlrev_b32_e32 v42, 16, v37
  v_and_b32_e32     v43, 0xffff0000, v37
  v_fmac_f32_e32 v3, v40, v24
  v_fmac_f32_e32 v4, v41, v25
  v_fmac_f32_e32 v3, v42, v26
  v_fmac_f32_e32 v4, v43, v27
  v_lshlrev_b32_e32 v40, 16, v38
  v_and_b32_e32     v41, 0xffff0000, v38
  v_lshlrev_b32_e32 v42, 16, v39
  v_and_b32_e32     v43, 0xffff0000, v39
  v_fmac_f32_e32 v3, v40, v28
  v_fmac_f32_e32 v4, v41, v29
  v_fmac_f32_e32 v3, v42, v30
  v_fmac_f32_e32 v4, v43, v31

.Lmmw32bf_tail:
  s_sub_u32    s24, s16, s19
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lmmw32bf_red
  v_lshlrev_b32_e32 v7, 3, v0             ; lane * 8
.Lmmw32bf_tlp:
  s_cmp_lt_u32 s19, s16
  s_cbranch_scc0 .Lmmw32bf_red
  v_add_nc_u32_e32 v44, s19, v7
  v_cmp_gt_u32_e32 vcc_lo, s16, v44
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lmmw32bf_tnx
  global_load_b128 v[8:11],  v6, s[34:35]
  global_load_b128 v[12:15], v6, s[34:35] offset:16
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v40, 16, v16
  v_and_b32_e32     v41, 0xffff0000, v16
  v_lshlrev_b32_e32 v42, 16, v17
  v_and_b32_e32     v43, 0xffff0000, v17
  v_fmac_f32_e32 v1, v40, v8
  v_fmac_f32_e32 v2, v41, v9
  v_fmac_f32_e32 v1, v42, v10
  v_fmac_f32_e32 v2, v43, v11
  v_lshlrev_b32_e32 v40, 16, v18
  v_and_b32_e32     v41, 0xffff0000, v18
  v_lshlrev_b32_e32 v42, 16, v19
  v_and_b32_e32     v43, 0xffff0000, v19
  v_fmac_f32_e32 v1, v40, v12
  v_fmac_f32_e32 v2, v41, v13
  v_fmac_f32_e32 v1, v42, v14
  v_fmac_f32_e32 v2, v43, v15
  v_lshlrev_b32_e32 v40, 16, v20
  v_and_b32_e32     v41, 0xffff0000, v20
  v_lshlrev_b32_e32 v42, 16, v21
  v_and_b32_e32     v43, 0xffff0000, v21
  v_fmac_f32_e32 v3, v40, v8
  v_fmac_f32_e32 v4, v41, v9
  v_fmac_f32_e32 v3, v42, v10
  v_fmac_f32_e32 v4, v43, v11
  v_lshlrev_b32_e32 v40, 16, v22
  v_and_b32_e32     v41, 0xffff0000, v22
  v_lshlrev_b32_e32 v42, 16, v23
  v_and_b32_e32     v43, 0xffff0000, v23
  v_fmac_f32_e32 v3, v40, v12
  v_fmac_f32_e32 v4, v41, v13
  v_fmac_f32_e32 v3, v42, v14
  v_fmac_f32_e32 v4, v43, v15
.Lmmw32bf_tnx:
  s_mov_b32 exec_lo, s26
  s_add_u32  s19, s19, 256
  s_add_u32  s34, s34, 1024
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  512
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 512
  s_addc_u32 s11, s11, 0
  s_branch .Lmmw32bf_tlp

.Lmmw32bf_red:
  v_add_f32_e32 v1, v1, v2
  v_add_f32_e32 v2, v3, v4
  ds_swizzle_b32 v8, v1 offset:0x401f
  ds_swizzle_b32 v9, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9
  ds_swizzle_b32 v8, v1 offset:0x201f
  ds_swizzle_b32 v9, v2 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9
  ds_swizzle_b32 v8, v1 offset:0x101f
  ds_swizzle_b32 v9, v2 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9
  ds_swizzle_b32 v8, v1 offset:0x081f
  ds_swizzle_b32 v9, v2 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9
  ds_swizzle_b32 v8, v1 offset:0x041f
  ds_swizzle_b32 v9, v2 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmw32bf_exit
  v_mov_b32_e32 v10, 0
  s_add_u32 s25, s28, 1
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 .Lmmw32bf_st1
  global_store_b64 v10, v[1:2], s[30:31]
  s_branch .Lmmw32bf_exit
.Lmmw32bf_st1:
  global_store_b32 v10, v1, s[30:31]
.Lmmw32bf_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 34b. hc_down_inject_silu_bf16_sk4: ka_hc_down_inject_pq4_t (wg=128, gx=N_dn+N_inj, gy=nt, lds=16)
//      Fuses BF16 hc_down (+scale+silu+alt_dst mirror) and BF16 hc_inject on shared F32 x into 1 launch!
//      4-wave Split-K (1 row/WG, 1024 elems/step double-buffered): 8x occupancy vs r2_w1 + saves 160 launches/tok!
inline void append_hc_down_inject_silu_bf16_sk4(std::string & s, bool is_gfx12 = false) {
    static const bool no_q8_nt = (std::getenv("GGML_KILN_GFX12_NO_Q8_NT") != nullptr);
    const std::string nt((is_gfx12 && !no_q8_nt) ? " th:TH_LOAD_NT" : "");
    s += R"ASM(
.kernel hc_down_inject_silu_bf16_sk4
  .workgroup_id x y
  .vgprs 48
  .sgprs 64
  .lds 16
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_dn_va, x_va (F32)
  s_load_b64  s[14:15], s[0:1], 0x10      ; lo_dst_va
  s_load_b64  s[16:17], s[0:1], 0x18      ; K (elems, %8==0), N_dn
  s_load_b128 s[20:23], s[0:1], 0x20      ; w_dn_nb1, x_nb1, lo_nb1, scale_bits
  s_load_b64  s[42:43], s[0:1], 0x30      ; alt_dst_va[42:43]
  s_load_b64  s[44:45], s[0:1], 0x38      ; w_inj_va[44:45]
  s_load_b64  s[46:47], s[0:1], 0x40      ; inj_dst_va
  s_load_b128 s[48:51], s[0:1], 0x48      ; N_inj(48), w_inj_nb1(49), inj_nb1(50), dn_wgs(51 = N_dn)
  v_lshrrev_b32_e32 v2, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v2             ; wave_id (SGPR)
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s2, s51
  s_cbranch_scc1 .Lhcdibf_dn
  s_sub_u32    s28, s2, s51
  s_mov_b32    s8,  s44
  s_mov_b32    s9,  s45
  s_mov_b32    s14, s46
  s_mov_b32    s15, s47
  s_mov_b32    s17, s48
  s_mov_b32    s20, s49
  s_mov_b32    s22, s50
  s_mov_b32    s23, 0
  s_mov_b32    s42, 0
  s_mov_b32    s43, 0
  s_branch     .Lhcdibf_go
.Lhcdibf_dn:
  s_mov_b32    s28, s2
.Lhcdibf_go:
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lhcdibf_exit

  ; x_ptr = x_va + gy*x_nb1 + wave_id*1024
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s32, s29, 10
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, 0

  ; dst_ptr = dst_va + gy*dst_nb1 + row*4
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; w_ptr = w_va + row*w_nb1 + wave_id*512
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_lshl_b32   s32, s29, 9
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v3, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; w_off = lane * 16 (8 bf16)
  v_lshlrev_b32_e32 v6, 5, v0             ; x_off = lane * 32 (8 f32)

  ; 4 waves * 32 lanes * 8 elems = 1024 elems/step; double-buffered = 2048 elems/iter!
  s_and_b32    s18, s16, 0xfffff800       ; K & ~2047
  s_mov_b32    s19, 0
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lhcdibf_tail

  global_load_b128 v[8:11],  v6, s[34:35]
  global_load_b128 v[12:15], v6, s[34:35] offset:16
)ASM";
    s += "  global_load_b128 v[16:19], v5, s[8:9]" + nt + "\n";
    s += R"ASM(.Lhcdibf_lp:
  s_add_u32  s34, s34, 4096
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  2048
  s_addc_u32 s9,  s9,  0
  global_load_b128 v[20:23], v6, s[34:35]
  global_load_b128 v[24:27], v6, s[34:35] offset:16
)ASM";
    s += "  global_load_b128 v[28:31], v5, s[8:9]" + nt + "\n";
    s += R"ASM(  s_waitcnt vmcnt(3)
  v_lshlrev_b32_e32 v32, 16, v16
  v_and_b32_e32     v33, 0xffff0000, v16
  v_lshlrev_b32_e32 v34, 16, v17
  v_and_b32_e32     v35, 0xffff0000, v17
  v_fmac_f32_e32 v1, v32, v8
  v_fmac_f32_e32 v3, v33, v9
  v_fmac_f32_e32 v1, v34, v10
  v_fmac_f32_e32 v3, v35, v11
  v_lshlrev_b32_e32 v32, 16, v18
  v_and_b32_e32     v33, 0xffff0000, v18
  v_lshlrev_b32_e32 v34, 16, v19
  v_and_b32_e32     v35, 0xffff0000, v19
  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v3, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v3, v35, v15

  s_add_u32  s19, s19, 2048
  s_add_u32  s34, s34, 4096
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  2048
  s_addc_u32 s9,  s9,  0
  s_cmp_lt_u32 s19, s18
  s_cbranch_scc0 .Lhcdibf_epi_b
  global_load_b128 v[8:11],  v6, s[34:35]
  global_load_b128 v[12:15], v6, s[34:35] offset:16
)ASM";
    s += "  global_load_b128 v[16:19], v5, s[8:9]" + nt + "\n";
    s += R"ASM(  s_waitcnt vmcnt(3)
  v_lshlrev_b32_e32 v32, 16, v28
  v_and_b32_e32     v33, 0xffff0000, v28
  v_lshlrev_b32_e32 v34, 16, v29
  v_and_b32_e32     v35, 0xffff0000, v29
  v_fmac_f32_e32 v1, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v1, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  v_lshlrev_b32_e32 v32, 16, v30
  v_and_b32_e32     v33, 0xffff0000, v30
  v_lshlrev_b32_e32 v34, 16, v31
  v_and_b32_e32     v35, 0xffff0000, v31
  v_fmac_f32_e32 v1, v32, v24
  v_fmac_f32_e32 v3, v33, v25
  v_fmac_f32_e32 v1, v34, v26
  v_fmac_f32_e32 v3, v35, v27
  s_branch .Lhcdibf_lp

.Lhcdibf_epi_b:
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v32, 16, v28
  v_and_b32_e32     v33, 0xffff0000, v28
  v_lshlrev_b32_e32 v34, 16, v29
  v_and_b32_e32     v35, 0xffff0000, v29
  v_fmac_f32_e32 v1, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v1, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  v_lshlrev_b32_e32 v32, 16, v30
  v_and_b32_e32     v33, 0xffff0000, v30
  v_lshlrev_b32_e32 v34, 16, v31
  v_and_b32_e32     v35, 0xffff0000, v31
  v_fmac_f32_e32 v1, v32, v24
  v_fmac_f32_e32 v3, v33, v25
  v_fmac_f32_e32 v1, v34, v26
  v_fmac_f32_e32 v3, v35, v27

.Lhcdibf_tail:
  s_cmp_lt_u32 s19, s16
  s_cbranch_scc0 .Lhcdibf_red
  v_lshlrev_b32_e32 v7, 3, v0             ; lane * 8
  s_lshl_b32        s32, s29, 8           ; wave_id * 256
  v_add_nc_u32_e32  v7, s32, v7           ; thread elem offset within 1024-elem step
.Lhcdibf_tlp:
  s_cmp_lt_u32 s19, s16
  s_cbranch_scc0 .Lhcdibf_red
  v_add_nc_u32_e32 v36, s19, v7
  v_cmp_gt_u32_e32 vcc_lo, s16, v36
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lhcdibf_tnx
  global_load_b128 v[8:11],  v6, s[34:35]
  global_load_b128 v[12:15], v6, s[34:35] offset:16
  global_load_b128 v[16:19], v5, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v32, 16, v16
  v_and_b32_e32     v33, 0xffff0000, v16
  v_lshlrev_b32_e32 v34, 16, v17
  v_and_b32_e32     v35, 0xffff0000, v17
  v_fmac_f32_e32 v1, v32, v8
  v_fmac_f32_e32 v3, v33, v9
  v_fmac_f32_e32 v1, v34, v10
  v_fmac_f32_e32 v3, v35, v11
  v_lshlrev_b32_e32 v32, 16, v18
  v_and_b32_e32     v33, 0xffff0000, v18
  v_lshlrev_b32_e32 v34, 16, v19
  v_and_b32_e32     v35, 0xffff0000, v19
  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v3, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v3, v35, v15
.Lhcdibf_tnx:
  s_mov_b32 exec_lo, s26
  s_add_u32  s19, s19, 1024
  s_add_u32  s34, s34, 4096
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  2048
  s_addc_u32 s9,  s9,  0
  s_branch .Lhcdibf_tlp

.Lhcdibf_red:
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v8, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8

  v_lshlrev_b32_e32 v4, 2, v2
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  ds_store_b32 v4, v1
  s_mov_b32 exec_lo, s40
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lhcdibf_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lhcdibf_exit
  v_mov_b32_e32 v10, 0
  ds_load_b128 v[16:19], v10
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v16, v16, v18
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lhcdibf_st
  v_mul_f32_e32 v16, s23, v16
  v_mul_f32_e32 v17, 0xbfb8aa3b, v16
  v_exp_f32_e32 v17, v17
  v_add_f32_e32 v17, 0x3f800000, v17
  v_rcp_f32_e32 v17, v17
  v_mul_f32_e32 v16, v16, v17
.Lhcdibf_st:
  global_store_b32 v10, v16, s[30:31]
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lhcdibf_exit
  s_or_b32      s32, s42, s43
  s_cmp_eq_u32  s32, 0
  s_cbranch_scc1 .Lhcdibf_exit
  s_lshl_b32    s32, s17, 2
  s_mul_i32     s33, s3, s32
  s_lshl_b32    s32, s28, 2
  s_add_u32     s32, s32, s33
  s_add_u32     s42, s42, s32
  s_addc_u32    s43, s43, 0
  global_store_b32 v10, v16, s[42:43]
.Lhcdibf_exit:
  s_endpgm
.end_kernel
)ASM";
}

// Fast 1-thread-per-row sum/mean kernel for small ne0 (<= 32) on contiguous tensors (e.g. Zaya CCA k_res mean!)
// Reuses ka_sum_rows_t (40 B): src_va(0x00), dst_va(0x08), ne0(0x10), nb01=total_rows(0x14), nb1=scale_bits(0x18), pad(0x1c)
// wg=256, gx=div_ceil(total_rows, 256), gy=1, lds=0, 0 barriers!
inline void append_sum_rows_small_f32(std::string & s) {
    s += R"ASM(
.kernel sum_rows_small_f32
  .workgroup_id x
  .vgprs 16
  .sgprs 24
  .lds 0
  .kernarg_size 40
  .max_workgroup_size 256
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x0        ; src_va[4:5], dst_va[6:7]
  s_load_b128 s[8:11], s[0:1], 0x10       ; ne0(8), total_rows(9), scale_bits(10), pad(11)
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 8, v0            ; row = wg_x * 256 + tid
  v_cmp_gt_u32_e32 vcc_lo, s9, v1
  s_and_saveexec_b32 s12, vcc_lo
  s_cbranch_execz .Lsrsm_exit

  ; src_ptr = src_va + row * ne0 * 4
  s_lshl_b32 s13, s8, 2                   ; row_bytes = ne0 * 4
  v_mul_lo_u32 v2, v1, s13
  v_mul_hi_u32 v3, v1, s13
  v_add_co_u32 v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo

  ; Fast path for ne0 == 8 (Zaya CCA k_res mean: 2x b128 loads!)
  s_cmp_eq_u32 s8, 8
  s_cbranch_scc0 .Lsrsm_gen
  global_load_b128 v[4:7],  v[2:3], off offset:0
  global_load_b128 v[8:11], v[2:3], off offset:16
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v4, v4, v8
  s_branch .Lsrsm_store

.Lsrsm_gen:
  v_mov_b32_e32 v4, 0
  s_mov_b32 s14, 0
.Lsrsm_lp:
  s_cmp_lt_u32 s14, s8
  s_cbranch_scc0 .Lsrsm_store
  global_load_b32 v5, v[2:3], off
  v_add_co_u32 v2, vcc_lo, 4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v5
  s_add_u32 s14, s14, 1
  s_branch .Lsrsm_lp

.Lsrsm_store:
  v_mul_f32_e32 v4, s10, v4
  v_lshlrev_b32_e32 v6, 2, v1
  v_lshrrev_b32_e32 v7, 30, v1
  v_add_co_u32 v6, vcc_lo, s6, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s7, v7, vcc_lo
  global_store_b32 v[6:7], v4, off

.Lsrsm_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =========================================================================
// Wave 1D-4d: gdn_prefill_fused_d128{_q8_pq128,_q8_pq128r}_gfx11
//   Single-launch fused GDN prefill (register-resident S[128][128], 8 waves/WG,
//   4 lanes/row zero-stall DPP reduction, 4-token window 2-ahead prefetch,
//   ONLY 1 s_barrier per 4 tokens) + inline Q/K L2-norm + inline gated RMSNorm
//   -> direct F16 / Q8_PQ128 / Q8_PQ128r (+ optional F32) output!
//   Grid = { H, B, 1 }, WG = { 256, 1, 1 }, LDS = 29184 B, VGPRs = 160, SGPRs = 96.
// =========================================================================
struct alignas(8) ka_gdn_prefill_fused_t {
    uint64_t q_va;          // 0x00
    uint64_t k_va;          // 0x08
    uint64_t v_va;          // 0x10
    uint64_t g_va;          // 0x18
    uint64_t beta_va;       // 0x20
    uint64_t state_va;      // 0x28
    uint64_t s_out_va;      // 0x30
    uint64_t z_va;          // 0x38
    uint64_t norm_w_va;     // 0x40
    uint64_t out_va;        // 0x48 (F16 or Q8_PQ128/PQ128r, 0 if none)
    uint32_t H;             // 0x50
    uint32_t H_k;           // 0x54
    uint32_t T;             // 0x58
    uint32_t B;             // 0x5c
    uint32_t rq3;           // 0x60
    uint32_t rk3;           // 0x64
    uint32_t flags;         // 0x68 (bit 0: gdn_l2_qk, bit 1: out_is_f16, bit 2: gdn_bg)
    float    scale;         // 0x6c (1/sqrt(128))
    float    qk_eps;        // 0x70
    float    rms_eps;       // 0x74
    uint32_t st_seq_stride; // 0x78
    uint32_t z_nb1;         // 0x7c
    uint32_t q_nb1;         // 0x80
    uint32_t q_nb2;         // 0x84
    uint32_t q_nb3;         // 0x88
    uint32_t k_nb1;         // 0x8c
    uint32_t k_nb2;         // 0x90
    uint32_t k_nb3;         // 0x94
    uint32_t v_nb1;         // 0x98
    uint32_t v_nb2;         // 0x9c
    uint32_t v_nb3;         // 0xa0
    uint32_t g_nb1;         // 0xa4
    uint32_t g_nb2;         // 0xa8
    uint32_t g_nb3;         // 0xac
    uint32_t b_nb1;         // 0xb0
    uint32_t b_nb2;         // 0xb4
    uint32_t b_nb3;         // 0xb8
    uint32_t z_nb2;         // 0xbc
    uint32_t out_nb1;       // 0xc0
    uint32_t out_nb2;       // 0xc4
    uint32_t w_nb1;         // 0xc8
    uint32_t w_nb2;         // 0xcc
    uint64_t dt_va;         // 0xd0
    uint64_t a_va;          // 0xd8
    uint64_t f32_dst_va;    // 0xe0
    uint32_t f32_nb1;       // 0xe8
    uint32_t f32_nb2;       // 0xec
    uint32_t z_nb3;         // 0xf0
    uint32_t out_nb3;       // 0xf4
    uint32_t f32_nb3;       // 0xf8
    uint32_t pad0;          // 0xfc
};
static_assert(sizeof(ka_gdn_prefill_fused_t) == 256, "ka_gdn_prefill_fused_t size");

// out_mode: 0 = F32/F16, 1 = Q8_PQ128, 2 = Q8_PQ128r
inline void append_gdn_prefill_fused_d128_gfx11(std::string & s, int out_mode) {
    const char * kname = (out_mode == 0) ? "gdn_prefill_fused_d128_gfx11"
                       : (out_mode == 1) ? "gdn_prefill_fused_d128_q8_pq128_gfx11"
                                         : "gdn_prefill_fused_d128_q8_pq128r_gfx11";
    const std::string pfx = (out_mode == 0) ? ".Lgpff_"
                          : (out_mode == 1) ? ".Lgpfp1_"
                                            : ".Lgpfp2_";

    char hdr[512];
    std::snprintf(hdr, sizeof(hdr),
        "\n.kernel %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs 192\n"
        "  .sgprs 96\n"
        "  .lds 29184\n"
        "  .kernarg_size 256\n"
        "  .max_workgroup_size 256\n"
        "  .arg by_value 0 256\n\n", kname);
    s += hdr;

    s +=
        "  s_load_b128 s[60:63], s[0:1], 0x00\n"
        "  s_load_b128 s[64:67], s[0:1], 0x10\n"
        "  s_load_b128 s[68:71], s[0:1], 0x20\n"
        "  s_load_b128 s[72:75], s[0:1], 0x30\n"
        "  s_load_b128 s[76:79], s[0:1], 0x40\n"
        "  s_load_b128 s[20:23], s[0:1], 0x50\n"
        "  s_load_b128 s[80:83], s[0:1], 0x60\n"
        "  s_load_b64  s[26:27], s[0:1], 0x70\n"
        "  s_load_b64  s[28:29], s[0:1], 0x78\n"
        "  s_load_b128 s[84:87], s[0:1], 0x80\n"
        "  s_load_b128 s[88:91], s[0:1], 0x90\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mov_b32 s24, s82\n"
        "  s_mov_b32 s25, s83\n"
        "  s_cmp_eq_u32 s22, 0\n"
        "  s_cbranch_scc1 " + pfx + "exit\n"
        "  s_sub_u32 s23, s22, 1\n"
        "  s_add_u32 s39, s22, 3\n"
        "  s_lshr_b32 s39, s39, 2\n"
        "  v_and_b32_e32     v144, 31, v0\n"
        "  v_lshrrev_b32_e32 v154, 5,  v0\n"
        "  v_readfirstlane_b32 s52, v154\n"
        "  s_waitcnt_depctr depctr_va_sdst(0)\n"
        "  s_cmp_lt_u32 s52, 4\n"
        "  s_cselect_b32 s36, 1, 0\n"
        "  s_lshr_b32 s37, s52, 2\n"
        "  s_and_b32  s38, s52, 3\n"
        "  v_and_b32_e32     v155, 3,  v144\n"
        "  v_lshrrev_b32_e32 v156, 2,  v144\n"
        "  v_cmp_eq_u32_e32  vcc_lo, 0, v155\n"
        "  s_mov_b32         s45, vcc_lo\n"
        "  v_cmp_eq_u32_e32  vcc_lo, 0, v144\n"
        "  s_mov_b32         s46, vcc_lo\n"
        "  v_lshlrev_b32_e32 v145, 4, v144\n"
        "  v_lshlrev_b32_e32 v146, 2, v144\n"
        "  v_and_b32_e32     v157, 7, v144\n"
        "  v_lshrrev_b32_e32 v158, 3, v144\n"
        "  v_lshl_add_u32    v157, v157, 2, v158\n"
        "  v_lshlrev_b32_e32 v157, 4, v157\n"
        "  s_lshl_b32        s53, s38, 9\n"
        "  v_add_nc_u32_e32  v147, s53, v157\n"
        "  v_add_nc_u32_e32  v148, s53, v145\n"
        "  v_lshlrev_b32_e32 v149, 4, v155\n"
        "  s_lshl_b32        s53, s52, 4\n"
        "  v_add_nc_u32_e32  v157, s53, v156\n"
        "  v_add_nc_u32_e32  v158, 8, v157\n"
        "  v_lshlrev_b32_e32 v150, 2, v157\n"
        "  v_lshlrev_b32_e32 v151, 2, v158\n"
        "  v_lshlrev_b32_e32 v159, 7, v155\n"
        "  v_lshl_add_u32    v152, v157, 9, v159\n"
        "  v_lshl_add_u32    v153, v158, 9, v159\n"
        "  s_mov_b32 s53, s2\n" +
        pfx + "hkmod:\n"
        "  s_cmp_ge_u32 s53, s21\n"
        "  s_cbranch_scc0 " + pfx + "hkdone\n"
        "  s_sub_u32 s53, s53, s21\n"
        "  s_branch " + pfx + "hkmod\n" +
        pfx + "hkdone:\n"
        "  s_mov_b32 s54, 0\n"
        "  s_mov_b32 s56, s3\n" +
        pfx + "rqd:\n"
        "  s_cmp_lt_u32 s56, s80\n"
        "  s_cbranch_scc1 " + pfx + "rqdone\n"
        "  s_sub_u32 s56, s56, s80\n"
        "  s_add_u32 s54, s54, 1\n"
        "  s_branch " + pfx + "rqd\n" +
        pfx + "rqdone:\n"
        "  s_mov_b32 s55, 0\n"
        "  s_mov_b32 s56, s3\n" +
        pfx + "rkd:\n"
        "  s_cmp_lt_u32 s56, s81\n"
        "  s_cbranch_scc1 " + pfx + "rkdone\n"
        "  s_sub_u32 s56, s56, s81\n"
        "  s_add_u32 s55, s55, 1\n"
        "  s_branch " + pfx + "rkd\n" +
        pfx + "rkdone:\n"
        "  s_mul_i32    s56, s3, s28\n"
        "  s_mul_hi_u32 s57, s3, s28\n"
        "  s_add_u32    s12, s70, s56\n"
        "  s_addc_u32   s13, s71, s57\n"
        "  s_mul_i32    s56, s2, 65536\n"
        "  s_mul_hi_u32 s57, s2, 65536\n"
        "  s_add_u32    s12, s12, s56\n"
        "  s_addc_u32   s13, s13, s57\n"
        "  s_mul_i32    s58, s3, s20\n"
        "  s_add_u32    s58, s58, s2\n"
        "  s_mul_i32    s56, s58, 65536\n"
        "  s_mul_hi_u32 s57, s58, 65536\n"
        "  s_add_u32    s14, s72, s56\n"
        "  s_addc_u32   s15, s73, s57\n";
    for (int i = 0; i < 8; ++i) {
        char sl[160];
        std::snprintf(sl, sizeof(sl),
            "  global_load_b128 v[%d:%d], v152, s[12:13] offset:%d slc\n"
            "  global_load_b128 v[%d:%d], v153, s[12:13] offset:%d slc\n",
            i * 4, i * 4 + 3, i * 16,
            32 + i * 4, 32 + i * 4 + 3, i * 16);
        s += sl;
    }
    s +=
        "  s_load_b128 s[80:83], s[0:1], 0xa0\n"
        "  s_load_b128 s[56:59], s[0:1], 0xb0\n"
        "  s_load_b128 s[16:19], s[0:1], 0xc0\n"
        "  s_load_b128 s[48:51], s[0:1], 0xd0\n"
        "  s_load_b128 s[8:11],  s[0:1], 0xe0\n"
        "  s_load_b64  s[30:31], s[0:1], 0xf0\n"
        "  s_load_b64  s[32:33], s[0:1], 0xf8\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mul_i32    s40, s2, s18\n"
        "  s_mul_hi_u32 s41, s2, s18\n"
        "  s_add_u32    s76, s76, s40\n"
        "  s_addc_u32   s77, s77, s41\n"
        "  s_mul_i32    s40, s3, s19\n"
        "  s_mul_hi_u32 s41, s3, s19\n"
        "  s_add_u32    s76, s76, s40\n"
        "  s_addc_u32   s77, s77, s41\n"
        "  global_load_b128 v[128:131], v145, s[76:77]\n"
        "  s_mov_b32 s34, 0\n"
        "  s_mov_b32 s35, 0\n"
        "  s_bitcmp1_b32 s24, 2\n"
        "  s_cbranch_scc0 " + pfx + "nobg0\n"
        "  s_lshl_b32 s40, s2, 2\n"
        "  s_load_b32 s34, s[48:49], s40\n"
        "  s_load_b32 s35, s[50:51], s40\n"
        "  s_waitcnt lgkmcnt(0)\n" +
        pfx + "nobg0:\n"
        "  s_mov_b32 s33, s11\n"
        "  s_mov_b32 s18, s8\n"
        "  s_mov_b32 s19, s9\n"
        "  s_or_b32  s40, s18, s19\n"
        "  s_cmp_eq_u32 s40, 0\n"
        "  s_cbranch_scc1 " + pfx + "nof32a\n"
        "  s_mul_i32    s40, s2, s10\n"
        "  s_mul_hi_u32 s41, s2, s10\n"
        "  s_add_u32    s18, s18, s40\n"
        "  s_addc_u32   s19, s19, s41\n"
        "  s_mul_i32    s40, s3, s32\n"
        "  s_mul_hi_u32 s41, s3, s32\n"
        "  s_add_u32    s18, s18, s40\n"
        "  s_addc_u32   s19, s19, s41\n" +
        pfx + "nof32a:\n"
        "  s_mov_b32 s32, s17\n"
        "  s_mov_b32 s42, s16\n"
        "  s_mov_b32 s16, s78\n"
        "  s_mov_b32 s17, s79\n"
        "  s_or_b32  s40, s16, s17\n"
        "  s_cmp_eq_u32 s40, 0\n"
        "  s_cbranch_scc1 " + pfx + "noouta\n"
        "  s_mul_i32    s40, s2, s42\n"
        "  s_mul_hi_u32 s41, s2, s42\n"
        "  s_add_u32    s16, s16, s40\n"
        "  s_addc_u32   s17, s17, s41\n"
        "  s_mul_i32    s40, s3, s31\n"
        "  s_mul_hi_u32 s41, s3, s31\n"
        "  s_add_u32    s16, s16, s40\n"
        "  s_addc_u32   s17, s17, s41\n" +
        pfx + "noouta:\n"
        "  s_mov_b32 s43, s30\n"
        "  s_mov_b32 s30, s82\n"
        "  s_mov_b32 s31, s57\n"
        "  s_mul_i32    s40, s2, s81\n"
        "  s_mul_hi_u32 s41, s2, s81\n"
        "  s_add_u32    s8,  s66, s40\n"
        "  s_addc_u32   s9,  s67, s41\n"
        "  s_mul_i32    s40, s3, s83\n"
        "  s_mul_hi_u32 s41, s3, s83\n"
        "  s_add_u32    s8,  s8,  s40\n"
        "  s_addc_u32   s9,  s9,  s41\n"
        "  s_mul_i32    s40, s2, s56\n"
        "  s_mul_hi_u32 s41, s2, s56\n"
        "  s_add_u32    s10, s68, s40\n"
        "  s_addc_u32   s11, s69, s41\n"
        "  s_mul_i32    s40, s3, s58\n"
        "  s_mul_hi_u32 s41, s3, s58\n"
        "  s_add_u32    s10, s10, s40\n"
        "  s_addc_u32   s11, s11, s41\n"
        "  s_cmp_eq_u32 s36, 0\n"
        "  s_cbranch_scc1 " + pfx + "set_vz\n"
        "  s_mul_i32    s40, s53, s84\n"
        "  s_mul_hi_u32 s41, s53, s84\n"
        "  s_add_u32    s4,  s60, s40\n"
        "  s_addc_u32   s5,  s61, s41\n"
        "  s_mul_i32    s40, s54, s86\n"
        "  s_mul_hi_u32 s41, s54, s86\n"
        "  s_add_u32    s4,  s4,  s40\n"
        "  s_addc_u32   s5,  s5,  s41\n"
        "  s_mul_i32    s40, s53, s87\n"
        "  s_mul_hi_u32 s41, s53, s87\n"
        "  s_add_u32    s6,  s62, s40\n"
        "  s_addc_u32   s7,  s63, s41\n"
        "  s_mul_i32    s40, s55, s89\n"
        "  s_mul_hi_u32 s41, s55, s89\n"
        "  s_add_u32    s6,  s6,  s40\n"
        "  s_addc_u32   s7,  s7,  s41\n"
        "  s_mov_b32    s28, s85\n"
        "  s_mov_b32    s29, s88\n"
        "  s_branch     " + pfx + "src_ok\n" +
        pfx + "set_vz:\n"
        "  s_mul_i32    s40, s2, s90\n"
        "  s_mul_hi_u32 s41, s2, s90\n"
        "  s_add_u32    s4,  s64, s40\n"
        "  s_addc_u32   s5,  s65, s41\n"
        "  s_mul_i32    s40, s3, s80\n"
        "  s_mul_hi_u32 s41, s3, s80\n"
        "  s_add_u32    s4,  s4,  s40\n"
        "  s_addc_u32   s5,  s5,  s41\n"
        "  s_mul_i32    s40, s2, s29\n"
        "  s_mul_hi_u32 s41, s2, s29\n"
        "  s_add_u32    s6,  s74, s40\n"
        "  s_addc_u32   s7,  s75, s41\n"
        "  s_mul_i32    s40, s3, s43\n"
        "  s_mul_hi_u32 s41, s3, s43\n"
        "  s_add_u32    s6,  s6,  s40\n"
        "  s_addc_u32   s7,  s7,  s41\n"
        "  s_mov_b32    s28, s91\n"
        "  s_mov_b32    s29, s59\n" +
        pfx + "src_ok:\n"
        "  s_waitcnt vmcnt(0)\n";

    auto emit_load_window = [&](const char * w_sgpr, int w_add, int r_vbase, int g_sgpr, int b_sgpr, const char * tag) {
        char b[2048];
        std::snprintf(b, sizeof(b),
            "  s_add_u32    s52, %s, %d\n"
            "  s_lshl_b32   s52, s52, 2\n"
            "  s_add_u32    s52, s52, s38\n"
            "  s_min_u32    s52, s52, s23\n"
            "  s_mul_i32    s54, s52, s28\n"
            "  s_mul_hi_u32 s55, s52, s28\n"
            "  s_add_u32    s56, s4,  s54\n"
            "  s_addc_u32   s57, s5,  s55\n"
            "  s_mul_i32    s54, s52, s29\n"
            "  s_mul_hi_u32 s55, s52, s29\n"
            "  s_add_u32    s58, s6,  s54\n"
            "  s_addc_u32   s59, s7,  s55\n"
            "  s_cmp_eq_u32 s36, 0\n"
            "  s_cbranch_scc1 %sldg_%s\n"
            "  global_load_b128 v[%d:%d], v145, s[56:57]\n"
            "  global_load_b128 v[%d:%d], v145, s[58:59]\n"
            "  s_mul_i32    s54, s52, s30\n"
            "  s_mul_hi_u32 s55, s52, s30\n"
            "  s_add_u32    s56, s8,  s54\n"
            "  s_addc_u32   s57, s9,  s55\n"
            "  s_load_b32   s%d, s[56:57], 0x0\n"
            "  s_mul_i32    s54, s52, s31\n"
            "  s_mul_hi_u32 s55, s52, s31\n"
            "  s_add_u32    s56, s10, s54\n"
            "  s_addc_u32   s57, s11, s55\n"
            "  s_load_b32   s%d, s[56:57], 0x0\n"
            "  s_branch %sldd_%s\n"
            "%sldg_%s:\n"
            "  global_load_b128 v[%d:%d], v145, s[56:57] slc\n"
            "  global_load_b128 v[%d:%d], v145, s[58:59] slc\n"
            "%sldd_%s:\n",
            w_sgpr, w_add,
            pfx.c_str(), tag,
            r_vbase + 0, r_vbase + 3,
            r_vbase + 4, r_vbase + 7,
            g_sgpr, b_sgpr,
            pfx.c_str(), tag,
            pfx.c_str(), tag,
            r_vbase + 0, r_vbase + 3,
            r_vbase + 4, r_vbase + 7,
            pfx.c_str(), tag);
        s += b;
    };

    auto emit_commit_window = [&](int slot, const char * w_sgpr, int w_add, int r_vbase,
                                  int g_sgpr, int b_sgpr, int vmcnt_wait, const char * tag) {
        const int sq_off = 0x0000 + slot * 2048;
        const int sk_off = 0x1000 + slot * 2048;
        const int sv_off = 0x2000 + slot * 2048;
        const int sn_off = 0x7000 + slot * 64;
        const int sg_off = 0x7080 + slot * 64;
        char b[4096];
        std::snprintf(b, sizeof(b),
            "  s_waitcnt vmcnt(%d)\n"
            "  s_cmp_eq_u32 s36, 0\n"
            "  s_cbranch_scc1 %scvz_%s\n"
            "  ds_store_b128 v147, v[%d:%d] offset:%d\n"
            "  ds_store_b128 v147, v[%d:%d] offset:%d\n"
            "  v_mul_f32_e32  v154, v%d, v%d\n"
            "  v_fmac_f32_e32 v154, v%d, v%d\n"
            "  v_fmac_f32_e32 v154, v%d, v%d\n"
            "  v_fmac_f32_e32 v154, v%d, v%d\n"
            "  v_mul_f32_e32  v155, v%d, v%d\n"
            "  v_fmac_f32_e32 v155, v%d, v%d\n"
            "  v_fmac_f32_e32 v155, v%d, v%d\n"
            "  v_fmac_f32_e32 v155, v%d, v%d\n"
            "  v_mul_f32_e32  v156, v%d, v%d\n"
            "  v_fmac_f32_e32 v156, v%d, v%d\n"
            "  v_fmac_f32_e32 v156, v%d, v%d\n"
            "  v_fmac_f32_e32 v156, v%d, v%d\n"
            "  v_add_f32_dpp  v154, v154, v154 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v155, v155, v155 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v156, v156, v156 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v154, v154, v154 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v155, v155, v155 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v156, v156, v156 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v154, v154, v154 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v155, v155, v155 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v156, v156, v156 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v154, v154, v154 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v155, v155, v155 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v156, v156, v156 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "  ds_swizzle_b32 v157, v154 offset:0x401f\n"
            "  ds_swizzle_b32 v158, v155 offset:0x401f\n"
            "  ds_swizzle_b32 v159, v156 offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32  v154, v154, v157\n"
            "  v_add_f32_e32  v155, v155, v158\n"
            "  v_add_f32_e32  v156, v156, v159\n"
            "  s_and_saveexec_b32 s47, s46\n"
            "  s_cbranch_execz %scn_sk_%s\n"
            "  v_mov_b32_e32  v157, 0x3f800000\n"
            "  v_mov_b32_e32  v158, s25\n"
            "  s_bitcmp1_b32  s24, 0\n"
            "  s_cbranch_scc0 %scl2_sk_%s\n"
            "  v_add_f32_e32  v155, s26, v155\n"
            "  v_rsq_f32_e32  v157, v155\n"
            "  v_add_f32_e32  v154, s26, v154\n"
            "  v_rsq_f32_e32  v154, v154\n"
            "  v_mul_f32_e32  v158, s25, v154\n"
            "%scl2_sk_%s:\n"
            "  s_lshl_b32     s52, s38, 4\n"
            "  v_mov_b32_e32  v159, s52\n"
            "  ds_store_b32   v159, v157 offset:%d\n"
            "  ds_store_b32   v159, v158 offset:%d\n"
            "  ds_store_b32   v159, v156 offset:%d\n"
            "  v_mov_b32_e32  v154, s%d\n"
            "  v_mov_b32_e32  v155, s%d\n"
            "  s_bitcmp1_b32  s24, 2\n"
            "  s_cbranch_scc0 %scbg_sk_%s\n"
            "  v_mul_f32_e32  v155, 0xbfb8aa3b, v155\n"
            "  v_exp_f32_e32  v155, v155\n"
            "  v_add_f32_e32  v155, 1.0, v155\n"
            "  v_rcp_f32_e32  v155, v155\n"
            "  v_add_f32_e32  v154, s34, v154\n"
            "  v_cmp_lt_f32_e32 vcc_lo, 0x41a00000, v154\n"
            "  v_mul_f32_e32  v156, 0x3fb8aa3b, v154\n"
            "  v_exp_f32_e32  v156, v156\n"
            "  v_add_f32_e32  v156, 0x3f800000, v156\n"
            "  v_log_f32_e32  v156, v156\n"
            "  v_mul_f32_e32  v156, 0x3f317218, v156\n"
            "  v_cndmask_b32_e32 v154, v156, v154, vcc_lo\n"
            "  v_mul_f32_e32  v154, s35, v154\n"
            "%scbg_sk_%s:\n"
            "  v_mul_f32_e32  v154, 0x3fb8aa3b, v154\n"
            "  v_exp_f32_e32  v154, v154\n"
            "  ds_store_b32   v159, v154 offset:%d\n"
            "  ds_store_b32   v159, v155 offset:%d\n"
            "%scn_sk_%s:\n"
            "  s_mov_b32 exec_lo, s47\n"
            "  s_branch %scdone_%s\n"
            "%scvz_%s:\n"
            "  ds_store_b128 v148, v[%d:%d] offset:%d\n"
            "  s_add_u32     s52, %s, %d\n"
            "  s_and_b32     s52, s52, 3\n"
            "  s_lshl_b32    s52, s52, 11\n"
            "  v_add_nc_u32_e32 v154, s52, v148\n"
            "  ds_store_b128 v154, v[%d:%d] offset:0x5000\n"
            "%scdone_%s:\n",
            vmcnt_wait, pfx.c_str(), tag,
            r_vbase + 0, r_vbase + 3, sq_off,
            r_vbase + 4, r_vbase + 7, sk_off,
            r_vbase + 0, r_vbase + 0, r_vbase + 1, r_vbase + 1, r_vbase + 2, r_vbase + 2, r_vbase + 3, r_vbase + 3,
            r_vbase + 4, r_vbase + 4, r_vbase + 5, r_vbase + 5, r_vbase + 6, r_vbase + 6, r_vbase + 7, r_vbase + 7,
            r_vbase + 4, r_vbase + 0, r_vbase + 5, r_vbase + 1, r_vbase + 6, r_vbase + 2, r_vbase + 7, r_vbase + 3,
            pfx.c_str(), tag, pfx.c_str(), tag, pfx.c_str(), tag,
            sn_off + 0, sn_off + 4, sn_off + 8,
            g_sgpr, b_sgpr,
            pfx.c_str(), tag, pfx.c_str(), tag,
            sg_off + 0, sg_off + 4,
            pfx.c_str(), tag, pfx.c_str(), tag, pfx.c_str(), tag,
            r_vbase + 0, r_vbase + 3, sv_off,
            w_sgpr, w_add,
            r_vbase + 4, r_vbase + 7,
            pfx.c_str(), tag);
        s += b;
    };

    auto emit_epilogue = [&](const char * w_sgpr, int w_sub, const char * tag) {
        char b[2560];
        std::snprintf(b, sizeof(b),
            "  s_sub_u32    s52, %s, %d\n"
            "  s_and_b32    s53, s52, 1\n"
            "  s_cmp_eq_u32 s37, s53\n"
            "  s_cbranch_scc0 %sepdone_%s\n"
            "  s_lshl_b32   s54, s52, 2\n"
            "  s_add_u32    s54, s54, s38\n"
            "  s_cmp_lt_u32 s54, s22\n"
            "  s_cbranch_scc0 %sepdone_%s\n"
            "  s_and_b32    s53, s52, 3\n"
            "  s_lshl_b32   s53, s53, 11\n"
            "  v_add_nc_u32_e32 v154, s53, v148\n"
            "  ds_load_b128 v[96:99],   v154 offset:0x3000\n"
            "  ds_load_b128 v[100:103], v154 offset:0x5000\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_mul_f32_e32  v104, v96, v96\n"
            "  v_fmac_f32_e32 v104, v97, v97\n"
            "  v_fmac_f32_e32 v104, v98, v98\n"
            "  v_fmac_f32_e32 v104, v99, v99\n"
            "  v_add_f32_dpp  v104, v104, v104 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v104, v104, v104 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v104, v104, v104 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v104, v104, v104 row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "  ds_swizzle_b32 v105, v104 offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32  v104, v104, v105\n"
            "  v_mul_f32_e32  v104, 0x3c000000, v104\n"
            "  v_add_f32_e32  v104, s27, v104\n"
            "  v_rsq_f32_e32  v104, v104\n"
            "  v_readfirstlane_b32 s55, v104\n"
            "  v_dual_mul_f32 v100, 0xbfb8aa3b, v100 :: v_dual_mul_f32 v101, 0xbfb8aa3b, v101\n"
            "  v_dual_mul_f32 v102, 0xbfb8aa3b, v102 :: v_dual_mul_f32 v103, 0xbfb8aa3b, v103\n"
            "  v_exp_f32_e32  v100, v100\n"
            "  v_exp_f32_e32  v101, v101\n"
            "  v_exp_f32_e32  v102, v102\n"
            "  v_exp_f32_e32  v103, v103\n"
            "  v_dual_add_f32 v100, 1.0, v100 :: v_dual_add_f32 v101, 1.0, v101\n"
            "  v_dual_add_f32 v102, 1.0, v102 :: v_dual_add_f32 v103, 1.0, v103\n"
            "  v_rcp_f32_e32  v100, v100\n"
            "  v_rcp_f32_e32  v101, v101\n"
            "  v_rcp_f32_e32  v102, v102\n"
            "  v_rcp_f32_e32  v103, v103\n"
            "  s_waitcnt_depctr depctr_va_sdst(0)\n"
            "  v_dual_mul_f32 v96,  s55, v96  :: v_dual_mul_f32 v97,  s55, v97\n"
            "  v_dual_mul_f32 v98,  s55, v98  :: v_dual_mul_f32 v99,  s55, v99\n"
            "  v_dual_mul_f32 v96,  v128, v96 :: v_dual_mul_f32 v97,  v129, v97\n"
            "  v_dual_mul_f32 v98,  v130, v98 :: v_dual_mul_f32 v99,  v131, v99\n"
            "  v_dual_mul_f32 v96,  v100, v96 :: v_dual_mul_f32 v97,  v101, v97\n"
            "  v_dual_mul_f32 v98,  v102, v98 :: v_dual_mul_f32 v99,  v103, v99\n"
            "  s_or_b32       s55, s18, s19\n"
            "  s_cmp_eq_u32   s55, 0\n"
            "  s_cbranch_scc1 %sepf32_sk_%s\n"
            "  s_mul_i32      s56, s54, s33\n"
            "  s_mul_hi_u32   s57, s54, s33\n"
            "  s_add_u32      s56, s18, s56\n"
            "  s_addc_u32     s57, s19, s57\n"
            "  global_store_b128 v145, v[96:99], s[56:57] slc\n"
            "%sepf32_sk_%s:\n",
            w_sgpr, w_sub, pfx.c_str(), tag, pfx.c_str(), tag, pfx.c_str(), tag, pfx.c_str(), tag);
        s += b;

        if (out_mode == 0) {
            char f16b[512];
            std::snprintf(f16b, sizeof(f16b),
                "  s_or_b32       s55, s16, s17\n"
                "  s_cmp_eq_u32   s55, 0\n"
                "  s_cbranch_scc1 %sepdone_%s\n"
                "  s_mul_i32      s56, s54, s32\n"
                "  s_mul_hi_u32   s57, s54, s32\n"
                "  s_add_u32      s56, s16, s56\n"
                "  s_addc_u32     s57, s17, s57\n"
                "  v_cvt_pkrtz_f16_f32_e32 v104, v96, v97\n"
                "  v_cvt_pkrtz_f16_f32_e32 v105, v98, v99\n"
                "  v_lshlrev_b32_e32 v154, 3, v144\n"
                "  global_store_b64 v154, v[104:105], s[56:57] slc\n"
                "%sepdone_%s:\n",
                pfx.c_str(), tag, pfx.c_str(), tag);
            s += f16b;
        } else {
            char pqb[384];
            std::snprintf(pqb, sizeof(pqb),
                "  s_or_b32       s55, s16, s17\n"
                "  s_cmp_eq_u32   s55, 0\n"
                "  s_cbranch_scc1 %sepdone_%s\n"
                "  s_mul_i32      s52, s54, s32\n"
                "  s_mul_hi_u32   s53, s54, s32\n"
                "  s_add_u32      s52, s16, s52\n"
                "  s_addc_u32     s53, s17, s53\n",
                pfx.c_str(), tag);
            s += pqb;
            emit_fwht128_q8_pq_contig(s, 96, 97, 98, 99, 104, 146, 144, 52, 56, out_mode == 2, true);
            s += pfx + "epdone_" + tag + ":\n";
        }
    };

    auto emit_window_steps = [&](int slot, const char * w_sgpr, const char * tag) {
        const int sq_off = 0x0000 + slot * 2048;
        const int sk_off = 0x1000 + slot * 2048;
        const int sv_off = 0x2000 + slot * 2048;
        const int sn_off = 0x7000 + slot * 64;
        const int sg_off = 0x7080 + slot * 64;
        char b[3072];
        std::snprintf(b, sizeof(b),
            "  s_mov_b32 s42, 0\n"
            "  s_and_b32 s52, %s, 3\n"
            "  s_lshl_b32 s52, s52, 11\n"
            "%stloop_%s:\n"
            "  s_lshl_b32 s43, %s, 2\n"
            "  s_add_u32  s43, s43, s42\n"
            "  s_cmp_lt_u32 s43, s22\n"
            "  s_cbranch_scc0 %stdone_%s\n"
            "  s_lshl_b32 s53, s42, 9\n"
            "  s_lshl_b32 s54, s42, 4\n"
            "  v_mov_b32_e32 v154, s54\n"
            "  v_add_nc_u32_e32 v155, s53, v150\n"
            "  v_add_nc_u32_e32 v156, s53, v151\n"
            "  v_add_nc_u32_e32 v157, s53, v149\n"
            "  ; Stage 1 loads (Pass 1a needs ONLY sg, kv[0..15], qv[0..15]!)\n"
            "  ds_load_b64   v[141:142], v154 offset:%d\n"
            "  ds_load_b128  v[64:67],   v157 offset:%d\n"
            "  ds_load_b128  v[68:71],   v157 offset:%d\n"
            "  ds_load_b128  v[72:75],   v157 offset:%d\n"
            "  ds_load_b128  v[76:79],   v157 offset:%d\n"
            "  ds_load_b128  v[96:99],   v157 offset:%d\n"
            "  ds_load_b128  v[100:103], v157 offset:%d\n"
            "  ds_load_b128  v[104:107], v157 offset:%d\n"
            "  ds_load_b128  v[108:111], v157 offset:%d\n"
            "  ; Stage 2 loads (11 loads overlapped behind Pass 1a's 64 VOPD ops!)\n"
            "  ds_load_b128  v[80:83],   v157 offset:%d\n"
            "  ds_load_b128  v[84:87],   v157 offset:%d\n"
            "  ds_load_b128  v[88:91],   v157 offset:%d\n"
            "  ds_load_b128  v[92:95],   v157 offset:%d\n"
            "  ds_load_b128  v[160:163], v157 offset:%d\n"
            "  ds_load_b128  v[164:167], v157 offset:%d\n"
            "  ds_load_b128  v[168:171], v157 offset:%d\n"
            "  ds_load_b128  v[172:175], v157 offset:%d\n"
            "  ds_load_b96   v[138:140], v154 offset:%d\n"
            "  ds_load_b32   v136, v155 offset:%d\n"
            "  ds_load_b32   v137, v156 offset:%d\n"
            "  s_waitcnt lgkmcnt(11)\n"
            "  v_readfirstlane_b32 s44, v141\n"
            "  s_waitcnt_depctr depctr_va_sdst(0)\n"
            "  v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v133, 0\n"
            "  v_dual_mov_b32 v134, 0 :: v_dual_mov_b32 v135, 0\n",
            w_sgpr, pfx.c_str(), tag, w_sgpr, pfx.c_str(), tag,
            sg_off,
            sk_off + 0, sk_off + 64, sk_off + 128, sk_off + 192,
            sq_off + 0, sq_off + 64, sq_off + 128, sq_off + 192,
            sk_off + 256, sk_off + 320, sk_off + 384, sk_off + 448,
            sq_off + 256, sq_off + 320, sq_off + 384, sq_off + 448,
            sn_off, sv_off, sv_off);
        s += b;
        // Pass 1a: 100% VOPD dual-issue (j = 0..15, grouped by 4 to eliminate RAW stalls!)
        for (int g = 0; g < 16; g += 4) {
            for (int j = g; j < g + 4; j += 2) {
                char m[256];
                std::snprintf(m, sizeof(m),
                    "  v_dual_mul_f32 v%d, s44, v%d :: v_dual_mul_f32 v%d, s44, v%d\n"
                    "  v_dual_mul_f32 v%d, s44, v%d :: v_dual_mul_f32 v%d, s44, v%d\n",
                    j, j, 32 + j + 1, 32 + j + 1,
                    32 + j, 32 + j, j + 1, j + 1);
                s += m;
            }
            for (int j = g; j < g + 4; j += 2) {
                char m[384];
                std::snprintf(m, sizeof(m),
                    "  v_dual_fmac_f32 v132, v%d, v%d :: v_dual_fmac_f32 v133, v%d, v%d\n"
                    "  v_dual_fmac_f32 v134, v%d, v%d :: v_dual_fmac_f32 v135, v%d, v%d\n"
                    "  v_dual_fmac_f32 v132, v%d, v%d :: v_dual_fmac_f32 v133, v%d, v%d\n"
                    "  v_dual_fmac_f32 v134, v%d, v%d :: v_dual_fmac_f32 v135, v%d, v%d\n",
                    j, 64 + j, 32 + j + 1, 64 + j + 1,
                    j, 96 + j, 32 + j + 1, 96 + j + 1,
                    j + 1, 64 + j + 1, 32 + j, 64 + j,
                    j + 1, 96 + j + 1, 32 + j, 96 + j);
                s += m;
            }
        }
        // qv_hi (v[160:175]) already finished loading during Pass 1a!
        s += "  s_waitcnt lgkmcnt(0)\n";
        // Pass 1b: 100% VOPD dual-issue (j = 16..31)
        for (int g = 0; g < 16; g += 4) {
            for (int j = g; j < g + 4; j += 2) {
                char m[256];
                std::snprintf(m, sizeof(m),
                    "  v_dual_mul_f32 v%d, s44, v%d :: v_dual_mul_f32 v%d, s44, v%d\n"
                    "  v_dual_mul_f32 v%d, s44, v%d :: v_dual_mul_f32 v%d, s44, v%d\n",
                    16 + j, 16 + j, 48 + j + 1, 48 + j + 1,
                    48 + j, 48 + j, 16 + j + 1, 16 + j + 1);
                s += m;
            }
            for (int j = g; j < g + 4; j += 2) {
                char m[384];
                std::snprintf(m, sizeof(m),
                    "  v_dual_fmac_f32 v132, v%d, v%d :: v_dual_fmac_f32 v133, v%d, v%d\n"
                    "  v_dual_fmac_f32 v134, v%d, v%d :: v_dual_fmac_f32 v135, v%d, v%d\n"
                    "  v_dual_fmac_f32 v132, v%d, v%d :: v_dual_fmac_f32 v133, v%d, v%d\n"
                    "  v_dual_fmac_f32 v134, v%d, v%d :: v_dual_fmac_f32 v135, v%d, v%d\n",
                    16 + j, 80 + j, 48 + j + 1, 80 + j + 1,
                    16 + j, 160 + j, 48 + j + 1, 160 + j + 1,
                    16 + j + 1, 80 + j + 1, 48 + j, 80 + j,
                    16 + j + 1, 160 + j + 1, 48 + j, 160 + j);
                s += m;
            }
        }
        s +=
            "  v_add_f32_dpp  v132, v132, v132 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v133, v133, v133 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v134, v134, v134 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v135, v135, v135 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v132, v132, v132 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v133, v133, v133 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v134, v134, v134 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp  v135, v135, v135 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_mul_f32_e32  v143, v132, v138\n"
            "  v_sub_f32_e32  v143, v136, v143\n"
            "  v_mul_f32_e32  v143, v143, v142\n"
            "  v_mul_f32_e32  v132, v143, v138\n"
            "  v_fmac_f32_e32 v134, v140, v132\n"
            "  v_mul_f32_e32  v134, v134, v139\n"
            "  v_mul_f32_e32  v143, v133, v138\n"
            "  v_sub_f32_e32  v143, v137, v143\n"
            "  v_mul_f32_e32  v143, v143, v142\n"
            "  v_mul_f32_e32  v133, v143, v138\n"
            "  v_fmac_f32_e32 v135, v140, v133\n"
            "  v_mul_f32_e32  v135, v135, v139\n"
            "  v_add_nc_u32_e32 v155, s52, v155\n"
            "  v_add_nc_u32_e32 v156, s52, v156\n"
            "  s_and_saveexec_b32 s47, s45\n"
            "  ds_store_b32   v155, v134 offset:0x3000\n"
            "  ds_store_b32   v156, v135 offset:0x3000\n"
            "  s_mov_b32 exec_lo, s47\n";
        // Pass 2: 100% VOPD dual-issue S[0] += upd0 * k, S[1] += upd1 * k
        for (int j = 0; j < 32; j += 2) {
            char u[256];
            std::snprintf(u, sizeof(u),
                "  v_dual_fmac_f32 v%d, v132, v%d :: v_dual_fmac_f32 v%d, v133, v%d\n"
                "  v_dual_fmac_f32 v%d, v133, v%d :: v_dual_fmac_f32 v%d, v132, v%d\n",
                j, 64 + j, 32 + j + 1, 64 + j + 1,
                32 + j, 64 + j, j + 1, 64 + j + 1);
            s += u;
        }
        char tl_end[192];
        std::snprintf(tl_end, sizeof(tl_end),
            "  s_add_u32 s42, s42, 1\n"
            "  s_cmp_lt_u32 s42, 4\n"
            "  s_cbranch_scc1 %stloop_%s\n"
            "%stdone_%s:\n",
            pfx.c_str(), tag, pfx.c_str(), tag);
        s += tl_end;
    };

    s += "  s_mov_b32 s40, 0\n";
    emit_load_window("s40", 0, 112, 48, 49, "p0");
    emit_load_window("s40", 1, 120, 50, 51, "p1");
    emit_commit_window(0, "s40", 0, 112, 48, 49, 2, "p0");
    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n\n" +
         pfx + "wloop:\n";
    emit_load_window("s40", 2, 112, 48, 49, "a");
    emit_window_steps(0, "s40", "a");
    s += "  s_add_u32 s41, s40, 1\n"
         "  s_cmp_lt_u32 s41, s39\n"
         "  s_cbranch_scc0 " + pfx + "ac_sk\n";
    emit_commit_window(1, "s40", 1, 120, 50, 51, 2, "a");
    s += pfx + "ac_sk:\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n";
    emit_epilogue("s40", 0, "a");
    s += "  s_add_u32 s41, s40, 1\n"
         "  s_cmp_lt_u32 s41, s39\n"
         "  s_cbranch_scc0 " + pfx + "wdone\n";
    emit_load_window("s41", 2, 120, 50, 51, "b");
    emit_window_steps(1, "s41", "b");
    s += "  s_add_u32 s52, s41, 1\n"
         "  s_cmp_lt_u32 s52, s39\n"
         "  s_cbranch_scc0 " + pfx + "bc_sk\n";
    emit_commit_window(0, "s41", 1, 112, 48, 49, 2, "b");
    s += pfx + "bc_sk:\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n";
    emit_epilogue("s41", 0, "b");
    s += "  s_add_u32 s40, s40, 2\n"
         "  s_cmp_lt_u32 s40, s39\n"
         "  s_cbranch_scc1 " + pfx + "wloop\n\n" +
         pfx + "wdone:\n"
         "  s_waitcnt vmcnt(0)\n";
    for (int i = 0; i < 8; ++i) {
        char st[160];
        std::snprintf(st, sizeof(st),
            "  global_store_b128 v152, v[%d:%d], s[14:15] offset:%d slc\n"
            "  global_store_b128 v153, v[%d:%d], s[14:15] offset:%d slc\n",
            i * 4, i * 4 + 3, i * 16,
            32 + i * 4, 32 + i * 4 + 3, i * 16);
        s += st;
    }
    s += pfx + "exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n\n";
}

inline void append_pq4_kernels(std::string & s, bool is_gfx12 = false) {
    append_sum_rows_small_f32(s);
    append_dsv4_moe_wsum_2048_t1_f32(s);
    append_shexp_gate_mul_add_q8_0(s);
    append_shexp_gate_mul_add_bf16(s);
    append_mul_mat_w32_bf16_r2_w1(s);
    append_hc_down_inject_silu_bf16_sk4(s, is_gfx12);
    append_hc_down_inject_silu_pq4_1_q8_r2_w1(s, is_gfx12);
    append_hc_down_inject_silu_pq4_1_q8_sk4(s, is_gfx12);
    append_hc_mix_fused_pq4_1(s, is_gfx12);
    append_mul_mat_id_wsum_pq4_1_k512_r8_lds(s, is_gfx12);
    append_mul_mat_id_wsum_pq4_1_k512_r4_lds(s, is_gfx12);
    append_quantize_f32_to_q8_pq128(s);
    append_fwht128_f32_to_f32(s);
    append_fwht128_f32_to_f16(s);
    append_get_rows_pq4_1_f32(s);
    append_mul_mat_w32_pq4_1_q8_r2(s, is_gfx12);
    append_mul_mat_w32_pq4_1_q8_r4_nt(s, is_gfx12);
    append_mul_mat_w32_r1_q8_0_dp4a(s);
    append_mul_mat_w32_pq4_1_q8_r2_w1(s, is_gfx12);
    append_mul_mat_qkv3_pq4_1_q8_r2(s, is_gfx12);
    append_mul_mat_qkv4_pq4_1_q8_r2(s, is_gfx12);
    append_mul_mat_vec1_pq4_1_q8(s);
    append_mul_mat_glu_pq4_1_q8(s, is_gfx12);
    append_hc_up_gate_mean_pq4_1_q8(s, is_gfx12);
    append_hc_up_gate_mean_pq4_1_q8_q8out(s, is_gfx12);
    append_hc_up_gate_mean_pq4_1_q8_q8out_gx64(s, is_gfx12);
    append_mul_mat_w32_pq4_1_k512_r4_lds(s, is_gfx12);
    append_mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2(s, is_gfx12);
    append_mul_mat_id_glu_w32_pq4_1_q8_r2x2(s, is_gfx12);
    append_mul_mat_id_w32_pq4_1_k512_r8_lds(s, is_gfx12);
    append_mul_mat_id_w32_pq4_1_q8_r2(s, is_gfx12);
    append_mul_mat_w32_pq4_1_q8_m8(s, is_gfx12);
    append_mul_mat_qkv4_pq4_1_q8_m8(s, is_gfx12);
    append_mul_mat_id_t8_pq4_1_q8(s, is_gfx12);
    append_mul_mat_id_t8_glu_pq4_1_q8(s, is_gfx12);
    append_mul_mat_id_t8_wsum_pq4_1_q8(s, is_gfx12);
    append_mul_mat_id_t8_wsum_pq4_1_k512_q8(s, is_gfx12);
    append_mul_mat_w32_pq4_1_q8_m16(s, is_gfx12);
    append_mul_mat_id_t16_pq4_1_q8(s, is_gfx12);
    append_mul_mat_w32_wmma16_pq4_1(s, is_gfx12);
    append_mul_mat_wmma_64x32_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_wmma_128x64_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_128x64_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_64x32_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_128x64_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_32x32_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_64x64_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_wg128_pq4_1_q8_m8(s);
    append_mul_mat_wmma_128x128_pq4_1(s, is_gfx12);
    append_mul_mat_wmma_64x64_pq4_1(s, is_gfx12);
    append_mul_mat_vec_n8_pq4_1_f16(s);
    append_mul_mat_id_wmma_pq4_1_t32_ext(s, "mul_mat_id_wsum_wmma_pq4_1_t32", 1, is_gfx12);
    append_mul_mat_id_wmma_pq4_1_t32_ext(s, "mul_mat_id_glu_wmma_pq4_1_t32", 2, is_gfx12);
    append_mul_mat_qkv4_wmma_64x32_pq4_1_iu8(s, is_gfx12);
    append_rms_norm_fused_2048_q8_pq128_f32(s);
    append_rms_norm_fused_2304_q8_pq128_f32(s);
    append_glu_2d_q8_pq128_f32(s);
    append_scale_silu_q8_pq128_f32(s);
    append_dsv4_hc_post_rms_2048_q8_pq128_f32(s);
    append_dsv4_hc_post_rms_2048_q8_pq128_f32(s, false, true);
    append_dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128_f32(s, false, false);
    append_dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128_f32(s, false, true);
    append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(s, false, false, true);
    append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(s, false, true,  true);
    append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(s, false, false, false);
    append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(s, false, true,  false);
    append_situ_q8_pq128_f32(s);
    append_relu_sqr_q8_pq128_f32(s);
    append_hc3_read_rms_q8_pq128_f32(s);
    append_nemochonk_gdn_out_norm_q8_pq128_f32(s);
    append_situ_q8_16_f32(s);
    append_dsv4_hc_pre_q8_pq128_f32(s);
    append_rms_norm_gated_sig_q8_pq128_w32_f32(s);
    append_mul_sigmoid_q8_pq128_f32(s);
    append_hc_up_pre_wmma_128x64_pq4_1_iu8(s, is_gfx12);
    append_hc_up_pre_wmma_128x64_pq4_1_iu8(s, is_gfx12, true);
    append_moe_plan_t128(s);
    append_mul_mat_wmma_128x128_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_128x128_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_128x128_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_64x128_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_glu_q8_wmma_128x32_pq4_1_iu8(s, is_gfx12);
    append_mul_mat_id_glu_q8_wmma_128x64_pq4_1_iu8(s, is_gfx12);
    if (!is_gfx12) {
        append_mul_mat_id_wsum_wmma_256x32_pq4_1_iu8(s);
    }

    // PQ4_2 rotated-activation producers (q8_pq128r) + core GFX11/GFX12 consumer kernels
    append_pq4_2_producer(s, append_quantize_f32_to_q8_pq128);
    append_pq4_2_producer(s, append_rms_norm_fused_2048_q8_pq128_f32);
    append_pq4_2_producer(s, append_rms_norm_fused_2304_q8_pq128_f32);
    append_pq4_2_producer(s, append_glu_2d_q8_pq128_f32);
    append_pq4_2_producer(s, append_scale_silu_q8_pq128_f32);
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_2048_q8_pq128_f32(t, p2, false); });
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_2048_q8_pq128_f32(t, p2, true); });
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128_f32(t, p2, false); });
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_shexp_bf16_2048_q8_pq128_f32(t, p2, true); });
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(t, p2, false, true); });
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(t, p2, true,  true); });
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(t, p2, false, false); });
    append_pq4_2_producer(s, [](std::string & t, bool p2) { append_dsv4_hc_post_rms_2048_4s_q8_pq128_f16n(t, p2, true,  false); });
    append_pq4_2_producer(s, append_situ_q8_pq128_f32);
    append_pq4_2_producer(s, append_relu_sqr_q8_pq128_f32);
    append_pq4_2_producer(s, append_hc3_read_rms_q8_pq128_f32);
    append_pq4_2_producer(s, append_nemochonk_gdn_out_norm_q8_pq128_f32);
    append_pq4_2_producer(s, append_dsv4_hc_pre_q8_pq128_f32);
    append_pq4_2_producer(s, append_rms_norm_gated_sig_q8_pq128_w32_f32);
    append_pq4_2_producer(s, append_mul_sigmoid_q8_pq128_f32);
    append_gdn_prefill_fused_d128_gfx11(s, 0);
    append_gdn_prefill_fused_d128_gfx11(s, 1);
    append_gdn_prefill_fused_d128_gfx11(s, 2);
    append_pq4_2_kernels(s, is_gfx12);
}

} // namespace ggml_kiln
