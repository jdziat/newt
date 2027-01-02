#pragma once

#include <cstdio>
#include <cstdint>
#include <string>

namespace ggml_kiln {

// =============================================================================
// High-throughput GFX11 / GFX12 (RDNA3 / RDNA3.5 Strix Halo / RDNA4) Wave32
// Q8_16 Pre-Quantized DP4A (v_dot4_i32_iu8) zero-LDS, zero-s_barrier kernels!
//
// Internal Q8_16 block format (24 bytes per 16 elements, 4-byte aligned):
//   offset  0..15: int8_t qs[16]     (4 packed u32 dwords)
//   offset 16..19: float  d          (amax / 127.0f, full FP32)
//   offset 20..23: float  s_div4     (sum(x[0..15]) * 0.25f, full FP32)
//
// Advantages over on-the-fly quantization:
//   - Quantizes x ONCE per layer norm (cached & shared across Q/K/V and gate/up)
//   - Cuts inner-loop VALU by ~70 ops/block (zero quantize ops inside matvec!)
//   - Cuts x memory traffic 2x-4x (4B qs + 4B/8B ds instead of 16B+16B F32)
//   - 16-elem group matches Q6_K sub-blocks AND Q4_K/Q5_K/Q8_0 (2x16) exactly!
// =============================================================================

struct alignas(8) ka_quant_q8_16_t {
    uint64_t src_va;   // 0:  F32 input [K, M, ne2]
    uint64_t dst_va;   // 8:  Q8_16 output [K_blk16 * 24 B, M, ne2]
    uint32_t K_blk16;  // 16: K / 16
    uint32_t src_nb1;  // 20: src row stride in bytes
    uint32_t src_nb2;  // 24: src dim2 stride in bytes
    uint32_t dst_nb1;  // 28: dst row stride in bytes (= K_blk16 * 24)
    uint32_t dst_nb2;  // 32: dst dim2 stride in bytes (= M * dst_nb1)
    uint32_t pad;      // 36
};
static_assert(sizeof(ka_quant_q8_16_t) == 40, "ka_quant_q8_16_t size");

struct alignas(8) ka_gate_mul_add_t {
    uint64_t x_va;     // 0:  F32 x [ne0, ne1, ne2]
    uint64_t g_va;     // 8:  F32 gate (same shape or broadcast along dims)
    uint64_t res_va;   // 16: optional F32 residual [ne0, ne1, ne2] (unused if op_code < 2)
    uint64_t dst_va;   // 24: F32 output [ne0, ne1, ne2]
    uint32_t ne0;      // 32
    uint32_t x_nb1;    // 36
    uint32_t x_nb2;    // 40
    uint32_t g_nb0;    // 44: 4 or 0 (broadcast dim 0)
    uint32_t g_nb1;    // 48: byte stride or 0
    uint32_t g_nb2;    // 52: byte stride or 0
    uint32_t r_nb1;    // 56
    uint32_t r_nb2;    // 60
    uint32_t d_nb1;    // 64
    uint32_t d_nb2;    // 68
    uint32_t op_code;  // 72: 0=sig*x, 1=silu*x, 2=res+sig*x, 3=res+silu*x
    uint32_t pad;      // 76
};
static_assert(sizeof(ka_gate_mul_add_t) == 80, "ka_gate_mul_add_t size");

struct alignas(8) ka_hc_up_pre_q8_0_t {
    uint64_t w_va;     // 0:  Q8_0 w_up [K, 4 * n_embd]
    uint64_t lo_va;    // 8:  F32 lo [K, nt]
    uint64_t xn_va;    // 16: F32 xn [n_embd, 4, nt]
    uint64_t dst_va;   // 24: F32 mixed [n_embd, nt]
    uint32_t K_blk;    // 32: K / 32 (multiple of 8, e.g. 8 for K=256)
    uint32_t n_embd;   // 36
    uint32_t w_nb1;    // 40: bytes per row of w_up (= K_blk * 34)
    uint32_t lo_nb1;   // 44
    uint32_t xn_nb1;   // 48: stream stride (= n_embd * 4)
    uint32_t xn_nb2;   // 52: token stride (= 4 * n_embd * 4)
    uint32_t dst_nb1;  // 56
    float    scale;    // 60: 1.0f / 4.0f
};
static_assert(sizeof(ka_hc_up_pre_q8_0_t) == 64, "ka_hc_up_pre_q8_0_t size");

struct alignas(8) ka_hc_up_pre_q8_0_m4_t {
    uint64_t w_va;     // 0:  Q8_0 w_up [K, 4 * n_embd]
    uint64_t lo_va;    // 8:  F32 lo [K, nt]
    uint64_t xn_va;    // 16: F32 xn [n_embd, 4, nt]
    uint64_t dst_va;   // 24: F32 mixed [n_embd, nt]
    uint32_t K_blk;    // 32: K / 32 (multiple of 8, e.g. 8 for K=256)
    uint32_t n_embd;   // 36
    uint32_t w_nb1;    // 40: bytes per row of w_up (= K_blk * 34)
    uint32_t lo_nb1;   // 44
    uint32_t xn_nb1;   // 48: stream stride (= n_embd * 4)
    uint32_t xn_nb2;   // 52: token stride (= 4 * n_embd * 4)
    uint32_t dst_nb1;  // 56
    float    scale;    // 60: 1.0f / 4.0f
    uint32_t nt;       // 64: number of tokens (1..8)
    uint32_t pad;      // 68
};
static_assert(sizeof(ka_hc_up_pre_q8_0_m4_t) == 72, "ka_hc_up_pre_q8_0_m4_t size");

struct alignas(8) ka_hc_down_inject_silu_f32_t {
    uint64_t w_va;        // 0:  F32 [K, N]
    uint64_t x_va;        // 8:  F32 [K, M]
    uint64_t sc_dst_va;   // 16: F32 [N, M] (scaled matmul output; inject is rows [n_lo..N-1])
    uint64_t silu_dst_va; // 24: F32 [n_lo, M] (silu of rows [0..n_lo-1])
    uint64_t alt_dst_va;  // 32: optional hc_lo_bo mirror [n_lo, M] (0 = disabled)
    uint32_t K;           // 40: elements (multiple of 4)
    uint32_t N;           // 44: total rows (n_lo + hc)
    uint32_t n_lo;        // 48: rows getting silu -> silu_dst (+ alt_dst)
    uint32_t M;           // 52: tokens (1..8)
    uint32_t w_nb1;       // 56
    uint32_t x_nb1;       // 60
    uint32_t sc_nb1;      // 64
    uint32_t silu_nb1;    // 68
    uint32_t alt_nb1;     // 72
    float    scale;       // 76
    uint32_t pad0;        // 80
    uint32_t pad1;        // 84
};
static_assert(sizeof(ka_hc_down_inject_silu_f32_t) == 88, "ka_hc_down_inject_silu_f32_t size");

struct alignas(8) ka_hc_mix_fused_q8_t {
    uint64_t w_dn_va;     // 0x00: Q8_0 [K, N_dn]
    uint64_t x_q8_va;     // 0x08: Q8_16 [K, 1]
    uint64_t w_up_va;     // 0x10: Q8_0 [n_lo, 4*n_embd]
    uint64_t xn_f32_va;   // 0x18: F32 [n_embd, 4, 1]
    uint64_t sc_dst_va;   // 0x20: F32 [N_dn, 1] (writes inject rows [n_lo..N_dn-1])
    uint64_t pre_dst_va;  // 0x28: F32 [n_embd, 1]
    uint64_t q8_out_va;   // 0x30: optional Q8_16 [n_embd, 1] (0 = skip)
    uint64_t ws_va;       // 0x38: workspace (ws[0..1023]=lo[256], ws[1024..1039]=counters[4])
    uint32_t K_blk;       // 0x40: K / 32 (256 for K=8192)
    uint32_t N_dn;        // 0x44: 260
    uint32_t n_lo;        // 0x48: 256
    uint32_t n_embd;      // 0x4c: 2048
    uint32_t w_dn_nb1;    // 0x50: 8704
    uint32_t w_up_nb1;    // 0x54: 272
    uint32_t xn_nb1;      // 0x58: 8192
    float    scale_dn;    // 0x5c: scale on hc_down_inject
    float    scale_up;    // 0x60: 0.25f
    uint32_t grid_x;      // 0x64: number of workgroups launched (e.g. 40)
    uint32_t n_dn_tiles;  // 0x68: ceil(N_dn / 8)
    uint32_t n_up_units;  // 0x6c: n_embd / 16
    uint64_t silu_dst_va; // 0x70: optional mirror of silu(lo) F32 (0 = skip)
    uint64_t pad0;        // 0x78
};
static_assert(sizeof(ka_hc_mix_fused_q8_t) == 128, "ka_hc_mix_fused_q8_t size");

struct alignas(8) ka_mul_mat_hc_combine_t {
    uint64_t src0_va;  // 0x00: Q4_K weights [K, N]
    uint64_t src1_va;  // 0x08: Q8_16 activations [K]
    uint64_t dst_va;   // 0x10: F32 dst_hc [N, 4]
    uint32_t K;        // 0x18: K / 256
    uint32_t N;        // 0x1c: multiple of 4
    uint32_t nb01;     // 0x20: weight row bytes
    uint32_t nb11;     // 0x24: 0
    uint32_t nb1;      // 0x28: 0
    uint32_t pad;      // 0x2c: 0
    uint32_t nb02;     // 0x30: 0
    uint32_t nb12;     // 0x34: 0
    uint32_t nb2;      // 0x38: 0
    uint32_t r2;       // 0x3c: 1
    uint64_t r_va;     // 0x40: F32 res_hc [N, 4]
    uint64_t inj_va;   // 0x48: F32 inject [4]
    float    s1;       // 0x50: pre-sigmoid scale
    float    s2;       // 0x54: post-sigmoid scale
};
static_assert(sizeof(ka_mul_mat_hc_combine_t) == 88, "ka_mul_mat_hc_combine_t size");

struct alignas(8) ka_mul_mat_id_glu_q8_t {
    ka_mul_mat_id_glu_t base;   // 0x00..0x5f (96 B)
    uint64_t            q8_va;  // 0x60: optional Q8_16 output (0 = disabled)
    uint32_t            q8_nb1; // 0x68: slot stride bytes = (N/16)*24
    uint32_t            q8_nb2; // 0x6c: tok stride bytes = n_used*q8_nb1
};
static_assert(sizeof(ka_mul_mat_id_glu_q8_t) == 112, "ka_mul_mat_id_glu_q8_t size");

struct alignas(8) ka_hc_up_pre_q4k_q8_t {
    uint64_t w_va;     // 0x00: Q4_K w_up [256, 4 * n_embd]
    uint64_t lo_va;    // 0x08: F32 lo [256] (quantized inline to Q8_16 in LDS!)
    uint64_t xn_va;    // 0x10: F32 xn [n_embd, 4]
    uint64_t dst_va;   // 0x18: F32 mixed [n_embd]
    uint64_t q8_va;    // 0x20: optional Q8_16 output [n_embd/16] (0 = disabled)
    uint32_t n_embd;   // 0x28: multiple of 16
    uint32_t w_nb1;    // 0x2c: 144 (Q4_K row bytes for K=256)
    uint32_t xn_nb1;   // 0x30: stream stride (= n_embd * 4)
    float    scale;    // 0x34: 1.0f / 4.0f
    uint32_t pad0;     // 0x38
    uint32_t pad1;     // 0x3c
};
static_assert(sizeof(ka_hc_up_pre_q4k_q8_t) == 64, "ka_hc_up_pre_q4k_q8_t size");

struct alignas(8) ka_shexp_gate_mul_add_hc_t {
    uint64_t wg_va;    // 0x00: F32 [K, 1] (ffn_gate_inp_shexp)
    uint64_t cur_va;   // 0x08: F32 [K, M] (cur)
    uint64_t sh_va;    // 0x10: F32 [K, M] (ffn_shexp)
    uint64_t moe_va;   // 0x18: F32 [K, M] (moe_out)
    uint64_t r_va;     // 0x20: F32 [K, 4, M] (res_hc)
    uint64_t inj_va;   // 0x28: F32 [4, M] (inject)
    uint64_t dst_va;   // 0x30: F32 [K, 4, M] (res_hc_out)
    uint32_t K;        // 0x38: n_embd (multiple of 4)
    uint32_t cur_nb1;  // 0x3c
    uint32_t sh_nb1;   // 0x40
    uint32_t moe_nb1;  // 0x44
    float    s1;       // 0x48: pre-sigmoid scale on inj (usually 1.0f)
    float    s2;       // 0x4c: post-sigmoid scale on inj (usually 2.0f)
    uint32_t pad0;     // 0x50
    uint32_t pad1;     // 0x54
    uint32_t pad2;     // 0x58
    uint32_t pad3;     // 0x5c
};
static_assert(sizeof(ka_shexp_gate_mul_add_hc_t) == 96, "ka_shexp_gate_mul_add_hc_t size");

struct alignas(8) ka_shexp_gate_mul_add_t {
    uint64_t wg_va;    // 0:  F32 [K, 1] (ffn_gate_inp_shexp)
    uint64_t cur_va;   // 8:  F32 [K, M] (cur)
    uint64_t sh_va;    // 16: F32 [K, M] (ffn_shexp)
    uint64_t moe_va;   // 24: F32 [K, M] (moe_out)
    uint64_t dst_va;   // 32: F32 [K, M] (dst)
    uint32_t K;        // 40: n_embd (multiple of 4)
    uint32_t cur_nb1;  // 44
    uint32_t sh_nb1;   // 48
    uint32_t moe_nb1;  // 52
    uint32_t dst_nb1;  // 56
    uint32_t pad0;     // 60
    uint32_t pad1;     // 64
    uint32_t pad2;     // 68
};
static_assert(sizeof(ka_shexp_gate_mul_add_t) == 72, "ka_shexp_gate_mul_add_t size");

struct alignas(8) ka_rms_norm_fused_q8_16_t {
    uint64_t src_va;     // 0:  input x
    uint64_t res_va;     // 8:  optional residual r (0 = no fused ADD)
    uint64_t add_dst_va; // 16: where to write x + r (used when res_va != 0)
    uint64_t w_va;       // 24: scale weight w (required non-zero)
    uint64_t dst_va;     // 32: final F32 output rms_norm(x [+ r]) * w
    uint32_t ne0;        // 40: multiple of 16 (>= 256)
    uint32_t nb01;       // 44
    uint32_t nb1;        // 48
    float    eps;        // 52
    uint32_t nb02;       // 56
    uint32_t nb2;        // 60
    uint32_t nb_r1;      // 64
    uint32_t nb_r2;      // 68
    uint32_t nb_ad1;     // 72
    uint32_t nb_ad2;     // 76
    uint32_t nb_w1;      // 80
    uint32_t nb_w2;      // 84
    uint64_t q8_va;      // 88: Q8_16 output [ne0/16 * 24 B, ne1, ne2]
    uint32_t q8_nb1;     // 96: Q8_16 row stride (= (ne0/16) * 24)
    uint32_t q8_nb2;     // 100: Q8_16 dim2 stride
};
static_assert(sizeof(ka_rms_norm_fused_q8_16_t) == 104, "ka_rms_norm_fused_q8_16_t size");

struct alignas(8) ka_ssm_scan_t {
    uint64_t s0_va;           // 0x00: F32 s0  {nc, nr, nh, n_seqs+}
    uint64_t x_va;            // 0x08: F32 x   {nr, nh, nt, ns}
    uint64_t dt_va;           // 0x10: F32 dt  {nh, nt, ns}
    uint64_t A_va;            // 0x18: F32 A   {1, nh}
    uint64_t B_va;            // 0x20: F32 B   {nc, ng, nt, ns}
    uint64_t C_va;            // 0x28: F32 C   {nc, ng, nt, ns}
    uint64_t ids_va;          // 0x30: I32 ids {ns}
    uint64_t dst_va;          // 0x38: F32 y   {nr, nh, nt, ns}
    uint64_t s_dst_va;        // 0x40: F32 s_out base (dst_va + s_off)
    uint32_t nc;              // 0x48: d_state (<= 128)
    uint32_t nr;              // 0x4c: dim
    uint32_t nh;              // 0x50: n_head
    uint32_t heads_per_group; // 0x54: nh / ng
    uint32_t nt;              // 0x58: n_seq_tokens
    uint32_t ns;              // 0x5c: n_seqs
    uint32_t K;               // 0x60: snapshot count (>= 1)
    uint32_t ids_nb0;         // 0x64
    uint32_t s0_nb1;          // 0x68
    uint32_t s0_nb2;          // 0x6c
    uint32_t s0_nb3;          // 0x70
    uint32_t x_nb1;           // 0x74
    uint32_t x_nb2;           // 0x78
    uint32_t x_nb3;           // 0x7c
    uint32_t dt_nb1;          // 0x80
    uint32_t dt_nb2;          // 0x84
    uint32_t B_nb1;           // 0x88
    uint32_t B_nb2;           // 0x8c
    uint32_t B_nb3;           // 0x90
    uint32_t C_nb1;           // 0x94
    uint32_t C_nb2;           // 0x98
    uint32_t C_nb3;           // 0x9c
};
static_assert(sizeof(ka_ssm_scan_t) == 160, "ka_ssm_scan_t size");

struct alignas(8) ka_hc_down_silu_q8_0_t {
    uint64_t w_va;       // 0:  Q8_0 w_down [K, N]
    uint64_t xn_va;      // 8:  F32 xn [K, nt]
    uint64_t dst_va;     // 16: F32 lo [N, nt]
    uint64_t alt_dst_va; // 24: optional F32 scratch mirror of lo (0 = disabled)
    uint32_t K_blk;      // 32: K / 32
    uint32_t N;          // 36
    uint32_t w_nb1;      // 40
    uint32_t xn_nb1;     // 44
    uint32_t dst_nb1;    // 48
    uint32_t alt_nb1;    // 52
    float    scale;      // 56: e.g. 0.25f
    uint32_t pad;        // 60
};
static_assert(sizeof(ka_hc_down_silu_q8_0_t) == 64, "ka_hc_down_silu_q8_0_t size");

struct alignas(8) ka_mul_mat_id_bias_t {
    uint64_t src0_va;    // 0:  experts [K, N, n_expert]
    uint64_t src1_va;    // 8:  activations (Q8_16 for dp4a, F32 for se_q8_0)
    uint64_t ids_va;     // 16: expert ids int32 [n_used, n_tok]
    uint64_t dst_va;     // 24: output [N, n_used, n_tok]
    uint32_t K;          // 32: K_blk (K/256 for Q4_K, K/32 for Q8_0)
    uint32_t N;          // 36
    uint32_t n_expert;   // 40
    uint32_t n_x;        // 44: src1->ne[1] (bit 31 = skip_zero)
    uint32_t nb01;       // 48
    uint32_t nb02;       // 52
    uint32_t nb11;       // 56
    uint32_t nb12;       // 60
    uint32_t ids_nb0;    // 64
    uint32_t ids_nb1;    // 68
    uint32_t dst_nb1;    // 72
    uint32_t dst_nb2;    // 76
    uint64_t bias_va;    // 80: optional F32 lb.bias [N, n_expert] (0 = none)
    uint64_t se_ids_va;  // 88: optional I32 se_ids [n_se] (0 = none)
    uint32_t bias_nb1;   // 96: bias row/expert stride (0 = no bias)
    uint32_t n_se;       // 100: count of se_ids (0 = no SE skip/match)
};
static_assert(sizeof(ka_mul_mat_id_bias_t) == 104, "ka_mul_mat_id_bias_t size");

struct alignas(8) ka_mul_mat_lut_t {
    uint64_t src0_va;    // 0
    uint64_t src1_va;    // 8: Q8_16
    uint64_t dst_va;     // 16
    uint32_t K;          // 24: K_blk (K/256)
    uint32_t N;          // 28
    uint32_t nb01;       // 32
    uint32_t nb11;       // 36
    uint32_t nb1;        // 40
    uint32_t pad;        // 44
    uint32_t nb02;       // 48
    uint32_t nb12;       // 52
    uint32_t nb2;        // 56
    uint32_t r2;         // 60
    uint64_t lut_va;     // 64: VRAM LUT (iq2xs_grid + ksigns64 + iq3xxs_grid)
};
static_assert(sizeof(ka_mul_mat_lut_t) == 72, "ka_mul_mat_lut_t size");

struct alignas(8) ka_mul_mat_id_lut_t {
    uint64_t src0_va;    // 0
    uint64_t src1_va;    // 8: Q8_16
    uint64_t ids_va;     // 16
    uint64_t dst_va;     // 24
    uint32_t K;          // 32: K_blk (K/256)
    uint32_t N;          // 36
    uint32_t n_expert;   // 40
    uint32_t n_x;        // 44
    uint32_t nb01;       // 48
    uint32_t nb02;       // 52
    uint32_t nb11;       // 56
    uint32_t nb12;       // 60
    uint32_t ids_nb0;    // 64
    uint32_t ids_nb1;    // 68
    uint32_t dst_nb1;    // 72
    uint32_t dst_nb2;    // 76
    uint64_t lut_va;     // 80: VRAM LUT (iq2xs_grid + ksigns64 + iq3xxs_grid)
};
static_assert(sizeof(ka_mul_mat_id_lut_t) == 88, "ka_mul_mat_id_lut_t size");

struct alignas(8) ka_mul_mat_id_scale_t {
    uint64_t dst_va;     // 0:  [N, n_used, n_tok] F32 (in-place)
    uint64_t ids_va;     // 8:  [n_used, n_tok] I32
    uint64_t scale_va;   // 16: [1] | [n_expert] | [N, n_expert] F32
    uint32_t N;          // 24
    uint32_t n_used;     // 28
    uint32_t dst_nb1;    // 32
    uint32_t dst_nb2;    // 36
    uint32_t ids_nb0;    // 40
    uint32_t ids_nb1;    // 44
    uint32_t scale_nb0;  // 48
    uint32_t scale_nb1;  // 52
    uint32_t mode;       // 56: 0=per_tensor, 1=per_expert, 2=per_ch_exp
    uint32_t pad;        // 60
};
static_assert(sizeof(ka_mul_mat_id_scale_t) == 64, "ka_mul_mat_id_scale_t size");

struct alignas(8) ka_rms_norm_scale_t {
    uint64_t src_va;     // 0
    uint64_t dst_va;     // 8
    uint32_t ne0;        // 16 (128 or 256)
    uint32_t nb01;       // 20
    uint32_t nb1;        // 24
    float    eps;        // 28
    uint32_t nb02;       // 32
    uint32_t nb2;        // 36
    float    scale;      // 40
    uint32_t pad;        // 44
};
static_assert(sizeof(ka_rms_norm_scale_t) == 48, "ka_rms_norm_scale_t size");

struct alignas(8) ka_rms_norm_rope_t {
    uint64_t src_va;           // 0x00
    uint64_t w_va;             // 0x08
    uint64_t pos_va;           // 0x10
    uint64_t ff_va;            // 0x18 (0 if no freq_factors)
    uint64_t dst_va;           // 0x20
    uint64_t row_ids_va;       // 0x28 (0 if normal ROPE, !=0 if fused SET_ROWS)
    uint32_t nb01;             // 0x30
    uint32_t nb02;             // 0x34
    uint32_t nb1;              // 0x38
    uint32_t nb2;              // 0x3c
    uint32_t row_ids_nb0;      // 0x40
    float    eps;              // 0x44
    float    log2_theta_scale; // 0x48
    float    freq_scale;       // 0x4c
    float    mscale;           // 0x50
    uint32_t dst_type;         // 0x54 (0=F32, 1=F16, 2=BF16)
    uint32_t w_nb1;            // 0x58
    uint32_t w_nb2;            // 0x5c
    uint32_t pad0;             // 0x60
    uint32_t pad1;             // 0x64
    uint32_t pad2;             // 0x68
    uint32_t pad3;             // 0x6c
};
static_assert(sizeof(ka_rms_norm_rope_t) == 112, "ka_rms_norm_rope_t size");

// -----------------------------------------------------------------------------
// quantize_q8_16_f32: 1 wave32 (32 threads) = 2 blocks of 16 floats!
//   Grid = { ceil(K_blk16 / 2), M, ne2 }, WG = { 32, 1, 1 }, LDS = 0.
// -----------------------------------------------------------------------------
static inline void append_quantize_q8_16_f32(std::string & s) {
    s += R"ASM(
.kernel quantize_q8_16_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 28
  .lds 0
  .kernarg_size 40
  .max_workgroup_size 32
  .arg by_value 0 40

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src_va, s[10:11]=dst_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; s12=K_blk16, s13=src_nb1, s14=src_nb2, s15=dst_nb1
  s_load_b64  s[16:17], s[0:1], 0x20      ; s16=dst_nb2, s17=pad
  s_waitcnt lgkmcnt(0)

  ; src_row = src_va + wg_y * src_nb1 + wg_z * src_nb2 -> s[8:9]
  s_mul_i32    s18, s3, s13
  s_mul_hi_u32 s19, s3, s13
  s_add_u32    s8,  s8,  s18
  s_addc_u32   s9,  s9,  s19
  s_mul_i32    s18, s4, s14
  s_mul_hi_u32 s19, s4, s14
  s_add_u32    s8,  s8,  s18
  s_addc_u32   s9,  s9,  s19

  ; dst_row = dst_va + wg_y * dst_nb1 + wg_z * dst_nb2 -> s[10:11]
  s_mul_i32    s18, s3, s15
  s_mul_hi_u32 s19, s3, s15
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19
  s_mul_i32    s18, s4, s16
  s_mul_hi_u32 s19, s4, s16
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19

  ; blk = wg_x * 2 + (lane >> 4) -> v1; elem_in_blk = lane & 15 -> v2
  s_lshl_b32        s20, s2, 1
  v_lshrrev_b32_e32 v1,  4,  v0
  v_add_nc_u32_e32  v1,  s20, v1          ; blk (0..K_blk16-1)
  v_and_b32_e32     v2,  15, v0           ; elem_in_blk (0..15)
  v_cmp_gt_u32_e32  vcc_lo, s12, v1
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz   .Lqq816_exit

  ; Load 1 float per lane: off = (blk * 16 + elem_in_blk) * 4 = (wg_x * 32 + lane) * 4
  s_lshl_b32        s21, s2, 5
  v_add_nc_u32_e32  v3,  s21, v0
  v_lshlrev_b32_e32 v3,  2,   v3
  global_load_b32   v4,  v3,  s[8:9]
  s_waitcnt vmcnt(0)

  ; 16-lane reduction within each half-wave (xor 8, 4, 2, 1 stay inside 0..15 and 16..31)
  v_and_b32_e32     v5,  0x7fffffff, v4   ; amax = |x|
  v_mov_b32_e32     v6,  v4               ; sum = x

  ds_swizzle_b32    v7,  v5 offset:0x201f
  ds_swizzle_b32    v8,  v6 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5,  v5, v7
  v_add_f32_e32     v6,  v6, v8

  ds_swizzle_b32    v7,  v5 offset:0x101f
  ds_swizzle_b32    v8,  v6 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5,  v5, v7
  v_add_f32_e32     v6,  v6, v8

  ds_swizzle_b32    v7,  v5 offset:0x081f
  ds_swizzle_b32    v8,  v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5,  v5, v7
  v_add_f32_e32     v6,  v6, v8

  ds_swizzle_b32    v7,  v5 offset:0x041f
  ds_swizzle_b32    v8,  v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32     v5,  v5, v7           ; block amax
  v_add_f32_e32     v6,  v6, v8           ; block sum

  ; inv = (amax > 0) ? (127.0f / amax) : 0.0f
  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo
  ; d = amax * (1.0f / 127.0f), s_div4 = sum * 0.25f
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6

  ; Quantize this lane's element -> signed byte in low 8 bits of v8
  v_mul_f32_e32     v8,  v4, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8

  ; Pack 4 consecutive lanes into 1 u32 on lanes where (lane & 3) == 0
  ds_swizzle_b32    v9,  v8 offset:0x041f ; lane ^ 1
  ds_swizzle_b32    v10, v8 offset:0x081f ; lane ^ 2
  ds_swizzle_b32    v11, v8 offset:0x0c1f ; lane ^ 3
  s_waitcnt lgkmcnt(0)

  ; dst_blk_off = blk * 24 -> v14
  v_mul_lo_u32      v14, v1, 24

  ; Lanes with (lane & 3) == 0 write 4 packed bytes at dst_blk_off + (elem_in_blk & ~3)
  v_and_b32_e32     v15, 3, v2
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s23, vcc_lo
  v_lshl_or_b32     v8,  v9,  8,  v8
  v_lshl_or_b32     v8,  v10, 16, v8
  v_lshl_or_b32     v8,  v11, 24, v8
  v_add_nc_u32_e32  v15, v14, v2          ; since (elem_in_blk & 3) == 0, elem_in_blk == dword_idx * 4!
  global_store_b32  v15, v8,  s[10:11]
  s_mov_b32 exec_lo, s23

  ; Lanes with elem_in_blk == 0 (lanes 0, 16) write {d, s_div4} at dst_blk_off + 16
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s23, vcc_lo
  global_store_b64  v14, v[12:13], s[10:11] offset:16
  s_mov_b32 exec_lo, s23

.Lqq816_exit:
  s_endpgm
.end_kernel
)ASM";
}

// Common wave32 4-row prologue for dense (wg128=true -> 16 rows/WG, false -> 4 rows/WG),
// MoE ID (wg=32, 4 rows/WG), or fused SwiGLU (is_glu=true -> 2 output rows/wave: s[8:9]=gate[r0],
// s[10:11]=gate[r1], s[12:13]=up[r0], s[14:15]=up[r1], dst_ptr=s[30:31], x_ptr=s[34:35]!).
static inline void append_dp4a_prologue(std::string & s, const std::string & pfx,
                                        bool is_id, bool wg128, int vgprs, int sgprs,
                                        bool is_glu = false, bool has_bias_se = false,
                                        int lds_bytes = 0, bool has_lut = false,
                                        bool splitk4 = false, bool is_hc_combine = false,
                                        bool is_glu_q8 = false) {
    const int ka_sz = is_hc_combine ? 88
                    : (is_glu ? (is_id ? (is_glu_q8 ? 112 : 96) : 64)
                              : (is_id ? (has_bias_se ? 104 : (has_lut ? 88 : 80))
                                       : (has_lut ? 72 : 64)));
    int eff_sgprs = sgprs;
    if (has_bias_se && eff_sgprs < 56) eff_sgprs = 56;
    if ((has_lut || is_glu_q8) && eff_sgprs < 52) eff_sgprs = 52;
    const int eff_lds = is_glu_q8 ? 64 : (splitk4 ? (((lds_bytes + 15) & ~15) + 64) : lds_bytes);
    const int max_wg = is_glu_q8 ? 256 : ((wg128 || splitk4) ? 128 : 32);
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
        "  .workgroup_id x y z\n"
        "  .vgprs %d\n"
        "  .sgprs %d\n"
        "  .lds %d\n"
        "  .kernarg_size %d\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 %d\n\n",
        vgprs, eff_sgprs, eff_lds, ka_sz, max_wg, ka_sz);
    s += hdr;

    if (is_glu) {
        if (is_id) {
            // ka_mul_mat_id_glu_t (96 B):
            // 0:gate, 8:up, 16:src1, 24:ids, 32:dst, 40:K, 44:N, 48:n_expert, 52:n_x,
            // 56:nb_g1, 60:nb_g2, 64:nb_u1, 68:nb_u2, 72:nb11, 76:nb12, 80:ids_nb0, 84:ids_nb1, 88:dst_nb1, 92:dst_nb2
            s += R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate, s[10:11]=up
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1, s[14:15]=ids
  s_load_b128 s[16:19], s[0:1], 0x20      ; s[16:17]=dst, s18=K, s19=N
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=n_expert, s21=n_x, s22=nb_g1, s23=nb_g2
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=nb_u1, s25=nb_u2, s26=nb11, s27=nb12
  s_load_b128 s[40:43], s[0:1], 0x50      ; s40=ids_nb0, s41=ids_nb1, s42=dst_nb1, s43=dst_nb2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s16                   ; dst_lo
  s_mov_b32    s31, s17                   ; dst_hi
  s_mov_b32    s16, s18                   ; s16 = K_blk
  s_mov_b32    s17, s19                   ; s17 = N
)ASM";
            if (is_glu_q8) {
                s += "  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..7)\n"
                     "  v_and_b32_e32     v0, 31, v0            ; lane (0..31)\n"
                     "  v_readfirstlane_b32 s39, v1             ; save wave_id in s39\n"
                     "  s_lshl_b32   s28, s2, 4                 ; wg_x * 16\n"
                     "  s_lshl_b32   s32, s39, 1                ; wave_id * 2\n"
                     "  s_add_u32    s28, s28, s32              ; r0 = wg_x * 16 + wave_id * 2\n";
            } else {
                if (splitk4) {
                    s += "  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)\n"
                         "  v_and_b32_e32     v0, 31, v0            ; lane (0..31)\n"
                         "  v_readfirstlane_b32 s39, v1             ; save wave_id in s39\n";
                }
                s += "  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2\n";
            }
            s += "  s_cmp_ge_u32 s28, s17\n"
                 "  s_cbranch_scc1 " + pfx + "exit\n";
            s += R"ASM(
  ; dst_ptr = dst + slot*dst_nb1 + tok*dst_nb2 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s42
  s_mul_hi_u32 s33, s3, s42
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_mul_i32    s32, s4, s43
  s_mul_hi_u32 s33, s4, s43
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; e = ids[slot, tok] -> s29
  s_mul_i32    s32, s3, s40
  s_mul_i32    s33, s4, s41
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s29, s20
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out

  ; x_ptr = src1 + (n_x > 1 ? slot*nb11 : 0) + tok*nb12 -> s[34:35]
  s_mov_b32    s34, s12
  s_mov_b32    s35, s13
  s_and_b32    s32, s21, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(no_xslot
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
)ASM" + pfx + R"ASM(no_xslot:
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  ; Advance gate (s[8:9]) and up (s[12:13]) by expert e
  s_mov_b32    s12, s10
  s_mov_b32    s13, s11
  s_mul_i32    s32, s29, s23
  s_mul_hi_u32 s33, s29, s23
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s29, s25
  s_mul_hi_u32 s33, s29, s25
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33

  ; r1 = min(r0 + 1, N - 1) -> s25; build s[8:9]=g0, s[10:11]=g1, s[12:13]=u0, s[14:15]=u1
  s_sub_u32    s20, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s20
  s_mul_i32    s32, s25, s22
  s_mul_hi_u32 s33, s25, s22
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s22
  s_mul_hi_u32 s33, s28, s22
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s25, s24
  s_mul_hi_u32 s33, s25, s24
  s_add_u32    s14, s12, s32
  s_addc_u32   s15, s13, s33
  s_mul_i32    s32, s28, s24
  s_mul_hi_u32 s33, s28, s24
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
  s_mov_b32    s19, s21                   ; keep n_x in s19 for zero_out skip bit check
)ASM";
            if (splitk4) {
                s += "  s_mov_b32    s29, s39                   ; restore wave_id (0..3) into s29\n";
            }
            s += R"ASM(
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
)ASM";
        } else {
            // ka_mul_mat_glu_t (64 B):
            // 0:gate, 8:up, 16:src1, 24:dst, 32:K, 36:N, 40:nb_g1, 44:nb_u1, 48:nb11, 52:nb1
            s += R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate, s[10:11]=up
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K, s17=N, s18=nb_g1, s19=nb_u1
  s_load_b64  s[20:21], s[0:1], 0x30      ; s20=nb11, s21=nb1
  s_waitcnt lgkmcnt(0)
)ASM";
            if (is_glu_q8) {
                s += "  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..7)\n"
                     "  v_readfirstlane_b32 s39, v1             ; save wave_id in s39\n"
                     "  v_and_b32_e32     v0, 31, v0            ; lane (0..31)\n"
                     "  s_lshl_b32   s28, s2, 4                 ; wg_x * 16\n"
                     "  s_lshl_b32   s32, s39, 1                ; wave_id * 2\n"
                     "  s_add_u32    s28, s28, s32              ; r0 = wg_x * 16 + wave_id * 2\n";
            } else if (wg128 && splitk4) {
                s += "  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)\n"
                     "  v_readfirstlane_b32 s29, v1\n"
                     "  v_and_b32_e32     v0, 31, v0            ; lane (0..31)\n"
                     "  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2 (4-wave Split-K!)\n";
            } else if (wg128) {
                s += "  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)\n"
                     "  v_readfirstlane_b32 s32, v1\n"
                     "  v_and_b32_e32     v0, 31, v0            ; lane (0..31)\n"
                     "  s_lshl_b32   s28, s2, 3                 ; wg_x * 8\n"
                     "  s_lshl_b32   s32, s32, 1                ; wave_id * 2\n"
                     "  s_add_u32    s28, s28, s32              ; r0 = wg_x * 8 + wave_id * 2\n";
            } else {
                s += "  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2\n";
            }
            s += "  s_cmp_ge_u32 s28, s17\n"
                 "  s_cbranch_scc1 " + pfx + "exit\n\n"
                 R"ASM(  ; x_ptr = src1 + wg_y * nb11 -> s[34:35]
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s34, s12, s32
  s_addc_u32   s35, s13, s33

  ; dst_ptr = dst + wg_y * nb1 + r0 * 4 -> s[30:31]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; build s[8:9]=g0, s[10:11]=g1, s[12:13]=u0, s[14:15]=u1
  s_mov_b32    s12, s10
  s_mov_b32    s13, s11
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s18
  s_mul_hi_u32 s33, s25, s18
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s18
  s_mul_hi_u32 s33, s28, s18
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s25, s19
  s_mul_hi_u32 s33, s25, s19
  s_add_u32    s14, s12, s32
  s_addc_u32   s15, s13, s33
  s_mul_i32    s32, s28, s19
  s_mul_hi_u32 s33, s28, s19
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
)ASM";
        }
        return;
    }

    if (is_id) {
        s += R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (Q8_16)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
)ASM";
        if (has_bias_se) {
            s += "  s_load_b128 s[44:47], s[0:1], 0x50      ; bias_va, se_ids_va\n"
                 "  s_load_b64  s[48:49], s[0:1], 0x60      ; bias_nb1, n_se\n";
        } else if (has_lut) {
            s += "  s_load_b64  s[46:47], s[0:1], 0x50      ; lut_va\n";
        }
        s += R"ASM(  s_waitcnt lgkmcnt(0)
)ASM";
        if (splitk4) {
            s += "  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)\n"
                 "  v_and_b32_e32     v0, 31, v0            ; lane (0..31)\n"
                 "  v_readfirstlane_b32 s39, v1             ; save wave_id in s39\n";
        }
        s += R"ASM(
  s_lshl_b32   s28, s2, 2                 ; r0 = wg_x * 4
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; dst_ptr = dst + slot*dst_nb1 + tok*dst_nb2 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; e = ids[slot, tok] -> s29 (coherent global_load_b32 to avoid stale s_dcache!)
  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  v_mov_b32_e32 v1, s32
  global_load_b32 v1, v1, s[12:13]
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s29, v1
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out
)ASM";
        if (has_bias_se) {
            // If n_se > 0, check if e is in static se_ids[0..n_se-1]; if so, exit immediately (SE kernel overwrites!)
            s += "  s_cmp_eq_u32 s49, 0\n"
                 "  s_cbranch_scc1 " + pfx + "no_se_chk\n"
                 "  s_mov_b32 s50, 0\n"
                 + pfx + "se_loop:\n"
                 "  s_cmp_lt_u32 s50, s49\n"
                 "  s_cbranch_scc0 " + pfx + "no_se_chk\n"
                 "  s_lshl_b32 s32, s50, 2\n"
                 "  s_load_b32 s33, s[46:47], s32\n"
                 "  s_waitcnt lgkmcnt(0)\n"
                 "  s_cmp_eq_u32 s29, s33\n"
                 "  s_cbranch_scc1 " + pfx + "exit\n"
                 "  s_add_u32 s50, s50, 1\n"
                 "  s_branch " + pfx + "se_loop\n"
                 + pfx + "no_se_chk:\n"
                 "  ; bias_ptr = bias_va + e * bias_nb1 + r0 * 4 -> s[44:45] (only if bias_nb1 != 0)\n"
                 "  s_cmp_eq_u32 s48, 0\n"
                 "  s_cbranch_scc1 " + pfx + "no_bptr\n"
                 "  s_mul_i32    s32, s29, s48\n"
                 "  s_mul_hi_u32 s33, s29, s48\n"
                 "  s_add_u32    s44, s44, s32\n"
                 "  s_addc_u32   s45, s45, s33\n"
                 "  s_lshl_b32   s32, s28, 2\n"
                 "  s_lshr_b32   s33, s28, 30\n"
                 "  s_add_u32    s44, s44, s32\n"
                 "  s_addc_u32   s45, s45, s33\n"
                 + pfx + "no_bptr:\n";
        }
        s += R"ASM(
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
        if (splitk4) {
            s += "  s_mov_b32    s29, s39                   ; restore wave_id (0..3) into s29\n";
        }
        s += R"ASM(
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(no_xslot
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
)ASM" + pfx + R"ASM(no_xslot:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
)ASM";
    } else {
        s += R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (Q8_16)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
)ASM";
        if (has_lut) {
            s += "  s_load_b64  s[46:47], s[0:1], 0x40      ; lut_va\n";
        }
        s += R"ASM(  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no_z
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
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z_div_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
)ASM" + pfx + R"ASM(z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 )ASM" + pfx + R"ASM(z_div_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch )ASM" + pfx + R"ASM(z_div
)ASM" + pfx + R"ASM(z_div_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM" + pfx + R"ASM(no_z:
)ASM";
        if (wg128 && splitk4) {
            s += R"ASM(  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_lshl_b32   s28, s2, 2
)ASM";
        } else if (wg128) {
            s += R"ASM(  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_lshl_b32   s28, s2,  4
  s_lshl_b32   s29, s29, 2
  s_add_u32    s28, s28, s29
)ASM";
        } else {
            s += "  s_lshl_b32   s28, s2, 2\n";
        }
        s += "  s_cmp_ge_u32 s28, s17\n  s_cbranch_scc1 " + pfx + "exit\n";
        s += R"ASM(  s_mul_i32    s32, s3, s21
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
)ASM";
    }

    s += R"ASM(  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
)ASM";
}

static inline void append_dp4a_splitk4_ptr_offset(std::string & s, int w_bytes, int x_bytes) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32    s32, s29, %d\n"
        "  s_add_u32    s8,  s8,  s32\n"
        "  s_addc_u32   s9,  s9,  0\n"
        "  s_add_u32    s10, s10, s32\n"
        "  s_addc_u32   s11, s11, 0\n"
        "  s_add_u32    s12, s12, s32\n"
        "  s_addc_u32   s13, s13, 0\n"
        "  s_add_u32    s14, s14, s32\n"
        "  s_addc_u32   s15, s15, 0\n"
        "  s_mul_i32    s32, s29, %d\n"
        "  s_add_u32    s34, s34, s32\n"
        "  s_addc_u32   s35, s35, 0\n",
        w_bytes, x_bytes);
    s += buf;
}

static inline void append_dp4a_epilogue(std::string & s, const std::string & pfx,
                                        bool is_id, bool is_glu = false, bool has_bias_se = false,
                                        bool splitk4 = false, int splitk_lds_off = 0,
                                        bool is_geglu = false, bool is_hc_combine = false,
                                        bool is_glu_q8 = false) {
    s += pfx + "reduce:\n";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    if (splitk4) {
        char sk[1024];
        std::snprintf(sk, sizeof(sk),
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_lshl_b32 s32, s29, 4\n"
            "  v_mov_b32_e32 v32, s32\n"
            "  ds_store_b128 v32, v[1:4] offset:%d\n"
            "  s_mov_b32 exec_lo, s24\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  s_cmp_eq_u32 s29, 0\n"
            "  s_cbranch_scc0 %sexit\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_cbranch_execz %sexit\n"
            "  v_mov_b32_e32 v32, 0\n"
            "  ds_load_b128 v[5:8],   v32 offset:%d\n"
            "  ds_load_b128 v[9:12],  v32 offset:%d\n"
            "  ds_load_b128 v[13:16], v32 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v5\n"
            "  v_add_f32_e32 v2, v2, v6\n"
            "  v_add_f32_e32 v3, v3, v7\n"
            "  v_add_f32_e32 v4, v4, v8\n"
            "  v_add_f32_e32 v1, v1, v9\n"
            "  v_add_f32_e32 v2, v2, v10\n"
            "  v_add_f32_e32 v3, v3, v11\n"
            "  v_add_f32_e32 v4, v4, v12\n"
            "  v_add_f32_e32 v1, v1, v13\n"
            "  v_add_f32_e32 v2, v2, v14\n"
            "  v_add_f32_e32 v3, v3, v15\n"
            "  v_add_f32_e32 v4, v4, v16\n"
            "  s_mov_b32 exec_lo, s24\n",
            splitk_lds_off, pfx.c_str(), pfx.c_str(),
            splitk_lds_off + 16, splitk_lds_off + 32, splitk_lds_off + 48);
        s += sk;
    }
    if (is_hc_combine) {
        // Wave 0 has y[0..3] in v[1:4] on lane 0! Broadcast to lanes 0..3 (= 4 HC streams)
        // and directly execute dst_hc[h] = r_hc[h] + s2 * sigmoid(s1 * inj[h]) * y[0..3]!
        s += "  v_readfirstlane_b32 s24, v1\n"
             "  v_readfirstlane_b32 s25, v2\n"
             "  v_readfirstlane_b32 s26, v3\n"
             "  v_readfirstlane_b32 s27, v4\n"
             "  s_load_b128 s[36:39], s[0:1], 0x40      ; r_va[36:37], inj_va[38:39]\n"
             "  s_load_b64  s[40:41], s[0:1], 0x50      ; s1(40), s2(41)\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_lshl_b32   s32, s28, 2                ; r0 * 4\n"
             "  s_lshr_b32   s33, s28, 30\n"
             "  s_add_u32    s36, s36, s32\n"
             "  s_addc_u32   s37, s37, s33              ; r_va + r0*4\n"
             "  s_mov_b32    exec_lo, 0x0000000f        ; lanes 0..3 = HC streams 0..3\n"
             "  v_lshlrev_b32_e32 v5, 2, v0             ; h * 4\n"
             "  s_lshl_b32   s32, s17, 2                ; stream_bytes = N * 4\n"
             "  v_mul_lo_u32 v6, v0, s32                ; h * N * 4\n"
             "  global_load_b32  v7,      v5, s[38:39]  ; inj[h]\n"
             "  global_load_b128 v[8:11], v6, s[36:37]  ; r[r0..r0+3, h]\n"
             "  s_waitcnt vmcnt(0)\n"
             "  v_mul_f32_e32 v7, s40, v7\n"
             "  v_mul_f32_e32 v7, 0xbfb8aa3b, v7\n"
             "  v_exp_f32_e32 v7, v7\n"
             "  v_add_f32_e32 v7, 1.0, v7\n"
             "  v_rcp_f32_e32 v7, v7\n"
             "  v_mul_f32_e32 v7, s41, v7               ; w[h] = s2 * sigmoid(s1 * inj[h])\n"
             "  v_fmac_f32_e32 v8,  s24, v7\n"
             "  v_fmac_f32_e32 v9,  s25, v7\n"
             "  v_fmac_f32_e32 v10, s26, v7\n"
             "  v_fmac_f32_e32 v11, s27, v7\n"
             "  global_store_b128 v6, v[8:11], s[30:31]\n"
             + pfx + "exit:\n  s_endpgm\n.end_kernel\n";
        return;
    }
    if (is_glu && is_glu_q8) {
        // 8 waves x 2 GLU rows/wave = 16 consecutive rows/WG -> emit F32 + inline Q8_16 block!
        s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
             "  s_and_saveexec_b32 s24, vcc_lo\n"
             "  v_mul_f32_e32 v32, 0xbfb8aa3b, v1\n"
             "  v_mul_f32_e32 v33, 0xbfb8aa3b, v2\n"
             "  v_exp_f32_e32 v32, v32\n"
             "  v_exp_f32_e32 v33, v33\n"
             "  v_add_f32_e32 v32, 1.0, v32\n"
             "  v_add_f32_e32 v33, 1.0, v33\n"
             "  v_rcp_f32_e32 v32, v32\n"
             "  v_rcp_f32_e32 v33, v33\n"
             "  v_mul_f32_e32 v1,  v1,  v32\n"
             "  v_mul_f32_e32 v2,  v2,  v33\n"
             "  v_mul_f32_e32 v1,  v1,  v3\n"
             "  v_mul_f32_e32 v2,  v2,  v4\n"
             "  s_mov_b32 exec_lo, s24\n"
             "  s_branch " + pfx + "q8store\n";
        if (is_id) {
            s += pfx + "zero_out:\n"
                 "  v_mov_b32_e32 v1, 0\n"
                 "  v_mov_b32_e32 v2, 0\n";
        }
        s += pfx + "q8store:\n"
             "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
             "  s_and_saveexec_b32 s24, vcc_lo\n"
             "  v_mov_b32_e32 v32, 0\n"
             "  global_store_b64 v32, v[1:2], s[30:31]\n"
             "  s_lshl_b32    s32, s39, 3\n"
             "  v_mov_b32_e32 v32, s32\n"
             "  ds_store_b64  v32, v[1:2]\n"
             "  s_mov_b32 exec_lo, s24\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n"
             "  s_cmp_eq_u32 s39, 0\n"
             "  s_cbranch_scc0 " + pfx + "exit\n";
        if (is_id) {
            s += "  s_load_b128 s[44:47], s[0:1], 0x60      ; q8_va[44:45], q8_nb1(46), q8_nb2(47)\n"
                 "  s_waitcnt lgkmcnt(0)\n"
                 "  s_or_b32 s24, s44, s45\n"
                 "  s_cmp_eq_u32 s24, 0\n"
                 "  s_cbranch_scc1 " + pfx + "exit\n"
                 "  s_mul_i32    s32, s3, s46\n"
                 "  s_mul_hi_u32 s33, s3, s46\n"
                 "  s_add_u32    s44, s44, s32\n"
                 "  s_addc_u32   s45, s45, s33\n"
                 "  s_mul_i32    s32, s4, s47\n"
                 "  s_mul_hi_u32 s33, s4, s47\n"
                 "  s_add_u32    s44, s44, s32\n"
                 "  s_addc_u32   s45, s45, s33\n";
        } else {
            s += "  s_load_b64 s[44:45], s[0:1], 0x38       ; q8_va[44:45] in pad0/pad1!\n"
                 "  s_waitcnt lgkmcnt(0)\n"
                 "  s_or_b32 s24, s44, s45\n"
                 "  s_cmp_eq_u32 s24, 0\n"
                 "  s_cbranch_scc1 " + pfx + "exit\n"
                 "  s_lshr_b32   s46, s17, 4\n"
                 "  s_mul_i32    s46, s46, 24\n"
                 "  s_mul_i32    s32, s3,  s46\n"
                 "  s_mul_hi_u32 s33, s3,  s46\n"
                 "  s_add_u32    s44, s44, s32\n"
                 "  s_addc_u32   s45, s45, s33\n";
        }
        s += "  s_mov_b32    exec_lo, 0x0000ffff\n"
             "  v_lshlrev_b32_e32 v3, 2, v0\n"
             "  ds_load_b32  v4, v3\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_and_b32_e32 v5, 0x7fffffff, v4\n"
             "  v_mov_b32_e32 v6, v4\n";
        static const char * kSwizG[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwizG[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwizG[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += "  v_rcp_f32_e32     v7,  v5\n"
             "  v_mul_f32_e32     v7,  0x42fe0000, v7\n"
             "  v_cmp_lt_f32_e32  vcc_lo, 0, v5\n"
             "  v_cndmask_b32_e32 v7,  0, v7, vcc_lo\n"
             "  v_mul_f32_e32     v12, 0x3c010204, v5\n"
             "  v_mul_f32_e32     v13, 0x3e800000, v6\n"
             "  v_mul_f32_e32     v8,  v4, v7\n"
             "  v_rndne_f32_e32   v8,  v8\n"
             "  v_cvt_i32_f32_e32 v8,  v8\n"
             "  v_and_b32_e32     v8,  0xff, v8\n"
             "  ds_swizzle_b32    v9,  v8 offset:0x041f\n"
             "  ds_swizzle_b32    v10, v8 offset:0x081f\n"
             "  ds_swizzle_b32    v11, v8 offset:0x0c1f\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_mul_i32         s24, s2, 24\n"
             "  v_mov_b32_e32     v14, s24\n"
             "  v_and_b32_e32     v15, 3, v0\n"
             "  v_cmp_eq_u32_e32  vcc_lo, 0, v15\n"
             "  s_and_saveexec_b32 s25, vcc_lo\n"
             "  v_lshl_or_b32     v8,  v9,  8,  v8\n"
             "  v_lshl_or_b32     v8,  v10, 16, v8\n"
             "  v_lshl_or_b32     v8,  v11, 24, v8\n"
             "  v_add_nc_u32_e32  v15, v14, v0\n"
             "  global_store_b32  v15, v8, s[44:45]\n"
             "  s_mov_b32         exec_lo, s25\n"
             "  v_cmp_eq_u32_e32  vcc_lo, 0, v0\n"
             "  s_and_saveexec_b32 s25, vcc_lo\n"
             "  global_store_b64  v14, v[12:13], s[44:45] offset:16\n"
             "  s_mov_b32         exec_lo, s25\n"
             + pfx + "exit:\n  s_endpgm\n.end_kernel\n";
        return;
    }
    if (is_glu) {
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
)ASM";
        if (is_geglu) {
            // GEGLU(g, u) = (g / (1 + exp(-2*sqrt(2/pi)*(g + 0.044715*g^3)))) * u
            // -2*sqrt(2/pi)*log2(e) = -2.3022081f (0xc0135761), 0.044715f (0x3d372713)
            s += R"ASM(  v_mul_f32_e32 v32, v1, v1
  v_mul_f32_e32 v33, v2, v2
  v_mul_f32_e32 v32, v32, v1
  v_mul_f32_e32 v33, v33, v2
  v_fma_f32     v32, 0x3d372713, v32, v1
  v_fma_f32     v33, 0x3d372713, v33, v2
  v_mul_f32_e32 v32, 0xc0135761, v32
  v_mul_f32_e32 v33, 0xc0135761, v33
  v_exp_f32_e32 v32, v32
  v_exp_f32_e32 v33, v33
  v_add_f32_e32 v32, 1.0, v32
  v_add_f32_e32 v33, 1.0, v33
  v_rcp_f32_e32 v32, v32
  v_rcp_f32_e32 v33, v33
  v_mul_f32_e32 v1,  v1,  v32
  v_mul_f32_e32 v2,  v2,  v33
  v_mul_f32_e32 v1,  v1,  v3
  v_mul_f32_e32 v2,  v2,  v4
)ASM";
        } else {
            s += R"ASM(  ; SwiGLU(g0, u0) = (g0 / (1 + exp(-g0))) * u0 -> v1; same for (g1, u1) -> v2
  v_mul_f32_e32 v32, 0xbfb8aa3b, v1
  v_mul_f32_e32 v33, 0xbfb8aa3b, v2
  v_exp_f32_e32 v32, v32
  v_exp_f32_e32 v33, v33
  v_add_f32_e32 v32, 1.0, v32
  v_add_f32_e32 v33, 1.0, v33
  v_rcp_f32_e32 v32, v32
  v_rcp_f32_e32 v33, v33
  v_mul_f32_e32 v1,  v1,  v32
  v_mul_f32_e32 v2,  v2,  v33
  v_mul_f32_e32 v1,  v1,  v3
  v_mul_f32_e32 v2,  v2,  v4
)ASM";
        }
        s += R"ASM(  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_branch )ASM" + pfx + R"ASM(exit
)ASM";
        if (is_id) {
            s += pfx + R"ASM(zero_out:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:4
)ASM";
        }
        s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
        return;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
)ASM";
    if (has_bias_se) {
        s += "  s_cmp_eq_u32  s48, 0\n"
             "  s_cbranch_scc1 " + pfx + "no_badd\n"
             "  v_mov_b32_e32 v33, 0\n"
             "  v_mov_b32_e32 v34, 0\n"
             "  v_mov_b32_e32 v35, 0\n"
             "  v_mov_b32_e32 v36, 0\n"
             "  global_load_b32 v33, v32, s[44:45]\n"
             "  s_cmp_lt_u32  s25, 2\n"
             "  s_cbranch_scc1 " + pfx + "bwait\n"
             "  global_load_b32 v34, v32, s[44:45] offset:4\n"
             "  s_cmp_lt_u32  s25, 3\n"
             "  s_cbranch_scc1 " + pfx + "bwait\n"
             "  global_load_b32 v35, v32, s[44:45] offset:8\n"
             "  s_cmp_lt_u32  s25, 4\n"
             "  s_cbranch_scc1 " + pfx + "bwait\n"
             "  global_load_b32 v36, v32, s[44:45] offset:12\n"
             + pfx + "bwait:\n"
             "  s_waitcnt vmcnt(0)\n"
             "  v_add_f32_e32 v1, v1, v33\n"
             "  v_add_f32_e32 v2, v2, v34\n"
             "  v_add_f32_e32 v3, v3, v35\n"
             "  v_add_f32_e32 v4, v4, v36\n"
             + pfx + "no_badd:\n";
    }
    s += R"ASM(  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v4, s[30:31] offset:12
  s_branch )ASM" + pfx + R"ASM(exit
)ASM";
    if (is_id) {
        s += pfx + R"ASM(zero_out:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
)ASM";
        if (splitk4) {
            s += "  s_cmp_eq_u32 s39, 0\n  s_cbranch_scc0 " + pfx + "exit\n";
        }
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:12
)ASM";
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// 1. Q4_K & Q5_K x Q8_16 DP4A wave32 matvec (4 rows/wave, ZERO quantize ops!)
//    v5 = x_lo_qs_off, v40 = x_lo_ds_off (x_hi = offset:48 on both!)
//    Advance per 256-elem block: x += 384 (16 * 24 B), w += 144 (Q4_K) or 176 (Q5_K)
// =============================================================================
static inline void append_mul_mat_w32_q45_K_dp4a(std::string & s, const char * name,
                                                 bool is_q5, bool is_id, bool wg128,
                                                 bool is_glu = false, bool has_bias_se = false,
                                                 bool is_geglu = false, bool is_hc_combine = false,
                                                 bool is_glu_q8 = false) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128 && !is_glu_q8;
    const int blk_bytes = is_q5 ? 176 : 144;
    const int qs_base   = is_q5 ? 48  : 16;
    s += "\n.kernel "; s += name; s += "\n";

    if (!is_q5) {
        // 16-lane global_load_b128 Q4_K DP4A (2 superblocks/wave, 4 rows/wave, 64 VGPRs = full 32 waves/CU):
        // 2x K-unrolled ping-pong software-pipelined qloop4 (ZERO memory bubbles!), ZERO ds_bpermute,
        // ZERO SMEM K$ loads, ZERO lgkmcnt stalls, ZERO v_cmp/exec-mask in main loops!
        append_dp4a_prologue(s, pfx, is_id, wg128, 64, 56, is_glu, has_bias_se, 0, false, splitk4, is_hc_combine, is_glu_q8);
        const int k_step = splitk4 ? 8 : 2;
        if (splitk4) {
            append_dp4a_splitk4_ptr_offset(s, 288, 768);
        }
        {
            char setup[2048];
            std::snprintf(setup, sizeof(setup),
                "  v_lshrrev_b32_e32 v18, 4,  v0           ; hw  = lane >> 4 (0 or 1)\n"
                "  v_and_b32_e32     v19, 15, v0           ; l16 = lane & 15 (0..15, 1-to-1 with Q8_16 blk!)\n"
                "  v_lshrrev_b32_e32 v28, 1,  v19          ; sub = l16 >> 1  (0..7)\n"
                "  v_and_b32_e32     v29, 1,  v19          ; half = l16 & 1  (0 or 1)\n"
                "  v_lshrrev_b32_e32 v30, 1,  v28          ; g   = sub >> 1  (0..3)\n"
                "  v_and_b32_e32     v31, 1,  v28\n"
                "  v_lshlrev_b32_e32 v31, 2,  v31          ; nibble_sh = (sub & 1) * 4 (0 or 4)\n"
                "  v_and_b32_e32     v9,  3,  v28\n"
                "  v_lshlrev_b32_e32 v9,  3,  v9           ; sh8  = (sub & 3) * 8 (0, 8, 16, 24)\n"
                "  v_lshrrev_b32_e32 v20, 2,  v28          ; sub_ge4 = (sub >= 4) ? 1 : 0\n"
                "  v_lshl_add_u32    v10, v20, 1, v9       ; sh8h = sh8 + (sub >= 4 ? 2 : 0)\n"
                "  v_lshl_add_u32    v11, v20, 2, v9       ; sh8m = sh8 + (sub >= 4 ? 4 : 0)\n"
                "  v_mul_lo_u32      v21, v18, 384         ; hw * 384\n"
                "  v_mul_lo_u32      v22, v19, 24          ; l16 * 24\n"
                "  v_add_nc_u32_e32  v5,  v21, v22         ; x_qs_off = hw*384 + l16*24 (b128!)\n"
                "  v_add_nc_u32_e32  v6,  16,  v5          ; x_ds_off = x_qs_off + 16   (b64!)\n"
                "  v_mul_lo_u32      v7,  v18, 144         ; hdr_off  = hw * 144        (b128!)\n"
                "  v_lshlrev_b32_e32 v30, 5,  v30          ; g * 32\n"
                "  v_lshlrev_b32_e32 v29, 4,  v29          ; half * 16\n"
                "  v_add_nc_u32_e32  v8,  16, v30\n"
                "  v_add_nc_u32_e32  v8,  v8, v29\n"
                "  v_add_nc_u32_e32  v8,  v7, v8           ; qs_off = hw*144 + 16 + g*32 + half*16 (b128!)\n"
                "  s_mov_b32         vcc_lo, 0x00ff00ff    ; constant mask: sub < 4 (l16 < 8)\n"
                "  %s\n"
                "  s_add_u32         s26, s25, 1\n"
                "  s_add_u32         s27, s26, %d\n",
                splitk4 ? "s_lshl_b32        s25, s29, 1" : "s_mov_b32         s25, 0",
                k_step);
            s += setup;
        }
        auto emit_b128_row = [&](int r, int h, int q, int xq0, int xd, int xs, int wait_vm, bool scale_xs) {
            char rb[2048];
            int pos = 0;
            pos += std::snprintf(rb + pos, sizeof(rb) - (size_t)pos,
                "  s_waitcnt vmcnt(%d)\n", wait_vm);
            if (scale_xs) {
                pos += std::snprintf(rb + pos, sizeof(rb) - (size_t)pos,
                    "  v_mul_f32_e32     v%d, 0xc0800000, v%d\n", xs, xs);
            }
            pos += std::snprintf(rb + pos, sizeof(rb) - (size_t)pos,
                "  v_cndmask_b32_e32 v18, v%d, v%d, vcc_lo\n"
                "  v_cndmask_b32_e32 v19, v%d, v%d, vcc_lo\n"
                "  v_lshrrev_b32_e32 v18, v9,  v18\n"
                "  v_lshrrev_b32_e32 v19, v11, v19\n"
                "  v_and_b32_e32     v18, 15,  v18\n"
                "  v_and_b32_e32     v19, 15,  v19\n"
                "  v_lshrrev_b32_e32 v28, v10, v%d\n"
                "  v_lshrrev_b32_e32 v29, v10, v%d\n"
                "  v_and_b32_e32     v28, 48,  v28\n"
                "  v_and_b32_e32     v29, 48,  v29\n"
                "  v_or_b32_e32      v18, v18, v28\n"
                "  v_or_b32_e32      v19, v19, v29\n"
                "  v_cvt_f32_u32_e32 v18, v18\n"
                "  v_cvt_f32_u32_e32 v19, v19\n"
                "  v_lshrrev_b32_e32 v28, 16,  v%d\n"
                "  v_and_b32_e32     v29, 0xffff, v%d\n"
                "  v_cvt_f32_f16_e32 v29, v29\n"
                "  v_cvt_f32_f16_e32 v28, v28\n"
                "  v_mul_f32_e32     v18, v29, v18\n"
                "  v_mul_f32_e32     v19, v28, v19\n"
                "  v_mul_f32_e32     v18, v18, v%d\n"
                "  v_fmac_f32_e32    v%d, v19, v%d\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, v30 neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, v30 neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, v30 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v30, v30\n"
                "  v_fmac_f32_e32    v%d, v18, v30\n",
                h + 3, h + 1, h + 3, h + 2,
                h + 1, h + 2, h, h, xd, r + 1, xs,
                q, xq0, q + 1, xq0 + 1, q + 2, xq0 + 2, q + 3, xq0 + 3, r + 1);
            s += rb;
        };
        auto emit_b128_body = [&]() {
            s += "  global_load_b128 v[12:15], v5, s[34:35]\n"
                 "  global_load_b64  v[16:17], v6, s[34:35]\n"
                 "  global_load_b128 v[20:23], v7, s[8:9]\n"
                 "  global_load_b128 v[24:27], v8, s[8:9]\n"
                 "  global_load_b128 v[32:35], v7, s[10:11]\n"
                 "  global_load_b128 v[36:39], v8, s[10:11]\n"
                 "  global_load_b128 v[40:43], v7, s[12:13]\n"
                 "  global_load_b128 v[44:47], v8, s[12:13]\n"
                 "  global_load_b128 v[48:51], v7, s[14:15]\n"
                 "  global_load_b128 v[52:55], v8, s[14:15]\n";
            emit_b128_row(0, 20, 24, 12, 16, 17, 6, true);
            emit_b128_row(1, 32, 36, 12, 16, 17, 4, false);
            emit_b128_row(2, 40, 44, 12, 16, 17, 2, false);
            emit_b128_row(3, 48, 52, 12, 16, 17, 0, false);
        };

        // 2x K-unrolled ping-pong software-pipelined loop (4 superblocks/wave/iter!)
        const int x_off_b = 384 * k_step;
        const int w_off_b = 144 * k_step;
        s += pfx + "qloop4:\n"
             "  s_cmp_lt_u32 s27, s16\n"
             "  s_cbranch_scc0 " + pfx + "qloop2\n"
             "  global_load_b128 v[12:15], v5, s[34:35]\n"
             "  global_load_b64  v[16:17], v6, s[34:35]\n"
             "  global_load_b128 v[20:23], v7, s[8:9]\n"
             "  global_load_b128 v[24:27], v8, s[8:9]\n"
             "  global_load_b128 v[32:35], v7, s[10:11]\n"
             "  global_load_b128 v[36:39], v8, s[10:11]\n"
             "  global_load_b128 v[40:43], v7, s[12:13]\n"
             "  global_load_b128 v[44:47], v8, s[12:13]\n"
             "  global_load_b128 v[48:51], v7, s[14:15]\n"
             "  global_load_b128 v[52:55], v8, s[14:15]\n";
        emit_b128_row(0, 20, 24, 12, 16, 17, 6, true);
        emit_b128_row(1, 32, 36, 12, 16, 17, 4, false);
        {
            char pb[512];
            std::snprintf(pb, sizeof(pb),
                "  global_load_b128 v[56:59], v5, s[34:35] offset:%d\n"
                "  global_load_b64  v[60:61], v6, s[34:35] offset:%d\n"
                "  global_load_b128 v[20:23], v7, s[8:9]   offset:%d\n"
                "  global_load_b128 v[24:27], v8, s[8:9]   offset:%d\n"
                "  global_load_b128 v[32:35], v7, s[10:11] offset:%d\n"
                "  global_load_b128 v[36:39], v8, s[10:11] offset:%d\n",
                x_off_b, x_off_b, w_off_b, w_off_b, w_off_b, w_off_b);
            s += pb;
        }
        emit_b128_row(2, 40, 44, 12, 16, 17, 8, false);
        {
            char pb2[256];
            std::snprintf(pb2, sizeof(pb2),
                "  global_load_b128 v[40:43], v7, s[12:13] offset:%d\n"
                "  global_load_b128 v[44:47], v8, s[12:13] offset:%d\n",
                w_off_b, w_off_b);
            s += pb2;
        }
        emit_b128_row(3, 48, 52, 12, 16, 17, 8, false);
        {
            char pb3[256];
            std::snprintf(pb3, sizeof(pb3),
                "  global_load_b128 v[48:51], v7, s[14:15] offset:%d\n"
                "  global_load_b128 v[52:55], v8, s[14:15] offset:%d\n",
                w_off_b, w_off_b);
            s += pb3;
        }
        emit_b128_row(0, 20, 24, 56, 60, 61, 6, true);
        emit_b128_row(1, 32, 36, 56, 60, 61, 4, false);
        emit_b128_row(2, 40, 44, 56, 60, 61, 2, false);
        emit_b128_row(3, 48, 52, 56, 60, 61, 0, false);
        {
            char adv4[512];
            std::snprintf(adv4, sizeof(adv4),
                "  v_add_nc_u32_e32 v5,  %d, v5\n"
                "  v_add_nc_u32_e32 v6,  %d, v6\n"
                "  v_add_nc_u32_e32 v7,  %d, v7\n"
                "  v_add_nc_u32_e32 v8,  %d, v8\n"
                "  s_add_u32        s25, s25, %d\n"
                "  s_add_u32        s26, s26, %d\n"
                "  s_add_u32        s27, s27, %d\n"
                "  s_branch %sqloop4\n\n",
                2 * x_off_b, 2 * x_off_b, 2 * w_off_b, 2 * w_off_b,
                2 * k_step, 2 * k_step, 2 * k_step, pfx.c_str());
            s += adv4;
        }

        s += pfx + "qloop2:\n"
             "  s_cmp_lt_u32 s26, s16\n"
             "  s_cbranch_scc0 " + pfx + "qtail1\n";
        emit_b128_body();
        {
            char adv[1024];
            std::snprintf(adv, sizeof(adv),
                "  v_add_nc_u32_e32 v5,  %d, v5\n"
                "  v_add_nc_u32_e32 v6,  %d, v6\n"
                "  v_add_nc_u32_e32 v7,  %d, v7\n"
                "  v_add_nc_u32_e32 v8,  %d, v8\n"
                "  s_add_u32        s25, s25, %d\n"
                "  s_add_u32        s26, s26, %d\n"
                "  s_branch %sqloop2\n\n"
                "%sqtail1:\n"
                "  s_cmp_lt_u32 s25, s16\n"
                "  s_cbranch_scc0 %sreduce\n"
                "  s_mov_b32 exec_lo, 0x0000ffff\n",
                x_off_b, x_off_b, w_off_b, w_off_b,
                k_step, k_step, pfx.c_str(), pfx.c_str(), pfx.c_str());
            s += adv;
        }
        emit_b128_body();
        s += "  s_mov_b32 exec_lo, 0xffffffff\n";
        append_dp4a_epilogue(s, pfx, is_id, is_glu, has_bias_se, splitk4, 0, is_geglu, is_hc_combine, is_glu_q8);
        return;
    }

    // Unified 16-lane global_load_b64 Q5_K x Q8_16 DP4A: 2 superblocks/wave
    // (8 superblocks = 2048 elems = 1408 B contiguous per row/iter with 4-wave Split-K!).
    append_dp4a_prologue(s, pfx, is_id, wg128, is_q5 ? 60 : 48, 48, is_glu, has_bias_se, 0, false, splitk4, is_hc_combine, is_glu_q8);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 2 * blk_bytes, 768);
    }
    const int k_step = splitk4 ? 8 : 2;
    {
        char gbuf[2048];
        std::snprintf(gbuf, sizeof(gbuf),
            "  v_lshrrev_b32_e32 v47, 4,  v0           ; hw = lane >> 4 (0 or 1)\n"
            "  v_and_b32_e32     v42, 15, v0           ; l16 = lane & 15 (0..15)\n"
            "  v_lshrrev_b32_e32 v7,  2,  v42          ; g = l16 >> 2 (0..3)\n"
            "  v_and_b32_e32     v6,  1,  v7\n"
            "  v_lshlrev_b32_e32 v6,  4,  v6           ; sh = (g & 1) * 16\n"
            "  v_and_b32_e32     v43, 3,  v42          ; sub = l16 & 3 (0..3)\n"
            "  v_lshrrev_b32_e32 v44, 1,  v43          ; sub >> 1 (0..1)\n"
            "  v_lshlrev_b32_e32 v45, 2,  v7           ; g * 4\n"
            "  v_add_nc_u32_e32  v44, v45, v44         ; b_lo (0..15)\n"
            "  v_mul_lo_u32      v44, v44, 24          ; b_lo * 24\n"
            "  v_mul_lo_u32      v45, v47, 384         ; hw * 384\n"
            "  v_add_nc_u32_e32  v44, v45, v44         ; hw*384 + b_lo*24\n"
            "  v_and_b32_e32     v45, 1,  v43\n"
            "  v_lshlrev_b32_e32 v45, 3,  v45          ; (sub & 1) * 8\n"
            "  v_add_nc_u32_e32  v5,  v44, v45         ; x_lo_qs_off (b64!)\n"
            "  v_add_nc_u32_e32  v40, 16,  v44         ; x_lo_ds_off (b64!)\n"
            "  v_mul_lo_u32      v45, v47, %d          ; hw * blk_bytes\n"
            "  v_lshlrev_b32_e32 v41, 2,  v43          ; (lane & 3) * 4\n"
            "  v_add_nc_u32_e32  v41, v45, v41         ; hdr_off\n"
            "  v_lshlrev_b32_e32 v8,  3,  v42          ; l16 * 8\n"
            "  v_add_nc_u32_e32  v8,  %d,  v8\n"
            "  v_add_nc_u32_e32  v8,  v45, v8          ; qs_off (b64!)\n",
            blk_bytes, qs_base);
        s += gbuf;
    }
    if (is_q5) {
        s += R"ASM(  v_lshlrev_b32_e32 v56, 3,  v43          ; sub * 8
  v_add_nc_u32_e32  v56, 16, v56
  v_add_nc_u32_e32  v56, v45, v56         ; qh_off = hw*176 + 16 + sub*8 (b64!)
  v_lshlrev_b32_e32 v57, 1,  v7           ; qh_sh0 = 2 * g
  v_add_nc_u32_e32  v58, 1,  v57          ; qh_sh1 = 2 * g + 1
)ASM";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v42, 6,  v47          ; hw * 64 (bpermute addr for lane 0/16)
  v_add_nc_u32_e32  v43, 4,  v42          ; lane 1/17
  v_add_nc_u32_e32  v44, 8,  v42          ; lane 2/18
  v_add_nc_u32_e32  v45, 12, v42          ; lane 3/19
)ASM";
    if (splitk4) {
        s += "  s_lshl_b32        s25, s29, 1\n"
             "  v_add_nc_u32_e32  v46, s25, v47\n";
    } else {
        s += "  s_mov_b32         s25, 0\n"
             "  v_mov_b32_e32     v46, v47\n";
    }
    s += pfx + "qloop:\n"
         "  s_cmp_lt_u32  s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v46\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "qnext\n"
         "  global_load_b64  v[12:13], v5,  s[34:35]\n"
         "  global_load_b64  v[14:15], v5,  s[34:35] offset:48\n"
         "  global_load_b64  v[16:17], v40, s[34:35]\n"
         "  global_load_b64  v[18:19], v40, s[34:35] offset:48\n"
         "  global_load_b32  v9,       v41, s[8:9]\n"
         "  global_load_b32  v10,      v41, s[10:11]\n"
         "  global_load_b32  v11,      v41, s[12:13]\n"
         "  global_load_b32  v31,      v41, s[14:15]\n";
    if (is_q5) {
        s += "  global_load_b64  v[48:49], v56, s[8:9]\n"
             "  global_load_b64  v[50:51], v56, s[10:11]\n"
             "  global_load_b64  v[52:53], v56, s[12:13]\n"
             "  global_load_b64  v[54:55], v56, s[14:15]\n";
    }
    s += "  global_load_b64  v[20:21], v8,  s[8:9]\n"
         "  global_load_b64  v[22:23], v8,  s[10:11]\n"
         "  global_load_b64  v[24:25], v8,  s[12:13]\n"
         "  global_load_b64  v[26:27], v8,  s[14:15]\n";

    const int hvgpr[4] = { 9, 10, 11, 31 };
    const int wwait[4] = { 3, 2, 1, 0 };
    for (int r = 0; r < 4; ++r) {
        int hv = hvgpr[r];
        int q0 = 20 + r * 2;
        int q1 = q0 + 1;
        int h0 = 48 + r * 2;
        int h1 = h0 + 1;
        char buf[4096];
        int pos = 0;
        pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
            "  s_waitcnt vmcnt(%d)\n"
            "  ds_bpermute_b32   v32, v42, v%d\n"
            "  ds_bpermute_b32   v28, v43, v%d\n"
            "  ds_bpermute_b32   v29, v44, v%d\n"
            "  ds_bpermute_b32   v30, v45, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshrrev_b32_e32 v33, 16, v32\n"
            "  v_and_b32_e32     v32, 0xffff, v32\n"
            "  v_cvt_f32_f16_e32 v32, v32\n"
            "  v_cvt_f32_f16_e32 v33, v33\n"
            "  v_lshrrev_b32_e32 v28, v6, v28\n"
            "  v_lshrrev_b32_e32 v29, v6, v29\n"
            "  v_lshrrev_b32_e32 v30, v6, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v7\n"
            "  v_and_b32_e32     v34, 63, v28\n"
            "  v_and_b32_e32     v35, 63, v29\n"
            "  v_bfe_u32         v36, v28, 8, 6\n"
            "  v_bfe_u32         v37, v29, 8, 6\n"
            "  v_and_b32_e32     v38, 15, v30\n"
            "  v_bfe_u32         v39, v28, 6, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 4, 4\n"
            "  v_bfe_u32         v39, v29, 6, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 8, 4\n"
            "  v_bfe_u32         v39, v28, 14, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 12, 4\n"
            "  v_bfe_u32         v39, v29, 14, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_cvt_f32_u32_e32 v36, v36\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_mul_f32_e32     v34, v32, v34\n"
            "  v_mul_f32_e32     v35, v33, v35\n"
            "  v_mul_f32_e32     v36, v32, v36\n"
            "  v_mul_f32_e32     v37, v33, v37\n"
            "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n",
            wwait[r], hv, hv, hv, hv, q0);
        if (is_q5) {
            pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                "  v_lshrrev_b32_e32 v39, v57, v%d\n"
                "  v_and_b32_e32     v39, 0x01010101, v39\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n", h0);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
            "  v_dot4_i32_iu8    v28, v38, v12, 0   neg_lo:[0,1,0]\n"
            "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n", q1);
        if (is_q5) {
            pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                "  v_lshrrev_b32_e32 v39, v57, v%d\n"
                "  v_and_b32_e32     v39, 0x01010101, v39\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n", h1);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
            "  v_dot4_i32_iu8    v28, v38, v13, v28 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v28, v28\n"
            "  v_mul_f32_e32     v34, v34, v16\n"
            "  v_fmac_f32_e32    v%d, v34, v28\n"
            "  v_lshrrev_b32_e32 v38, 4, v%d\n"
            "  v_and_b32_e32     v38, 0x0f0f0f0f, v38\n", r + 1, q0);
        if (is_q5) {
            pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                "  v_lshrrev_b32_e32 v39, v58, v%d\n"
                "  v_and_b32_e32     v39, 0x01010101, v39\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n", h0);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
            "  v_dot4_i32_iu8    v29, v38, v14, 0   neg_lo:[0,1,0]\n"
            "  v_lshrrev_b32_e32 v38, 4, v%d\n"
            "  v_and_b32_e32     v38, 0x0f0f0f0f, v38\n", q1);
        if (is_q5) {
            pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                "  v_lshrrev_b32_e32 v39, v58, v%d\n"
                "  v_and_b32_e32     v39, 0x01010101, v39\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n", h1);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
            "  v_dot4_i32_iu8    v29, v38, v15, v29 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v29, v29\n"
            "  v_mul_f32_e32     v36, v36, v18\n"
            "  v_fmac_f32_e32    v%d, v36, v29\n"
            "  v_mul_f32_e32     v38, v35, v17\n"
            "  v_fmac_f32_e32    v38, v37, v19\n"
            "  v_add_f32_e32     v38, v38, v38\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n", r + 1, r + 1, r + 1);
        s += buf;
    }
    char q45adv[448];
    if (is_q5) {
        std::snprintf(q45adv, sizeof(q45adv),
            "%sqnext:\n"
            "  s_mov_b32         exec_lo, s24\n"
            "  v_add_nc_u32_e32  v46, %d, v46\n"
            "  v_add_nc_u32_e32  v41, %d, v41\n"
            "  v_add_nc_u32_e32  v56, %d, v56\n"
            "  v_add_nc_u32_e32  v8,  %d, v8\n"
            "  v_add_nc_u32_e32  v5,  %d, v5\n"
            "  v_add_nc_u32_e32  v40, %d, v40\n"
            "  s_add_u32         s25, s25, %d\n"
            "  s_branch %sqloop\n\n",
            pfx.c_str(), k_step, blk_bytes * k_step, blk_bytes * k_step, blk_bytes * k_step,
            384 * k_step, 384 * k_step, k_step, pfx.c_str());
    } else {
        std::snprintf(q45adv, sizeof(q45adv),
            "%sqnext:\n"
            "  s_mov_b32         exec_lo, s24\n"
            "  v_add_nc_u32_e32  v46, %d, v46\n"
            "  v_add_nc_u32_e32  v41, %d, v41\n"
            "  v_add_nc_u32_e32  v8,  %d, v8\n"
            "  v_add_nc_u32_e32  v5,  %d, v5\n"
            "  v_add_nc_u32_e32  v40, %d, v40\n"
            "  s_add_u32         s25, s25, %d\n"
            "  s_branch %sqloop\n\n",
            pfx.c_str(), k_step, blk_bytes * k_step, blk_bytes * k_step,
            384 * k_step, 384 * k_step, k_step, pfx.c_str());
    }
    s += q45adv;
    append_dp4a_epilogue(s, pfx, is_id, is_glu, has_bias_se, splitk4, 0, is_geglu, is_hc_combine, is_glu_q8);
}

// =============================================================================
// 2. 16-lane global_load_b64 Q6_K x Q8_16 DP4A wave32 matvec (2 superblocks/wave,
//    8 superblocks = 1680 B/row/iter with 4-wave Split-K, ZERO v_readlane/bpermute!)
// =============================================================================
static inline void append_mul_mat_w32_q6_K_dp4a(std::string & s, const char * name,
                                                bool is_id, bool wg128,
                                                bool is_glu = false) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    const int k_step = splitk4 ? 8 : 2;
    s += "\n.kernel "; s += name; s += "\n";
    // 64 VGPRs (rounds to 72 on GFX11 = FULL 16 waves/SIMD occupancy!):
    //   2-phase X double-buffering (X0=v[12:19], X1=v[56:63]) + 4 ring-buffered W row slots
    //   keeps 8..12 global loads continuously in flight across K-loop iterations with ZERO
    //   vmcnt(0) stalls in the fast path, SALU base-pointer advance, and zero-literal qh unpack!
    append_dp4a_prologue(s, pfx, is_id, wg128, 64, 48, is_glu, false, 0, false, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 420, 768);
    }

    s += R"ASM(  v_lshrrev_b32_e32 v47, 4,  v0           ; hw = lane >> 4 (0 or 1)
  v_and_b32_e32     v42, 15, v0           ; l16 = lane & 15 (0..15)
  v_lshrrev_b32_e32 v43, 3,  v42          ; h = l16 >> 3 (0 or 1)
  v_bfe_u32         v44, v42, 2, 1        ; sub = (l16 >> 2) & 1 (0 or 1)
  v_and_b32_e32     v45, 3,  v42          ; l2 = l16 & 3 (0..3)
  v_lshlrev_b32_e32 v20, 3,  v43          ; h * 8
  v_lshlrev_b32_e32 v21, 1,  v44          ; sub * 2
  v_lshrrev_b32_e32 v22, 1,  v45          ; l2 >> 1
  v_add_nc_u32_e32  v20, v20, v21
  v_add_nc_u32_e32  v20, v20, v22         ; b_lo (0..15)
  v_mul_lo_u32      v21, v20, 24          ; b_lo * 24
  v_mul_lo_u32      v22, v47, 384         ; hw * 384
  v_add_nc_u32_e32  v21, v22, v21         ; hw*384 + b_lo*24
  v_and_b32_e32     v22, 1,  v45
  v_lshlrev_b32_e32 v22, 3,  v22          ; (l2 & 1) * 8
  v_add_nc_u32_e32  v5,  v21, v22         ; x_lo_qs_off (b64!)
  v_add_nc_u32_e32  v40, 16,  v21         ; x_lo_ds_off (b64!)

  v_mul_lo_u32      v21, v47, 210         ; hw * 210
  v_lshlrev_b32_e32 v7,  3,  v42          ; l16 * 8
  v_add_nc_u32_e32  v7,  v21, v7          ; ql_off = hw*210 + l16*8 (b64!)
  v_lshlrev_b32_e32 v8,  5,  v43          ; h * 32
  v_lshlrev_b32_e32 v22, 3,  v45          ; l2 * 8
  v_add_nc_u32_e32  v8,  v8,  v22
  v_add_nc_u32_e32  v8,  128, v8
  v_add_nc_u32_e32  v8,  v21, v8          ; qh_off = hw*210 + 128 + h*32 + l2*8 (b64!)
  v_lshlrev_b32_e32 v6,  3,  v43          ; h * 8
  v_add_nc_u32_e32  v6,  192, v6
  v_add_nc_u32_e32  v6,  v21, v6          ; sc_off = hw*210 + 192 + h*8 (b64: sc[0..3] & sc[4..7]!)
  v_and_b32_e32     v9,  3,  v20
  v_lshlrev_b32_e32 v9,  3,  v9           ; sc_bit_off = (b_lo & 3) * 8 (0, 8, 16, 24)
  v_add_nc_u32_e32  v41, 208, v21         ; d_off  = hw*210 + 208 (u16!)
  v_lshlrev_b32_e32 v10, 1,  v44          ; qh_sh0 = sub * 2 (0 or 2; hi qh stays in bits 4..5!)
  s_mov_b32         s36, 0x03030303       ; lo qh 2-bit mask
  s_mov_b32         s37, 0x0f0f0f0f       ; ql 4-bit mask
  s_mov_b32         s38, 0x30303030       ; hi qh 2-bit mask (pre-aligned!)
  s_mov_b32         s44, 0xc2800000       ; -64.0f (Q8_16 sum factor)
)ASM";
    if (splitk4) {
        s += "  s_lshl_b32        s25, s29, 1\n";
    } else {
        s += "  s_mov_b32         s25, 0\n";
    }

    static const char * kQ6Ptr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    auto emit_q6_x_ld = [&](int xb) {
        char ld[256];
        std::snprintf(ld, sizeof(ld),
            "  global_load_b64  v[%d:%d], v5,  s[34:35]\n"
            "  global_load_b64  v[%d:%d], v5,  s[34:35] offset:96\n"
            "  global_load_b64  v[%d:%d], v40, s[34:35]\n"
            "  global_load_b64  v[%d:%d], v40, s[34:35] offset:96\n",
            xb, xb+1, xb+2, xb+3, xb+4, xb+5, xb+6, xb+7);
        s += ld;
    };
    auto emit_q6_row_ld = [&](int r) {
        char ld[384];
        std::snprintf(ld, sizeof(ld),
            "  global_load_u16  v%d,      v41, %s\n"
            "  global_load_b64  v[%d:%d], v6,  %s\n"
            "  global_load_b64  v[%d:%d], v8,  %s\n"
            "  global_load_b64  v[%d:%d], v7,  %s\n",
            28 + r, kQ6Ptr[r],
            32 + 2*r, 33 + 2*r, kQ6Ptr[r],
            48 + 2*r, 49 + 2*r, kQ6Ptr[r],
            20 + 2*r, 21 + 2*r, kQ6Ptr[r]);
        s += ld;
    };
    auto emit_q6_adv_ptrs = [&]() {
        char adv[384];
        std::snprintf(adv, sizeof(adv),
            "  s_add_u32  s8,  s8,  %d\n  s_addc_u32 s9,  s9,  0\n"
            "  s_add_u32  s10, s10, %d\n  s_addc_u32 s11, s11, 0\n"
            "  s_add_u32  s12, s12, %d\n  s_addc_u32 s13, s13, 0\n"
            "  s_add_u32  s14, s14, %d\n  s_addc_u32 s15, s15, 0\n"
            "  s_add_u32  s34, s34, %d\n  s_addc_u32 s35, s35, 0\n"
            "  s_add_u32  s25, s25, %d\n",
            210 * k_step, 210 * k_step, 210 * k_step, 210 * k_step,
            384 * k_step, k_step);
        s += adv;
    };
    auto emit_q6_row_comp = [&](int r, int xb) {
        int vd = 28 + r, vsl = 32 + 2*r, vsh = 33 + 2*r;
        int ql0 = 20 + 2*r, ql1 = 21 + 2*r, qh0 = 48 + 2*r, qh1 = 49 + 2*r;
        char buf[2048];
        int pos = 0;
        if (r == 0) {
            pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                "  v_mul_f32_e32    v%d, s44, v%d\n"
                "  v_mul_f32_e32    v%d, s44, v%d\n",
                xb + 5, xb + 5, xb + 7, xb + 7);
        }
        pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
            "  v_cvt_f32_f16_e32 v42, v%d\n"
            "  v_bfe_i32         v43, v%d, v9, 8\n"
            "  v_bfe_i32         v44, v%d, v9, 8\n"
            "  v_cvt_f32_i32_e32 v43, v43\n"
            "  v_cvt_f32_i32_e32 v44, v44\n"
            "  v_mul_f32_e32     v43, v42, v43\n"
            "  v_mul_f32_e32     v44, v42, v44\n"
            "  v_lshrrev_b32_e32 v%d, v10, v%d\n"
            "  v_lshrrev_b32_e32 v%d, v10, v%d\n"
            "  v_and_b32_e32     v45, s36, v%d\n"
            "  v_and_b32_e32     v42, s37, v%d\n"
            "  v_lshl_or_b32     v42, v45, 4, v42\n"
            "  v_dot4_i32_iu8    v47, v42, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_and_b32_e32     v45, s36, v%d\n"
            "  v_and_b32_e32     v42, s37, v%d\n"
            "  v_lshl_or_b32     v42, v45, 4, v42\n"
            "  v_dot4_i32_iu8    v47, v42, v%d, v47 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v47, v47\n"
            "  v_fma_f32         v47, v47, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v43, v47\n"
            "  v_and_b32_e32     v45, s38, v%d\n"
            "  v_lshrrev_b32_e32 v42, 4,   v%d\n"
            "  v_and_or_b32      v42, v42, s37, v45\n"
            "  v_dot4_i32_iu8    v47, v42, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_and_b32_e32     v45, s38, v%d\n"
            "  v_lshrrev_b32_e32 v42, 4,   v%d\n"
            "  v_and_or_b32      v42, v42, s37, v45\n"
            "  v_dot4_i32_iu8    v47, v42, v%d, v47 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v47, v47\n"
            "  v_fma_f32         v47, v47, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v44, v47\n",
            vd, vsl, vsh,
            qh0, qh0, qh1, qh1,
            qh0, ql0, xb, qh1, ql1, xb + 1, xb + 4, xb + 5, r + 1,
            qh0, ql0, xb + 2, qh1, ql1, xb + 3, xb + 6, xb + 7, r + 1);
        s += buf;
    };

    // Fast interior pipelined loop: all 32 lanes (2 superblocks) valid whenever s25 + 2 <= s16!
    s += "  s_add_u32     s26, s25, 2\n"
         "  s_cmp_le_u32  s26, s16\n"
         "  s_cbranch_scc0 " + pfx + "qtail\n";
    emit_q6_x_ld(12);
    emit_q6_row_ld(0);
    emit_q6_row_ld(1);

    auto emit_q6_phase = [&](int phase) {
        const int cur_x = (phase == 0) ? 12 : 56;
        const int nxt_x = (phase == 0) ? 56 : 12;
        const std::string tag = (phase == 0) ? "p0" : "p1";
        s += pfx + tag + ":\n"
             "  s_waitcnt vmcnt(4)\n";
        emit_q6_row_ld(2);
        emit_q6_row_comp(0, cur_x);
        s += "  s_waitcnt vmcnt(4)\n";
        emit_q6_row_ld(3);
        emit_q6_row_comp(1, cur_x);
        emit_q6_adv_ptrs();
        s += "  s_add_u32     s26, s25, 2\n"
             "  s_cmp_le_u32  s26, s16\n"
             "  s_cbranch_scc0 " + pfx + tag + "_last\n"
             "  s_waitcnt vmcnt(4)\n";
        emit_q6_x_ld(nxt_x);
        emit_q6_row_ld(0);
        emit_q6_row_comp(2, cur_x);
        s += "  s_waitcnt vmcnt(8)\n";
        emit_q6_row_ld(1);
        emit_q6_row_comp(3, cur_x);
        if (phase == 1) {
            s += "  s_branch " + pfx + "p0\n";
        }
    };
    emit_q6_phase(0);
    emit_q6_phase(1);

    for (int phase = 0; phase < 2; ++phase) {
        const int cur_x = (phase == 0) ? 12 : 56;
        const std::string tag = (phase == 0) ? "p0" : "p1";
        s += pfx + tag + "_last:\n"
             "  s_waitcnt vmcnt(4)\n";
        emit_q6_row_comp(2, cur_x);
        s += "  s_waitcnt vmcnt(0)\n";
        emit_q6_row_comp(3, cur_x);
        if (phase == 0) {
            s += "  s_branch " + pfx + "qtail\n";
        }
    }

    // Rare odd-K_blk tail (s25 < s16 -> at most 1 remaining superblock on hw == 0!)
    s += pfx + "qtail:\n"
         "  s_cmp_lt_u32  s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_lshrrev_b32_e32 v46, 4, v0\n"
         "  v_add_nc_u32_e32  v46, s25, v46\n"
         "  v_cmp_gt_u32_e32  vcc_lo, s16, v46\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "qtail_dn\n";
    emit_q6_x_ld(12);
    emit_q6_row_ld(0);
    emit_q6_row_ld(1);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_q6_row_ld(2);
    emit_q6_row_comp(0, 12);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_q6_row_ld(3);
    emit_q6_row_comp(1, 12);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_q6_row_comp(2, 12);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_q6_row_comp(3, 12);
    s += pfx + "qtail_dn:\n"
         "  s_mov_b32 exec_lo, s24\n\n";
    append_dp4a_epilogue(s, pfx, is_id, is_glu, false, splitk4, 0);
}

// =============================================================================
// 3. Q8_0 x Q8_16 DP4A wave32 matvec (4 rows/wave, 4 lanes/blk b64 = 8 int8s/lane,
//    2-stage software-pipelined 16 blocks/iter = 512 elems, 2x fewer d loads & FMAs,
//    ZERO vmcnt(0) stalls in main loop!)
//    v5 = (lane >> 1) * 24 + (lane & 1) * 8 (x_qs_off, b64)
//    v8 = (lane >> 1) * 24 + 16             (x_d_off, b32)
//    v6 = (lane >> 2) * 34                  (d_off, u16)
//    v7 = (lane >> 2) * 34 + 2 + (lane&3)*8 (qs_off, b64)
// =============================================================================
static inline void append_mul_mat_w32_q8_0_dp4a(std::string & s, const char * name,
                                                bool is_id, bool wg128, bool is_gfx12 = false) {
    // Do NOT emit TH_LOAD_NT on Q8_0 (34-byte unaligned u16+b64 loads share 128B cache lines;
    // TH_LOAD_NT doubles L0/L1/L2 traffic and regresses AllPQ4_2-Q8Dense tg128 by -13% on GFX12!).
    (void) is_gfx12;
    const char * nt = "";
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 56, 48);

    s += R"ASM(  v_lshrrev_b32_e32 v39, 2, v0            ; blk = lane >> 2 (0..7 -> 8 blocks/bank!)
  v_and_b32_e32     v7,  3, v0            ; sub = lane & 3  (0..3 -> 8 int8s/lane!)
  v_mul_lo_u32      v6,  v39, 34          ; d_off = blk * 34
  v_lshlrev_b32_e32 v7,  3, v7
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; qs_off = blk * 34 + 2 + sub * 8

  v_lshrrev_b32_e32 v9,  1, v0            ; ib16 = lane >> 1 (0..15)
  v_mul_lo_u32      v9,  v9, 24           ; ib16 * 24
  v_and_b32_e32     v10, 1, v0
  v_lshlrev_b32_e32 v10, 3, v10           ; (lane & 1) * 8
  v_add_nc_u32_e32  v5,  v9, v10          ; x_qs_off (b64)
  v_add_nc_u32_e32  v8,  16, v9           ; x_d_off  (b32)

  s_and_b32         s25, s16, 0xfffffff8  ; K_8 = K_blk & ~7
  s_mov_b32         s26, 0
  s_cmp_eq_u32      s25, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(tail8
)ASM";
    auto emit_q8d_ld = [&](int bank, bool advance) {
        const int xq = bank == 0 ? 12 : 36;
        const int xd = bank == 0 ? 14 : 38;
        const int db = bank == 0 ? 16 : 40;
        const int qb = bank == 0 ? 20 : 44;
        char lbuf[1024];
        std::snprintf(lbuf, sizeof(lbuf),
            "  global_load_b64  v[%d:%d], v5, s[34:35]\n"
            "  global_load_b32  v%d,      v8, s[34:35]\n"
            "  global_load_u16  v%d,      v6, s[8:9]%s\n"
            "  global_load_b64  v[%d:%d], v7, s[8:9]%s\n"
            "  global_load_u16  v%d,      v6, s[10:11]%s\n"
            "  global_load_b64  v[%d:%d], v7, s[10:11]%s\n"
            "  global_load_u16  v%d,      v6, s[12:13]%s\n"
            "  global_load_b64  v[%d:%d], v7, s[12:13]%s\n"
            "  global_load_u16  v%d,      v6, s[14:15]%s\n"
            "  global_load_b64  v[%d:%d], v7, s[14:15]%s\n",
            xq, xq+1, xd,
            db,   nt, qb,   qb+1, nt,
            db+1, nt, qb+2, qb+3, nt,
            db+2, nt, qb+4, qb+5, nt,
            db+3, nt, qb+6, qb+7, nt);
        s += lbuf;
        if (advance) {
            s += "  s_add_u32  s34, s34, 384\n  s_addc_u32 s35, s35, 0\n"
                 "  s_add_u32  s8,  s8,  272\n  s_addc_u32 s9,  s9,  0\n"
                 "  s_add_u32  s10, s10, 272\n  s_addc_u32 s11, s11, 0\n"
                 "  s_add_u32  s12, s12, 272\n  s_addc_u32 s13, s13, 0\n"
                 "  s_add_u32  s14, s14, 272\n  s_addc_u32 s15, s15, 0\n"
                 "  s_add_u32  s26, s26, 8\n";
        }
    };
    auto emit_q8d_comp = [&](int bank, int base_wait) {
        const int xq = bank == 0 ? 12 : 36;
        const int xd = bank == 0 ? 14 : 38;
        const int db = bank == 0 ? 16 : 40;
        const int qb = bank == 0 ? 20 : 44;
        for (int r = 0; r < 4; ++r) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cvt_f32_f16_e32 v9,  v%d\n"
                "  v_dot4_i32_iu8    v10, v%d, v%d, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v10, v%d, v%d, v10 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v10, v10\n"
                "  v_mul_f32_e32     v9,  v9,  v%d\n"
                "  v_fmac_f32_e32    v%d, v9,  v10\n",
                base_wait - 2 * r, db + r,
                qb + 2 * r, xq, qb + 2 * r + 1, xq + 1, xd, r + 1);
            s += buf;
        }
    };
    emit_q8d_ld(0, true);
    s += pfx + "loop16:\n"
         "  s_cmp_lt_u32 s26, s25\n"
         "  s_cbranch_scc0 " + pfx + "last0\n";
    emit_q8d_ld(1, true);
    emit_q8d_comp(0, 16);
    s += "  s_cmp_lt_u32 s26, s25\n"
         "  s_cbranch_scc0 " + pfx + "last1\n";
    emit_q8d_ld(0, true);
    emit_q8d_comp(1, 16);
    s += "  s_branch " + pfx + "loop16\n\n"
         + pfx + "last0:\n";
    emit_q8d_comp(0, 6);
    s += "  s_branch " + pfx + "tail8\n\n"
         + pfx + "last1:\n";
    emit_q8d_comp(1, 6);
    s += pfx + "tail8:\n"
         "  s_cmp_lt_u32 s26, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_add_nc_u32_e32  v39, s26, v39\n"
         "  v_cmp_gt_u32_e32  vcc_lo, s16, v39\n"
         "  s_and_saveexec_b32 s27, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "tdone\n";
    emit_q8d_ld(0, false);
    emit_q8d_comp(0, 6);
    s += pfx + "tdone:\n"
         "  s_mov_b32 exec_lo, s27\n\n";
    append_dp4a_epilogue(s, pfx, is_id);
}

// =============================================================================
// 4. get_rows_q5_K: dequantize Q5_K rows -> F32 (uses ka_get_rows_t)
// =============================================================================
static inline void append_get_rows_q5_K(std::string & s) {
    s += R"ASM(
.kernel get_rows_q5_K
  .workgroup_id x y z
  .vgprs 20
  .sgprs 32
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0_va, s[10:11]=src1_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=dst_va, s14=ne0, s15=nb01
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=nb10, s17=nb1, s18=src_type, s19=nb02
  s_load_b64  s[20:21], s[0:1], 0x30      ; s20=nb11, s21=nb2
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s3, s16
  s_mul_i32    s25, s4, s20
  s_add_u32    s24, s24, s25
  s_load_b32   s26, s[10:11], s24
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s4, s19
  s_mul_hi_u32 s25, s4, s19
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s26, s15
  s_mul_hi_u32 s25, s26, s15
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s2,  176
  s_mul_hi_u32 s25, s2,  176
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  s_mul_i32    s24, s4,  s21
  s_mul_hi_u32 s25, s4,  s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3,  s17
  s_mul_hi_u32 s25, s3,  s17
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2,  10
  s_lshr_b32   s25, s2,  22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_lshl_b32       s24, s2, 8
  v_add_nc_u32_e32 v1,  s24, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lgrq5k_exit

  s_load_b128 s[24:27], s[8:9], 0x0
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s28, s24, 16
  s_and_b32  s24, s24, 0xffff
  v_cvt_f32_f16_e32 v2, s24
  v_cvt_f32_f16_e32 v3, s28

  v_lshrrev_b32_e32 v4, 6,  v0
  v_bfe_u32         v5, v0, 5, 1
  v_and_b32_e32     v6, 31, v0
  v_lshlrev_b32_e32 v7, 1,  v4
  v_add_nc_u32_e32  v7, v7, v5

  v_add_nc_u32_e32  v8, 16, v6
  v_lshlrev_b32_e32 v9, 5,  v4
  v_add_nc_u32_e32  v9, v9, v6
  v_add_nc_u32_e32  v9, 48, v9
  global_load_u8    v10, v8, s[8:9]
  global_load_u8    v11, v9, s[8:9]
  s_waitcnt vmcnt(0)

  v_lshlrev_b32_e32 v12, 2,  v5
  v_lshrrev_b32_e32 v11, v12, v11
  v_and_b32_e32     v11, 15, v11
  v_lshrrev_b32_e32 v10, v7, v10
  v_and_b32_e32     v10, 1,  v10
  v_lshl_or_b32     v11, v10, 4, v11
  v_cvt_f32_u32_e32 v11, v11

  v_and_b32_e32     v12, 3,  v7
  v_lshlrev_b32_e32 v12, 3,  v12
  v_lshrrev_b32_e64 v13, v12, s25
  v_lshrrev_b32_e64 v14, v12, s26
  v_lshrrev_b32_e64 v15, v12, s27
  v_and_b32_e32     v16, 63, v13
  v_and_b32_e32     v17, 63, v14
  v_and_b32_e32     v18, 15, v15
  v_bfe_u32         v19, v13, 6, 2
  v_lshl_or_b32     v18, v19, 4, v18
  v_bfe_u32         v19, v15, 4, 4
  v_bfe_u32         v14, v14, 6, 2
  v_lshl_or_b32     v19, v14, 4, v19
  v_cmp_gt_u32_e32  vcc_lo, 4, v7
  v_cndmask_b32_e32 v16, v18, v16, vcc_lo
  v_cndmask_b32_e32 v17, v19, v17, vcc_lo
  v_cvt_f32_u32_e32 v16, v16
  v_cvt_f32_u32_e32 v17, v17
  v_mul_f32_e32     v16, v2,  v16
  v_mul_f32_e32     v17, v3,  v17
  v_mul_f32_e32     v11, v16, v11
  v_sub_f32_e32     v11, v11, v17

  v_lshlrev_b32_e32 v12, 2, v0
  global_store_b32  v12, v11, s[12:13]
.Lgrq5k_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 4b. get_rows_q4_K: dequantize Q4_K rows -> F32 (uses ka_get_rows_t)
// =============================================================================
static inline void append_get_rows_q4_K(std::string & s) {
    s += R"ASM(
.kernel get_rows_q4_K
  .workgroup_id x y z
  .vgprs 20
  .sgprs 32
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0_va, s[10:11]=src1_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=dst_va, s14=ne0, s15=nb01
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=nb10, s17=nb1, s18=src_type, s19=nb02
  s_load_b64  s[20:21], s[0:1], 0x30      ; s20=nb11, s21=nb2
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s3, s16
  s_mul_i32    s25, s4, s20
  s_add_u32    s24, s24, s25
  s_load_b32   s26, s[10:11], s24
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s4, s19
  s_mul_hi_u32 s25, s4, s19
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s26, s15
  s_mul_hi_u32 s25, s26, s15
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s2,  144
  s_mul_hi_u32 s25, s2,  144
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  s_mul_i32    s24, s4,  s21
  s_mul_hi_u32 s25, s4,  s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3,  s17
  s_mul_hi_u32 s25, s3,  s17
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2,  10
  s_lshr_b32   s25, s2,  22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_lshl_b32       s24, s2, 8
  v_add_nc_u32_e32 v1,  s24, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lgrq4k_exit

  s_load_b128 s[24:27], s[8:9], 0x0       ; s24={dmin,d}, s[25:27]=scales[12]
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s28, s24, 16
  s_and_b32  s24, s24, 0xffff
  v_cvt_f32_f16_e32 v2, s24
  v_cvt_f32_f16_e32 v3, s28

  v_lshrrev_b32_e32 v4, 6,  v0            ; chunk 0..3 (64 elems)
  v_bfe_u32         v5, v0, 5, 1          ; 0=lo nibble, 1=hi nibble
  v_and_b32_e32     v6, 31, v0            ; l = 0..31
  v_lshlrev_b32_e32 v7, 1,  v4
  v_add_nc_u32_e32  v7, v7, v5            ; subblock 0..7

  v_lshlrev_b32_e32 v9, 5,  v4
  v_add_nc_u32_e32  v9, v9, v6
  v_add_nc_u32_e32  v9, 16, v9            ; qs[chunk*32 + l] at +16
  global_load_u8    v11, v9, s[8:9]
  s_waitcnt vmcnt(0)

  v_lshlrev_b32_e32 v12, 2,  v5
  v_lshrrev_b32_e32 v11, v12, v11
  v_and_b32_e32     v11, 15, v11
  v_cvt_f32_u32_e32 v11, v11

  v_and_b32_e32     v12, 3,  v7
  v_lshlrev_b32_e32 v12, 3,  v12
  v_lshrrev_b32_e64 v13, v12, s25
  v_lshrrev_b32_e64 v14, v12, s26
  v_lshrrev_b32_e64 v15, v12, s27
  v_and_b32_e32     v16, 63, v13
  v_and_b32_e32     v17, 63, v14
  v_and_b32_e32     v18, 15, v15
  v_bfe_u32         v19, v13, 6, 2
  v_lshl_or_b32     v18, v19, 4, v18
  v_bfe_u32         v19, v15, 4, 4
  v_bfe_u32         v14, v14, 6, 2
  v_lshl_or_b32     v19, v14, 4, v19
  v_cmp_gt_u32_e32  vcc_lo, 4, v7
  v_cndmask_b32_e32 v16, v18, v16, vcc_lo
  v_cndmask_b32_e32 v17, v19, v17, vcc_lo
  v_cvt_f32_u32_e32 v16, v16
  v_cvt_f32_u32_e32 v17, v17
  v_mul_f32_e32     v16, v2,  v16
  v_mul_f32_e32     v17, v3,  v17
  v_mul_f32_e32     v11, v16, v11
  v_sub_f32_e32     v11, v11, v17

  v_lshlrev_b32_e32 v12, 2, v0
  global_store_b32  v12, v11, s[12:13]
.Lgrq4k_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 4c. get_rows_q6_K: dequantize Q6_K rows -> F32 (uses ka_get_rows_t)
// =============================================================================
static inline void append_get_rows_q6_K(std::string & s) {
    s += R"ASM(
.kernel get_rows_q6_K
  .workgroup_id x y z
  .vgprs 20
  .sgprs 32
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0_va, s[10:11]=src1_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=dst_va, s14=ne0, s15=nb01
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=nb10, s17=nb1, s18=src_type, s19=nb02
  s_load_b64  s[20:21], s[0:1], 0x30      ; s20=nb11, s21=nb2
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s3, s16
  s_mul_i32    s25, s4, s20
  s_add_u32    s24, s24, s25
  s_load_b32   s26, s[10:11], s24
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s4, s19
  s_mul_hi_u32 s25, s4, s19
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s26, s15
  s_mul_hi_u32 s25, s26, s15
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s2,  210
  s_mul_hi_u32 s25, s2,  210
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  s_mul_i32    s24, s4,  s21
  s_mul_hi_u32 s25, s4,  s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3,  s17
  s_mul_hi_u32 s25, s3,  s17
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2,  10
  s_lshr_b32   s25, s2,  22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_lshl_b32       s24, s2, 8
  v_add_nc_u32_e32 v1,  s24, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lgrq6k_exit

  ; half = v0 >> 7, qidx = (v0 >> 5) & 3, l = v0 & 31
  v_lshrrev_b32_e32 v4, 7,  v0            ; half 0..1
  v_bfe_u32         v5, v0, 5, 2          ; qidx 0..3
  v_and_b32_e32     v6, 31, v0            ; l 0..31

  ; ql_off = half*64 + (qidx&1)*32 + l
  v_lshlrev_b32_e32 v7, 6,  v4
  v_and_b32_e32     v8, 1,  v5
  v_lshlrev_b32_e32 v8, 5,  v8
  v_add_nc_u32_e32  v7, v7, v8
  v_add_nc_u32_e32  v7, v7, v6

  ; qh_off = 128 + half*32 + l
  v_lshlrev_b32_e32 v8, 5,  v4
  v_add_nc_u32_e32  v8, v8, v6
  v_add_nc_u32_e32  v8, 128, v8

  ; sc_off = 192 + (v0 >> 4)
  v_lshrrev_b32_e32 v9, 4,  v0
  v_add_nc_u32_e32  v9, 192, v9

  ; d_off = 208 (2-byte aligned, since block_q6_K is 210 bytes)
  v_mov_b32_e32     v14, 208

  global_load_u8    v10, v7,  s[8:9]      ; ql
  global_load_u8    v11, v8,  s[8:9]      ; qh
  global_load_u8    v12, v9,  s[8:9]      ; sc (i8)
  global_load_u16   v13, v14, s[8:9]      ; d (fp16)
  s_waitcnt vmcnt(0)

  ; ql_sh = (qidx & 2) << 1 (0 for qidx 0/1, 4 for qidx 2/3)
  v_and_b32_e32     v15, 2, v5
  v_lshlrev_b32_e32 v15, 1, v15
  v_lshrrev_b32_e32 v10, v15, v10
  v_and_b32_e32     v10, 15, v10

  ; qh_sh = qidx << 1 (0, 2, 4, 6)
  v_lshlrev_b32_e32 v15, 1, v5
  v_lshrrev_b32_e32 v11, v15, v11
  v_and_b32_e32     v11, 3, v11
  v_lshl_or_b32     v10, v11, 4, v10      ; u6 0..63
  v_add_nc_u32_e32  v10, -32, v10         ; signed -32..31
  v_cvt_f32_i32_e32 v10, v10

  v_bfe_i32         v12, v12, 0, 8        ; sign-extend i8 scale
  v_cvt_f32_i32_e32 v12, v12
  v_cvt_f32_f16_e32 v13, v13

  v_mul_f32_e32     v10, v10, v12
  v_mul_f32_e32     v10, v10, v13

  v_lshlrev_b32_e32 v15, 2, v0
  global_store_b32  v15, v10, s[12:13]
.Lgrq6k_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 4c2. get_rows_q2_K: dequantize Q2_K rows -> F32 (uses ka_get_rows_t)
// =============================================================================
static inline void append_get_rows_q2_K(std::string & s) {
    s += R"ASM(
.kernel get_rows_q2_K
  .workgroup_id x y z
  .vgprs 20
  .sgprs 32
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s3, s16
  s_mul_i32    s25, s4, s20
  s_add_u32    s24, s24, s25
  s_load_b32   s26, s[10:11], s24
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s4, s19
  s_mul_hi_u32 s25, s4, s19
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s26, s15
  s_mul_hi_u32 s25, s26, s15
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s2,  84
  s_mul_hi_u32 s25, s2,  84
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  s_mul_i32    s24, s4,  s21
  s_mul_hi_u32 s25, s4,  s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3,  s17
  s_mul_hi_u32 s25, s3,  s17
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2,  10
  s_lshr_b32   s25, s2,  22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_lshl_b32       s24, s2, 8
  v_add_nc_u32_e32 v1,  s24, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lgrq2k_exit

  ; is = v0 >> 4, qs_off = 16 + (v0>>7)*32 + (v0&31), dm_off = 80
  v_lshrrev_b32_e32 v4, 4,  v0
  v_lshrrev_b32_e32 v5, 7,  v0
  v_lshlrev_b32_e32 v5, 5,  v5
  v_and_b32_e32     v6, 31, v0
  v_add_nc_u32_e32  v5, v5, v6
  v_add_nc_u32_e32  v5, 16, v5
  v_mov_b32_e32     v7, 80

  global_load_u8    v10, v4, s[8:9]
  global_load_u8    v11, v5, s[8:9]
  global_load_b32   v12, v7, s[8:9]
  s_waitcnt vmcnt(0)

  v_bfe_u32         v8,  v0, 5, 2
  v_lshlrev_b32_e32 v8,  1,  v8
  v_lshrrev_b32_e32 v11, v8, v11
  v_and_b32_e32     v11, 3,  v11
  v_cvt_f32_u32_e32 v11, v11

  v_and_b32_e32     v13, 0xffff, v12
  v_lshrrev_b32_e32 v14, 16,     v12
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v14, v14
  v_and_b32_e32     v15, 15, v10
  v_lshrrev_b32_e32 v16, 4,  v10
  v_cvt_f32_u32_e32 v15, v15
  v_cvt_f32_u32_e32 v16, v16
  v_mul_f32_e32     v13, v13, v15
  v_mul_f32_e32     v13, v13, v11
  v_mul_f32_e32     v14, v14, v16
  v_sub_f32_e32     v10, v13, v14

  v_lshlrev_b32_e32 v15, 2, v0
  global_store_b32  v15, v10, s[12:13]
.Lgrq2k_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 4c3. get_rows_q3_K: dequantize Q3_K rows -> F32 (uses ka_get_rows_t)
// =============================================================================
static inline void append_get_rows_q3_K(std::string & s) {
    s += R"ASM(
.kernel get_rows_q3_K
  .workgroup_id x y z
  .vgprs 20
  .sgprs 32
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s3, s16
  s_mul_i32    s25, s4, s20
  s_add_u32    s24, s24, s25
  s_load_b32   s26, s[10:11], s24
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s4, s19
  s_mul_hi_u32 s25, s4, s19
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s26, s15
  s_mul_hi_u32 s25, s26, s15
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s2,  110
  s_mul_hi_u32 s25, s2,  110
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  s_mul_i32    s24, s4,  s21
  s_mul_hi_u32 s25, s4,  s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3,  s17
  s_mul_hi_u32 s25, s3,  s17
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2,  10
  s_lshr_b32   s25, s2,  22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_lshl_b32       s24, s2, 8
  v_add_nc_u32_e32 v1,  s24, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lgrq3k_exit

  ; hm_off = v0 & 31, qs_off = 32 + (v0>>7)*32 + (v0&31), is = v0 >> 4
  v_and_b32_e32     v4, 31, v0            ; hm_off
  v_lshrrev_b32_e32 v5, 7,  v0
  v_lshlrev_b32_e32 v5, 5,  v5
  v_add_nc_u32_e32  v5, v5, v4
  v_add_nc_u32_e32  v5, 32, v5            ; qs_off
  v_lshrrev_b32_e32 v6, 4,  v0            ; is (0..15)
  v_and_b32_e32     v7, 7,  v6
  v_add_nc_u32_e32  v7, 96, v7            ; sc_lo_off
  v_and_b32_e32     v8, 3,  v6
  v_add_nc_u32_e32  v8, 104, v8           ; sc_hi_off
  v_mov_b32_e32     v9, 108               ; d_off

  global_load_u8    v10, v4, s[8:9]       ; hm
  global_load_u8    v11, v5, s[8:9]       ; qs
  global_load_u8    v12, v7, s[8:9]       ; sc_lo
  global_load_u8    v13, v8, s[8:9]       ; sc_hi
  global_load_u16   v14, v9, s[8:9]       ; d (fp16)
  s_waitcnt vmcnt(0)

  v_bfe_u32         v15, v0, 5, 2
  v_lshlrev_b32_e32 v15, 1,  v15          ; q_sh
  v_lshrrev_b32_e32 v11, v15, v11
  v_and_b32_e32     v11, 3,   v11         ; ql (0..3)
  v_lshrrev_b32_e32 v15, 5,   v0          ; m_sh (0..7)
  v_lshrrev_b32_e32 v10, v15, v10
  v_and_b32_e32     v10, 1,   v10         ; hm_bit (0..1)
  v_lshlrev_b32_e32 v10, 2,   v10
  v_or_b32_e32      v11, v11, v10         ; 0..7
  v_add_nc_u32_e32  v11, -4,  v11         ; -4..3
  v_cvt_f32_i32_e32 v11, v11

  v_lshrrev_b32_e32 v15, 3,   v6
  v_lshlrev_b32_e32 v15, 2,   v15         ; sc_lo_sh (0 or 4)
  v_lshrrev_b32_e32 v12, v15, v12
  v_and_b32_e32     v12, 15,  v12
  v_lshrrev_b32_e32 v15, 2,   v6
  v_lshlrev_b32_e32 v15, 1,   v15         ; sc_hi_sh (0, 2, 4, 6)
  v_lshrrev_b32_e32 v13, v15, v13
  v_and_b32_e32     v13, 3,   v13
  v_lshlrev_b32_e32 v13, 4,   v13
  v_or_b32_e32      v12, v12, v13
  v_add_nc_u32_e32  v12, -32, v12
  v_cvt_f32_i32_e32 v12, v12

  v_cvt_f32_f16_e32 v14, v14
  v_mul_f32_e32     v10, v14, v12
  v_mul_f32_e32     v10, v10, v11

  v_lshlrev_b32_e32 v15, 2, v0
  global_store_b32  v15, v10, s[12:13]
.Lgrq3k_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 4d. top_k_large_f32: exact single-pass GPU top-K (1 <= K <= 32, arbitrary N)
//     Uses ka_argsort_t (40 B). WG = 128, grid = {nrows, 1, 1}, LDS = 32832 B.
//     Deterministic descending order with lower-index tie-break.
// =============================================================================
static inline void append_top_k_large_f32(std::string & s) {
    s += R"ASM(
.kernel top_k_large_f32
  .workgroup_id x
  .vgprs 44
  .sgprs 40
  .lds 32832
  .kernarg_size 40
  .max_workgroup_size 128
  .arg by_value 0 40

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; src_ne0, dst_ne0 (K<=32), pad_n, nb01
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb1, desc
  s_waitcnt lgkmcnt(0)

  ; src_row = src + wg_x * nb01
  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  ; dst_row = dst + wg_x * nb1
  s_mul_i32    s14, s2, s12
  s_mul_hi_u32 s15, s2, s12
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  s_mov_b32 s16, 0xff800000               ; -inf
  s_mov_b32 s17, 0x7fffffff               ; sentinel idx
  s_mov_b32 s26, s16                      ; exact WG lower bound T <= max_t(v1[t])

  ; v16 = tid * 4 (bank-conflict-free base offset per thread in LDS)
  v_lshlrev_b32_e32 v16, 2, v0

  ; Init K slots per thread to (-inf, 0x7fffffff) and shared WG threshold at LDS 32800
  v_mov_b32_e32 v1, s16
  v_mov_b32_e32 v2, s17
  v_mov_b32_e32 v3, 0                     ; min_slot = 0
  v_mov_b32_e32 v17, 32800
  ds_store_b32  v17, v1
  s_mov_b32     s18, 0
.Ltkl_init:
  s_cmp_lt_u32  s18, s9
  s_cbranch_scc0 .Ltkl_init_done
  s_lshl_b32    s19, s18, 9               ; slot * 512
  v_add_nc_u32_e32 v17, s19, v16
  ds_store_b32  v17, v1
  ds_store_b32  v17, v2 offset:16384
  s_add_u32     s18, s18, 1
  s_branch .Ltkl_init
.Ltkl_init_done:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 16-wide (4x global_load_b128) coalesced scan (2048 elems/iter) with exact lower-bound fast-reject
  s_and_b32 s19, s8, 0xfffff800           ; vec_end = src_ne0 & ~2047
  s_mov_b32 s18, 0                        ; s_base = 0
  v_lshlrev_b32_e32 v26, 2, v0            ; tid * 4
.Ltkl_vscan:
  s_cmp_lt_u32 s18, s19
  s_cbranch_scc0 .Ltkl_scan
  v_add_nc_u32_e32  v4,  s18,  v26        ; base_idx = s_base + tid*4
  v_lshlrev_b32_e32 v9,  2,    v4         ; byte offset
  v_add_nc_u32_e32  v27, 4096, v9         ; +1024 elems byte offset
  global_load_b128  v[20:23], v9,  s[4:5]
  global_load_b128  v[28:31], v9,  s[4:5] offset:2048
  global_load_b128  v[32:35], v27, s[4:5]
  global_load_b128  v[36:39], v27, s[4:5] offset:2048
  s_waitcnt vmcnt(0)

  ; Block-wise max4 + overall max16 fast-reject against exact lower bound s26
  v_max_f32_e32 v24, v20, v21
  v_max_f32_e32 v25, v22, v23
  v_max_f32_e32 v24, v24, v25             ; max of block 0
  v_max_f32_e32 v25, v28, v29
  v_max_f32_e32 v10, v30, v31
  v_max_f32_e32 v25, v25, v10             ; max of block 1
  v_max_f32_e32 v24, v24, v25
  v_max_f32_e32 v25, v32, v33
  v_max_f32_e32 v10, v34, v35
  v_max_f32_e32 v25, v25, v10             ; max of block 2
  v_max_f32_e32 v24, v24, v25
  v_max_f32_e32 v25, v36, v37
  v_max_f32_e32 v10, v38, v39
  v_max_f32_e32 v25, v25, v10             ; max of block 3
  v_max_f32_e32 v24, v24, v25             ; max16
  v_cmp_le_f32_e32 vcc_lo, s26, v24
  s_and_b32        s21, vcc_lo, exec_lo
  s_cmp_eq_u32     s21, 0
  s_cbranch_scc1 .Ltkl_vnext              ; wave fast-path: all 16x32 elements < exact lower bound!
)ASM";
    const int blk_vreg[4] = { 20, 28, 32, 36 };
    const int blk_off[4]  = { 0, 512, 1024, 1536 };
    for (int b = 0; b < 4; ++b) {
        const int rv = blk_vreg[b];
        char bb[512];
        std::snprintf(bb, sizeof(bb),
            "  v_max_f32_e32    v24, v%d, v%d\n"
            "  v_max_f32_e32    v25, v%d, v%d\n"
            "  v_max_f32_e32    v24, v24, v25\n"
            "  v_cmp_le_f32_e32 vcc_lo, s26, v24\n"
            "  s_and_b32        s21, vcc_lo, exec_lo\n"
            "  s_cmp_eq_u32     s21, 0\n"
            "  s_cbranch_scc1 .Ltkl_vb%d_dn\n",
            rv, rv + 1, rv + 2, rv + 3, b);
        s += bb;
        for (int j = 0; j < 4; ++j) {
            char jb[2048];
            std::snprintf(jb, sizeof(jb),
                "  v_mov_b32_e32    v7, v%d\n"
                "  v_cmp_le_f32_e32 vcc_lo, s26, v7\n"
                "  s_and_b32        s21, vcc_lo, exec_lo\n"
                "  s_cmp_eq_u32     s21, 0\n"
                "  s_cbranch_scc1 .Ltkl_vb%d_j%d_dn\n"
                "  v_add_nc_u32_e32 v8, %d, v4\n"
                "  v_cmp_eq_f32_e32 vcc_lo, v7, v1\n"
                "  s_mov_b32        s21, vcc_lo\n"
                "  v_cmp_lt_u32_e32 vcc_lo, v8, v2\n"
                "  s_and_b32        s21, s21, vcc_lo\n"
                "  v_cmp_gt_f32_e32 vcc_lo, v7, v1\n"
                "  s_or_b32         s21, s21, vcc_lo\n"
                "  v_cmp_le_f32_e32 vcc_lo, s26, v7\n"
                "  s_and_b32        s21, s21, vcc_lo\n"
                "  s_and_b32        s21, s21, exec_lo\n"
                "  s_cmp_eq_u32     s21, 0\n"
                "  s_cbranch_scc1 .Ltkl_vb%d_j%d_dn\n"
                "  s_and_saveexec_b32 s22, s21\n"
                "  v_lshlrev_b32_e32  v17, 9, v3\n"
                "  v_add_nc_u32_e32   v17, v17, v16\n"
                "  ds_store_b32       v17, v7\n"
                "  ds_store_b32       v17, v8 offset:16384\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  ds_load_b32        v1, v16\n"
                "  ds_load_b32        v2, v16 offset:16384\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_mov_b32_e32      v3, 0\n"
                "  s_mov_b32          s23, 1\n"
                ".Ltkl_vrmin_b%d_%d:\n"
                "  s_cmp_lt_u32       s23, s9\n"
                "  s_cbranch_scc0 .Ltkl_vrmin_b%d_%d_dn\n"
                "  s_lshl_b32         s24, s23, 9\n"
                "  v_add_nc_u32_e32   v17, s24, v16\n"
                "  ds_load_b32        v10, v17\n"
                "  ds_load_b32        v11, v17 offset:16384\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_cmp_eq_f32_e32   vcc_lo, v10, v1\n"
                "  s_mov_b32          s25, vcc_lo\n"
                "  v_cmp_gt_u32_e32   vcc_lo, v11, v2\n"
                "  s_and_b32          s25, s25, vcc_lo\n"
                "  v_cmp_lt_f32_e32   vcc_lo, v10, v1\n"
                "  s_or_b32           vcc_lo, vcc_lo, s25\n"
                "  v_cndmask_b32_e32  v1, v1, v10, vcc_lo\n"
                "  v_cndmask_b32_e32  v2, v2, v11, vcc_lo\n"
                "  v_mov_b32_e32      v12, s23\n"
                "  v_cndmask_b32_e32  v3, v3, v12, vcc_lo\n"
                "  s_add_u32          s23, s23, 1\n"
                "  s_branch .Ltkl_vrmin_b%d_%d\n"
                ".Ltkl_vrmin_b%d_%d_dn:\n"
                "  s_mov_b32 exec_lo, s22\n"
                ".Ltkl_vb%d_j%d_dn:\n",
                rv + j, b, j, blk_off[b] + j, b, j, b, j, b, j, b, j, b, j, b, j);
            s += jb;
        }
        char bend[64];
        std::snprintf(bend, sizeof(bend), ".Ltkl_vb%d_dn:\n", b);
        s += bend;
    }
    s += R"ASM(  ; Refresh exact WG lower bound s26 = max(s26, lds[32800], max_over_wave(v1))
  v_mov_b32_e32  v24, v1
  ds_swizzle_b32 v25, v24 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v24, v24, v25
  ds_swizzle_b32 v25, v24 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v24, v24, v25
  ds_swizzle_b32 v25, v24 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v24, v24, v25
  ds_swizzle_b32 v25, v24 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v24, v24, v25
  ds_swizzle_b32 v25, v24 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v24, v24, v25
  v_mov_b32_e32  v17, 32800
  ds_load_b32    v25, v17
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v24, v24, v25
  v_max_f32_e32  v24, s26, v24
  v_readfirstlane_b32 s26, v24
  ds_store_b32   v17, v24
  s_waitcnt lgkmcnt(0)
.Ltkl_vnext:
  s_add_u32 s18, s18, 2048
  s_branch .Ltkl_vscan

  ; Tail coalesced scan over remaining (< 512) elements
.Ltkl_scan:
  s_cmp_lt_u32 s18, s8
  s_cbranch_scc0 .Ltkl_scan_done

  v_add_nc_u32_e32 v4, s18, v0            ; v_idx = s_base + tid
  v_mov_b32_e32    v7, s16                ; default -inf
  v_mov_b32_e32    v8, s17                ; default sentinel idx
  v_cmp_gt_u32_e32 vcc_lo, s8, v4         ; v_idx < src_ne0
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Ltkl_ld_skip
  v_lshlrev_b32_e32 v9, 2, v4
  global_load_b32   v7, v9, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v8, v4
.Ltkl_ld_skip:
  s_mov_b32 exec_lo, s20

  ; better = (v7 > v1) || (v7 == v1 && v8 < v2)
  v_cmp_eq_f32_e32 vcc_lo, v7, v1
  s_mov_b32        s21, vcc_lo
  v_cmp_lt_u32_e32 vcc_lo, v8, v2
  s_and_b32        s21, s21, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, v7, v1
  s_or_b32         s21, s21, vcc_lo
  s_and_b32        s21, s21, exec_lo
  s_cmp_eq_u32     s21, 0
  s_cbranch_scc1 .Ltkl_scan_next          ; wave fast-path: nobody improved!

  ; Slow path: only improving lanes update their min_slot & recompute min
  s_and_saveexec_b32 s22, s21
  v_lshlrev_b32_e32  v17, 9, v3
  v_add_nc_u32_e32   v17, v17, v16
  ds_store_b32       v17, v7
  ds_store_b32       v17, v8 offset:16384
  s_waitcnt lgkmcnt(0)

  ; Re-scan slots 0..K-1 to find new worst (v1=min_val, v2=min_idx, v3=min_slot)
  ds_load_b32        v1, v16
  ds_load_b32        v2, v16 offset:16384
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32      v3, 0
  s_mov_b32          s23, 1
.Ltkl_rmin:
  s_cmp_lt_u32       s23, s9
  s_cbranch_scc0 .Ltkl_rmin_done
  s_lshl_b32         s24, s23, 9
  v_add_nc_u32_e32   v17, s24, v16
  ds_load_b32        v10, v17
  ds_load_b32        v11, v17 offset:16384
  s_waitcnt lgkmcnt(0)
  ; worse = (v10 < v1) || (v10 == v1 && v11 > v2)
  v_cmp_eq_f32_e32   vcc_lo, v10, v1
  s_mov_b32          s25, vcc_lo
  v_cmp_gt_u32_e32   vcc_lo, v11, v2
  s_and_b32          s25, s25, vcc_lo
  v_cmp_lt_f32_e32   vcc_lo, v10, v1
  s_or_b32           vcc_lo, vcc_lo, s25
  v_cndmask_b32_e32  v1, v1, v10, vcc_lo
  v_cndmask_b32_e32  v2, v2, v11, vcc_lo
  v_mov_b32_e32      v12, s23
  v_cndmask_b32_e32  v3, v3, v12, vcc_lo
  s_add_u32          s23, s23, 1
  s_branch .Ltkl_rmin
.Ltkl_rmin_done:
  s_mov_b32 exec_lo, s22

.Ltkl_scan_next:
  s_add_u32 s18, s18, 128
  s_branch .Ltkl_scan

.Ltkl_scan_done:
  s_barrier

  ; v18 = 32768 + (tid >> 5) * 8 (wave scratch store address)
  v_lshrrev_b32_e32 v18, 5, v0
  v_lshlrev_b32_e32 v18, 3, v18
  v_add_nc_u32_e32  v18, 32768, v18
  v_mov_b32_e32     v19, 32768            ; base of 4-wave scratch

  ; Final K-pass exact global extraction across all 128 threads
  s_mov_b32 s18, 0                        ; s_out = 0..K-1
.Ltkl_out:
  s_cmp_lt_u32 s18, s9
  s_cbranch_scc0 .Ltkl_exit

  ; 1. Each thread finds its own best remaining slot (v1=bv, v2=bi, v6=bslot)
  ds_load_b32   v1, v16
  ds_load_b32   v2, v16 offset:16384
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v6, 0
  s_mov_b32     s23, 1
.Ltkl_lmax:
  s_cmp_lt_u32     s23, s9
  s_cbranch_scc0 .Ltkl_lmax_done
  s_lshl_b32       s24, s23, 9
  v_add_nc_u32_e32 v17, s24, v16
  ds_load_b32      v10, v17
  ds_load_b32      v11, v17 offset:16384
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32  vcc_lo, v10, v1
  s_mov_b32         s25, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v11, v2
  s_and_b32         s25, s25, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v10, v1
  s_or_b32          vcc_lo, vcc_lo, s25
  v_cndmask_b32_e32 v1, v1, v10, vcc_lo
  v_cndmask_b32_e32 v2, v2, v11, vcc_lo
  v_mov_b32_e32     v12, s23
  v_cndmask_b32_e32 v6, v6, v12, vcc_lo
  s_add_u32         s23, s23, 1
  s_branch .Ltkl_lmax
.Ltkl_lmax_done:
  v_mov_b32_e32 v5, v2                    ; save thread's own best idx

  ; 2. Wave32 butterfly max-reduce (v1, v2)
)ASM";
    static const char * kTklSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v10, v1 offset:"; s += kTklSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v11, v2 offset:"; s += kTklSwiz[st]; s += "\n";
        s += R"ASM(  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32  vcc_lo, v10, v1
  s_mov_b32         s25, vcc_lo
  v_cmp_lt_u32_e32  vcc_lo, v11, v2
  s_and_b32         s25, s25, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v10, v1
  s_or_b32          vcc_lo, vcc_lo, s25
  v_cndmask_b32_e32 v1, v1, v10, vcc_lo
  v_cndmask_b32_e32 v2, v2, v11, vcc_lo
)ASM";
    }
    s += R"ASM(
  ; 3. Lane 0 of each of the 4 waves writes wave winner to scratch[wave_id]
  v_and_b32_e32      v12, 31, v0
  v_cmp_eq_u32_e32   vcc_lo, 0, v12
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Ltkl_wstore_skip
  ds_store_b32 v18, v1 offset:0
  ds_store_b32 v18, v2 offset:4
.Ltkl_wstore_skip:
  s_mov_b32 exec_lo, s22
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 4. All 128 threads merge the 4 wave winners -> global (v1, v2)
  ds_load_b32 v1, v19 offset:0
  ds_load_b32 v2, v19 offset:4
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int w = 1; w < 4; ++w) {
        char wb[512];
        std::snprintf(wb, sizeof(wb),
            "  ds_load_b32 v10, v19 offset:%d\n"
            "  ds_load_b32 v11, v19 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_eq_f32_e32  vcc_lo, v10, v1\n"
            "  s_mov_b32         s25, vcc_lo\n"
            "  v_cmp_lt_u32_e32  vcc_lo, v11, v2\n"
            "  s_and_b32         s25, s25, vcc_lo\n"
            "  v_cmp_gt_f32_e32  vcc_lo, v10, v1\n"
            "  s_or_b32          vcc_lo, vcc_lo, s25\n"
            "  v_cndmask_b32_e32 v1, v1, v10, vcc_lo\n"
            "  v_cndmask_b32_e32 v2, v2, v11, vcc_lo\n",
            w * 8, w * 8 + 4);
        s += wb;
    }
    s += R"ASM(
  ; 5. Thread 0 writes dst[s_out] = (g_idx == 0x7fffffff ? -1 : g_idx)
  v_cmp_eq_u32_e32   vcc_lo, 0, v0
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Ltkl_ostore_skip
  v_cmp_eq_u32_e32   vcc_lo, s17, v2
  v_mov_b32_e32      v13, -1
  v_cndmask_b32_e32  v13, v2, v13, vcc_lo
  s_lshl_b32         s24, s18, 2
  v_mov_b32_e32      v14, s24
  global_store_b32   v14, v13, s[6:7]
.Ltkl_ostore_skip:
  s_mov_b32 exec_lo, s22

  ; 6. Owning thread (v5 == v2 && v2 != 0x7fffffff) invalidates its winning slot
  v_cmp_eq_u32_e32   vcc_lo, v5, v2
  s_mov_b32          s25, vcc_lo
  v_cmp_ne_u32_e32   vcc_lo, s17, v2
  s_and_b32          s25, s25, vcc_lo
  s_and_saveexec_b32 s22, s25
  s_cbranch_execz .Ltkl_inval_skip
  v_lshlrev_b32_e32  v17, 9, v6
  v_add_nc_u32_e32   v17, v17, v16
  v_mov_b32_e32      v13, s16
  v_mov_b32_e32      v14, s17
  ds_store_b32       v17, v13
  ds_store_b32       v17, v14 offset:16384
.Ltkl_inval_skip:
  s_mov_b32 exec_lo, s22
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_add_u32 s18, s18, 1
  s_branch .Ltkl_out

.Ltkl_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 5. rms_norm_fused_w32_f32: Zero-LDS, zero-s_barrier 1-wave32 RMS_NORM+MUL
//    for small heads (ne0 == 128 or ne0 == 256, has_res == 0, has_w != 0)!
//    Uses identical ka_rms_norm_fused_t (88 B). WG = 32, grid = {ne1, ne2, 1}.
// =============================================================================
static inline void append_rms_norm_fused_w32_f32(std::string & s) {
    s += R"ASM(
.kernel rms_norm_fused_w32_f32
  .workgroup_id x y
  .vgprs 24
  .sgprs 32
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 32
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, res_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va, w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0, nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b64  s[24:25], s[0:1], 0x50      ; nb_w1, nb_w2
  s_waitcnt lgkmcnt(0)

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

  v_lshlrev_b32_e32 v3, 4, v0             ; lane * 16 B (0..496)
  s_cmp_eq_u32 s14, 256
  s_cbranch_scc1 .Lrfw32_256

  ; ne0 == 128: 32 lanes x 4 floats = 128
  global_load_b128 v[4:7],   v3, s[4:5]
  global_load_b128 v[16:19], v3, s[10:11]
  s_waitcnt vmcnt(1)
  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_mul_f32_e32 v1, 0x3c000000, v1        ; * (1 / 128.0f)
  v_add_f32_e32 v1, s17, v1
  v_rsq_f32_e32 v1, v1
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v1
  v_mul_f32_e32 v5, v5, v1
  v_mul_f32_e32 v6, v6, v1
  v_mul_f32_e32 v7, v7, v1
  v_mul_f32_e32 v4, v4, v16
  v_mul_f32_e32 v5, v5, v17
  v_mul_f32_e32 v6, v6, v18
  v_mul_f32_e32 v7, v7, v19
  global_store_b128 v3, v[4:7], s[12:13]
  s_endpgm

.Lrfw32_256:
  ; ne0 == 256: 32 lanes x 8 floats = 256
  global_load_b128 v[4:7],   v3, s[4:5]
  global_load_b128 v[8:11],  v3, s[4:5]   offset:512
  global_load_b128 v[16:19], v3, s[10:11]
  global_load_b128 v[20:23], v3, s[10:11] offset:512
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v1, v4,  v4
  v_fmac_f32_e32 v1, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v1, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v1, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v1, v11, v11
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_mul_f32_e32 v1, 0x3b800000, v1        ; * (1 / 256.0f)
  v_add_f32_e32 v1, s17, v1
  v_rsq_f32_e32 v1, v1
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  v_mul_f32_e32 v4,  v4,  v16
  v_mul_f32_e32 v5,  v5,  v17
  v_mul_f32_e32 v6,  v6,  v18
  v_mul_f32_e32 v7,  v7,  v19
  v_mul_f32_e32 v8,  v8,  v20
  v_mul_f32_e32 v9,  v9,  v21
  v_mul_f32_e32 v10, v10, v22
  v_mul_f32_e32 v11, v11, v23
  global_store_b128 v3, v[4:7],  s[12:13]
  global_store_b128 v3, v[8:11], s[12:13] offset:512
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 6. gate_mul_add_f32: Fused [res +] {sigmoid,silu}(g) * x with full 3D broadcast!
//    Grid = { ceil(ne0 / 64), ne1, ne2 }, WG = { 64, 1, 1 }, LDS = 0.
// =============================================================================
static inline void append_gate_mul_add_f32(std::string & s) {
    s += R"ASM(
.kernel gate_mul_add_f32
  .workgroup_id x y z
  .vgprs 10
  .sgprs 32
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; x_va, g_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; res_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; ne0, x_nb1, x_nb2, g_nb0
  s_load_b128 s[20:23], s[0:1], 0x30      ; g_nb1, g_nb2, r_nb1, r_nb2
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_nb1, d_nb2, op_code, pad
  v_lshl_add_u32 v1, s2, 6, v0            ; col = wg_x * 64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lgma_exit

  ; Advance x, g, dst (and res if op_code >= 2) by wg_y (s3) and wg_z (s4)
  s_mul_i32    s29, s3, s17
  s_mul_hi_u32 s30, s3, s17
  s_add_u32    s8,  s8, s29
  s_addc_u32   s9,  s9, s30
  s_mul_i32    s29, s4, s18
  s_mul_hi_u32 s30, s4, s18
  s_add_u32    s8,  s8, s29
  s_addc_u32   s9,  s9, s30

  s_mul_i32    s29, s3, s20
  s_mul_hi_u32 s30, s3, s20
  s_add_u32    s10, s10, s29
  s_addc_u32   s11, s11, s30
  s_mul_i32    s29, s4, s21
  s_mul_hi_u32 s30, s4, s21
  s_add_u32    s10, s10, s29
  s_addc_u32   s11, s11, s30

  s_mul_i32    s29, s3, s24
  s_mul_hi_u32 s30, s3, s24
  s_add_u32    s14, s14, s29
  s_addc_u32   s15, s15, s30
  s_mul_i32    s29, s4, s25
  s_mul_hi_u32 s30, s4, s25
  s_add_u32    s14, s14, s29
  s_addc_u32   s15, s15, s30

  v_lshlrev_b32_e32 v2, 2, v1             ; col * 4
  v_mul_lo_u32      v3, v1, s19           ; col * g_nb0
  global_load_b32   v4, v2, s[8:9]        ; x
  global_load_b32   v5, v3, s[10:11]      ; g

  s_cmp_ge_u32 s26, 2
  s_cbranch_scc0 .Lgma_no_res
  s_mul_i32    s29, s3, s22
  s_mul_hi_u32 s30, s3, s22
  s_add_u32    s12, s12, s29
  s_addc_u32   s13, s13, s30
  s_mul_i32    s29, s4, s23
  s_mul_hi_u32 s30, s4, s23
  s_add_u32    s12, s12, s29
  s_addc_u32   s13, s13, s30
  global_load_b32 v6, v2, s[12:13]        ; res
.Lgma_no_res:
  s_waitcnt vmcnt(0)

  ; sig = 1 / (1 + exp(-g))
  v_mul_f32_e32 v7, 0xbfb8aa3b, v5        ; -g * log2(e)
  v_exp_f32_e32 v7, v7
  v_add_f32_e32 v7, 1.0, v7
  v_rcp_f32_e32 v7, v7
  s_and_b32     s29, s26, 1               ; bit 0 = silu
  s_cmp_eq_u32  s29, 0
  s_cbranch_scc1 .Lgma_mul
  v_mul_f32_e32 v7, v5, v7                ; silu(g)
.Lgma_mul:
  v_mul_f32_e32 v4, v4, v7                ; x * act(g)
  s_cmp_ge_u32  s26, 2
  s_cbranch_scc0 .Lgma_store
  v_add_f32_e32 v4, v4, v6                ; res + x * act(g)
.Lgma_store:
  global_store_b32 v2, v4, s[14:15]
.Lgma_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 7. hc_up_pre_q8_0: Fused Qwen4 mHC up-projection (Q8_0, K%256==0) +
//    sigmoid gate + 4-stream mean! Zero LDS, zero s_barrier, 1 loop iter for K=256!
//    Grid = { n_embd, nt, 1 }, WG = { 32, 1, 1 }.
// =============================================================================
static inline void append_hc_up_pre_q8_0(std::string & s) {
    s += R"ASM(
.kernel hc_up_pre_q8_0
  .workgroup_id x y
  .vgprs 40
  .sgprs 40
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, n_embd, w_nb1, lo_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_waitcnt lgkmcnt(0)

  ; lo_row = lo_va + t * lo_nb1 -> s[34:35]
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s34, s10, s24
  s_addc_u32   s35, s11, s25

  ; xn_col = xn_va + t * xn_nb2 + c * 4 -> s[28:29]
  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s28, s28, s24
  s_addc_u32   s29, s29, s25

  ; dst_ptr = dst_va + t * dst_nb1 + c * 4 -> s[30:31]
  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  ; 4 stream weight row pointers: s[8:9]=row(c), s[10:11]=row(c+E), s[12:13]=row(c+2E), s[14:15]=row(c+3E)
  s_mul_i32    s24, s2, s18               ; c * w_nb1
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s17, s18              ; n_embd * w_nb1 (stride between streams)
  s_mul_hi_u32 s25, s17, s18
  s_add_u32    s10, s8,  s24
  s_addc_u32   s11, s9,  s25
  s_add_u32    s12, s10, s24
  s_addc_u32   s13, s11, s25
  s_add_u32    s14, s12, s24
  s_addc_u32   s15, s13, s25

  ; 32 lanes = 8 Q8_0 blocks x 4 lanes/block (each lane handles 8 elems = 2x b128 of x, 1x b64 of qs!)
  v_lshrrev_b32_e32 v5, 2, v0             ; blk = lane >> 2 (0..7)
  v_and_b32_e32     v6, 3, v0             ; sub = lane & 3  (0..3)
  v_mul_lo_u32      v7, v5, 34            ; d_off = blk * 34
  v_lshlrev_b32_e32 v8, 3, v6             ; sub * 8
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8            ; qs_off = blk * 34 + 2 + sub * 8
  v_lshlrev_b32_e32 v9, 5, v0             ; x_off = lane * 32 B (8 floats)

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32     s26, 0

.Lhcup_loop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lhcup_reduce
  global_load_b128 v[12:15], v9, s[34:35]
  global_load_b128 v[16:19], v9, s[34:35] offset:16
  global_load_u16  v20,      v7, s[8:9]
  global_load_b64  v[24:25], v8, s[8:9]
  global_load_u16  v21,      v7, s[10:11]
  global_load_b64  v[26:27], v8, s[10:11]
  global_load_u16  v22,      v7, s[12:13]
  global_load_b64  v[28:29], v8, s[12:13]
  global_load_u16  v23,      v7, s[14:15]
  global_load_b64  v[30:31], v8, s[14:15]
)ASM";
    const int d_v[4]  = { 20, 21, 22, 23 };
    const int q0_v[4] = { 24, 26, 28, 30 };
    const int q1_v[4] = { 25, 27, 29, 31 };
    const int wm[4]   = { 6,  4,  2,  0 };
    for (int st = 0; st < 4; ++st) {
        char buf[1664];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v32, v%d\n"
            "  v_bfe_i32         v33, v%d, 0,  8\n"
            "  v_bfe_i32         v34, v%d, 8,  8\n"
            "  v_bfe_i32         v35, v%d, 16, 8\n"
            "  v_bfe_i32         v36, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v33, v33\n"
            "  v_cvt_f32_i32_e32 v34, v34\n"
            "  v_cvt_f32_i32_e32 v35, v35\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_mul_f32_e32     v37, v33, v12\n"
            "  v_mul_f32_e32     v38, v34, v13\n"
            "  v_fmac_f32_e32    v37, v35, v14\n"
            "  v_fmac_f32_e32    v38, v36, v15\n"
            "  v_bfe_i32         v33, v%d, 0,  8\n"
            "  v_bfe_i32         v34, v%d, 8,  8\n"
            "  v_bfe_i32         v35, v%d, 16, 8\n"
            "  v_bfe_i32         v36, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v33, v33\n"
            "  v_cvt_f32_i32_e32 v34, v34\n"
            "  v_cvt_f32_i32_e32 v35, v35\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_fmac_f32_e32    v37, v33, v16\n"
            "  v_fmac_f32_e32    v38, v34, v17\n"
            "  v_fmac_f32_e32    v37, v35, v18\n"
            "  v_fmac_f32_e32    v38, v36, v19\n"
            "  v_add_f32_e32     v37, v37, v38\n"
            "  v_fmac_f32_e32    v%d, v32, v37\n",
            wm[st], d_v[st],
            q0_v[st], q0_v[st], q0_v[st], q0_v[st],
            q1_v[st], q1_v[st], q1_v[st], q1_v[st],
            st + 1);
        s += buf;
    }
    s += R"ASM(  v_add_nc_u32_e32 v7,  272,  v7
  v_add_nc_u32_e32 v8,  272,  v8
  v_add_nc_u32_e32 v9,  1024, v9
  s_add_u32        s26, s26,  8
  s_branch .Lhcup_loop

.Lhcup_reduce:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcup_exit
  ; Load xn[c, 0..3, t]
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, s20                  ; xn_nb1
  v_lshlrev_b32_e32 v34, 1, v33           ; 2 * xn_nb1
  v_add_nc_u32_e32  v35, v33, v34         ; 3 * xn_nb1
  global_load_b32 v12, v32, s[28:29]
  global_load_b32 v13, v33, s[28:29]
  global_load_b32 v14, v34, s[28:29]
  global_load_b32 v15, v35, s[28:29]
  ; sigmoid(v1..v4)
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v1, v1, v12
  v_fmac_f32_e32 v1, v2, v13
  v_fmac_f32_e32 v1, v3, v14
  v_fmac_f32_e32 v1, v4, v15
  v_mul_f32_e32  v1, s23, v1              ; * scale (1 / hc)
  global_store_b32 v32, v1, s[30:31]
.Lhcup_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 8. hc_down_silu_q8_0: Fused Qwen4 mHC down-projection (Q8_0) + scale + silu
//    + optional scratch mirror (eliminates gallocr aliasing on hc_up_pre_q8_0!).
//    Grid = { N, nt, 1 }, WG = { 128, 1, 1 } (1 row/WG = 256 WGs -> 25.6 waves/CU!).
// =============================================================================
static inline void append_hc_down_silu_q8_0(std::string & s) {
    s += R"ASM(
.kernel hc_down_silu_q8_0
  .workgroup_id x y
  .vgprs 24
  .sgprs 32
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, xn_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, alt_dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, N, w_nb1, xn_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_nb1, alt_nb1, scale, pad
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lhcd_exit

  ; w_row = w_va + row * w_nb1 -> s[8:9]
  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  ; xn_row = xn_va + t * xn_nb1 -> s[10:11]
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  ; dst_ptr = dst_va + t * dst_nb1 + row * 4 -> s[12:13]
  s_mul_i32    s24, s3, s20
  s_mul_hi_u32 s25, s3, s20
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  ; alt_ptr = alt_dst_va + t * alt_nb1 + row * 4 -> s[14:15] (only if non-zero)
  s_or_b32     s26, s14, s15
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd_noalt
  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
.Lhcd_noalt:

  ; 128 lanes = 16 Q8_0 blocks/iter (8 lanes/block, 4 int8/lane, 4 floats/lane via b128)
  v_lshrrev_b32_e32 v5, 3, v0             ; blk = tid >> 3 (0..15)
  v_and_b32_e32     v6, 7, v0             ; sub = tid & 7  (0..7)
  v_mul_lo_u32      v7, v5, 34            ; d_off = blk * 34
  v_lshlrev_b32_e32 v8, 2, v6             ; sub * 4
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8            ; qs_off = blk * 34 + 2 + sub * 4
  v_lshlrev_b32_e32 v9, 4, v0             ; x_off = tid * 16 B (4 floats)

  v_mov_b32_e32 v1, 0
  s_mov_b32     s24, 0
.Lhcd_loop:
  s_cmp_lt_u32 s24, s16
  s_cbranch_scc0 .Lhcd_reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd_next
  global_load_b128 v[12:15], v9, s[10:11]
  global_load_u16  v16, v7, s[8:9]
  global_load_b32  v17, v8, s[8:9]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  v_bfe_i32         v18, v17, 0,  8
  v_bfe_i32         v19, v17, 8,  8
  v_bfe_i32         v20, v17, 16, 8
  v_bfe_i32         v21, v17, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_cvt_f32_i32_e32 v19, v19
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_mul_f32_e32     v22, v18, v12
  v_fmac_f32_e32    v22, v19, v13
  v_fmac_f32_e32    v22, v20, v14
  v_fmac_f32_e32    v22, v21, v15
  v_fmac_f32_e32    v1,  v16, v22
.Lhcd_next:
  s_mov_b32        exec_lo, s25
  v_add_nc_u32_e32 v5,  16,   v5
  v_add_nc_u32_e32 v7,  544,  v7
  v_add_nc_u32_e32 v8,  544,  v8
  v_add_nc_u32_e32 v9,  2048, v9
  s_add_u32        s24, s24,  16
  s_branch .Lhcd_loop

.Lhcd_reduce:
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2

  v_lshrrev_b32_e32 v2, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v3, 31, v0            ; lane (0..31)
  v_cmp_eq_u32_e32  vcc_lo, 0, v3
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd_wskip
  v_lshlrev_b32_e32 v4, 2, v2
  ds_store_b32      v4, v1
.Lhcd_wskip:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd_exit
  v_mov_b32_e32 v4, 0
  ds_load_b128  v[5:8], v4
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v5, v6
  v_add_f32_e32 v2, v7, v8
  v_add_f32_e32 v1, v1, v2
  v_mul_f32_e32 v1, s22, v1               ; * scale
  ; silu(v1) = v1 / (1 + exp(-v1))
  v_mul_f32_e32 v2, 0xbfb8aa3b, v1
  v_exp_f32_e32 v2, v2
  v_add_f32_e32 v2, 1.0, v2
  v_rcp_f32_e32 v2, v2
  v_mul_f32_e32 v1, v1, v2
  global_store_b32 v4, v1, s[12:13]
  s_cmp_eq_u32  s26, 0
  s_cbranch_scc1 .Lhcd_exit
  global_store_b32 v4, v1, s[14:15]
.Lhcd_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 9. mul_mat_id_se_w32_q8_0: Inline-SE lookup + zero-LDS wave32 Q8_0 overwrite!
//    Eliminates super_expert_route(mode=0) AND super_expert_blend_f32!
//    Non-SE slots (~92% on 3-node TP) exit in ~10 cycles without touching dst!
//    Grid = { div_ceil(N, 4), n_used, n_tok }, WG = { 32, 1, 1 }, LDS = 0.
// =============================================================================
static inline void append_mul_mat_id_se_w32_q8_0(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_se_w32_q8_0
  .workgroup_id x y z
  .vgprs 40
  .sgprs 56
  .lds 0
  .kernarg_size 104
  .max_workgroup_size 32
  .arg by_value 0 104

  s_load_b128 s[8:11],  s[0:1], 0x0       ; se_w_va, x_va (F32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, N, n_se_w, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_load_b128 s[44:47], s[0:1], 0x50      ; unused_bias, se_ids_va
  s_load_b64  s[48:49], s[0:1], 0x60      ; unused, n_se
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; r0 = wg_x * 4
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmise_exit

  ; Coherent load e = ids[slot, tok] -> s29
  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  v_mov_b32_e32 v1, s32
  global_load_b32 v1, v1, s[12:13]
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s29, v1

  ; Scan static se_ids[0..n_se-1] for e -> matched se_idx in s50
  s_mov_b32    s50, 0
.Lmise_scan:
  s_cmp_lt_u32 s50, s49
  s_cbranch_scc0 .Lmise_exit              ; not a super-expert -> instant exit!
  s_lshl_b32   s32, s50, 2
  s_load_b32   s33, s[46:47], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, s33
  s_cbranch_scc1 .Lmise_found
  s_add_u32    s50, s50, 1
  s_branch .Lmise_scan

.Lmise_found:
  s_cmp_ge_u32 s50, s18
  s_cbranch_scc1 .Lmise_exit

  ; dst_ptr = dst + slot*dst_nb1 + tok*dst_nb2 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; x_ptr = x + (n_x > 1 ? slot*nb11 : 0) + tok*nb12 -> s[34:35]
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmise_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmise_nox:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  ; se_w expert base = se_w + se_idx * nb02 -> s[8:9]
  s_mul_i32    s32, s50, s21
  s_mul_hi_u32 s33, s50, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; 4 row pointers -> s[8:9], s[10:11], s[12:13], s[14:15]
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; 32 lanes = 8 Q8_0 blocks/iter (4 lanes/block, 8 floats/lane)
  v_lshrrev_b32_e32 v5, 2, v0             ; blk = lane >> 2 (0..7)
  v_and_b32_e32     v6, 3, v0             ; sub = lane & 3  (0..3)
  v_mul_lo_u32      v7, v5, 34            ; d_off = blk * 34
  v_lshlrev_b32_e32 v8, 3, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8            ; qs_off = blk * 34 + 2 + sub * 8
  v_lshlrev_b32_e32 v9, 5, v0             ; x_off = lane * 32 B

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32     s26, 0

.Lmise_loop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lmise_reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lmise_next
  global_load_b128 v[12:15], v9, s[34:35]
  global_load_b128 v[16:19], v9, s[34:35] offset:16
  global_load_u16  v20, v7, s[8:9]
  global_load_b32  v21, v8, s[8:9]
  global_load_b32  v22, v8, s[8:9]   offset:4
  global_load_u16  v23, v7, s[10:11]
  global_load_b32  v24, v8, s[10:11]
  global_load_b32  v25, v8, s[10:11] offset:4
  global_load_u16  v26, v7, s[12:13]
  global_load_b32  v27, v8, s[12:13]
  global_load_b32  v28, v8, s[12:13] offset:4
  global_load_u16  v29, v7, s[14:15]
  global_load_b32  v30, v8, s[14:15]
  global_load_b32  v31, v8, s[14:15] offset:4
)ASM";
    const int d_v[4]  = { 20, 23, 26, 29 };
    const int q0_v[4] = { 21, 24, 27, 30 };
    const int q1_v[4] = { 22, 25, 28, 31 };
    const int wm[4]   = { 9,  6,  3,  0 };
    for (int r = 0; r < 4; ++r) {
        char buf[1536];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v32, v%d\n"
            "  v_bfe_i32         v33, v%d, 0,  8\n"
            "  v_bfe_i32         v34, v%d, 8,  8\n"
            "  v_bfe_i32         v35, v%d, 16, 8\n"
            "  v_bfe_i32         v36, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v33, v33\n"
            "  v_cvt_f32_i32_e32 v34, v34\n"
            "  v_cvt_f32_i32_e32 v35, v35\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_mul_f32_e32     v37, v33, v12\n"
            "  v_fmac_f32_e32    v37, v34, v13\n"
            "  v_fmac_f32_e32    v37, v35, v14\n"
            "  v_fmac_f32_e32    v37, v36, v15\n"
            "  v_bfe_i32         v33, v%d, 0,  8\n"
            "  v_bfe_i32         v34, v%d, 8,  8\n"
            "  v_bfe_i32         v35, v%d, 16, 8\n"
            "  v_bfe_i32         v36, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v33, v33\n"
            "  v_cvt_f32_i32_e32 v34, v34\n"
            "  v_cvt_f32_i32_e32 v35, v35\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_fmac_f32_e32    v37, v33, v16\n"
            "  v_fmac_f32_e32    v37, v34, v17\n"
            "  v_fmac_f32_e32    v37, v35, v18\n"
            "  v_fmac_f32_e32    v37, v36, v19\n"
            "  v_fmac_f32_e32    v%d, v32, v37\n",
            wm[r], d_v[r],
            q0_v[r], q0_v[r], q0_v[r], q0_v[r],
            q1_v[r], q1_v[r], q1_v[r], q1_v[r],
            r + 1);
        s += buf;
    }
    s += R"ASM(.Lmise_next:
  s_mov_b32        exec_lo, s27
  v_add_nc_u32_e32 v5,  8,    v5
  v_add_nc_u32_e32 v7,  272,  v7
  v_add_nc_u32_e32 v8,  272,  v8
  v_add_nc_u32_e32 v9,  1024, v9
  s_add_u32        s26, s26,  8
  s_branch .Lmise_loop

.Lmise_reduce:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmise_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmise_exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmise_exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmise_exit
  global_store_b32 v32, v4, s[30:31] offset:12
.Lmise_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 10. mul_mat_w32_r1_f32: Zero-LDS wave32 1-row F32 matvec (N <= 256, K%4==0)
//     Speeds up MoE router [2048, 256] F32 (256 WGs vs 64 WGs!).
// =============================================================================
static inline void append_mul_mat_w32_r1_f32(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_r1_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 40
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0 (F32), src1 (F32)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[28:31], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmr1f_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmr1f_noz
  s_mul_i32    s32, s4, s29
  s_mul_hi_u32 s33, s4, s29
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s30
  s_mul_hi_u32 s33, s4, s30
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s34, s4
  s_cmp_le_u32 s31, 1
  s_cbranch_scc1 .Lmmr1f_zdone
  s_mov_b32    s34, 0
  s_mov_b32    s35, s4
.Lmmr1f_zdiv:
  s_cmp_ge_u32 s35, s31
  s_cbranch_scc0 .Lmmr1f_zdone
  s_sub_u32    s35, s35, s31
  s_add_u32    s34, s34, 1
  s_branch .Lmmr1f_zdiv
.Lmmr1f_zdone:
  s_mul_i32    s32, s34, s28
  s_mul_hi_u32 s33, s34, s28
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmr1f_noz:

  s_mul_i32    s32, s2, s20               ; row * nb01
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s3, s21               ; m * nb11
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s3, s22               ; m * nb1
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33

  v_lshlrev_b32_e32 v2, 2, v0             ; elem = lane * 4
  v_lshlrev_b32_e32 v3, 4, v0             ; byte_off = lane * 16
  v_mov_b32_e32     v1, 0
  s_mov_b32         s24, 0
.Lmmr1f_loop:
  s_cmp_lt_u32 s24, s16
  s_cbranch_scc0 .Lmmr1f_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v2
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lmmr1f_next
  global_load_b128 v[4:7],  v3, s[8:9]
  global_load_b128 v[8:11], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v8
  v_fmac_f32_e32 v1, v5, v9
  v_fmac_f32_e32 v1, v6, v10
  v_fmac_f32_e32 v1, v7, v11
.Lmmr1f_next:
  s_mov_b32        exec_lo, s25
  v_add_nc_u32_e32 v2,  128, v2
  v_add_nc_u32_e32 v3,  512, v3
  s_add_u32        s24, s24, 128
  s_branch .Lmmr1f_loop

.Lmmr1f_red:
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lmmr1f_exit
  v_mov_b32_e32 v2, 0
  global_store_b32 v2, v1, s[14:15]
.Lmmr1f_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 11. mul_mat_wg256_r1_bf16: 8-wave/WG BF16 matvec for tiny N <= 16, K >= 1024
//     (Qwen4 hc_inject [8192, 4] & ffn_gate_inp_shexp [2048, 1] -> 8x more waves!)
// =============================================================================
static inline void append_mul_mat_wg256_r1_bf16(std::string & s) {
    s += R"ASM(
.kernel mul_mat_wg256_r1_bf16
  .workgroup_id x y z
  .vgprs 16
  .sgprs 40
  .lds 32
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0 (BF16), src1 (F32)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[28:31], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmm256b_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmm256b_noz
  s_mul_i32    s32, s4, s29
  s_mul_hi_u32 s33, s4, s29
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s30
  s_mul_hi_u32 s33, s4, s30
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s34, s4
  s_cmp_le_u32 s31, 1
  s_cbranch_scc1 .Lmm256b_zdone
  s_mov_b32    s34, 0
  s_mov_b32    s35, s4
.Lmm256b_zdiv:
  s_cmp_ge_u32 s35, s31
  s_cbranch_scc0 .Lmm256b_zdone
  s_sub_u32    s35, s35, s31
  s_add_u32    s34, s34, 1
  s_branch .Lmm256b_zdiv
.Lmm256b_zdone:
  s_mul_i32    s32, s34, s28
  s_mul_hi_u32 s33, s34, s28
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmm256b_noz:

  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33

  v_lshlrev_b32_e32 v2, 2, v0             ; elem = tid * 4 (0..1020)
  v_lshlrev_b32_e32 v3, 3, v0             ; w_off = tid * 8 B (4 bf16)
  v_lshlrev_b32_e32 v4, 4, v0             ; x_off = tid * 16 B (4 f32)
  v_mov_b32_e32     v1, 0
  s_mov_b32         s24, 0
.Lmm256b_loop:
  s_cmp_lt_u32 s24, s16
  s_cbranch_scc0 .Lmm256b_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v2
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lmm256b_next
  global_load_b64  v[6:7],  v3, s[8:9]
  global_load_b128 v[8:11], v4, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v12, 16, v6
  v_and_b32_e32     v13, 0xffff0000, v6
  v_lshlrev_b32_e32 v14, 16, v7
  v_and_b32_e32     v15, 0xffff0000, v7
  v_fmac_f32_e32 v1, v12, v8
  v_fmac_f32_e32 v1, v13, v9
  v_fmac_f32_e32 v1, v14, v10
  v_fmac_f32_e32 v1, v15, v11
.Lmm256b_next:
  s_mov_b32        exec_lo, s25
  v_add_nc_u32_e32 v2,  1024, v2
  v_add_nc_u32_e32 v3,  2048, v3
  v_add_nc_u32_e32 v4,  4096, v4
  s_add_u32        s24, s24,  1024
  s_branch .Lmm256b_loop

.Lmm256b_red:
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v2

  v_lshrrev_b32_e32 v2, 5, v0             ; wave_id (0..7)
  v_and_b32_e32     v3, 31, v0            ; lane (0..31)
  v_cmp_eq_u32_e32  vcc_lo, 0, v3
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lmm256b_wskip
  v_lshlrev_b32_e32 v4, 2, v2
  ds_store_b32      v4, v1
.Lmm256b_wskip:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lmm256b_exit
  v_mov_b32_e32 v4, 0
  ds_load_b128  v[5:8],   v4
  ds_load_b128  v[9:12],  v4 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v5, v5, v6
  v_add_f32_e32 v7, v7, v8
  v_add_f32_e32 v9, v9, v10
  v_add_f32_e32 v11, v11, v12
  v_add_f32_e32 v5, v5, v7
  v_add_f32_e32 v9, v9, v11
  v_add_f32_e32 v1, v5, v9
  global_store_b32 v4, v1, s[14:15]
.Lmm256b_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 12. Multi-token (M = 2..16, tiled 4 tokens/wave) Q8_16 DP4A wave32 kernels!
//     Loads 1 weight row ONCE and computes 4 tokens (m0..m3) in parallel ->
//     up to 4x LESS DRAM weight traffic for MTP speculative verify & small-batch!
//     Uses standard ka_mul_mat_vec4_t (64 B) with ka.pad = M!
//     Grid = { N, div_ceil(M, 4), ne2 }, WG = { 32, 1, 1 }, LDS = 0.
// =============================================================================
static inline void append_dp4a_m4_prologue(std::string & s, const std::string & pfx, int vgprs, int sgprs) {
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
        "  .workgroup_id x y z\n"
        "  .vgprs %d\n"
        "  .sgprs %d\n"
        "  .lds 0\n"
        "  .kernarg_size 64\n"
        "  .max_workgroup_size 32\n"
        "  .arg by_value 0 64\n\n",
        vgprs, sgprs);
    s += hdr;
    s += R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (Q8_16)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s23
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(noz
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
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zdone
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
)ASM" + pfx + R"ASM(zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 )ASM" + pfx + R"ASM(zdone
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch )ASM" + pfx + R"ASM(zdiv
)ASM" + pfx + R"ASM(zdone:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM" + pfx + R"ASM(noz:

  ; w_ptr = src0 + row * nb01 -> s[8:9]
  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; dst_ptr = dst + m0 * nb1 + row * 4 -> s[30:31]
  s_mul_i32    s32, s29, s22
  s_mul_hi_u32 s33, s29, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 4 token Q8_16 pointers: s[10:11]=x0, s[12:13]=x1, s[14:15]=x2, s[34:35]=x3
  s_sub_u32    s24, s23, 1                ; M - 1
  s_add_u32    s25, s29, 1
  s_min_u32    s25, s25, s24
  s_add_u32    s26, s29, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s29, 3
  s_min_u32    s27, s27, s24
  s_mul_i32    s32, s25, s21
  s_mul_hi_u32 s33, s25, s21
  s_add_u32    s12, s10, s32
  s_addc_u32   s13, s11, s33
  s_mul_i32    s32, s26, s21
  s_mul_hi_u32 s33, s26, s21
  s_add_u32    s14, s10, s32
  s_addc_u32   s15, s11, s33
  s_mul_i32    s32, s27, s21
  s_mul_hi_u32 s33, s27, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
)ASM";
}

static inline void append_dp4a_m4_epilogue(std::string & s, const std::string & pfx) {
    s += pfx + "reduce:\n";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s23, s29             ; M - m0
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32     s30, s30, s22
  s_addc_u32    s31, s31, 0
  global_store_b32 v32, v2, s[30:31]
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32     s30, s30, s22
  s_addc_u32    s31, s31, 0
  global_store_b32 v32, v3, s[30:31]
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32     s30, s30, s22
  s_addc_u32    s31, s31, 0
  global_store_b32 v32, v4, s[30:31]
)ASM" + pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// 12a. Q4_K / Q5_K x 4 tokens Q8_16 DP4A:
//   - Q4_K: 16-lane b64 (2 superblocks/wave) + 2 output rows/wave (grid.x = ceil(N/2), 60 VGPRs, 0 LDS!)
//     2x wider W loads, 2x fewer loop iters, 2x fewer x L1/L2 loads, m_rem early exit!
//   - Q5_K: 16-lane b64 (2 superblocks/wave), 1 output row/wave (grid.x = N, 64 VGPRs, 0 LDS!)
static inline void append_mul_mat_w32_q45_K_m4_dp4a(std::string & s, const char * name, bool is_q5) {
    const std::string pfx = std::string(".L") + name + "_";
    const int blk_bytes = is_q5 ? 176 : 144;
    const int qs_base   = is_q5 ? 48  : 16;
    s += "\n.kernel "; s += name; s += "\n";

    if (!is_q5) {
        // 2-row/wave, 16-lane b64 Q4_K x 4 tokens!
        s += "  .workgroup_id x y z\n"
             "  .vgprs 60\n"
             "  .sgprs 48\n"
             "  .lds 0\n"
             "  .kernarg_size 64\n"
             "  .max_workgroup_size 32\n"
             "  .arg by_value 0 64\n\n"
             "  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (Q8_16)\n"
             "  s_load_b64  s[14:15], s[0:1], 0x10      ; dst\n"
             "  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N\n"
             "  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, M\n"
             "  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2\n"
             "  s_waitcnt lgkmcnt(0)\n\n"
             "  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2\n"
             "  s_cmp_ge_u32 s28, s17\n"
             "  s_cbranch_scc1 " + pfx + "exit\n"
             "  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4\n"
             "  s_cmp_ge_u32 s29, s23\n"
             "  s_cbranch_scc1 " + pfx + "exit\n\n"
             "  s_cmp_eq_u32 s4, 0\n"
             "  s_cbranch_scc1 " + pfx + "noz\n"
             "  s_mul_i32    s32, s4, s41\n"
             "  s_mul_hi_u32 s33, s4, s41\n"
             "  s_add_u32    s10, s10, s32\n"
             "  s_addc_u32   s11, s11, s33\n"
             "  s_mul_i32    s32, s4, s42\n"
             "  s_mul_hi_u32 s33, s4, s42\n"
             "  s_add_u32    s14, s14, s32\n"
             "  s_addc_u32   s15, s15, s33\n"
             "  s_mov_b32    s44, s4\n"
             "  s_cmp_le_u32 s43, 1\n"
             "  s_cbranch_scc1 " + pfx + "zdone\n"
             "  s_mov_b32    s44, 0\n"
             "  s_mov_b32    s45, s4\n" + pfx + "zdiv:\n"
             "  s_cmp_ge_u32 s45, s43\n"
             "  s_cbranch_scc0 " + pfx + "zdone\n"
             "  s_sub_u32    s45, s45, s43\n"
             "  s_add_u32    s44, s44, 1\n"
             "  s_branch " + pfx + "zdiv\n" + pfx + "zdone:\n"
             "  s_mul_i32    s32, s44, s40\n"
             "  s_mul_hi_u32 s33, s44, s40\n"
             "  s_add_u32    s8,  s8,  s32\n"
             "  s_addc_u32   s9,  s9,  s33\n" + pfx + "noz:\n\n"
             "  ; w1_ptr = src0 + min(r0+1, N-1) * nb01 -> s[36:37], w0_ptr -> s[8:9]\n"
             "  s_sub_u32    s24, s17, 1\n"
             "  s_add_u32    s25, s28, 1\n"
             "  s_min_u32    s25, s25, s24\n"
             "  s_mul_i32    s32, s25, s20\n"
             "  s_mul_hi_u32 s33, s25, s20\n"
             "  s_add_u32    s36, s8,  s32\n"
             "  s_addc_u32   s37, s9,  s33\n"
             "  s_mul_i32    s32, s28, s20\n"
             "  s_mul_hi_u32 s33, s28, s20\n"
             "  s_add_u32    s8,  s8,  s32\n"
             "  s_addc_u32   s9,  s9,  s33\n\n"
             "  ; dst_ptr = dst + m0 * nb1 + r0 * 4 -> s[30:31]\n"
             "  s_mul_i32    s32, s29, s22\n"
             "  s_mul_hi_u32 s33, s29, s22\n"
             "  s_add_u32    s30, s14, s32\n"
             "  s_addc_u32   s31, s15, s33\n"
             "  s_lshl_b32   s32, s28, 2\n"
             "  s_lshr_b32   s33, s28, 30\n"
             "  s_add_u32    s30, s30, s32\n"
             "  s_addc_u32   s31, s31, s33\n\n"
             "  ; 4 token Q8_16 pointers: s[10:11]=x0, s[12:13]=x1, s[14:15]=x2, s[34:35]=x3\n"
             "  s_sub_u32    s24, s23, 1\n"
             "  s_add_u32    s25, s29, 1\n"
             "  s_min_u32    s25, s25, s24\n"
             "  s_add_u32    s26, s29, 2\n"
             "  s_min_u32    s26, s26, s24\n"
             "  s_add_u32    s27, s29, 3\n"
             "  s_min_u32    s27, s27, s24\n"
             "  s_mul_i32    s32, s25, s21\n"
             "  s_mul_hi_u32 s33, s25, s21\n"
             "  s_add_u32    s12, s10, s32\n"
             "  s_addc_u32   s13, s11, s33\n"
             "  s_mul_i32    s32, s26, s21\n"
             "  s_mul_hi_u32 s33, s26, s21\n"
             "  s_add_u32    s14, s10, s32\n"
             "  s_addc_u32   s15, s11, s33\n"
             "  s_mul_i32    s32, s27, s21\n"
             "  s_mul_hi_u32 s33, s27, s21\n"
             "  s_add_u32    s34, s10, s32\n"
             "  s_addc_u32   s35, s11, s33\n"
             "  s_mul_i32    s32, s29, s21\n"
             "  s_mul_hi_u32 s33, s29, s21\n"
             "  s_add_u32    s10, s10, s32\n"
             "  s_addc_u32   s11, s11, s33\n"
             "  s_sub_u32    s26, s23, s29              ; m_rem = M - m0\n\n"
             "  v_mov_b32_e32 v1,  0\n"
             "  v_mov_b32_e32 v2,  0\n"
             "  v_mov_b32_e32 v3,  0\n"
             "  v_mov_b32_e32 v4,  0\n"
             "  v_mov_b32_e32 v56, 0\n"
             "  v_mov_b32_e32 v57, 0\n"
             "  v_mov_b32_e32 v58, 0\n"
             "  v_mov_b32_e32 v59, 0\n\n"
             "  ; 16-lane b64 lane mapping (2 superblocks/wave)\n"
             "  v_lshrrev_b32_e32 v46, 4,  v0           ; hw = lane >> 4 (0 or 1) -> my_sb init\n"
             "  v_and_b32_e32     v42, 15, v0           ; l16 = lane & 15\n"
             "  v_lshrrev_b32_e32 v7,  2,  v42          ; g = l16 >> 2 (0..3)\n"
             "  v_and_b32_e32     v6,  1,  v7\n"
             "  v_lshlrev_b32_e32 v6,  4,  v6           ; sh = (g & 1) * 16\n"
             "  v_and_b32_e32     v43, 3,  v42          ; sub = l16 & 3\n"
             "  v_lshrrev_b32_e32 v44, 1,  v43\n"
             "  v_lshlrev_b32_e32 v45, 2,  v7\n"
             "  v_add_nc_u32_e32  v44, v45, v44         ; b_lo\n"
             "  v_mul_lo_u32      v44, v44, 24\n"
             "  v_mul_lo_u32      v45, v46, 384\n"
             "  v_add_nc_u32_e32  v44, v45, v44\n"
             "  v_and_b32_e32     v45, 1,  v43\n"
             "  v_lshlrev_b32_e32 v45, 3,  v45\n"
             "  v_add_nc_u32_e32  v5,  v44, v45         ; x_lo_qs_off (b64)\n"
             "  v_add_nc_u32_e32  v40, 16,  v44         ; x_lo_ds_off (b64)\n"
             "  v_mul_lo_u32      v45, v46, 144\n"
             "  v_lshlrev_b32_e32 v41, 2,  v43\n"
             "  v_add_nc_u32_e32  v41, v45, v41         ; hdr_off\n"
             "  v_lshlrev_b32_e32 v8,  3,  v42\n"
             "  v_add_nc_u32_e32  v8,  16, v8\n"
             "  v_add_nc_u32_e32  v8,  v45, v8          ; qs_off (b64)\n"
             "  v_lshlrev_b32_e32 v42, 6,  v46          ; bpermute addrs\n"
             "  v_add_nc_u32_e32  v43, 4,  v42\n"
             "  v_add_nc_u32_e32  v44, 8,  v42\n"
             "  v_add_nc_u32_e32  v45, 12, v42\n"
             "  s_mov_b32         s25, 0\n\n" + pfx + "qloop:\n"
             "  s_cmp_lt_u32  s25, s16\n"
             "  s_cbranch_scc0 " + pfx + "reduce\n"
             "  v_cmp_gt_u32_e32 vcc_lo, s16, v46\n"
             "  s_and_saveexec_b32 s24, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "qnext\n"
             "  ; Issue BOTH rows' W loads + Token 0 x loads in parallel (8 loads in flight!)\n"
             "  global_load_b32  v9,       v41, s[8:9]\n"
             "  global_load_b32  v10,      v41, s[36:37]\n"
             "  global_load_b64  v[20:21], v8,  s[8:9]\n"
             "  global_load_b64  v[22:23], v8,  s[36:37]\n"
             "  global_load_b64  v[12:13], v5,  s[10:11]\n"
             "  global_load_b64  v[14:15], v5,  s[10:11] offset:48\n"
             "  global_load_b64  v[16:17], v40, s[10:11]\n"
             "  global_load_b64  v[18:19], v40, s[10:11] offset:48\n"
             "  s_waitcnt vmcnt(4)\n";
        for (int r = 0; r < 2; ++r) {
            const int hv = (r == 0) ? 9 : 10;
            const int sc = (r == 0) ? 24 : 28;
            char ubuf[2048];
            std::snprintf(ubuf, sizeof(ubuf),
                "  ds_bpermute_b32   v32, v42, v%d\n"
                "  ds_bpermute_b32   v34, v43, v%d\n"
                "  ds_bpermute_b32   v35, v44, v%d\n"
                "  ds_bpermute_b32   v36, v45, v%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v33, 16, v32\n"
                "  v_and_b32_e32     v32, 0xffff, v32\n"
                "  v_cvt_f32_f16_e32 v32, v32\n"
                "  v_cvt_f32_f16_e32 v33, v33\n"
                "  v_lshrrev_b32_e32 v34, v6, v34\n"
                "  v_lshrrev_b32_e32 v35, v6, v35\n"
                "  v_lshrrev_b32_e32 v36, v6, v36\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v7\n"
                "  v_and_b32_e32     v%d, 63, v34\n"
                "  v_and_b32_e32     v%d, 63, v35\n"
                "  v_bfe_u32         v%d, v34, 8, 6\n"
                "  v_bfe_u32         v%d, v35, 8, 6\n"
                "  v_and_b32_e32     v38, 15, v36\n"
                "  v_bfe_u32         v39, v34, 6, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v%d, v38, v%d, vcc_lo\n"
                "  v_bfe_u32         v38, v36, 4, 4\n"
                "  v_bfe_u32         v39, v35, 6, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v%d, v38, v%d, vcc_lo\n"
                "  v_bfe_u32         v38, v36, 8, 4\n"
                "  v_bfe_u32         v39, v34, 14, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v%d, v38, v%d, vcc_lo\n"
                "  v_bfe_u32         v38, v36, 12, 4\n"
                "  v_bfe_u32         v39, v35, 14, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v%d, v38, v%d, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v%d, v%d\n"
                "  v_cvt_f32_u32_e32 v%d, v%d\n"
                "  v_cvt_f32_u32_e32 v%d, v%d\n"
                "  v_cvt_f32_u32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v32, v%d\n"
                "  v_mul_f32_e32     v%d, v33, v%d\n"
                "  v_mul_f32_e32     v%d, v32, v%d\n"
                "  v_mul_f32_e32     v%d, v33, v%d\n",
                hv, hv, hv, hv,
                sc, sc + 1, sc + 2, sc + 3,
                sc, sc, sc + 1, sc + 1, sc + 2, sc + 2, sc + 3, sc + 3,
                sc, sc, sc + 1, sc + 1, sc + 2, sc + 2, sc + 3, sc + 3,
                sc, sc, sc + 1, sc + 1, sc + 2, sc + 2, sc + 3, sc + 3);
            s += ubuf;
        }
        const char * xreg[4] = { "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]" };
        auto emit_two_row_dot = [&](int cur, int t) {
            for (int r = 0; r < 2; ++r) {
                const int q0  = (r == 0) ? 20 : 22;
                const int q1  = q0 + 1;
                const int sc  = (r == 0) ? 24 : 28;
                const int acc = (r == 0) ? (1 + t) : (56 + t);
                char dbuf[1024];
                std::snprintf(dbuf, sizeof(dbuf),
                    "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n"
                    "  v_dot4_i32_iu8    v32, v38, v%d, 0   neg_lo:[0,1,0]\n"
                    "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n"
                    "  v_dot4_i32_iu8    v32, v38, v%d, v32 neg_lo:[0,1,0]\n"
                    "  v_cvt_f32_i32_e32 v32, v32\n"
                    "  v_mul_f32_e32     v38, v%d, v%d\n"
                    "  v_fmac_f32_e32    v%d, v38, v32\n"
                    "  v_lshrrev_b32_e32 v38, 4, v%d\n"
                    "  v_and_b32_e32     v38, 0x0f0f0f0f, v38\n"
                    "  v_dot4_i32_iu8    v33, v38, v%d, 0   neg_lo:[0,1,0]\n"
                    "  v_lshrrev_b32_e32 v38, 4, v%d\n"
                    "  v_and_b32_e32     v38, 0x0f0f0f0f, v38\n"
                    "  v_dot4_i32_iu8    v33, v38, v%d, v33 neg_lo:[0,1,0]\n"
                    "  v_cvt_f32_i32_e32 v33, v33\n"
                    "  v_mul_f32_e32     v38, v%d, v%d\n"
                    "  v_fmac_f32_e32    v%d, v38, v33\n"
                    "  v_mul_f32_e32     v38, v%d, v%d\n"
                    "  v_fmac_f32_e32    v38, v%d, v%d\n"
                    "  v_add_f32_e32     v38, v38, v38\n"
                    "  v_sub_f32_e32     v%d, v%d, v38\n",
                    q0, cur, q1, cur + 1, sc, cur + 4, acc,
                    q0, cur + 2, q1, cur + 3, sc + 2, cur + 6, acc,
                    sc + 1, cur + 5, sc + 3, cur + 7, acc, acc);
                s += dbuf;
            }
        };
        for (int t = 0; t < 4; ++t) {
            const int cur = (t & 1) ? 48 : 12;
            const int nxt = (t & 1) ? 12 : 48;
            if (t < 3) {
                char pbuf[512];
                std::snprintf(pbuf, sizeof(pbuf),
                    "  s_cmp_le_u32 s26, %d\n"
                    "  s_cbranch_scc1 %st%d_last\n"
                    "  global_load_b64  v[%d:%d], v5,  %s\n"
                    "  global_load_b64  v[%d:%d], v5,  %s offset:48\n"
                    "  global_load_b64  v[%d:%d], v40, %s\n"
                    "  global_load_b64  v[%d:%d], v40, %s offset:48\n"
                    "  s_waitcnt vmcnt(4)\n",
                    t + 1, pfx.c_str(), t,
                    nxt, nxt + 1, xreg[t + 1], nxt + 2, nxt + 3, xreg[t + 1],
                    nxt + 4, nxt + 5, xreg[t + 1], nxt + 6, nxt + 7, xreg[t + 1]);
                s += pbuf;
                emit_two_row_dot(cur, t);
                s += "  s_branch " + pfx + "t" + std::to_string(t) + "_next\n"
                     + pfx + "t" + std::to_string(t) + "_last:\n"
                     "  s_waitcnt vmcnt(0)\n";
                emit_two_row_dot(cur, t);
                s += "  s_branch " + pfx + "qnext\n"
                     + pfx + "t" + std::to_string(t) + "_next:\n";
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_two_row_dot(cur, t);
            }
        }
        s += pfx + "qnext:\n"
             "  s_mov_b32         exec_lo, s24\n"
             "  v_add_nc_u32_e32  v46, 2,   v46\n"
             "  v_add_nc_u32_e32  v41, 288, v41\n"
             "  v_add_nc_u32_e32  v8,  288, v8\n"
             "  v_add_nc_u32_e32  v5,  768, v5\n"
             "  v_add_nc_u32_e32  v40, 768, v40\n"
             "  s_add_u32         s25, s25, 2\n"
             "  s_branch " + pfx + "qloop\n\n"
             + pfx + "reduce:\n";
        static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v32, v56 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v57 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v58 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v59 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v56, v56, v32\n";
            s += "  v_add_f32_e32 v57, v57, v33\n";
            s += "  v_add_f32_e32 v58, v58, v34\n";
            s += "  v_add_f32_e32 v59, v59, v35\n";
        }
        s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
             "  s_and_saveexec_b32 s24, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "exit\n"
             "  v_mov_b32_e32 v32, 0\n"
             "  s_add_u32     s27, s28, 1              ; r1 = r0 + 1\n";
        for (int t = 0; t < 4; ++t) {
            char sbuf[384];
            std::snprintf(sbuf, sizeof(sbuf),
                "%s"
                "  global_store_b32 v32, v%d, s[30:31]\n"
                "  s_cmp_lt_u32  s27, s17\n"
                "  s_cbranch_scc0 %sst%d_skip\n"
                "  global_store_b32 v32, v%d, s[30:31] offset:4\n"
                "%sst%d_skip:\n",
                (t == 0) ? "" : ("  s_cmp_lt_u32 s26, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 " + pfx + "exit\n  s_add_u32 s30, s30, s22\n  s_addc_u32 s31, s31, 0\n").c_str(),
                1 + t, pfx.c_str(), t, 56 + t, pfx.c_str(), t);
            s += sbuf;
        }
        s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
        return;
    }

    // Q5_K: 16-lane b64 (2 superblocks/wave), 1 row/wave!
    append_dp4a_m4_prologue(s, pfx, 64, 48);
    s += "  s_sub_u32         s26, s23, s29         ; m_rem = M - m0\n"
         "  v_lshrrev_b32_e32 v46, 4,  v0           ; hw = lane >> 4\n"
         "  v_and_b32_e32     v42, 15, v0           ; l16 = lane & 15\n"
         "  v_lshrrev_b32_e32 v7,  2,  v42          ; g\n"
         "  v_and_b32_e32     v6,  1,  v7\n"
         "  v_lshlrev_b32_e32 v6,  4,  v6           ; sh\n"
         "  v_and_b32_e32     v43, 3,  v42          ; sub\n"
         "  v_lshrrev_b32_e32 v44, 1,  v43\n"
         "  v_lshlrev_b32_e32 v45, 2,  v7\n"
         "  v_add_nc_u32_e32  v44, v45, v44\n"
         "  v_mul_lo_u32      v44, v44, 24\n"
         "  v_mul_lo_u32      v45, v46, 384\n"
         "  v_add_nc_u32_e32  v44, v45, v44\n"
         "  v_and_b32_e32     v45, 1,  v43\n"
         "  v_lshlrev_b32_e32 v45, 3,  v45\n"
         "  v_add_nc_u32_e32  v5,  v44, v45         ; x_lo_qs_off\n"
         "  v_add_nc_u32_e32  v40, 16,  v44         ; x_lo_ds_off\n"
         "  v_mul_lo_u32      v45, v46, 176\n"
         "  v_lshlrev_b32_e32 v41, 2,  v43\n"
         "  v_add_nc_u32_e32  v41, v45, v41         ; hdr_off\n"
         "  v_lshlrev_b32_e32 v58, 3,  v43\n"
         "  v_add_nc_u32_e32  v58, 16, v58\n"
         "  v_add_nc_u32_e32  v58, v45, v58         ; qh_off (b64)\n"
         "  v_lshlrev_b32_e32 v8,  3,  v42\n"
         "  v_add_nc_u32_e32  v8,  48, v8\n"
         "  v_add_nc_u32_e32  v8,  v45, v8          ; qs_off (b64)\n"
         "  v_lshlrev_b32_e32 v59, 1,  v7           ; qh_sh0\n"
         "  v_add_nc_u32_e32  v60, 1,  v59          ; qh_sh1\n"
         "  v_lshlrev_b32_e32 v42, 6,  v46\n"
         "  v_add_nc_u32_e32  v43, 4,  v42\n"
         "  v_add_nc_u32_e32  v44, 8,  v42\n"
         "  v_add_nc_u32_e32  v45, 12, v42\n"
         "  s_mov_b32         s25, 0\n"
         + pfx + "qloop:\n"
         "  s_cmp_lt_u32  s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v46\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "qnext\n"
         "  global_load_b32  v9,       v41, s[8:9]\n"
         "  global_load_b64  v[56:57], v58, s[8:9]\n"
         "  global_load_b64  v[20:21], v8,  s[8:9]\n"
         "  global_load_b64  v[12:13], v5,  s[10:11]\n"
         "  global_load_b64  v[14:15], v5,  s[10:11] offset:48\n"
         "  global_load_b64  v[16:17], v40, s[10:11]\n"
         "  global_load_b64  v[18:19], v40, s[10:11] offset:48\n"
         "  s_waitcnt vmcnt(4)\n"
         "  ds_bpermute_b32   v32, v42, v9\n"
         "  ds_bpermute_b32   v28, v43, v9\n"
         "  ds_bpermute_b32   v29, v44, v9\n"
         "  ds_bpermute_b32   v30, v45, v9\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_lshrrev_b32_e32 v33, 16, v32\n"
         "  v_and_b32_e32     v32, 0xffff, v32\n"
         "  v_cvt_f32_f16_e32 v32, v32\n"
         "  v_cvt_f32_f16_e32 v33, v33\n"
         "  v_lshrrev_b32_e32 v28, v6, v28\n"
         "  v_lshrrev_b32_e32 v29, v6, v29\n"
         "  v_lshrrev_b32_e32 v30, v6, v30\n"
         "  v_cmp_gt_u32_e32  vcc_lo, 2, v7\n"
         "  v_and_b32_e32     v34, 63, v28\n"
         "  v_and_b32_e32     v35, 63, v29\n"
         "  v_bfe_u32         v36, v28, 8, 6\n"
         "  v_bfe_u32         v37, v29, 8, 6\n"
         "  v_and_b32_e32     v38, 15, v30\n"
         "  v_bfe_u32         v39, v28, 6, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
         "  v_bfe_u32         v38, v30, 4, 4\n"
         "  v_bfe_u32         v39, v29, 6, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
         "  v_bfe_u32         v38, v30, 8, 4\n"
         "  v_bfe_u32         v39, v28, 14, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
         "  v_bfe_u32         v38, v30, 12, 4\n"
         "  v_bfe_u32         v39, v29, 14, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
         "  v_cvt_f32_u32_e32 v34, v34\n"
         "  v_cvt_f32_u32_e32 v35, v35\n"
         "  v_cvt_f32_u32_e32 v36, v36\n"
         "  v_cvt_f32_u32_e32 v37, v37\n"
         "  v_mul_f32_e32     v34, v32, v34\n"
         "  v_mul_f32_e32     v35, v33, v35\n"
         "  v_mul_f32_e32     v36, v32, v36\n"
         "  v_mul_f32_e32     v37, v33, v37\n"
         "  v_and_b32_e32     v22, 0x0f0f0f0f, v20\n"
         "  v_lshrrev_b32_e32 v39, v59, v56\n"
         "  v_and_b32_e32     v39, 0x01010101, v39\n"
         "  v_lshl_or_b32     v22, v39, 4, v22\n"
         "  v_and_b32_e32     v23, 0x0f0f0f0f, v21\n"
         "  v_lshrrev_b32_e32 v39, v59, v57\n"
         "  v_and_b32_e32     v39, 0x01010101, v39\n"
         "  v_lshl_or_b32     v23, v39, 4, v23\n"
         "  v_lshrrev_b32_e32 v24, 4, v20\n"
         "  v_and_b32_e32     v24, 0x0f0f0f0f, v24\n"
         "  v_lshrrev_b32_e32 v39, v60, v56\n"
         "  v_and_b32_e32     v39, 0x01010101, v39\n"
         "  v_lshl_or_b32     v24, v39, 4, v24\n"
         "  v_lshrrev_b32_e32 v25, 4, v21\n"
         "  v_and_b32_e32     v25, 0x0f0f0f0f, v25\n"
         "  v_lshrrev_b32_e32 v39, v60, v57\n"
         "  v_and_b32_e32     v39, 0x01010101, v39\n"
         "  v_lshl_or_b32     v25, v39, 4, v25\n";
    const char * xreg[4] = { "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]" };
    auto emit_q5_dot = [&](int cur, int t) {
        char dbuf[768];
        std::snprintf(dbuf, sizeof(dbuf),
            "  v_dot4_i32_iu8    v28, v22, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v28, v23, v%d, v28 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v28, v28\n"
            "  v_mul_f32_e32     v38, v34, v%d\n"
            "  v_fmac_f32_e32    v%d, v38, v28\n"
            "  v_dot4_i32_iu8    v29, v24, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v29, v25, v%d, v29 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v29, v29\n"
            "  v_mul_f32_e32     v38, v36, v%d\n"
            "  v_fmac_f32_e32    v%d, v38, v29\n"
            "  v_mul_f32_e32     v38, v35, v%d\n"
            "  v_fmac_f32_e32    v38, v37, v%d\n"
            "  v_add_f32_e32     v38, v38, v38\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            cur, cur + 1, cur + 4, t + 1,
            cur + 2, cur + 3, cur + 6, t + 1,
            cur + 5, cur + 7, t + 1, t + 1);
        s += dbuf;
    };
    for (int t = 0; t < 4; ++t) {
        const int cur = (t & 1) ? 48 : 12;
        const int nxt = (t & 1) ? 12 : 48;
        if (t < 3) {
            char pbuf[512];
            std::snprintf(pbuf, sizeof(pbuf),
                "  s_cmp_le_u32 s26, %d\n"
                "  s_cbranch_scc1 %st%d_last\n"
                "  global_load_b64  v[%d:%d], v5,  %s\n"
                "  global_load_b64  v[%d:%d], v5,  %s offset:48\n"
                "  global_load_b64  v[%d:%d], v40, %s\n"
                "  global_load_b64  v[%d:%d], v40, %s offset:48\n"
                "  s_waitcnt vmcnt(4)\n",
                t + 1, pfx.c_str(), t,
                nxt, nxt + 1, xreg[t + 1], nxt + 2, nxt + 3, xreg[t + 1],
                nxt + 4, nxt + 5, xreg[t + 1], nxt + 6, nxt + 7, xreg[t + 1]);
            s += pbuf;
            emit_q5_dot(cur, t);
            s += "  s_branch " + pfx + "t" + std::to_string(t) + "_next\n"
                 + pfx + "t" + std::to_string(t) + "_last:\n"
                 "  s_waitcnt vmcnt(0)\n";
            emit_q5_dot(cur, t);
            s += "  s_branch " + pfx + "qnext\n"
                 + pfx + "t" + std::to_string(t) + "_next:\n";
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
            emit_q5_dot(cur, t);
        }
    }
    char adv[384];
    std::snprintf(adv, sizeof(adv),
        "%sqnext:\n"
        "  s_mov_b32         exec_lo, s24\n"
        "  v_add_nc_u32_e32  v46, 2,   v46\n"
        "  v_add_nc_u32_e32  v41, %d,  v41\n"
        "  v_add_nc_u32_e32  v58, %d,  v58\n"
        "  v_add_nc_u32_e32  v8,  %d,  v8\n"
        "  v_add_nc_u32_e32  v5,  768, v5\n"
        "  v_add_nc_u32_e32  v40, 768, v40\n"
        "  s_add_u32         s25, s25, 2\n"
        "  s_branch %sqloop\n\n",
        pfx.c_str(), 2 * blk_bytes, 2 * blk_bytes, 2 * blk_bytes, pfx.c_str());
    s += adv;
    (void) qs_base;
    append_dp4a_m4_epilogue(s, pfx);
}

// 12b. Q6_K x 4 tokens Q8_16 DP4A (16-lane b64 = 2 superblocks/wave, ZERO ds_bpermute,
//      2x wider W & X loads, 2x fewer cvt/fma/fmac, cross-iter W+T0 software pipelining,
//      ZERO vmcnt(0) stalls in main loop, 48 VGPRs -> full max occupancy!)
static inline void append_mul_mat_w32_q6_K_m4_dp4a(std::string & s) {
    const std::string pfx = ".Lmul_mat_w32_q6_K_m4_dp4a_";
    s += "\n.kernel mul_mat_w32_q6_K_m4_dp4a\n";
    append_dp4a_m4_prologue(s, pfx, 48, 48);
    s += R"ASM(  v_lshrrev_b32_e32 v34, 4,  v0           ; hw = lane >> 4 (0 or 1)
  v_and_b32_e32     v35, 15, v0           ; l16 = lane & 15 (0..15)
  v_lshrrev_b32_e32 v36, 3,  v35          ; h = l16 >> 3 (0 or 1)
  v_bfe_u32         v37, v35, 2, 1        ; sub = (l16 >> 2) & 1 (0 or 1)
  v_and_b32_e32     v20, 3,  v35          ; l2 = l16 & 3 (0..3)
  v_lshlrev_b32_e32 v21, 3,  v36          ; h * 8
  v_lshlrev_b32_e32 v22, 1,  v37          ; sub * 2
  v_lshrrev_b32_e32 v23, 1,  v20          ; l2 >> 1
  v_add_nc_u32_e32  v21, v21, v22
  v_add_nc_u32_e32  v21, v21, v23         ; b_lo (0..15)
  v_mul_lo_u32      v22, v21, 24          ; b_lo * 24
  v_mul_lo_u32      v23, v34, 384         ; hw * 384
  v_add_nc_u32_e32  v22, v23, v22         ; hw*384 + b_lo*24
  v_and_b32_e32     v23, 1,  v20
  v_lshlrev_b32_e32 v23, 3,  v23          ; (l2 & 1) * 8
  v_add_nc_u32_e32  v5,  v22, v23         ; x_lo_qs_off (b64!)
  v_add_nc_u32_e32  v11, 16,  v22         ; x_lo_ds_off (b64!)

  v_mul_lo_u32      v22, v34, 210         ; hw * 210
  v_lshlrev_b32_e32 v7,  3,  v35          ; l16 * 8
  v_add_nc_u32_e32  v7,  v22, v7          ; ql_off = hw*210 + l16*8 (b64!)
  v_lshlrev_b32_e32 v8,  5,  v36          ; h * 32
  v_lshlrev_b32_e32 v23, 3,  v20          ; l2 * 8
  v_add_nc_u32_e32  v8,  v8,  v23
  v_add_nc_u32_e32  v8,  128, v8
  v_add_nc_u32_e32  v8,  v22, v8          ; qh_off = hw*210 + 128 + h*32 + l2*8 (b64!)
  v_lshlrev_b32_e32 v6,  3,  v36          ; h * 8
  v_add_nc_u32_e32  v6,  192, v6
  v_add_nc_u32_e32  v6,  v22, v6          ; sc_off = hw*210 + 192 + h*8 (b64!)
  v_and_b32_e32     v9,  3,  v21
  v_lshlrev_b32_e32 v9,  3,  v9           ; sc_bit_off = (b_lo & 3) * 8
  v_add_nc_u32_e32  v31, 208, v22         ; d_off = hw*210 + 208 (u16!)
  v_lshlrev_b32_e32 v10, 1,  v37          ; qh_sh0 = sub * 2

  s_sub_u32         s37, s23, s29         ; m_rem = M - m0 (loop-invariant!)
  s_mov_b32         s38, 0x03030303       ; lo qh 2-bit mask
  s_mov_b32         s39, 0x0f0f0f0f       ; ql 4-bit mask
  s_mov_b32         s40, 0x30303030       ; hi qh 2-bit mask
  s_mov_b32         s41, 0xc2800000       ; -64.0f (16-lane b64 Q8_16 sum factor)
  s_and_b32         s26, s16, 0xfffffffe  ; K_even = K_blk & ~1
  s_mov_b32         s25, 0
  s_cmp_eq_u32      s26, 0
  s_cbranch_scc1 .Lmul_mat_w32_q6_K_m4_dp4a_qtail
)ASM";
    auto emit_m4_w_ld = [&]() {
        s += "  global_load_u16  v20,      v31, s[8:9]\n"
             "  global_load_b64  v[21:22], v6,  s[8:9]\n"
             "  global_load_b64  v[23:24], v8,  s[8:9]\n"
             "  global_load_b64  v[25:26], v7,  s[8:9]\n";
    };
    auto emit_m4_x_ld = [&](int xb, const char * sptr) {
        char ld[256];
        std::snprintf(ld, sizeof(ld),
            "  global_load_b64  v[%d:%d], v5,  %s\n"
            "  global_load_b64  v[%d:%d], v5,  %s offset:96\n"
            "  global_load_b64  v[%d:%d], v11, %s\n"
            "  global_load_b64  v[%d:%d], v11, %s offset:96\n",
            xb, xb+1, sptr, xb+2, xb+3, sptr, xb+4, xb+5, sptr, xb+6, xb+7, sptr);
        s += ld;
    };
    auto emit_m4_adv = [&]() {
        s += "  s_add_u32  s8,  s8,  420\n  s_addc_u32 s9,  s9,  0\n"
             "  s_add_u32  s10, s10, 768\n  s_addc_u32 s11, s11, 0\n"
             "  s_add_u32  s12, s12, 768\n  s_addc_u32 s13, s13, 0\n"
             "  s_add_u32  s14, s14, 768\n  s_addc_u32 s15, s15, 0\n"
             "  s_add_u32  s34, s34, 768\n  s_addc_u32 s35, s35, 0\n"
             "  s_add_u32  s25, s25, 2\n";
    };
    auto emit_m4_unpack = [&]() {
        s += "  v_cvt_f32_f16_e32 v34, v20\n"
             "  v_bfe_i32         v27, v21, v9, 8\n"
             "  v_bfe_i32         v28, v22, v9, 8\n"
             "  v_cvt_f32_i32_e32 v27, v27\n"
             "  v_cvt_f32_i32_e32 v28, v28\n"
             "  v_mul_f32_e32     v27, v34, v27       ; d * sc_lo\n"
             "  v_mul_f32_e32     v28, v34, v28       ; d * sc_hi\n"
             "  v_lshrrev_b32_e32 v23, v10, v23       ; qh0 >> qh_sh0\n"
             "  v_lshrrev_b32_e32 v24, v10, v24       ; qh1 >> qh_sh0\n"
             "  v_and_b32_e32     v35, s38, v23\n"
             "  v_and_b32_e32     v34, s39, v25\n"
             "  v_lshl_or_b32     v29, v35, 4, v34    ; w_lo0\n"
             "  v_and_b32_e32     v35, s38, v24\n"
             "  v_and_b32_e32     v34, s39, v26\n"
             "  v_lshl_or_b32     v30, v35, 4, v34    ; w_lo1\n"
             "  v_and_b32_e32     v35, s40, v23\n"
             "  v_lshrrev_b32_e32 v34, 4,   v25\n"
             "  v_and_or_b32      v32, v34, s39, v35  ; w_hi0\n"
             "  v_and_b32_e32     v35, s40, v24\n"
             "  v_lshrrev_b32_e32 v34, 4,   v26\n"
             "  v_and_or_b32      v33, v34, s39, v35  ; w_hi1\n";
    };
    auto emit_m4_dot = [&](int xb, int acc_v) {
        char dbuf[768];
        std::snprintf(dbuf, sizeof(dbuf),
            "  v_mul_f32_e32     v%d, s41, v%d\n"
            "  v_mul_f32_e32     v%d, s41, v%d\n"
            "  v_dot4_i32_iu8    v36, v29, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v36, v30, v%d, v36 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_fma_f32         v36, v36, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v27, v36\n"
            "  v_dot4_i32_iu8    v37, v32, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v37, v33, v%d, v37 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v37, v37\n"
            "  v_fma_f32         v37, v37, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v28, v37\n",
            xb+5, xb+5, xb+7, xb+7,
            xb, xb+1, xb+4, xb+5, acc_v,
            xb+2, xb+3, xb+6, xb+7, acc_v);
        s += dbuf;
    };

    // Pre-issue initial W (4 loads) + Token 0 X (4 loads) before entering pipelined loop!
    emit_m4_w_ld();
    emit_m4_x_ld(12, "s[10:11]");
    s += ".Lmul_mat_w32_q6_K_m4_dp4a_qloop:\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_m4_unpack();
    // Issue Token 1 X into v[40:47], then compute Token 0!
    emit_m4_x_ld(40, "s[12:13]");
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_dot(12, 1);
    // Issue Token 2 X into v[12:19], then compute Token 1!
    emit_m4_x_ld(12, "s[14:15]");
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_dot(40, 2);
    // Branch once on loop-invariant m_rem >= 4:
    s += "  s_cmp_lt_u32 s37, 4\n"
         "  s_cbranch_scc1 .Lmul_mat_w32_q6_K_m4_dp4a_skip3\n";
    // m_rem >= 4: issue Token 3 X into v[40:47], compute Token 2, then prefetch NEXT W+T0!
    emit_m4_x_ld(40, "s[34:35]");
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_dot(12, 3);
    emit_m4_adv();
    s += "  s_cmp_lt_u32 s25, s26\n"
         "  s_cbranch_scc0 .Lmul_mat_w32_q6_K_m4_dp4a_last3\n";
    emit_m4_w_ld();
    emit_m4_x_ld(12, "s[10:11]");
    s += "  s_waitcnt vmcnt(8)\n";
    emit_m4_dot(40, 4);
    s += "  s_branch .Lmul_mat_w32_q6_K_m4_dp4a_qloop\n\n"
         ".Lmul_mat_w32_q6_K_m4_dp4a_last3:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_m4_dot(40, 4);
    s += "  s_branch .Lmul_mat_w32_q6_K_m4_dp4a_qtail\n\n"
         ".Lmul_mat_w32_q6_K_m4_dp4a_skip3:\n";
    emit_m4_adv();
    s += "  s_cmp_lt_u32 s25, s26\n"
         "  s_cbranch_scc0 .Lmul_mat_w32_q6_K_m4_dp4a_last2\n";
    emit_m4_w_ld();
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_dot(12, 3);
    emit_m4_x_ld(12, "s[10:11]");
    s += "  s_branch .Lmul_mat_w32_q6_K_m4_dp4a_qloop\n\n"
         ".Lmul_mat_w32_q6_K_m4_dp4a_last2:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_m4_dot(12, 3);
    // Odd-K_blk tail (s25 < s16 -> single superblock on hw == 0, lanes 0..15!)
    s += ".Lmul_mat_w32_q6_K_m4_dp4a_qtail:\n"
         "  s_cmp_lt_u32 s25, s16\n"
         "  s_cbranch_scc0 .Lmul_mat_w32_q6_K_m4_dp4a_reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, 16, v0\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz .Lmul_mat_w32_q6_K_m4_dp4a_tdn\n";
    emit_m4_w_ld();
    emit_m4_x_ld(12, "s[10:11]");
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_unpack();
    emit_m4_x_ld(40, "s[12:13]");
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_dot(12, 1);
    emit_m4_x_ld(12, "s[14:15]");
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_dot(40, 2);
    s += "  s_cmp_lt_u32 s37, 4\n"
         "  s_cbranch_scc1 .Lmul_mat_w32_q6_K_m4_dp4a_tskip3\n";
    emit_m4_x_ld(40, "s[34:35]");
    s += "  s_waitcnt vmcnt(4)\n";
    emit_m4_dot(12, 3);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_m4_dot(40, 4);
    s += "  s_branch .Lmul_mat_w32_q6_K_m4_dp4a_tdn\n"
         ".Lmul_mat_w32_q6_K_m4_dp4a_tskip3:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_m4_dot(12, 3);
    s += ".Lmul_mat_w32_q6_K_m4_dp4a_tdn:\n"
         "  s_mov_b32 exec_lo, s24\n\n";
    append_dp4a_m4_epilogue(s, pfx);
}

// 12c. Q8_0 x 4 tokens Q8_16 DP4A (1 weight load for 4 tokens -> 4x faster lm_head on MTP!)
static inline void append_mul_mat_w32_q8_0_m4_dp4a(std::string & s) {
    const std::string pfx = ".Lmul_mat_w32_q8_0_m4_dp4a_";
    s += "\n.kernel mul_mat_w32_q8_0_m4_dp4a\n";
    append_dp4a_m4_prologue(s, pfx, 40, 48);
    s += R"ASM(  v_lshrrev_b32_e32 v37, 3, v0            ; blk32 = lane >> 3 (0..3)
  v_and_b32_e32     v7,  7, v0            ; sub = lane & 7 (0..7)
  v_mul_lo_u32      v6,  v37, 34          ; d_off = blk32 * 34
  v_lshlrev_b32_e32 v7,  2, v7
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; qs_off = blk32 * 34 + 2 + sub * 4
  v_lshrrev_b32_e32 v9,  2, v0            ; b16 = lane >> 2 (0..7)
  v_mul_lo_u32      v9,  v9, 24
  v_and_b32_e32     v10, 3, v0
  v_lshlrev_b32_e32 v10, 2, v10
  v_add_nc_u32_e32  v5,  v9, v10          ; x_qs_off
  v_add_nc_u32_e32  v8,  16, v9           ; x_d_off
  s_mov_b32         s26, 0
.Lmul_mat_w32_q8_0_m4_dp4a_loop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lmul_mat_w32_q8_0_m4_dp4a_reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v37
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lmul_mat_w32_q8_0_m4_dp4a_next
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16              ; d_w
)ASM";
    const char * xreg[4] = { "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]" };
    // Issue all 4 token X loads in parallel before waiting to hide L2/DRAM latency!
    for (int t = 0; t < 4; ++t) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
            "  global_load_b32  v%d, v5, %s\n"
            "  global_load_b32  v%d, v8, %s\n",
            20 + t * 2, xreg[t], 21 + t * 2, xreg[t]);
        s += buf;
    }
    for (int t = 0; t < 4; ++t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_dot4_i32_iu8    v18, v17, v%d, 0 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v18, v18\n"
            "  v_mul_f32_e32     v19, v16, v%d\n"
            "  v_fmac_f32_e32    v%d, v19, v18\n",
            (3 - t) * 2, 20 + t * 2, 21 + t * 2, t + 1);
        s += buf;
    }
    s += R"ASM(.Lmul_mat_w32_q8_0_m4_dp4a_next:
  s_mov_b32        exec_lo, s25
  v_add_nc_u32_e32 v37, 4,   v37
  v_add_nc_u32_e32 v6,  136, v6
  v_add_nc_u32_e32 v7,  136, v7
  v_add_nc_u32_e32 v5,  192, v5
  v_add_nc_u32_e32 v8,  192, v8
  s_add_u32        s26, s26, 4
  s_branch .Lmul_mat_w32_q8_0_m4_dp4a_loop

)ASM";
    append_dp4a_m4_epilogue(s, pfx);
}

// =============================================================================
// 13. Multi-token (M = 2..8, 4 tokens/WG) mHC + F32 Router kernels!
//     4x LESS DRAM traffic on Qwen4 hc_down (180 MB), hc_up (178 MB), and MoE
//     router (84 MB) during MTP speculative verification!
// =============================================================================

// 13a. hc_down_silu_q8_0_m4: reads 1 Q8_0 row ONCE for up to 4 tokens (m0..m3)!
//      Uses ka_hc_down_silu_q8_0_t (64 B) with ka.pad = nt!
//      Grid = { N, div_ceil(nt, 4), 1 }, WG = { 128, 1, 1 }, LDS = 64 B.
static inline void append_hc_down_silu_q8_0_m4(std::string & s) {
    s += R"ASM(
.kernel hc_down_silu_q8_0_m4
  .workgroup_id x y
  .vgprs 32
  .sgprs 44
  .lds 64
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, xn_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, alt_dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, N, w_nb1, xn_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_nb1, alt_nb1, scale, nt (pad)
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lhcd4_exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s23
  s_cbranch_scc1 .Lhcd4_exit

  ; w_row = w_va + row * w_nb1 -> s[8:9]
  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  ; dst_ptr = dst_va + m0 * dst_nb1 + row * 4 -> s[12:13]
  s_mul_i32    s24, s29, s20
  s_mul_hi_u32 s25, s29, s20
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  ; alt_ptr = alt_dst_va + m0 * alt_nb1 + row * 4 -> s[14:15] (only if non-zero)
  s_or_b32     s26, s14, s15
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4_noalt
  s_mul_i32    s24, s29, s21
  s_mul_hi_u32 s25, s29, s21
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
.Lhcd4_noalt:

  ; 4 token xn pointers: s[10:11]=x0, s[32:33]=x1, s[34:35]=x2, s[36:37]=x3
  s_sub_u32    s28, s23, 1                ; nt - 1
  s_add_u32    s24, s29, 1
  s_min_u32    s24, s24, s28
  s_mul_i32    s30, s24, s19
  s_mul_hi_u32 s31, s24, s19
  s_add_u32    s32, s10, s30
  s_addc_u32   s33, s11, s31
  s_add_u32    s24, s29, 2
  s_min_u32    s24, s24, s28
  s_mul_i32    s30, s24, s19
  s_mul_hi_u32 s31, s24, s19
  s_add_u32    s34, s10, s30
  s_addc_u32   s35, s11, s31
  s_add_u32    s24, s29, 3
  s_min_u32    s24, s24, s28
  s_mul_i32    s30, s24, s19
  s_mul_hi_u32 s31, s24, s19
  s_add_u32    s36, s10, s30
  s_addc_u32   s37, s11, s31
  s_mul_i32    s30, s29, s19
  s_mul_hi_u32 s31, s29, s19
  s_add_u32    s10, s10, s30
  s_addc_u32   s11, s11, s31

  v_lshrrev_b32_e32 v5, 3, v0
  v_and_b32_e32     v6, 7, v0
  v_mul_lo_u32      v7, v5, 34
  v_lshlrev_b32_e32 v8, 2, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8
  v_lshlrev_b32_e32 v9, 4, v0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32     s24, 0
.Lhcd4_loop:
  s_cmp_lt_u32 s24, s16
  s_cbranch_scc0 .Lhcd4_reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd4_next
  ; Load weight ONCE + all 4 tokens x in flight!
  global_load_u16  v16,     v7, s[8:9]
  global_load_b32  v17,     v8, s[8:9]
  global_load_b128 v[12:15], v9, s[10:11]
  global_load_b128 v[24:27], v9, s[32:33]
  s_waitcnt vmcnt(2)
  v_cvt_f32_f16_e32 v16, v16
  v_bfe_i32         v18, v17, 0,  8
  v_bfe_i32         v19, v17, 8,  8
  v_bfe_i32         v20, v17, 16, 8
  v_bfe_i32         v21, v17, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_cvt_f32_i32_e32 v19, v19
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_mul_f32_e32     v18, v16, v18
  v_mul_f32_e32     v19, v16, v19
  v_mul_f32_e32     v20, v16, v20
  v_mul_f32_e32     v21, v16, v21
  ; Token 0 ready (vmcnt(1))
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v1, v18, v12
  v_fmac_f32_e32 v1, v19, v13
  v_fmac_f32_e32 v1, v20, v14
  v_fmac_f32_e32 v1, v21, v15
  ; Prefetch token 2 into v[12:15], compute token 1 (vmcnt(1))
  global_load_b128 v[12:15], v9, s[34:35]
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v2, v18, v24
  v_fmac_f32_e32 v2, v19, v25
  v_fmac_f32_e32 v2, v20, v26
  v_fmac_f32_e32 v2, v21, v27
  ; Prefetch token 3 into v[24:27], compute token 2 (vmcnt(1))
  global_load_b128 v[24:27], v9, s[36:37]
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v18, v12
  v_fmac_f32_e32 v3, v19, v13
  v_fmac_f32_e32 v3, v20, v14
  v_fmac_f32_e32 v3, v21, v15
  ; Compute token 3 (vmcnt(0))
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v18, v24
  v_fmac_f32_e32 v4, v19, v25
  v_fmac_f32_e32 v4, v20, v26
  v_fmac_f32_e32 v4, v21, v27
.Lhcd4_next:
  s_mov_b32        exec_lo, s25
  v_add_nc_u32_e32 v5,  16,   v5
  v_add_nc_u32_e32 v7,  544,  v7
  v_add_nc_u32_e32 v8,  544,  v8
  v_add_nc_u32_e32 v9,  2048, v9
  s_add_u32        s24, s24,  16
  s_branch .Lhcd4_loop

.Lhcd4_reduce:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v12\n";
        s += "  v_add_f32_e32 v2, v2, v13\n";
        s += "  v_add_f32_e32 v3, v3, v14\n";
        s += "  v_add_f32_e32 v4, v4, v15\n";
    }
    s += R"ASM(  v_lshrrev_b32_e32 v16, 5, v0            ; wave_id (0..3)
  v_and_b32_e32     v17, 31, v0           ; lane (0..31)
  v_cmp_eq_u32_e32  vcc_lo, 0, v17
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd4_wskip
  v_lshlrev_b32_e32 v18, 4, v16           ; wave_id * 16 B
  ds_store_b128     v18, v[1:4]
.Lhcd4_wskip:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd4_exit
  v_mov_b32_e32 v18, 0
  ds_load_b128  v[1:4],   v18
  ds_load_b128  v[5:8],   v18 offset:16
  ds_load_b128  v[12:15], v18 offset:32
  ds_load_b128  v[19:22], v18 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v1, v1, v12
  v_add_f32_e32 v2, v2, v13
  v_add_f32_e32 v3, v3, v14
  v_add_f32_e32 v4, v4, v15
  v_add_f32_e32 v1, v1, v19
  v_add_f32_e32 v2, v2, v20
  v_add_f32_e32 v3, v3, v21
  v_add_f32_e32 v4, v4, v22
  ; * scale + silu for all 4 tokens
  v_mul_f32_e32 v1, s22, v1
  v_mul_f32_e32 v2, s22, v2
  v_mul_f32_e32 v3, s22, v3
  v_mul_f32_e32 v4, s22, v4
  v_mul_f32_e32 v5, 0xbfb8aa3b, v1
  v_mul_f32_e32 v6, 0xbfb8aa3b, v2
  v_mul_f32_e32 v7, 0xbfb8aa3b, v3
  v_mul_f32_e32 v8, 0xbfb8aa3b, v4
  v_exp_f32_e32 v5, v5
  v_exp_f32_e32 v6, v6
  v_exp_f32_e32 v7, v7
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v5, 1.0, v5
  v_add_f32_e32 v6, 1.0, v6
  v_add_f32_e32 v7, 1.0, v7
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v5, v5
  v_rcp_f32_e32 v6, v6
  v_rcp_f32_e32 v7, v7
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v1, v1, v5
  v_mul_f32_e32 v2, v2, v6
  v_mul_f32_e32 v3, v3, v7
  v_mul_f32_e32 v4, v4, v8

  s_sub_u32 s28, s23, s29                 ; nt - m0
  global_store_b32 v18, v1, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4_s1
  global_store_b32 v18, v1, s[14:15]
.Lhcd4_s1:
  s_cmp_lt_u32 s28, 2
  s_cbranch_scc1 .Lhcd4_exit
  s_add_u32  s12, s12, s20
  s_addc_u32 s13, s13, 0
  global_store_b32 v18, v2, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4_s2
  s_add_u32  s14, s14, s21
  s_addc_u32 s15, s15, 0
  global_store_b32 v18, v2, s[14:15]
.Lhcd4_s2:
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 .Lhcd4_exit
  s_add_u32  s12, s12, s20
  s_addc_u32 s13, s13, 0
  global_store_b32 v18, v3, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4_s3
  s_add_u32  s14, s14, s21
  s_addc_u32 s15, s15, 0
  global_store_b32 v18, v3, s[14:15]
.Lhcd4_s3:
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 .Lhcd4_exit
  s_add_u32  s12, s12, s20
  s_addc_u32 s13, s13, 0
  global_store_b32 v18, v4, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4_exit
  s_add_u32  s14, s14, s21
  s_addc_u32 s15, s15, 0
  global_store_b32 v18, v4, s[14:15]
.Lhcd4_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 13b. hc_up_pre_q8_0_m4: Zero-LDS wave32 Q8_0 hc_up + sigmoid + 4-stream mean
//      reusing all 4 streams of w_up ONCE across up to 4 tokens (m0..m3)!
//      Uses ka_hc_up_pre_q8_0_m4_t (72 B = ka_hc_up_pre_q8_0_t + nt).
//      Grid = { n_embd, div_ceil(nt, 4), 1 }, WG = { 32, 1, 1 }, LDS = 0.
static inline void append_hc_up_pre_q8_0_m4(std::string & s) {
    s += R"ASM(
.kernel hc_up_pre_q8_0_m4
  .workgroup_id x y
  .vgprs 44
  .sgprs 56
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 32
  .arg by_value 0 72

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, n_embd, w_nb1, lo_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_load_b32  s48,      s[0:1], 0x40      ; nt
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s49, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s49, s48
  s_cbranch_scc1 .Lhcup4_exit

  ; 4 token lo pointers: s[34:35]=lo0, s[36:37]=lo1, s[38:39]=lo2, s[40:41]=lo3
  s_sub_u32    s50, s48, 1                ; nt - 1
  s_add_u32    s24, s49, 1
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s36, s10, s25
  s_addc_u32   s37, s11, s26
  s_add_u32    s24, s49, 2
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s38, s10, s25
  s_addc_u32   s39, s11, s26
  s_add_u32    s24, s49, 3
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s40, s10, s25
  s_addc_u32   s41, s11, s26
  s_mul_i32    s25, s49, s19
  s_mul_hi_u32 s26, s49, s19
  s_add_u32    s34, s10, s25
  s_addc_u32   s35, s11, s26

  ; xn_col = xn_va + m0 * xn_nb2 + c * 4 -> s[28:29]
  s_mul_i32    s24, s49, s21
  s_mul_hi_u32 s25, s49, s21
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s28, s28, s24
  s_addc_u32   s29, s29, s25

  ; dst_ptr = dst_va + m0 * dst_nb1 + c * 4 -> s[30:31]
  s_mul_i32    s24, s49, s22
  s_mul_hi_u32 s25, s49, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  ; w_row(c) -> s[8:9], stream stride = n_embd * w_nb1 -> s[42:43]
  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s42, s17, s18
  s_mul_hi_u32 s43, s17, s18

  ; 32 lanes = 8 Q8_0 blocks/iter
  v_lshrrev_b32_e32 v5, 2, v0
  v_and_b32_e32     v6, 3, v0
  v_mul_lo_u32      v7, v5, 34            ; base d_off
  v_lshlrev_b32_e32 v8, 3, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8            ; base qs_off
  v_lshlrev_b32_e32 v9, 5, v0             ; base x_off

  ; Final per-token stream sums in v[40:43] (lane 0)
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0

  ; Outer loop over 4 streams st = 0..3 (s44)
  s_mov_b32 s44, 0
.Lhcup4_st:
  s_cmp_lt_u32 s44, 4
  s_cbranch_scc0 .Lhcup4_store
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v10, v7
  v_mov_b32_e32 v11, v8
  v_mov_b32_e32 v39, v9
  s_mov_b32     s26, 0

.Lhcup4_kloop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lhcup4_red
  ; Load 1 stream's weight ONCE + unpack 8 floats into v[20:27]!
  global_load_u16 v28, v10, s[8:9]
  global_load_b32 v29, v11, s[8:9]
  global_load_b32 v30, v11, s[8:9] offset:4
  global_load_b128 v[12:15], v39, s[34:35]
  global_load_b128 v[16:19], v39, s[34:35] offset:16
  s_waitcnt vmcnt(2)
  v_cvt_f32_f16_e32 v28, v28
  v_bfe_i32 v20, v29, 0,  8
  v_bfe_i32 v21, v29, 8,  8
  v_bfe_i32 v22, v29, 16, 8
  v_bfe_i32 v23, v29, 24, 8
  v_bfe_i32 v24, v30, 0,  8
  v_bfe_i32 v25, v30, 8,  8
  v_bfe_i32 v26, v30, 16, 8
  v_bfe_i32 v27, v30, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_cvt_f32_i32_e32 v24, v24
  v_cvt_f32_i32_e32 v25, v25
  v_cvt_f32_i32_e32 v26, v26
  v_cvt_f32_i32_e32 v27, v27
  v_mul_f32_e32 v20, v28, v20
  v_mul_f32_e32 v21, v28, v21
  v_mul_f32_e32 v22, v28, v22
  v_mul_f32_e32 v23, v28, v23
  v_mul_f32_e32 v24, v28, v24
  v_mul_f32_e32 v25, v28, v25
  v_mul_f32_e32 v26, v28, v26
  v_mul_f32_e32 v27, v28, v27
  ; Token 0 ready (vmcnt(0) -> prefetch token 1 into v[31:38])
  global_load_b128 v[31:34], v39, s[36:37]
  global_load_b128 v[35:38], v39, s[36:37] offset:16
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v1, v20, v12
  v_fmac_f32_e32 v1, v21, v13
  v_fmac_f32_e32 v1, v22, v14
  v_fmac_f32_e32 v1, v23, v15
  v_fmac_f32_e32 v1, v24, v16
  v_fmac_f32_e32 v1, v25, v17
  v_fmac_f32_e32 v1, v26, v18
  v_fmac_f32_e32 v1, v27, v19
  ; Prefetch token 2 into v[12:19], compute token 1
  global_load_b128 v[12:15], v39, s[38:39]
  global_load_b128 v[16:19], v39, s[38:39] offset:16
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v20, v31
  v_fmac_f32_e32 v2, v21, v32
  v_fmac_f32_e32 v2, v22, v33
  v_fmac_f32_e32 v2, v23, v34
  v_fmac_f32_e32 v2, v24, v35
  v_fmac_f32_e32 v2, v25, v36
  v_fmac_f32_e32 v2, v26, v37
  v_fmac_f32_e32 v2, v27, v38
  ; Prefetch token 3 into v[31:38], compute token 2
  global_load_b128 v[31:34], v39, s[40:41]
  global_load_b128 v[35:38], v39, s[40:41] offset:16
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v3, v20, v12
  v_fmac_f32_e32 v3, v21, v13
  v_fmac_f32_e32 v3, v22, v14
  v_fmac_f32_e32 v3, v23, v15
  v_fmac_f32_e32 v3, v24, v16
  v_fmac_f32_e32 v3, v25, v17
  v_fmac_f32_e32 v3, v26, v18
  v_fmac_f32_e32 v3, v27, v19
  ; Compute token 3
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v20, v31
  v_fmac_f32_e32 v4, v21, v32
  v_fmac_f32_e32 v4, v22, v33
  v_fmac_f32_e32 v4, v23, v34
  v_fmac_f32_e32 v4, v24, v35
  v_fmac_f32_e32 v4, v25, v36
  v_fmac_f32_e32 v4, v26, v37
  v_fmac_f32_e32 v4, v27, v38
  v_add_nc_u32_e32 v10, 272,  v10
  v_add_nc_u32_e32 v11, 272,  v11
  v_add_nc_u32_e32 v39, 1024, v39
  s_add_u32        s26, s26,  8
  s_branch .Lhcup4_kloop

.Lhcup4_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    s += R"ASM(  ; Lane 0: sigmoid(v1..v4) * xn[c, st, m0..m3] -> accumulate into v[40:43]
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lhcup4_stnext
  s_sub_u32 s45, s48, s49                 ; nt - m0
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, s21                  ; xn_nb2
  v_lshlrev_b32_e32 v34, 1, v33           ; 2 * xn_nb2
  v_add_nc_u32_e32  v35, v33, v34         ; 3 * xn_nb2
  global_load_b32 v12, v32, s[28:29]
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc1 .Lhcup4_xwait
  global_load_b32 v13, v33, s[28:29]
  s_cmp_lt_u32 s45, 3
  s_cbranch_scc1 .Lhcup4_xwait
  global_load_b32 v14, v34, s[28:29]
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc1 .Lhcup4_xwait
  global_load_b32 v15, v35, s[28:29]
.Lhcup4_xwait:
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v40, v1, v12
  v_fmac_f32_e32 v41, v2, v13
  v_fmac_f32_e32 v42, v3, v14
  v_fmac_f32_e32 v43, v4, v15
.Lhcup4_stnext:
  s_mov_b32 exec_lo, s27
  s_add_u32  s8,  s8,  s42
  s_addc_u32 s9,  s9,  s43
  s_add_u32  s28, s28, s20                ; xn_col += xn_nb1 (next stream!)
  s_addc_u32 s29, s29, 0
  s_add_u32  s44, s44, 1
  s_branch .Lhcup4_st

.Lhcup4_store:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lhcup4_exit
  s_sub_u32 s45, s48, s49
  v_mov_b32_e32 v32, 0
  v_mul_f32_e32 v40, s23, v40
  global_store_b32 v32, v40, s[30:31]
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc1 .Lhcup4_exit
  s_add_u32  s30, s30, s22
  s_addc_u32 s31, s31, 0
  v_mul_f32_e32 v41, s23, v41
  global_store_b32 v32, v41, s[30:31]
  s_cmp_lt_u32 s45, 3
  s_cbranch_scc1 .Lhcup4_exit
  s_add_u32  s30, s30, s22
  s_addc_u32 s31, s31, 0
  v_mul_f32_e32 v42, s23, v42
  global_store_b32 v32, v42, s[30:31]
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc1 .Lhcup4_exit
  s_add_u32  s30, s30, s22
  s_addc_u32 s31, s31, 0
  v_mul_f32_e32 v43, s23, v43
  global_store_b32 v32, v43, s[30:31]
.Lhcup4_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 14. rms_norm_fused_q8_16_f32: Fused [ADD +] RMS_NORM + MUL + inline Q8_16 output!
//     Emits BOTH F32 dst AND Q8_16 q8_dst in 1 kernel pass (zero extra loads/barriers!).
//     Requires ne0 >= 256 && (ne0 % 16) == 0 && w_va != 0.
//     Grid = { ne1, ne2, 1 }, WG = { 256, 1, 1 }, LDS = 32 B.
static inline void append_rms_norm_fused_q8_16_f32(std::string & s) {
    auto emit_q8_16_4f = [&](const char * x0, const char * x1, const char * x2, const char * x3, const char * blk_v) {
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32 v24, 0x7fffffff, %s\n"
            "  v_and_b32_e32 v25, 0x7fffffff, %s\n"
            "  v_max_f32_e32 v24, v24, v25\n"
            "  v_and_b32_e32 v25, 0x7fffffff, %s\n"
            "  v_max_f32_e32 v24, v24, v25\n"
            "  v_and_b32_e32 v25, 0x7fffffff, %s\n"
            "  v_max_f32_e32 v24, v24, v25\n"
            "  v_add_f32_e32 v25, %s, %s\n"
            "  v_add_f32_e32 v26, %s, %s\n"
            "  v_add_f32_e32 v25, v25, v26\n"
            "  ds_swizzle_b32 v26, v24 offset:0x041f\n"
            "  ds_swizzle_b32 v27, v25 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v24, v24, v26\n"
            "  v_add_f32_e32 v25, v25, v27\n"
            "  ds_swizzle_b32 v26, v24 offset:0x081f\n"
            "  ds_swizzle_b32 v27, v25 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v24, v24, v26\n"
            "  v_add_f32_e32 v25, v25, v27\n"
            "  v_rcp_f32_e32 v26, v24\n"
            "  v_mul_f32_e32 v26, 0x42fe0000, v26\n"
            "  v_cmp_lt_f32_e32 vcc_lo, 0, v24\n"
            "  v_cndmask_b32_e32 v26, 0, v26, vcc_lo\n"
            "  v_mul_f32_e32 v24, 0x3c010204, v24\n"
            "  v_mul_f32_e32 v25, 0x3e800000, v25\n"
            "  v_mul_f32_e32 v27, %s, v26\n"
            "  v_rndne_f32_e32 v27, v27\n"
            "  v_cvt_i32_f32_e32 v27, v27\n"
            "  v_and_b32_e32 v27, 0xff, v27\n"
            "  v_mul_f32_e32 v28, %s, v26\n"
            "  v_rndne_f32_e32 v28, v28\n"
            "  v_cvt_i32_f32_e32 v28, v28\n"
            "  v_and_b32_e32 v28, 0xff, v28\n"
            "  v_lshl_or_b32 v27, v28, 8, v27\n"
            "  v_mul_f32_e32 v28, %s, v26\n"
            "  v_rndne_f32_e32 v28, v28\n"
            "  v_cvt_i32_f32_e32 v28, v28\n"
            "  v_and_b32_e32 v28, 0xff, v28\n"
            "  v_lshl_or_b32 v27, v28, 16, v27\n"
            "  v_mul_f32_e32 v28, %s, v26\n"
            "  v_rndne_f32_e32 v28, v28\n"
            "  v_cvt_i32_f32_e32 v28, v28\n"
            "  v_and_b32_e32 v28, 0xff, v28\n"
            "  v_lshl_or_b32 v27, v28, 24, v27\n"
            "  v_mul_lo_u32 v28, %s, 24\n"
            "  v_and_b32_e32 v29, 3, v0\n"
            "  v_lshlrev_b32_e32 v30, 2, v29\n"
            "  v_add_nc_u32_e32 v30, v28, v30\n"
            "  global_store_b32 v30, v27, s[36:37]\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v29\n"
            "  s_and_saveexec_b32 s34, vcc_lo\n"
            "  global_store_b64 v28, v[24:25], s[36:37] offset:16\n"
            "  s_mov_b32 exec_lo, s34\n",
            x0, x1, x2, x3, x0, x1, x2, x3, x0, x1, x2, x3, blk_v);
        s += buf;
    };

    s += R"ASM(
.kernel rms_norm_fused_q8_16_f32
  .workgroup_id x y
  .vgprs 40
  .sgprs 44
  .lds 32
  .kernarg_size 104
  .max_workgroup_size 256
  .arg by_value 0 104

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, res_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va, w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0, nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b128 s[20:23], s[0:1], 0x40      ; nb_r1, nb_r2, nb_ad1, nb_ad2
  s_load_b128 s[24:27], s[0:1], 0x50      ; nb_w1, nb_w2, q8_va_lo, q8_va_hi
  s_load_b64  s[30:31], s[0:1], 0x60      ; q8_nb1, q8_nb2
  s_waitcnt lgkmcnt(0)

  ; s[36:37] = q8_va + s3*q8_nb2 + s2*q8_nb1
  s_mul_i32    s38, s3, s31
  s_mul_hi_u32 s39, s3, s31
  s_add_u32    s36, s26, s38
  s_addc_u32   s37, s27, s39
  s_mul_i32    s38, s2, s30
  s_mul_hi_u32 s39, s2, s30
  s_add_u32    s36, s36, s38
  s_addc_u32   s37, s37, s39

  ; s[4:5] = src + s3*nb02 + s2*nb01
  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27
  s_mul_i32    s26, s2, s15
  s_mul_hi_u32 s27, s2, s15
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  ; s[12:13] = dst + s3*nb2 + s2*nb1
  s_mul_i32    s26, s3, s19
  s_mul_hi_u32 s27, s3, s19
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27
  s_mul_i32    s26, s2, s16
  s_mul_hi_u32 s27, s2, s16
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27

  ; has_res = (res_va != 0) -> s28
  s_or_b32 s28, s6, s7
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrfq_no_res
  s_mul_i32    s26, s3, s21
  s_mul_hi_u32 s27, s3, s21
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27
  s_mul_i32    s26, s2, s20
  s_mul_hi_u32 s27, s2, s20
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27
  s_mul_i32    s26, s3, s23
  s_mul_hi_u32 s27, s3, s23
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27
  s_mul_i32    s26, s2, s22
  s_mul_hi_u32 s27, s2, s22
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27
.Lrfq_no_res:

  ; w += s3*nb_w2 + s2*nb_w1
  s_mul_i32    s26, s3, s25
  s_mul_hi_u32 s27, s3, s25
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_mul_i32    s26, s2, s24
  s_mul_hi_u32 s27, s2, s24
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27

  v_lshrrev_b32_e32 v31, 2, v0            ; tid >> 2 (base Q8_16 blk 0..63)
  s_cmp_eq_u32 s14, 2048
  s_cbranch_scc1 .Lrfq_fast2k
  s_cmp_eq_u32 s14, 4096
  s_cbranch_scc1 .Lrfq_fast4k
  s_branch .Lrfq_gen

.Lrfq_fast4k:
  ; 1-round-trip fast path for ne0 == 4096 (16 floats/thread = 4 x b128, 4 Q8_16 blocks/thread-quad!)
  v_lshlrev_b32_e32 v3,  4, v0            ; tid * 16 B (0..4080)
  v_add_nc_u32_e32  v32, 4096,  v3
  v_add_nc_u32_e32  v33, 8192,  v3
  v_add_nc_u32_e32  v34, 12288, v3
  global_load_b128 v[4:7],   v3,  s[4:5]
  global_load_b128 v[8:11],  v32, s[4:5]
  global_load_b128 v[12:15], v33, s[4:5]
  global_load_b128 v[16:19], v34, s[4:5]
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrfq_f4k_noadd
  global_load_b128 v[20:23], v3,  s[6:7]
  global_load_b128 v[24:27], v32, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4,  v4,  v20
  v_add_f32_e32 v5,  v5,  v21
  v_add_f32_e32 v6,  v6,  v22
  v_add_f32_e32 v7,  v7,  v23
  v_add_f32_e32 v8,  v8,  v24
  v_add_f32_e32 v9,  v9,  v25
  v_add_f32_e32 v10, v10, v26
  v_add_f32_e32 v11, v11, v27
  global_store_b128 v3,  v[4:7],  s[8:9]
  global_store_b128 v32, v[8:11], s[8:9]
  global_load_b128 v[20:23], v33, s[6:7]
  global_load_b128 v[24:27], v34, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v12, v12, v20
  v_add_f32_e32 v13, v13, v21
  v_add_f32_e32 v14, v14, v22
  v_add_f32_e32 v15, v15, v23
  v_add_f32_e32 v16, v16, v24
  v_add_f32_e32 v17, v17, v25
  v_add_f32_e32 v18, v18, v26
  v_add_f32_e32 v19, v19, v27
  global_store_b128 v33, v[12:15], s[8:9]
  global_store_b128 v34, v[16:19], s[8:9]
  s_branch .Lrfq_f4k_sq
.Lrfq_f4k_noadd:
  s_waitcnt vmcnt(0)
.Lrfq_f4k_sq:
  v_mul_f32_e32  v1, v4,  v4
  v_fmac_f32_e32 v1, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v1, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v1, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v1, v11, v11
  v_fmac_f32_e32 v1, v12, v12
  v_fmac_f32_e32 v1, v13, v13
  v_fmac_f32_e32 v1, v14, v14
  v_fmac_f32_e32 v1, v15, v15
  v_fmac_f32_e32 v1, v16, v16
  v_fmac_f32_e32 v1, v17, v17
  v_fmac_f32_e32 v1, v18, v18
  v_fmac_f32_e32 v1, v19, v19
  ; Prefetch first half of w while reducing!
  global_load_b128 v[20:23], v3,  s[10:11]
  global_load_b128 v[24:27], v32, s[10:11]
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_and_b32_e32 v28, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v28
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrfq_f4k_sk
  v_lshrrev_b32_e32 v29, 5, v0
  v_lshlrev_b32_e32 v29, 2, v29
  ds_store_b32 v29, v1
  s_waitcnt lgkmcnt(0)
.Lrfq_f4k_sk:
  s_mov_b32 exec_lo, s33
  s_barrier
  v_mov_b32_e32 v29, 0
  ds_load_b128 v[28:31], v29
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v28, v28, v29
  v_add_f32_e32 v30, v30, v31
  v_add_f32_e32 v1,  v28, v30
  v_mov_b32_e32 v29, 16
  ds_load_b128 v[28:31], v29
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v28, v28, v29
  v_add_f32_e32 v30, v30, v31
  v_add_f32_e32 v28, v28, v30
  v_add_f32_e32 v1,  v1,  v28
  v_mul_f32_e32 v1,  0x39800000, v1       ; * (1 / 4096.0f)
  v_add_f32_e32 v1,  s17, v1
  v_rsq_f32_e32 v35, v1                   ; inv_rms in v35!
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v35
  v_mul_f32_e32 v5,  v5,  v35
  v_mul_f32_e32 v6,  v6,  v35
  v_mul_f32_e32 v7,  v7,  v35
  v_mul_f32_e32 v8,  v8,  v35
  v_mul_f32_e32 v9,  v9,  v35
  v_mul_f32_e32 v10, v10, v35
  v_mul_f32_e32 v11, v11, v35
  v_mul_f32_e32 v4,  v4,  v20
  v_mul_f32_e32 v5,  v5,  v21
  v_mul_f32_e32 v6,  v6,  v22
  v_mul_f32_e32 v7,  v7,  v23
  v_mul_f32_e32 v8,  v8,  v24
  v_mul_f32_e32 v9,  v9,  v25
  v_mul_f32_e32 v10, v10, v26
  v_mul_f32_e32 v11, v11, v27
  global_store_b128 v3,  v[4:7],  s[12:13]
  global_store_b128 v32, v[8:11], s[12:13]
  global_load_b128 v[20:23], v33, s[10:11]
  v_lshrrev_b32_e32 v31, 2, v0
)ASM";
    emit_q8_16_4f("v4", "v5", "v6", "v7", "v31");
    s += "  global_load_b128 v[4:7], v34, s[10:11]\n"
         "  v_add_nc_u32_e32 v31, 64, v31\n";
    emit_q8_16_4f("v8", "v9", "v10", "v11", "v31");
    s += R"ASM(  s_waitcnt vmcnt(1)
  v_mul_f32_e32 v12, v12, v35
  v_mul_f32_e32 v13, v13, v35
  v_mul_f32_e32 v14, v14, v35
  v_mul_f32_e32 v15, v15, v35
  v_mul_f32_e32 v12, v12, v20
  v_mul_f32_e32 v13, v13, v21
  v_mul_f32_e32 v14, v14, v22
  v_mul_f32_e32 v15, v15, v23
  global_store_b128 v33, v[12:15], s[12:13]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v16, v16, v35
  v_mul_f32_e32 v17, v17, v35
  v_mul_f32_e32 v18, v18, v35
  v_mul_f32_e32 v19, v19, v35
  v_mul_f32_e32 v16, v16, v4
  v_mul_f32_e32 v17, v17, v5
  v_mul_f32_e32 v18, v18, v6
  v_mul_f32_e32 v19, v19, v7
  global_store_b128 v34, v[16:19], s[12:13]
  v_add_nc_u32_e32 v31, 64, v31
)ASM";
    emit_q8_16_4f("v12", "v13", "v14", "v15", "v31");
    s += "  v_add_nc_u32_e32 v31, 64, v31\n";
    emit_q8_16_4f("v16", "v17", "v18", "v19", "v31");
    s += R"ASM(  s_endpgm

.Lrfq_fast2k:
  v_lshlrev_b32_e32 v3,  4, v0            ; tid * 16 B
  v_add_nc_u32_e32  v32, 4096, v3
  global_load_b128 v[4:7],   v3,  s[4:5]
  global_load_b128 v[8:11],  v32, s[4:5]
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrfq_f2k_noadd
  global_load_b128 v[16:19], v3,  s[6:7]
  global_load_b128 v[20:23], v32, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4,  v4,  v16
  v_add_f32_e32 v5,  v5,  v17
  v_add_f32_e32 v6,  v6,  v18
  v_add_f32_e32 v7,  v7,  v19
  v_add_f32_e32 v8,  v8,  v20
  v_add_f32_e32 v9,  v9,  v21
  v_add_f32_e32 v10, v10, v22
  v_add_f32_e32 v11, v11, v23
  global_store_b128 v3,  v[4:7],  s[8:9]
  global_store_b128 v32, v[8:11], s[8:9]
  global_load_b128 v[16:19], v3,  s[10:11]
  global_load_b128 v[20:23], v32, s[10:11]
  s_branch .Lrfq_f2k_sq
.Lrfq_f2k_noadd:
  global_load_b128 v[16:19], v3,  s[10:11]
  global_load_b128 v[20:23], v32, s[10:11]
  s_waitcnt vmcnt(2)
.Lrfq_f2k_sq:
  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  v_fmac_f32_e32 v1, v8, v8
  v_fmac_f32_e32 v1, v9, v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v1, v11, v11
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrfq_f2k_sk
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lrfq_f2k_sk:
  s_mov_b32 exec_lo, s33
  s_barrier
  v_mov_b32_e32 v13, 0
  ds_load_b128 v[24:27], v13
  ds_load_b128 v[12:15], v13 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v24, v24, v26
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v1,  v24, v12
  v_mul_f32_e32 v1,  0x3a000000, v1
  v_add_f32_e32 v1,  s17, v1
  v_rsq_f32_e32 v15, v1
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v15
  v_mul_f32_e32 v5,  v5,  v15
  v_mul_f32_e32 v6,  v6,  v15
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v15
  v_mul_f32_e32 v9,  v9,  v15
  v_mul_f32_e32 v10, v10, v15
  v_mul_f32_e32 v11, v11, v15
  v_mul_f32_e32 v4,  v4,  v16
  v_mul_f32_e32 v5,  v5,  v17
  v_mul_f32_e32 v6,  v6,  v18
  v_mul_f32_e32 v7,  v7,  v19
  v_mul_f32_e32 v8,  v8,  v20
  v_mul_f32_e32 v9,  v9,  v21
  v_mul_f32_e32 v10, v10, v22
  v_mul_f32_e32 v11, v11, v23
  global_store_b128 v3,  v[4:7],  s[12:13]
  global_store_b128 v32, v[8:11], s[12:13]
)ASM";
    emit_q8_16_4f("v4", "v5", "v6", "v7", "v31");
    s += "  v_add_nc_u32_e32 v31, 64, v31\n";
    emit_q8_16_4f("v8", "v9", "v10", "v11", "v31");
    s += R"ASM(  s_endpgm

.Lrfq_gen:
  ; General path for any ne0 multiple of 16 (e.g. 2688, 3840, 4096, 5120, 8192)
  ; Stride = 1024 floats/iter (256 threads x 4 consecutive floats = 64 Q8_16 blocks)
  v_mov_b32_e32 v1, 0
  v_lshlrev_b32_e32 v33, 2, v0            ; elem = tid * 4
  v_lshlrev_b32_e32 v3,  4, v0            ; byte_off = tid * 16
  s_mov_b32 s32, 0
.Lrfq_p1:
  s_cmp_lt_u32 s32, s14
  s_cbranch_scc0 .Lrfq_red
  v_cmp_gt_u32_e32 vcc_lo, s14, v33
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrfq_p1_next
  global_load_b128 v[4:7], v3, s[4:5]
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrfq_p1_noadd
  global_load_b128 v[8:11], v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[8:9]
  s_branch .Lrfq_p1_sq
.Lrfq_p1_noadd:
  s_waitcnt vmcnt(0)
.Lrfq_p1_sq:
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
.Lrfq_p1_next:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v33, 1024, v33
  v_add_nc_u32_e32 v3,  4096, v3
  s_add_u32 s32, s32, 1024
  s_branch .Lrfq_p1

.Lrfq_red:
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrfq_sk
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lrfq_sk:
  s_mov_b32 exec_lo, s33
  s_barrier
  v_mov_b32_e32 v13, 0
  ds_load_b128 v[24:27], v13
  ds_load_b128 v[12:15], v13 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v24, v24, v26
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v1,  v24, v12
  v_cvt_f32_u32_e32 v2, s14
  v_rcp_f32_e32 v2, v2
  v_mul_f32_e32 v1, v1, v2
  v_add_f32_e32 v1, s17, v1
  v_rsq_f32_e32 v15, v1                   ; inv_rms

  ; Pass 2: if has_res, read from add_dst (s[8:9]), else src (s[4:5])
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrfq_p2_init
  s_mov_b32 s4, s8
  s_mov_b32 s5, s9
.Lrfq_p2_init:
  v_lshlrev_b32_e32 v33, 2, v0
  v_lshlrev_b32_e32 v3,  4, v0
  v_lshrrev_b32_e32 v31, 2, v0
  s_mov_b32 s32, 0
.Lrfq_p2:
  s_cmp_lt_u32 s32, s14
  s_cbranch_scc0 .Lrfq_exit
  v_cmp_gt_u32_e32 vcc_lo, s14, v33
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrfq_p2_next
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v15
  v_mul_f32_e32 v5, v5, v15
  v_mul_f32_e32 v6, v6, v15
  v_mul_f32_e32 v7, v7, v15
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[12:13]
)ASM";
    emit_q8_16_4f("v4", "v5", "v6", "v7", "v31");
    s += R"ASM(.Lrfq_p2_next:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v33, 1024, v33
  v_add_nc_u32_e32 v3,  4096, v3
  v_add_nc_u32_e32 v31, 64,   v31
  s_add_u32 s32, s32, 1024
  s_branch .Lrfq_p2
.Lrfq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 14b. hc_down_silu_q8_0_dp4a: DP4A Q8_0 x Q8_16 hc_down + scale + SiLU + alt mirror!
//      Uses ka_hc_down_silu_q8_0_t (xn_va = Q8_16 from q8_16_cache!).
//      Grid = { N, nt, 1 }, WG = { 128, 1, 1 }, LDS = 16 B.
static inline void append_hc_down_silu_q8_0_dp4a(std::string & s) {
    s += R"ASM(
.kernel hc_down_silu_q8_0_dp4a
  .workgroup_id x y
  .vgprs 28
  .sgprs 32
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, xn_q8_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, alt_dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, N, w_nb1, xn_q8_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_nb1, alt_nb1, scale, pad
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lhcdq_exit

  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  s_mul_i32    s24, s3, s20
  s_mul_hi_u32 s25, s3, s20
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_or_b32     s26, s14, s15
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcdq_noalt
  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
.Lhcdq_noalt:

  ; 128 threads = 16 Q8_0 blocks/iter (8 threads/block = 4 elems/thread), 2x unrolled = 32 blocks/iter!
  v_lshrrev_b32_e32 v2, 3, v0             ; blk32 (0..15)
  v_and_b32_e32     v3, 7, v0             ; sub (0..7)
  v_mul_lo_u32      v4, v2, 34            ; d_off
  v_lshlrev_b32_e32 v5, 2, v3
  v_add_nc_u32_e32  v5, 2, v5
  v_add_nc_u32_e32  v5, v4, v5            ; qs_off

  v_lshrrev_b32_e32 v6, 2, v0             ; b16 (0..31)
  v_mul_lo_u32      v6, v6, 24
  v_and_b32_e32     v7, 3, v0
  v_lshlrev_b32_e32 v7, 2, v7
  v_add_nc_u32_e32  v8, v6, v7            ; x_qs_off
  v_add_nc_u32_e32  v9, 16, v6            ; x_d_off

  v_mov_b32_e32 v1, 0
  s_and_b32     s27, s16, 0xffffffe0      ; K_32 = K_blk & ~31
  s_mov_b32     s24, 0
.Lhcdq_loop32:
  s_cmp_lt_u32 s24, s27
  s_cbranch_scc0 .Lhcdq_tail16
  global_load_u16 v10, v4, s[8:9]
  global_load_b32 v11, v5, s[8:9]
  global_load_b32 v12, v8, s[10:11]
  global_load_b32 v13, v9, s[10:11]
  global_load_u16 v14, v4, s[8:9]   offset:544
  global_load_b32 v15, v5, s[8:9]   offset:544
  global_load_b32 v16, v8, s[10:11] offset:768
  global_load_b32 v17, v9, s[10:11] offset:768
  s_waitcnt vmcnt(4)
  v_dot4_i32_iu8    v18, v11, v12, 0 neg_lo:[1,1,0]
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v10, v10, v13
  v_fmac_f32_e32    v1,  v10, v18
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v19, v15, v16, 0 neg_lo:[1,1,0]
  v_cvt_f32_f16_e32 v14, v14
  v_cvt_f32_i32_e32 v19, v19
  v_mul_f32_e32     v14, v14, v17
  v_fmac_f32_e32    v1,  v14, v19
  v_add_nc_u32_e32  v2,  32,   v2
  v_add_nc_u32_e32  v4,  1088, v4
  v_add_nc_u32_e32  v5,  1088, v5
  v_add_nc_u32_e32  v8,  1536, v8
  v_add_nc_u32_e32  v9,  1536, v9
  s_add_u32         s24, s24,  32
  s_branch .Lhcdq_loop32

.Lhcdq_tail16:
  s_cmp_lt_u32 s24, s16
  s_cbranch_scc0 .Lhcdq_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v2
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcdq_tnext
  global_load_u16 v10, v4, s[8:9]
  global_load_b32 v11, v5, s[8:9]
  global_load_b32 v12, v8, s[10:11]
  global_load_b32 v13, v9, s[10:11]
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v18, v11, v12, 0 neg_lo:[1,1,0]
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v10, v10, v13
  v_fmac_f32_e32    v1,  v10, v18
.Lhcdq_tnext:
  s_mov_b32 exec_lo, s25
  v_add_nc_u32_e32 v2, 16,  v2
  v_add_nc_u32_e32 v4, 544, v4
  v_add_nc_u32_e32 v5, 544, v5
  v_add_nc_u32_e32 v8, 768, v8
  v_add_nc_u32_e32 v9, 768, v9
  s_add_u32 s24, s24, 16
  s_branch .Lhcdq_tail16

.Lhcdq_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v12\n";
    }
    s += R"ASM(  v_lshrrev_b32_e32 v16, 5, v0
  v_and_b32_e32     v17, 31, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v17
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcdq_wskip
  v_lshlrev_b32_e32 v18, 2, v16
  ds_store_b32      v18, v1
.Lhcdq_wskip:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcdq_exit
  v_mov_b32_e32 v18, 0
  ds_load_b128  v[12:15], v18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v1,  v12, v14
  v_mul_f32_e32 v1,  s22, v1
  v_mul_f32_e32 v2,  0xbfb8aa3b, v1
  v_exp_f32_e32 v2,  v2
  v_add_f32_e32 v2,  1.0, v2
  v_rcp_f32_e32 v2,  v2
  v_mul_f32_e32 v1,  v1,  v2
  global_store_b32 v18, v1, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcdq_exit
  global_store_b32 v18, v1, s[14:15]
.Lhcdq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 14c. hc_down_silu_q8_0_m4_dp4a: DP4A Q8_0 x Q8_16 hc_down for M=2..8 (1 weight read x 4 tokens!)
//      Uses ka_hc_down_silu_q8_0_t (ka.pad = nt, xn_va = Q8_16 from q8_16_cache!).
//      Grid = { N, div_ceil(nt, 4), 1 }, WG = { 128, 1, 1 }, LDS = 64 B.
static inline void append_hc_down_silu_q8_0_m4_dp4a(std::string & s) {
    s += R"ASM(
.kernel hc_down_silu_q8_0_m4_dp4a
  .workgroup_id x y
  .vgprs 32
  .sgprs 44
  .lds 64
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, xn_q8_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, alt_dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, N, w_nb1, xn_q8_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; dst_nb1, alt_nb1, scale, nt (pad)
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lhcd4q_exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s23
  s_cbranch_scc1 .Lhcd4q_exit

  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mul_i32    s24, s29, s20
  s_mul_hi_u32 s25, s29, s20
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_or_b32     s26, s14, s15
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4q_noalt
  s_mul_i32    s24, s29, s21
  s_mul_hi_u32 s25, s29, s21
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
.Lhcd4q_noalt:

  s_sub_u32    s28, s23, 1
  s_add_u32    s24, s29, 1
  s_min_u32    s24, s24, s28
  s_mul_i32    s30, s24, s19
  s_mul_hi_u32 s31, s24, s19
  s_add_u32    s32, s10, s30
  s_addc_u32   s33, s11, s31
  s_add_u32    s24, s29, 2
  s_min_u32    s24, s24, s28
  s_mul_i32    s30, s24, s19
  s_mul_hi_u32 s31, s24, s19
  s_add_u32    s34, s10, s30
  s_addc_u32   s35, s11, s31
  s_add_u32    s24, s29, 3
  s_min_u32    s24, s24, s28
  s_mul_i32    s30, s24, s19
  s_mul_hi_u32 s31, s24, s19
  s_add_u32    s36, s10, s30
  s_addc_u32   s37, s11, s31
  s_mul_i32    s30, s29, s19
  s_mul_hi_u32 s31, s29, s19
  s_add_u32    s10, s10, s30
  s_addc_u32   s11, s11, s31

  v_lshrrev_b32_e32 v5, 3, v0             ; blk32 (0..15)
  v_and_b32_e32     v6, 7, v0             ; sub (0..7)
  v_mul_lo_u32      v7, v5, 34            ; d_off
  v_lshlrev_b32_e32 v8, 2, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8            ; qs_off

  v_lshrrev_b32_e32 v9,  2, v0            ; b16 (0..31)
  v_mul_lo_u32      v9,  v9, 24
  v_and_b32_e32     v10, 3, v0
  v_lshlrev_b32_e32 v10, 2, v10
  v_add_nc_u32_e32  v11, v9, v10          ; x_qs_off
  v_add_nc_u32_e32  v9,  16, v9           ; x_d_off

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32     s24, 0
.Lhcd4q_loop:
  s_cmp_lt_u32 s24, s16
  s_cbranch_scc0 .Lhcd4q_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd4q_next
  global_load_u16 v12, v7,  s[8:9]
  global_load_b32 v13, v8,  s[8:9]
  global_load_b32 v14, v11, s[10:11]
  global_load_b32 v15, v9,  s[10:11]
  global_load_b32 v16, v11, s[32:33]
  global_load_b32 v17, v9,  s[32:33]
  global_load_b32 v18, v11, s[34:35]
  global_load_b32 v19, v9,  s[34:35]
  global_load_b32 v20, v11, s[36:37]
  global_load_b32 v21, v9,  s[36:37]
  s_waitcnt vmcnt(6)
  v_cvt_f32_f16_e32 v12, v12
  v_dot4_i32_iu8    v22, v13, v14, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v15, v12, v15
  v_fmac_f32_e32    v1,  v15, v22
  s_waitcnt vmcnt(4)
  v_dot4_i32_iu8    v23, v13, v16, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v17, v12, v17
  v_fmac_f32_e32    v2,  v17, v23
  s_waitcnt vmcnt(2)
  v_dot4_i32_iu8    v24, v13, v18, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v24, v24
  v_mul_f32_e32     v19, v12, v19
  v_fmac_f32_e32    v3,  v19, v24
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v25, v13, v20, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v25, v25
  v_mul_f32_e32     v21, v12, v21
  v_fmac_f32_e32    v4,  v21, v25
.Lhcd4q_next:
  s_mov_b32        exec_lo, s25
  v_add_nc_u32_e32 v5,  16,  v5
  v_add_nc_u32_e32 v7,  544, v7
  v_add_nc_u32_e32 v8,  544, v8
  v_add_nc_u32_e32 v9,  768, v9
  v_add_nc_u32_e32 v11, 768, v11
  s_add_u32        s24, s24, 16
  s_branch .Lhcd4q_loop

.Lhcd4q_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v12\n";
        s += "  v_add_f32_e32 v2, v2, v13\n";
        s += "  v_add_f32_e32 v3, v3, v14\n";
        s += "  v_add_f32_e32 v4, v4, v15\n";
    }
    s += R"ASM(  v_lshrrev_b32_e32 v16, 5, v0
  v_and_b32_e32     v17, 31, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v17
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd4q_wskip
  v_lshlrev_b32_e32 v18, 4, v16
  ds_store_b128     v18, v[1:4]
.Lhcd4q_wskip:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lhcd4q_exit
  v_mov_b32_e32 v18, 0
  ds_load_b128  v[1:4],   v18
  ds_load_b128  v[5:8],   v18 offset:16
  ds_load_b128  v[12:15], v18 offset:32
  ds_load_b128  v[19:22], v18 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v1, v1, v12
  v_add_f32_e32 v2, v2, v13
  v_add_f32_e32 v3, v3, v14
  v_add_f32_e32 v4, v4, v15
  v_add_f32_e32 v1, v1, v19
  v_add_f32_e32 v2, v2, v20
  v_add_f32_e32 v3, v3, v21
  v_add_f32_e32 v4, v4, v22
  v_mul_f32_e32 v1, s22, v1
  v_mul_f32_e32 v2, s22, v2
  v_mul_f32_e32 v3, s22, v3
  v_mul_f32_e32 v4, s22, v4
  v_mul_f32_e32 v5, 0xbfb8aa3b, v1
  v_mul_f32_e32 v6, 0xbfb8aa3b, v2
  v_mul_f32_e32 v7, 0xbfb8aa3b, v3
  v_mul_f32_e32 v8, 0xbfb8aa3b, v4
  v_exp_f32_e32 v5, v5
  v_exp_f32_e32 v6, v6
  v_exp_f32_e32 v7, v7
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v5, 1.0, v5
  v_add_f32_e32 v6, 1.0, v6
  v_add_f32_e32 v7, 1.0, v7
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v5, v5
  v_rcp_f32_e32 v6, v6
  v_rcp_f32_e32 v7, v7
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v1, v1, v5
  v_mul_f32_e32 v2, v2, v6
  v_mul_f32_e32 v3, v3, v7
  v_mul_f32_e32 v4, v4, v8

  s_sub_u32 s28, s23, s29
  global_store_b32 v18, v1, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4q_s1
  global_store_b32 v18, v1, s[14:15]
.Lhcd4q_s1:
  s_cmp_lt_u32 s28, 2
  s_cbranch_scc1 .Lhcd4q_exit
  s_add_u32  s12, s12, s20
  s_addc_u32 s13, s13, 0
  global_store_b32 v18, v2, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4q_s2
  s_add_u32  s14, s14, s21
  s_addc_u32 s15, s15, 0
  global_store_b32 v18, v2, s[14:15]
.Lhcd4q_s2:
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 .Lhcd4q_exit
  s_add_u32  s12, s12, s20
  s_addc_u32 s13, s13, 0
  global_store_b32 v18, v3, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4q_s3
  s_add_u32  s14, s14, s21
  s_addc_u32 s15, s15, 0
  global_store_b32 v18, v3, s[14:15]
.Lhcd4q_s3:
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 .Lhcd4q_exit
  s_add_u32  s12, s12, s20
  s_addc_u32 s13, s13, 0
  global_store_b32 v18, v4, s[12:13]
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lhcd4q_exit
  s_add_u32  s14, s14, s21
  s_addc_u32 s15, s15, 0
  global_store_b32 v18, v4, s[14:15]
.Lhcd4q_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 14d. hc_up_pre_q8_0_dp4a & hc_up_pre_q8_0_m4_dp4a (K == 256, K_blk == 8):
//      Inline-quantizes lo[0..255] ONCE per token into VGPRs before the 4-stream loop!
//      Zero lo reloads across all 4 streams; pure DP4A (2 v_dot4/token/stream)!
static inline void append_hc_up_pre_q8_0_dp4a_impl(std::string & s, bool is_m4) {
    auto emit_quant_lo8 = [&](const char * src_pair, const char * q0, const char * q1, const char * dlo) {
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  global_load_b128 v[24:27], v9, %s\n"
            "  global_load_b128 v[28:31], v9, %s offset:16\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_and_b32_e32 v32, 0x7fffffff, v24\n"
            "  v_and_b32_e32 v33, 0x7fffffff, v25\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  v_and_b32_e32 v33, 0x7fffffff, v26\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  v_and_b32_e32 v33, 0x7fffffff, v27\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  v_and_b32_e32 v33, 0x7fffffff, v28\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  v_and_b32_e32 v33, 0x7fffffff, v29\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  v_and_b32_e32 v33, 0x7fffffff, v30\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  v_and_b32_e32 v33, 0x7fffffff, v31\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  ds_swizzle_b32 v33, v32 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  ds_swizzle_b32 v33, v32 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v32, v32, v33\n"
            "  v_rcp_f32_e32 v33, v32\n"
            "  v_mul_f32_e32 v33, 0x42fe0000, v33\n"
            "  v_cmp_lt_f32_e32 vcc_lo, 0, v32\n"
            "  v_cndmask_b32_e32 v33, 0, v33, vcc_lo\n"
            "  v_mul_f32_e32 %s, 0x3c010204, v32\n"
            "  v_mul_f32_e32 %s, v24, v33\n"
            "  v_rndne_f32_e32 %s, %s\n"
            "  v_cvt_i32_f32_e32 %s, %s\n"
            "  v_and_b32_e32 %s, 0xff, %s\n"
            "  v_mul_f32_e32 v34, v25, v33\n"
            "  v_rndne_f32_e32 v34, v34\n"
            "  v_cvt_i32_f32_e32 v34, v34\n"
            "  v_and_b32_e32 v34, 0xff, v34\n"
            "  v_lshl_or_b32 %s, v34, 8, %s\n"
            "  v_mul_f32_e32 v34, v26, v33\n"
            "  v_rndne_f32_e32 v34, v34\n"
            "  v_cvt_i32_f32_e32 v34, v34\n"
            "  v_and_b32_e32 v34, 0xff, v34\n"
            "  v_lshl_or_b32 %s, v34, 16, %s\n"
            "  v_mul_f32_e32 v34, v27, v33\n"
            "  v_rndne_f32_e32 v34, v34\n"
            "  v_cvt_i32_f32_e32 v34, v34\n"
            "  v_and_b32_e32 v34, 0xff, v34\n"
            "  v_lshl_or_b32 %s, v34, 24, %s\n"
            "  v_mul_f32_e32 %s, v28, v33\n"
            "  v_rndne_f32_e32 %s, %s\n"
            "  v_cvt_i32_f32_e32 %s, %s\n"
            "  v_and_b32_e32 %s, 0xff, %s\n"
            "  v_mul_f32_e32 v34, v29, v33\n"
            "  v_rndne_f32_e32 v34, v34\n"
            "  v_cvt_i32_f32_e32 v34, v34\n"
            "  v_and_b32_e32 v34, 0xff, v34\n"
            "  v_lshl_or_b32 %s, v34, 8, %s\n"
            "  v_mul_f32_e32 v34, v30, v33\n"
            "  v_rndne_f32_e32 v34, v34\n"
            "  v_cvt_i32_f32_e32 v34, v34\n"
            "  v_and_b32_e32 v34, 0xff, v34\n"
            "  v_lshl_or_b32 %s, v34, 16, %s\n"
            "  v_mul_f32_e32 v34, v31, v33\n"
            "  v_rndne_f32_e32 v34, v34\n"
            "  v_cvt_i32_f32_e32 v34, v34\n"
            "  v_and_b32_e32 v34, 0xff, v34\n"
            "  v_lshl_or_b32 %s, v34, 24, %s\n",
            src_pair, src_pair, dlo,
            q0, q0, q0, q0, q0, q0, q0, q0, q0, q0, q0, q0, q0,
            q1, q1, q1, q1, q1, q1, q1, q1, q1, q1, q1, q1, q1);
        s += buf;
    };
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };

    if (!is_m4) {
        s += R"ASM(
.kernel hc_up_pre_q8_0_dp4a
  .workgroup_id x y
  .vgprs 40
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(8), n_embd, w_nb1, lo_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25

  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s28, s17, s18
  s_mul_hi_u32 s29, s17, s18

  v_lshrrev_b32_e32 v5, 2, v0
  v_and_b32_e32     v6, 3, v0
  v_mul_lo_u32      v7, v5, 34            ; d_off
  v_lshlrev_b32_e32 v8, 3, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8            ; qs_off
  v_lshlrev_b32_e32 v9, 5, v0             ; lo_off = lane * 32

  ; Quantize lo[0..255] ONCE into v12(q0), v13(q1), v14(d_lo) for all 4 streams!
)ASM";
        emit_quant_lo8("s[10:11]", "v12", "v13", "v14");
        s += R"ASM(  ; Prefetch all 4 streams of w_up (only 34 B/blk = 4x3 loads) or stream-by-stream!
  ; Pre-compute stream 1, 2, 3 weight pointers: s[30:31], s[32:33], s[34:35]
  s_add_u32  s30, s8,  s28
  s_addc_u32 s31, s9,  s29
  s_add_u32  s32, s30, s28
  s_addc_u32 s33, s31, s29
  s_add_u32  s34, s32, s28
  s_addc_u32 s35, s33, s29

  ; Issue ALL 4 streams' w_up loads in flight simultaneously!
  global_load_u16 v16, v7, s[8:9]
  global_load_b32 v17, v8, s[8:9]
  global_load_b32 v18, v8, s[8:9] offset:4
  global_load_u16 v19, v7, s[30:31]
  global_load_b32 v20, v8, s[30:31]
  global_load_b32 v21, v8, s[30:31] offset:4
  global_load_u16 v22, v7, s[32:33]
  global_load_b32 v23, v8, s[32:33]
  global_load_b32 v24, v8, s[32:33] offset:4
  global_load_u16 v25, v7, s[34:35]
  global_load_b32 v26, v8, s[34:35]
  global_load_b32 v27, v8, s[34:35] offset:4

  s_waitcnt vmcnt(9)
  v_cvt_f32_f16_e32 v16, v16
  v_dot4_i32_iu8    v1,  v17, v12, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v1,  v18, v13, v1 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v1,  v1
  v_mul_f32_e32     v16, v16, v14
  v_mul_f32_e32     v1,  v1,  v16

  s_waitcnt vmcnt(6)
  v_cvt_f32_f16_e32 v19, v19
  v_dot4_i32_iu8    v2,  v20, v12, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v2,  v21, v13, v2 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v2,  v2
  v_mul_f32_e32     v19, v19, v14
  v_mul_f32_e32     v2,  v2,  v19

  s_waitcnt vmcnt(3)
  v_cvt_f32_f16_e32 v22, v22
  v_dot4_i32_iu8    v3,  v23, v12, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v3,  v24, v13, v3 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v3,  v3
  v_mul_f32_e32     v22, v22, v14
  v_mul_f32_e32     v3,  v3,  v22

  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v25, v25
  v_dot4_i32_iu8    v4,  v26, v12, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v4,  v27, v13, v4 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v4,  v4
  v_mul_f32_e32     v25, v25, v14
  v_mul_f32_e32     v4,  v4,  v25

  ; Simultaneous 5-step wave32 reduction of ALL 4 streams v1..v4!
)ASM";
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lhcupq_exit
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, s20
  v_lshlrev_b32_e32 v34, 1, v33
  v_add_nc_u32_e32  v35, v33, v34
  global_load_b32 v16, v32, s[12:13]
  global_load_b32 v17, v33, s[12:13]
  global_load_b32 v18, v34, s[12:13]
  global_load_b32 v19, v35, s[12:13]
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v1, v1, v16
  v_fmac_f32_e32 v1, v2, v17
  v_fmac_f32_e32 v1, v3, v18
  v_fmac_f32_e32 v1, v4, v19
  v_mul_f32_e32  v1, s23, v1
  global_store_b32 v32, v1, s[14:15]
.Lhcupq_exit:
  s_endpgm
.end_kernel
)ASM";
        return;
    }

    // M=2..8 version: hc_up_pre_q8_0_m4_dp4a (K == 256, K_blk == 8)
    s += R"ASM(
.kernel hc_up_pre_q8_0_m4_dp4a
  .workgroup_id x y
  .vgprs 48
  .sgprs 56
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 32
  .arg by_value 0 72

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(8), n_embd, w_nb1, lo_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_load_b32  s48,      s[0:1], 0x40      ; nt
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s49, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s49, s48
  s_cbranch_scc1 .Lhcup4q_exit

  s_sub_u32    s50, s48, 1
  s_add_u32    s24, s49, 1
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s36, s10, s25
  s_addc_u32   s37, s11, s26
  s_add_u32    s24, s49, 2
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s38, s10, s25
  s_addc_u32   s39, s11, s26
  s_add_u32    s24, s49, 3
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s40, s10, s25
  s_addc_u32   s41, s11, s26
  s_mul_i32    s25, s49, s19
  s_mul_hi_u32 s26, s49, s19
  s_add_u32    s34, s10, s25
  s_addc_u32   s35, s11, s26

  s_mul_i32    s24, s49, s21
  s_mul_hi_u32 s25, s49, s21
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s28, s28, s24
  s_addc_u32   s29, s29, s25

  s_mul_i32    s24, s49, s22
  s_mul_hi_u32 s25, s49, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s42, s17, s18
  s_mul_hi_u32 s43, s17, s18

  v_lshrrev_b32_e32 v5, 2, v0
  v_and_b32_e32     v6, 3, v0
  v_mul_lo_u32      v7, v5, 34
  v_lshlrev_b32_e32 v8, 3, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8
  v_lshlrev_b32_e32 v9, 5, v0

  ; Quantize ALL 4 tokens of lo[0..255] ONCE into v[12:23] (3 VGPRs/token)!
)ASM";
    emit_quant_lo8("s[34:35]", "v12", "v13", "v14");
    emit_quant_lo8("s[36:37]", "v15", "v16", "v17");
    emit_quant_lo8("s[38:39]", "v18", "v19", "v20");
    emit_quant_lo8("s[40:41]", "v21", "v22", "v23");
    s += R"ASM(  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0

  s_mov_b32 s44, 0
.Lhcup4q_st:
  s_cmp_lt_u32 s44, 4
  s_cbranch_scc0 .Lhcup4q_store
  global_load_u16 v28, v7, s[8:9]
  global_load_b32 v29, v8, s[8:9]
  global_load_b32 v30, v8, s[8:9] offset:4
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v28, v28

  v_dot4_i32_iu8    v1,  v29, v12, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v1,  v30, v13, v1 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v1,  v1
  v_mul_f32_e32     v31, v28, v14
  v_mul_f32_e32     v1,  v1,  v31

  v_dot4_i32_iu8    v2,  v29, v15, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v2,  v30, v16, v2 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v2,  v2
  v_mul_f32_e32     v31, v28, v17
  v_mul_f32_e32     v2,  v2,  v31

  v_dot4_i32_iu8    v3,  v29, v18, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v3,  v30, v19, v3 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v3,  v3
  v_mul_f32_e32     v31, v28, v20
  v_mul_f32_e32     v3,  v3,  v31

  v_dot4_i32_iu8    v4,  v29, v21, 0 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v4,  v30, v22, v4 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v4,  v4
  v_mul_f32_e32     v31, v28, v23
  v_mul_f32_e32     v4,  v4,  v31

)ASM";
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lhcup4q_stnext
  s_sub_u32 s45, s48, s49
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, s21
  v_lshlrev_b32_e32 v34, 1, v33
  v_add_nc_u32_e32  v35, v33, v34
  global_load_b32 v24, v32, s[28:29]
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc1 .Lhcup4q_xwait
  global_load_b32 v25, v33, s[28:29]
  s_cmp_lt_u32 s45, 3
  s_cbranch_scc1 .Lhcup4q_xwait
  global_load_b32 v26, v34, s[28:29]
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc1 .Lhcup4q_xwait
  global_load_b32 v27, v35, s[28:29]
.Lhcup4q_xwait:
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v40, v1, v24
  v_fmac_f32_e32 v41, v2, v25
  v_fmac_f32_e32 v42, v3, v26
  v_fmac_f32_e32 v43, v4, v27
.Lhcup4q_stnext:
  s_mov_b32 exec_lo, s27
  s_add_u32  s8,  s8,  s42
  s_addc_u32 s9,  s9,  s43
  s_add_u32  s28, s28, s20
  s_addc_u32 s29, s29, 0
  s_add_u32  s44, s44, 1
  s_branch .Lhcup4q_st

.Lhcup4q_store:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lhcup4q_exit
  s_sub_u32 s45, s48, s49
  v_mov_b32_e32 v32, 0
  v_mul_f32_e32 v40, s23, v40
  global_store_b32 v32, v40, s[30:31]
  s_cmp_lt_u32 s45, 2
  s_cbranch_scc1 .Lhcup4q_exit
  s_add_u32  s30, s30, s22
  s_addc_u32 s31, s31, 0
  v_mul_f32_e32 v41, s23, v41
  global_store_b32 v32, v41, s[30:31]
  s_cmp_lt_u32 s45, 3
  s_cbranch_scc1 .Lhcup4q_exit
  s_add_u32  s30, s30, s22
  s_addc_u32 s31, s31, 0
  v_mul_f32_e32 v42, s23, v42
  global_store_b32 v32, v42, s[30:31]
  s_cmp_lt_u32 s45, 4
  s_cbranch_scc1 .Lhcup4q_exit
  s_add_u32  s30, s30, s22
  s_addc_u32 s31, s31, 0
  v_mul_f32_e32 v43, s23, v43
  global_store_b32 v32, v43, s[30:31]
.Lhcup4q_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 13c. mul_mat_w32_f32_m4: 2-wave (WG=64) F32 matmul (1 row x 4 tokens)
//      4x LESS DRAM traffic + 2x higher CU occupancy on MoE router [2048, 256] F32!
static inline void append_mul_mat_w32_f32_m4(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_f32_m4
  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K, N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12                   ; dst_lo
  s_mov_b32    s31, s13                   ; dst_hi
  s_mov_b32    s24, s16                   ; nb01
  s_mov_b32    s25, s17                   ; nb11
  s_mov_b32    s26, s18                   ; nb1
  s_mov_b32    s27, s19                   ; M
  s_mov_b32    s16, s14                   ; K
  s_mov_b32    s17, s15                   ; N

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lf32m4_exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 .Lf32m4_exit

  ; i2 offset (wg_z = s4)
  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lf32m4_no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 .Lf32m4_i2_ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 .Lf32m4_i2_ok
  s_sub_u32    s32, s32, 1
.Lf32m4_i2_ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
.Lf32m4_no2:

  ; w_row = src0 + wg_x * nb01 -> s[8:9]
  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; dst_ptr = dst + m0 * nb1 + wg_x * 4 -> s[30:31]
  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 4 token x pointers: s[10:11]=x0, s[12:13]=x1, s[14:15]=x2, s[34:35]=x3
  s_sub_u32    s28, s27, 1
  s_add_u32    s32, s29, 1
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s12, s10, s36
  s_addc_u32   s13, s11, s37
  s_add_u32    s32, s29, 2
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s14, s10, s36
  s_addc_u32   s15, s11, s37
  s_add_u32    s32, s29, 3
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s34, s10, s36
  s_addc_u32   s35, s11, s37
  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v2, 0
  v_mov_b32_e32     v3, 0
  v_mov_b32_e32     v4, 0
  v_lshlrev_b32_e32 v5, 2, v0             ; elem = tid * 4 (0..252)
  v_lshlrev_b32_e32 v6, 4, v0             ; byte_off = tid * 16 (0..1008)
  s_mov_b32         s32, 0
.Lf32m4_loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lf32m4_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lf32m4_next
  global_load_b128 v[8:11],  v6, s[8:9]
  global_load_b128 v[12:15], v6, s[10:11]
  global_load_b128 v[16:19], v6, s[12:13]
  global_load_b128 v[20:23], v6, s[14:15]
  global_load_b128 v[24:27], v6, s[34:35]
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v1, v8,  v12
  v_fmac_f32_e32 v1, v9,  v13
  v_fmac_f32_e32 v1, v10, v14
  v_fmac_f32_e32 v1, v11, v15
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v2, v10, v18
  v_fmac_f32_e32 v2, v11, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v8,  v20
  v_fmac_f32_e32 v3, v9,  v21
  v_fmac_f32_e32 v3, v10, v22
  v_fmac_f32_e32 v3, v11, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8,  v24
  v_fmac_f32_e32 v4, v9,  v25
  v_fmac_f32_e32 v4, v10, v26
  v_fmac_f32_e32 v4, v11, v27
.Lf32m4_next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v5,  256,  v5
  v_add_nc_u32_e32 v6,  1024, v6
  s_add_u32        s32, s32,  256
  s_branch .Lf32m4_loop

.Lf32m4_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v8,  v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v9,  v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v10, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v11, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v8\n";
        s += "  v_add_f32_e32 v2, v2, v9\n";
        s += "  v_add_f32_e32 v3, v3, v10\n";
        s += "  v_add_f32_e32 v4, v4, v11\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lf32m4_wskip
  v_mov_b32_e32 v12, 0
  ds_store_b128 v12, v[1:4]
.Lf32m4_wskip:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lf32m4_exit
  v_mov_b32_e32 v12, 0
  ds_load_b128  v[5:8], v12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8

  s_sub_u32 s28, s27, s29
  global_store_b32 v12, v1, s[30:31]
  s_cmp_lt_u32 s28, 2
  s_cbranch_scc1 .Lf32m4_exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v2, s[30:31]
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 .Lf32m4_exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v3, s[30:31]
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 .Lf32m4_exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v4, s[30:31]
.Lf32m4_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 13d. mul_mat_w32_{bf16,f16}_m4: 2-wave (WG=64) BF16/F16 weight-reuse matmul (1 row x 4 tokens)
//      3x-4x LESS DRAM traffic on BF16/F16 dense projections during MTP verify (M = 2..7)!
static inline void append_mul_mat_w32_16b_m4(std::string & s, const char * name, bool is_bf16) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K, N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12                   ; dst_lo
  s_mov_b32    s31, s13                   ; dst_hi
  s_mov_b32    s24, s16                   ; nb01
  s_mov_b32    s25, s17                   ; nb11
  s_mov_b32    s26, s18                   ; nb1
  s_mov_b32    s27, s19                   ; M
  s_mov_b32    s16, s14                   ; K
  s_mov_b32    s17, s15                   ; N

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(i2_ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 )ASM" + pfx + R"ASM(i2_ok
  s_sub_u32    s32, s32, 1
)ASM" + pfx + R"ASM(i2_ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
)ASM" + pfx + R"ASM(no2:

  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_sub_u32    s28, s27, 1
  s_add_u32    s32, s29, 1
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s12, s10, s36
  s_addc_u32   s13, s11, s37
  s_add_u32    s32, s29, 2
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s14, s10, s36
  s_addc_u32   s15, s11, s37
  s_add_u32    s32, s29, 3
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s34, s10, s36
  s_addc_u32   s35, s11, s37
  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  ; Compute remaining tokens m_rem = min(M - m0, 4) in s28
  s_sub_u32    s28, s27, s29              ; m_rem (1..4+)
  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v2, 0
  v_mov_b32_e32     v3, 0
  v_mov_b32_e32     v4, 0
  v_lshlrev_b32_e32 v5, 2, v0             ; elem = tid * 4 (0..252)
  v_lshlrev_b32_e32 v6, 4, v0             ; x_off = tid * 16 (0..1008)
  v_lshlrev_b32_e32 v7, 3, v0             ; w_off = tid * 8  (0..504)
  s_mov_b32         s32, 0
)ASM" + pfx + R"ASM(loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(red
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(next
  global_load_b64  v[8:9],   v7, s[8:9]
  global_load_b128 v[12:15], v6, s[10:11]
  global_load_b128 v[16:19], v6, s[12:13]
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(ld2
  global_load_b128 v[20:23], v6, s[14:15]
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(ld3
  global_load_b128 v[24:27], v6, s[34:35]
  s_waitcnt vmcnt(3)
  s_branch )ASM" + pfx + R"ASM(deq
)ASM" + pfx + R"ASM(ld3:
  s_waitcnt vmcnt(2)
  s_branch )ASM" + pfx + R"ASM(deq
)ASM" + pfx + R"ASM(ld2:
  s_waitcnt vmcnt(1)
)ASM" + pfx + R"ASM(deq:
)ASM";
    if (is_bf16) {
        s += R"ASM(  v_and_b32_e32     v11, 0xffff0000, v9
  v_lshlrev_b32_e32 v10, 16, v9
  v_and_b32_e32     v9,  0xffff0000, v8
  v_lshlrev_b32_e32 v8,  16, v8
)ASM";
    } else {
        s += R"ASM(  v_lshrrev_b32_e32 v11, 16, v9
  v_cvt_f32_f16_e32 v11, v11
  v_cvt_f32_f16_e32 v10, v9
  v_lshrrev_b32_e32 v9,  16, v8
  v_cvt_f32_f16_e32 v9,  v9
  v_cvt_f32_f16_e32 v8,  v8
)ASM";
    }
    s += R"ASM(  v_fmac_f32_e32 v1, v8,  v12
  v_fmac_f32_e32 v1, v9,  v13
  v_fmac_f32_e32 v1, v10, v14
  v_fmac_f32_e32 v1, v11, v15
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(c2
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(c3
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v2, v10, v18
  v_fmac_f32_e32 v2, v11, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v8,  v20
  v_fmac_f32_e32 v3, v9,  v21
  v_fmac_f32_e32 v3, v10, v22
  v_fmac_f32_e32 v3, v11, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8,  v24
  v_fmac_f32_e32 v4, v9,  v25
  v_fmac_f32_e32 v4, v10, v26
  v_fmac_f32_e32 v4, v11, v27
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(c3:
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v2, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v2, v10, v18
  v_fmac_f32_e32 v2, v11, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v3, v8,  v20
  v_fmac_f32_e32 v3, v9,  v21
  v_fmac_f32_e32 v3, v10, v22
  v_fmac_f32_e32 v3, v11, v23
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(c2:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v2, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v2, v10, v18
  v_fmac_f32_e32 v2, v11, v19
)ASM" + pfx + R"ASM(next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v5,  256,  v5
  v_add_nc_u32_e32 v6,  1024, v6
  v_add_nc_u32_e32 v7,  512,  v7
  s_add_u32        s32, s32,  256
  s_branch )ASM" + pfx + R"ASM(loop

)ASM" + pfx + R"ASM(red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v8,  v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v9,  v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v10, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v11, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v8\n";
        s += "  v_add_f32_e32 v2, v2, v9\n";
        s += "  v_add_f32_e32 v3, v3, v10\n";
        s += "  v_add_f32_e32 v4, v4, v11\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(wskip
  v_mov_b32_e32 v12, 0
  ds_store_b128 v12, v[1:4]
)ASM" + pfx + R"ASM(wskip:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v12, 0
  ds_load_b128  v[5:8], v12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8

  s_sub_u32 s28, s27, s29
  global_store_b32 v12, v1, s[30:31]
  s_cmp_lt_u32 s28, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v2, s[30:31]
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v3, s[30:31]
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v4, s[30:31]
)ASM" + pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}

// 13e2. mul_mat_w32_r4_q8_0_m4_f32: 2-wave (WG=64) Q8_0 x F32 4-row x 4-token pipelined matmul!
//       4x fewer X loads, 4x fewer WGs, 4x W MLP (vmcnt 6,4,2,0) -> crushes MTP verify Q8_0!
static inline void append_mul_mat_w32_r4_q8_0_m4_f32(std::string & s) {
    const std::string pfx = ".Lmmr4q8m4_";
    s += "\n.kernel mul_mat_w32_r4_q8_0_m4_f32\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 52
  .sgprs 64
  .lds 64
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  v_mov_b32_e32 v48, v0                   ; save tid (0..63)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (F32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K_blk, N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12                   ; dst_lo
  s_mov_b32    s31, s13                   ; dst_hi
  s_mov_b32    s24, s16                   ; nb01
  s_mov_b32    s25, s17                   ; nb11
  s_mov_b32    s26, s18                   ; nb1
  s_mov_b32    s27, s19                   ; M
  s_mov_b32    s16, s14                   ; K_blk
  s_mov_b32    s17, s15                   ; N

  s_lshl_b32   s38, s2, 2                 ; r0 = wg_x * 4
  s_cmp_ge_u32 s38, s17
  s_cbranch_scc1 .Lmmr4q8m4_exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 .Lmmr4q8m4_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmr4q8m4_no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 .Lmmr4q8m4_i2_ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 .Lmmr4q8m4_i2_ok
  s_sub_u32    s32, s32, 1
.Lmmr4q8m4_i2_ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
.Lmmr4q8m4_no2:

  ; 4 clamped row base pointers: s[8:9], s[40:41], s[42:43], s[44:45]
  s_sub_u32    s39, s17, s38              ; n_rem = N - r0
  s_sub_u32    s32, s17, 1                ; N - 1
  s_add_u32    s33, s38, 1
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s24
  s_mul_hi_u32 s37, s33, s24
  s_add_u32    s40, s8,  s36
  s_addc_u32   s41, s9,  s37
  s_add_u32    s33, s38, 2
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s24
  s_mul_hi_u32 s37, s33, s24
  s_add_u32    s42, s8,  s36
  s_addc_u32   s43, s9,  s37
  s_add_u32    s33, s38, 3
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s24
  s_mul_hi_u32 s37, s33, s24
  s_add_u32    s44, s8,  s36
  s_addc_u32   s45, s9,  s37
  s_mul_i32    s36, s38, s24
  s_mul_hi_u32 s37, s38, s24
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37

  ; dst += m0*nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s38, 2
  s_lshr_b32   s33, s38, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 4 clamped token X pointers: s[10:11], s[12:13], s[14:15], s[34:35]
  s_sub_u32    s28, s27, 1                ; M - 1
  s_add_u32    s32, s29, 1
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s12, s10, s36
  s_addc_u32   s13, s11, s37
  s_add_u32    s32, s29, 2
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s14, s10, s36
  s_addc_u32   s15, s11, s37
  s_add_u32    s32, s29, 3
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s34, s10, s36
  s_addc_u32   s35, s11, s37
  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  s_sub_u32    s28, s27, s29              ; m_rem = M - m0
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(  v_lshrrev_b32_e32 v44, 3, v48           ; blk32 = tid >> 3 (0..7)
  v_and_b32_e32     v46, 7, v48           ; sub = tid & 7 (0..7)
  v_mul_lo_u32      v45, v44, 34          ; d_off = blk32 * 34
  v_lshlrev_b32_e32 v46, 2, v46
  v_add_nc_u32_e32  v46, 2, v46
  v_add_nc_u32_e32  v46, v45, v46         ; qs_off
  v_lshlrev_b32_e32 v47, 4, v48           ; x_off = tid * 16
  s_mov_b32         s32, 0
.Lmmr4q8m4_loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lmmr4q8m4_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v44
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lmmr4q8m4_next
  ; Issue X loads FIRST, then all 4 rows of W -> vmcnt(6,4,2,0) guarantees X + row r ready!
  global_load_b128 v[16:19], v47, s[10:11]
  s_cmp_lt_u32 s28, 2
  s_cbranch_scc1 .Lmmr4q8m4_ldw
  global_load_b128 v[20:23], v47, s[12:13]
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 .Lmmr4q8m4_ldw
  global_load_b128 v[24:27], v47, s[14:15]
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 .Lmmr4q8m4_ldw
  global_load_b128 v[28:31], v47, s[34:35]
.Lmmr4q8m4_ldw:
  global_load_u16  v32, v45, s[8:9]
  global_load_b32  v33, v46, s[8:9]
  global_load_u16  v34, v45, s[40:41]
  global_load_b32  v35, v46, s[40:41]
  global_load_u16  v36, v45, s[42:43]
  global_load_b32  v37, v46, s[42:43]
  global_load_u16  v38, v45, s[44:45]
  global_load_b32  v39, v46, s[44:45]
)ASM";
    for (int r = 0; r < 4; ++r) {
        const int vd = 32 + r * 2, vq = 33 + r * 2, ab = r * 4;
        char rb[1536];
        std::snprintf(rb, sizeof(rb),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_bfe_i32         v40, v%d, 0,  8\n"
            "  v_bfe_i32         v41, v%d, 8,  8\n"
            "  v_bfe_i32         v42, v%d, 16, 8\n"
            "  v_bfe_i32         v43, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v40, v40\n"
            "  v_cvt_f32_i32_e32 v41, v41\n"
            "  v_cvt_f32_i32_e32 v42, v42\n"
            "  v_cvt_f32_i32_e32 v43, v43\n"
            "  v_mul_f32_e32     v40, v40, v%d\n"
            "  v_mul_f32_e32     v41, v41, v%d\n"
            "  v_mul_f32_e32     v42, v42, v%d\n"
            "  v_mul_f32_e32     v43, v43, v%d\n"
            "  v_fmac_f32_e32 v%d, v40, v16\n  v_fmac_f32_e32 v%d, v41, v17\n"
            "  v_fmac_f32_e32 v%d, v42, v18\n  v_fmac_f32_e32 v%d, v43, v19\n"
            "  s_cmp_lt_u32 s28, 2\n  s_cbranch_scc1 .Lmmr4q8m4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v40, v20\n  v_fmac_f32_e32 v%d, v41, v21\n"
            "  v_fmac_f32_e32 v%d, v42, v22\n  v_fmac_f32_e32 v%d, v43, v23\n"
            "  s_cmp_lt_u32 s28, 3\n  s_cbranch_scc1 .Lmmr4q8m4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v40, v24\n  v_fmac_f32_e32 v%d, v41, v25\n"
            "  v_fmac_f32_e32 v%d, v42, v26\n  v_fmac_f32_e32 v%d, v43, v27\n"
            "  s_cmp_lt_u32 s28, 4\n  s_cbranch_scc1 .Lmmr4q8m4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v40, v28\n  v_fmac_f32_e32 v%d, v41, v29\n"
            "  v_fmac_f32_e32 v%d, v42, v30\n  v_fmac_f32_e32 v%d, v43, v31\n"
            ".Lmmr4q8m4_r%d_dn:\n",
            6 - 2 * r, vd, vd, vq, vq, vq, vq, vd, vd, vd, vd,
            ab+0, ab+0, ab+0, ab+0, r,
            ab+1, ab+1, ab+1, ab+1, r,
            ab+2, ab+2, ab+2, ab+2, r,
            ab+3, ab+3, ab+3, ab+3, r);
        s += rb;
    }
    s += R"ASM(.Lmmr4q8m4_next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v44, 8,    v44
  v_add_nc_u32_e32 v45, 272,  v45
  v_add_nc_u32_e32 v46, 272,  v46
  v_add_nc_u32_e32 v47, 1024, v47
  s_add_u32        s32, s32,  8
  s_branch .Lmmr4q8m4_loop

.Lmmr4q8m4_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        for (int g = 0; g < 4; ++g) {
            char sb[512];
            const int b = g * 4;
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v40, v%d offset:%s\n"
                "  ds_swizzle_b32 v41, v%d offset:%s\n"
                "  ds_swizzle_b32 v42, v%d offset:%s\n"
                "  ds_swizzle_b32 v43, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v40\n"
                "  v_add_f32_e32 v%d, v%d, v41\n"
                "  v_add_f32_e32 v%d, v%d, v42\n"
                "  v_add_f32_e32 v%d, v%d, v43\n",
                b+0, kSwiz[st], b+1, kSwiz[st], b+2, kSwiz[st], b+3, kSwiz[st],
                b+0, b+0, b+1, b+1, b+2, b+2, b+3, b+3);
            s += sb;
        }
    }
    s += R"ASM(  v_mov_b32_e32 v40, 0
  v_cmp_eq_u32_e32 vcc_lo, 32, v48
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lmmr4q8m4_w1sk
  ds_store_b128 v40, v[0:3]   offset:0
  ds_store_b128 v40, v[4:7]   offset:16
  ds_store_b128 v40, v[8:11]  offset:32
  ds_store_b128 v40, v[12:15] offset:48
.Lmmr4q8m4_w1sk:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v48
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lmmr4q8m4_exit
  ds_load_b128 v[16:19], v40 offset:0
  ds_load_b128 v[20:23], v40 offset:16
  ds_load_b128 v[24:27], v40 offset:32
  ds_load_b128 v[28:31], v40 offset:48
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int i = 0; i < 16; ++i) {
        char ab[64];
        std::snprintf(ab, sizeof(ab), "  v_add_f32_e32 v%d, v%d, v%d\n", i, i, 16 + i);
        s += ab;
    }
    for (int t = 0; t < 4; ++t) {
        char tb[512];
        std::snprintf(tb, sizeof(tb),
            "  s_cmp_lt_u32 s28, %d\n  s_cbranch_scc1 .Lmmr4q8m4_exit\n"
            "  global_store_b32 v40, v%d, s[30:31] offset:0\n"
            "  s_cmp_lt_u32 s39, 2\n  s_cbranch_scc1 .Lmmr4q8m4_st%d_dn\n"
            "  global_store_b32 v40, v%d, s[30:31] offset:4\n"
            "  s_cmp_lt_u32 s39, 3\n  s_cbranch_scc1 .Lmmr4q8m4_st%d_dn\n"
            "  global_store_b32 v40, v%d, s[30:31] offset:8\n"
            "  s_cmp_lt_u32 s39, 4\n  s_cbranch_scc1 .Lmmr4q8m4_st%d_dn\n"
            "  global_store_b32 v40, v%d, s[30:31] offset:12\n"
            ".Lmmr4q8m4_st%d_dn:\n"
            "  s_add_u32  s30, s30, s26\n"
            "  s_addc_u32 s31, s31, 0\n",
            t + 1, 0 * 4 + t, t, 1 * 4 + t, t, 2 * 4 + t, t, 3 * 4 + t, t);
        s += tb;
    }
    s += ".Lmmr4q8m4_exit:\n  s_endpgm\n.end_kernel\n";
}

// 13e3. mul_mat_glu_q8_0_m4: 2-wave (WG=64) Q8_0 SwiGLU reading gate+up ONCE for up to 4 tokens!
//       Uses ka_mul_mat_glu_t (64 B) with M in pad0 (0x38). grid = { N, div_ceil(M, 4), 1 }.
static inline void append_mul_mat_glu_q8_0_m4(std::string & s) {
    s += R"ASM(
.kernel mul_mat_glu_q8_0_m4
  .workgroup_id x y
  .vgprs 40
  .sgprs 48
  .lds 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  v_mov_b32_e32 v39, v0                   ; save tid (0..63)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(16), N(17), nb_g1(18), nb_u1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb11(20), nb1(21), M(22), pad1(23)
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmgluq8m4_exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s22
  s_cbranch_scc1 .Lmmgluq8m4_exit

  ; gate_va += row*nb_g1, up_va += row*nb_u1
  s_mul_i32    s32, s2, s18
  s_mul_hi_u32 s33, s2, s18
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s2, s19
  s_mul_hi_u32 s33, s2, s19
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33

  ; dst_va += m0*nb1 + row*4 -> s[30:31]
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 4 clamped X pointers: s[12:13], s[24:25], s[26:27], s[34:35]
  s_sub_u32    s28, s22, 1                ; M - 1
  s_add_u32    s32, s29, 1
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s24, s12, s36
  s_addc_u32   s25, s13, s37
  s_add_u32    s32, s29, 2
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s26, s12, s36
  s_addc_u32   s27, s13, s37
  s_add_u32    s32, s29, 3
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s34, s12, s36
  s_addc_u32   s35, s13, s37
  s_mul_i32    s36, s29, s20
  s_mul_hi_u32 s37, s29, s20
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37

  s_sub_u32    s28, s22, s29              ; m_rem = M - m0
  v_mov_b32_e32 v0, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_lshrrev_b32_e32 v36, 3, v39
  v_and_b32_e32     v38, 7, v39
  v_mul_lo_u32      v37, v36, 34
  v_lshlrev_b32_e32 v38, 2, v38
  v_add_nc_u32_e32  v38, 2, v38
  v_add_nc_u32_e32  v38, v37, v38
  v_lshlrev_b32_e32 v12, 4, v39
  s_mov_b32         s32, 0
.Lmmgluq8m4_loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lmmgluq8m4_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v36
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lmmgluq8m4_next
  global_load_b128 v[16:19], v12, s[12:13]
  s_cmp_lt_u32 s28, 2
  s_cbranch_scc1 .Lmmgluq8m4_ldw
  global_load_b128 v[20:23], v12, s[24:25]
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 .Lmmgluq8m4_ldw
  global_load_b128 v[24:27], v12, s[26:27]
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 .Lmmgluq8m4_ldw
  global_load_b128 v[28:31], v12, s[34:35]
.Lmmgluq8m4_ldw:
  global_load_u16  v32, v37, s[8:9]
  global_load_b32  v33, v38, s[8:9]
  global_load_u16  v34, v37, s[10:11]
  global_load_b32  v35, v38, s[10:11]
)ASM";
    for (int r = 0; r < 2; ++r) {
        const int vd = 32 + r * 2, vq = 33 + r * 2, ab = r * 4;
        char rb[1280];
        std::snprintf(rb, sizeof(rb),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_bfe_i32         v8,  v%d, 0,  8\n"
            "  v_bfe_i32         v9,  v%d, 8,  8\n"
            "  v_bfe_i32         v10, v%d, 16, 8\n"
            "  v_bfe_i32         v11, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v8,  v8\n"
            "  v_cvt_f32_i32_e32 v9,  v9\n"
            "  v_cvt_f32_i32_e32 v10, v10\n"
            "  v_cvt_f32_i32_e32 v11, v11\n"
            "  v_mul_f32_e32     v8,  v8,  v%d\n"
            "  v_mul_f32_e32     v9,  v9,  v%d\n"
            "  v_mul_f32_e32     v10, v10, v%d\n"
            "  v_mul_f32_e32     v11, v11, v%d\n"
            "  v_fmac_f32_e32 v%d, v8, v16\n  v_fmac_f32_e32 v%d, v9, v17\n"
            "  v_fmac_f32_e32 v%d, v10, v18\n v_fmac_f32_e32 v%d, v11, v19\n"
            "  s_cmp_lt_u32 s28, 2\n  s_cbranch_scc1 .Lmmgluq8m4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v8, v20\n  v_fmac_f32_e32 v%d, v9, v21\n"
            "  v_fmac_f32_e32 v%d, v10, v22\n v_fmac_f32_e32 v%d, v11, v23\n"
            "  s_cmp_lt_u32 s28, 3\n  s_cbranch_scc1 .Lmmgluq8m4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v8, v24\n  v_fmac_f32_e32 v%d, v9, v25\n"
            "  v_fmac_f32_e32 v%d, v10, v26\n v_fmac_f32_e32 v%d, v11, v27\n"
            "  s_cmp_lt_u32 s28, 4\n  s_cbranch_scc1 .Lmmgluq8m4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v8, v28\n  v_fmac_f32_e32 v%d, v9, v29\n"
            "  v_fmac_f32_e32 v%d, v10, v30\n v_fmac_f32_e32 v%d, v11, v31\n"
            ".Lmmgluq8m4_r%d_dn:\n",
            2 - 2 * r, vd, vd, vq, vq, vq, vq, vd, vd, vd, vd,
            ab+0, ab+0, ab+0, ab+0, r,
            ab+1, ab+1, ab+1, ab+1, r,
            ab+2, ab+2, ab+2, ab+2, r,
            ab+3, ab+3, ab+3, ab+3, r);
        s += rb;
    }
    s += R"ASM(.Lmmgluq8m4_next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v36, 8,    v36
  v_add_nc_u32_e32 v37, 272,  v37
  v_add_nc_u32_e32 v38, 272,  v38
  v_add_nc_u32_e32 v12, 1024, v12
  s_add_u32        s32, s32,  8
  s_branch .Lmmgluq8m4_loop

.Lmmgluq8m4_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        for (int g = 0; g < 2; ++g) {
            char sb[512];
            const int b = g * 4;
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v8,  v%d offset:%s\n"
                "  ds_swizzle_b32 v9,  v%d offset:%s\n"
                "  ds_swizzle_b32 v10, v%d offset:%s\n"
                "  ds_swizzle_b32 v11, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v8\n"
                "  v_add_f32_e32 v%d, v%d, v9\n"
                "  v_add_f32_e32 v%d, v%d, v10\n"
                "  v_add_f32_e32 v%d, v%d, v11\n",
                b+0, kSwiz[st], b+1, kSwiz[st], b+2, kSwiz[st], b+3, kSwiz[st],
                b+0, b+0, b+1, b+1, b+2, b+2, b+3, b+3);
            s += sb;
        }
    }
    s += R"ASM(  v_mov_b32_e32 v8, 0
  v_cmp_eq_u32_e32 vcc_lo, 32, v39
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lmmgluq8m4_w1sk
  ds_store_b128 v8, v[0:3] offset:0
  ds_store_b128 v8, v[4:7] offset:16
.Lmmgluq8m4_w1sk:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v39
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lmmgluq8m4_exit
  ds_load_b128 v[16:19], v8 offset:0
  ds_load_b128 v[20:23], v8 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v0, v0, v16
  v_add_f32_e32 v1, v1, v17
  v_add_f32_e32 v2, v2, v18
  v_add_f32_e32 v3, v3, v19
  v_add_f32_e32 v4, v4, v20
  v_add_f32_e32 v5, v5, v21
  v_add_f32_e32 v6, v6, v22
  v_add_f32_e32 v7, v7, v23
)ASM";
    for (int t = 0; t < 4; ++t) {
        char tb[384];
        std::snprintf(tb, sizeof(tb),
            "  s_cmp_lt_u32 s28, %d\n  s_cbranch_scc1 .Lmmgluq8m4_exit\n"
            "  v_mul_f32_e32 v9, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v9, v9\n"
            "  v_add_f32_e32 v9, 1.0, v9\n"
            "  v_rcp_f32_e32 v9, v9\n"
            "  v_mul_f32_e32 v9, v%d, v9\n"
            "  v_mul_f32_e32 v9, v9, v%d\n"
            "  global_store_b32 v8, v9, s[30:31]\n"
            "  s_add_u32  s30, s30, s21\n"
            "  s_addc_u32 s31, s31, 0\n",
            t + 1, t, t, 4 + t);
        s += tb;
    }
    s += ".Lmmgluq8m4_exit:\n  s_endpgm\n.end_kernel\n";
}

// 13e4. hc_down_inject_silu_q8_0_m4: 2-wave (WG=64) 4-row x up to 4-token Q8_0 mHC down+inject!
//       Uses ka_hc_down_inject_silu_f32_t (88 B). grid = { div_ceil(N, 4), div_ceil(M, 4), 1 }, M >= 2.
static inline void append_hc_down_inject_silu_q8_0_m4(std::string & s) {
    s += R"ASM(
.kernel hc_down_inject_silu_q8_0_m4
  .workgroup_id x y
  .vgprs 52
  .sgprs 64
  .lds 64
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  v_mov_b32_e32 v48, v0                   ; save tid (0..63)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va[8:9], x_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; sc_dst_va[12:13], silu_dst_va[14:15]
  s_load_b64  s[16:17], s[0:1], 0x20      ; alt_dst_va[16:17]
  s_load_b128 s[20:23], s[0:1], 0x28      ; K_blk(20), N(21), n_lo(22), M(23)
  s_load_b128 s[24:27], s[0:1], 0x38      ; w_nb1(24), x_nb1(25), sc_nb1(26), silu_nb1(27)
  s_load_b64  s[28:29], s[0:1], 0x48      ; alt_nb1(28), scale(29)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s38, s2, 2                 ; r0 = wg_x * 4
  s_cmp_ge_u32 s38, s21
  s_cbranch_scc1 .Lhcdiqm4_exit

  ; Token tile offset m0 = wg_y * 4 (supports arbitrary M >= 2 via gy = div_ceil(M, 4))
  s_lshl_b32   s57, s3, 2
  s_cmp_ge_u32 s57, s23
  s_cbranch_scc1 .Lhcdiqm4_exit
  s_sub_u32    s23, s23, s57              ; m_rem = M - m0
  s_cmp_eq_u32 s57, 0
  s_cbranch_scc1 .Lhcdiqm4_m0ok
  s_mul_i32    s36, s57, s25
  s_mul_hi_u32 s37, s57, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s57, s26
  s_mul_hi_u32 s37, s57, s26
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_mul_i32    s36, s57, s27
  s_mul_hi_u32 s37, s57, s27
  s_add_u32    s14, s14, s36
  s_addc_u32   s15, s15, s37
  s_or_b32     s56, s16, s17
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lhcdiqm4_m0ok
  s_mul_i32    s36, s57, s28
  s_mul_hi_u32 s37, s57, s28
  s_add_u32    s16, s16, s36
  s_addc_u32   s17, s17, s37
.Lhcdiqm4_m0ok:

  ; 4 clamped row pointers: s[8:9], s[40:41], s[42:43], s[44:45]
  s_sub_u32    s39, s21, s38              ; n_rem = N - r0
  s_sub_u32    s32, s21, 1
  s_add_u32    s33, s38, 1
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s24
  s_mul_hi_u32 s37, s33, s24
  s_add_u32    s40, s8,  s36
  s_addc_u32   s41, s9,  s37
  s_add_u32    s33, s38, 2
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s24
  s_mul_hi_u32 s37, s33, s24
  s_add_u32    s42, s8,  s36
  s_addc_u32   s43, s9,  s37
  s_add_u32    s33, s38, 3
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s24
  s_mul_hi_u32 s37, s33, s24
  s_add_u32    s44, s8,  s36
  s_addc_u32   s45, s9,  s37
  s_mul_i32    s36, s38, s24
  s_mul_hi_u32 s37, s38, s24
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37

  ; Advance sc_dst, silu_dst, alt_dst by r0 * 4
  s_lshl_b32   s32, s38, 2
  s_lshr_b32   s33, s38, 30
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_or_b32     s56, s16, s17              ; has_alt
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lhcdiqm4_noalt
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
.Lhcdiqm4_noalt:

  ; 4 clamped X pointers: s[10:11], s[46:47], s[48:49], s[50:51]
  s_sub_u32    s32, s23, 1                ; M - 1
  s_min_u32    s33, 1, s32
  s_mul_i32    s36, s33, s25
  s_mul_hi_u32 s37, s33, s25
  s_add_u32    s46, s10, s36
  s_addc_u32   s47, s11, s37
  s_min_u32    s33, 2, s32
  s_mul_i32    s36, s33, s25
  s_mul_hi_u32 s37, s33, s25
  s_add_u32    s48, s10, s36
  s_addc_u32   s49, s11, s37
  s_min_u32    s33, 3, s32
  s_mul_i32    s36, s33, s25
  s_mul_hi_u32 s37, s33, s25
  s_add_u32    s50, s10, s36
  s_addc_u32   s51, s11, s37
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(  v_lshrrev_b32_e32 v44, 3, v48
  v_and_b32_e32     v46, 7, v48
  v_mul_lo_u32      v45, v44, 34
  v_lshlrev_b32_e32 v46, 2, v46
  v_add_nc_u32_e32  v46, 2, v46
  v_add_nc_u32_e32  v46, v45, v46
  v_lshlrev_b32_e32 v47, 4, v48
  s_mov_b32         s32, 0
.Lhcdiqm4_loop:
  s_cmp_lt_u32 s32, s20
  s_cbranch_scc0 .Lhcdiqm4_red
  v_cmp_gt_u32_e32 vcc_lo, s20, v44
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdiqm4_next
  global_load_b128 v[16:19], v47, s[10:11]
  s_cmp_lt_u32 s23, 2
  s_cbranch_scc1 .Lhcdiqm4_ldw
  global_load_b128 v[20:23], v47, s[46:47]
  s_cmp_lt_u32 s23, 3
  s_cbranch_scc1 .Lhcdiqm4_ldw
  global_load_b128 v[24:27], v47, s[48:49]
  s_cmp_lt_u32 s23, 4
  s_cbranch_scc1 .Lhcdiqm4_ldw
  global_load_b128 v[28:31], v47, s[50:51]
.Lhcdiqm4_ldw:
  global_load_u16  v32, v45, s[8:9]
  global_load_b32  v33, v46, s[8:9]
  global_load_u16  v34, v45, s[40:41]
  global_load_b32  v35, v46, s[40:41]
  global_load_u16  v36, v45, s[42:43]
  global_load_b32  v37, v46, s[42:43]
  global_load_u16  v38, v45, s[44:45]
  global_load_b32  v39, v46, s[44:45]
)ASM";
    for (int r = 0; r < 4; ++r) {
        const int vd = 32 + r * 2, vq = 33 + r * 2, ab = r * 4;
        char rb[1536];
        std::snprintf(rb, sizeof(rb),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_bfe_i32         v40, v%d, 0,  8\n"
            "  v_bfe_i32         v41, v%d, 8,  8\n"
            "  v_bfe_i32         v42, v%d, 16, 8\n"
            "  v_bfe_i32         v43, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v40, v40\n"
            "  v_cvt_f32_i32_e32 v41, v41\n"
            "  v_cvt_f32_i32_e32 v42, v42\n"
            "  v_cvt_f32_i32_e32 v43, v43\n"
            "  v_mul_f32_e32     v40, v40, v%d\n"
            "  v_mul_f32_e32     v41, v41, v%d\n"
            "  v_mul_f32_e32     v42, v42, v%d\n"
            "  v_mul_f32_e32     v43, v43, v%d\n"
            "  v_fmac_f32_e32 v%d, v40, v16\n  v_fmac_f32_e32 v%d, v41, v17\n"
            "  v_fmac_f32_e32 v%d, v42, v18\n  v_fmac_f32_e32 v%d, v43, v19\n"
            "  s_cmp_lt_u32 s23, 2\n  s_cbranch_scc1 .Lhcdiqm4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v40, v20\n  v_fmac_f32_e32 v%d, v41, v21\n"
            "  v_fmac_f32_e32 v%d, v42, v22\n  v_fmac_f32_e32 v%d, v43, v23\n"
            "  s_cmp_lt_u32 s23, 3\n  s_cbranch_scc1 .Lhcdiqm4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v40, v24\n  v_fmac_f32_e32 v%d, v41, v25\n"
            "  v_fmac_f32_e32 v%d, v42, v26\n  v_fmac_f32_e32 v%d, v43, v27\n"
            "  s_cmp_lt_u32 s23, 4\n  s_cbranch_scc1 .Lhcdiqm4_r%d_dn\n"
            "  v_fmac_f32_e32 v%d, v40, v28\n  v_fmac_f32_e32 v%d, v41, v29\n"
            "  v_fmac_f32_e32 v%d, v42, v30\n  v_fmac_f32_e32 v%d, v43, v31\n"
            ".Lhcdiqm4_r%d_dn:\n",
            6 - 2 * r, vd, vd, vq, vq, vq, vq, vd, vd, vd, vd,
            ab+0, ab+0, ab+0, ab+0, r,
            ab+1, ab+1, ab+1, ab+1, r,
            ab+2, ab+2, ab+2, ab+2, r,
            ab+3, ab+3, ab+3, ab+3, r);
        s += rb;
    }
    s += R"ASM(.Lhcdiqm4_next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v44, 8,    v44
  v_add_nc_u32_e32 v45, 272,  v45
  v_add_nc_u32_e32 v46, 272,  v46
  v_add_nc_u32_e32 v47, 1024, v47
  s_add_u32        s32, s32,  8
  s_branch .Lhcdiqm4_loop

.Lhcdiqm4_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        for (int g = 0; g < 4; ++g) {
            char sb[512];
            const int b = g * 4;
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v40, v%d offset:%s\n"
                "  ds_swizzle_b32 v41, v%d offset:%s\n"
                "  ds_swizzle_b32 v42, v%d offset:%s\n"
                "  ds_swizzle_b32 v43, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v40\n"
                "  v_add_f32_e32 v%d, v%d, v41\n"
                "  v_add_f32_e32 v%d, v%d, v42\n"
                "  v_add_f32_e32 v%d, v%d, v43\n",
                b+0, kSwiz[st], b+1, kSwiz[st], b+2, kSwiz[st], b+3, kSwiz[st],
                b+0, b+0, b+1, b+1, b+2, b+2, b+3, b+3);
            s += sb;
        }
    }
    s += R"ASM(  v_mov_b32_e32 v40, 0
  v_cmp_eq_u32_e32 vcc_lo, 32, v48
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdiqm4_w1sk
  ds_store_b128 v40, v[0:3]   offset:0
  ds_store_b128 v40, v[4:7]   offset:16
  ds_store_b128 v40, v[8:11]  offset:32
  ds_store_b128 v40, v[12:15] offset:48
.Lhcdiqm4_w1sk:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v48
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdiqm4_exit
  ds_load_b128 v[16:19], v40 offset:0
  ds_load_b128 v[20:23], v40 offset:16
  ds_load_b128 v[24:27], v40 offset:32
  ds_load_b128 v[28:31], v40 offset:48
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int i = 0; i < 16; ++i) {
        char ab[64];
        std::snprintf(ab, sizeof(ab), "  v_add_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, s29, v%d\n", i, i, 16 + i, i, i);
        s += ab;
    }
    for (int t = 0; t < 4; ++t) {
        char tb[1280];
        std::snprintf(tb, sizeof(tb),
            "  s_cmp_lt_u32 s23, %d\n  s_cbranch_scc1 .Lhcdiqm4_exit\n", t + 1);
        s += tb;
        for (int r = 0; r < 4; ++r) {
            std::snprintf(tb, sizeof(tb),
                "  s_add_u32 s34, s38, %d\n"
                "  s_cmp_ge_u32 s34, s21\n  s_cbranch_scc1 .Lhcdiqm4_t%d_r%d_dn\n"
                "  global_store_b32 v40, v%d, s[12:13] offset:%d\n"
                "  s_cmp_ge_u32 s34, s22\n  s_cbranch_scc1 .Lhcdiqm4_t%d_r%d_dn\n"
                "  v_mul_f32_e32 v41, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v41, v41\n"
                "  v_add_f32_e32 v41, 1.0, v41\n"
                "  v_rcp_f32_e32 v41, v41\n"
                "  v_mul_f32_e32 v41, v%d, v41\n"
                "  global_store_b32 v40, v41, s[14:15] offset:%d\n"
                "  s_cmp_eq_u32 s56, 0\n  s_cbranch_scc1 .Lhcdiqm4_t%d_r%d_dn\n"
                "  global_store_b32 v40, v41, s[16:17] offset:%d\n"
                ".Lhcdiqm4_t%d_r%d_dn:\n",
                r, t, r, r * 4 + t, r * 4, t, r, r * 4 + t, r * 4 + t, r * 4, t, r, r * 4, t, r);
            s += tb;
        }
        s += "  s_add_u32 s12, s12, s26\n  s_addc_u32 s13, s13, 0\n"
             "  s_add_u32 s14, s14, s27\n  s_addc_u32 s15, s15, 0\n"
             "  s_add_u32 s16, s16, s28\n  s_addc_u32 s17, s17, 0\n";
    }
    s += ".Lhcdiqm4_exit:\n  s_endpgm\n.end_kernel\n";
}

// 13e. mul_mat_w32_q8_0_m4_f32: 2-wave (WG=64) Q8_0 x F32 weight-reuse matmul (1 row x 4 tokens)
//      ZERO quantize_q8_16 overhead! Issues W (u16+b32) + X[0..m_rem-1] (b128) ALL IN PARALLEL,
//      256 elems/iter (8 Q8_0 blocks/iter), dynamic m_rem skip (0 wasted X3 loads at M=3)!
static inline void append_mul_mat_w32_q8_0_m4_f32(std::string & s) {
    const std::string pfx = ".Lmul_mat_w32_q8_0_m4_f32_";
    s += "\n.kernel mul_mat_w32_q8_0_m4_f32\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (F32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K (n_blks), N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12                   ; dst_lo
  s_mov_b32    s31, s13                   ; dst_hi
  s_mov_b32    s24, s16                   ; nb01
  s_mov_b32    s25, s17                   ; nb11
  s_mov_b32    s26, s18                   ; nb1
  s_mov_b32    s27, s19                   ; M
  s_mov_b32    s16, s14                   ; K (n_blks)
  s_mov_b32    s17, s15                   ; N

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(i2_ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 )ASM" + pfx + R"ASM(i2_ok
  s_sub_u32    s32, s32, 1
)ASM" + pfx + R"ASM(i2_ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
)ASM" + pfx + R"ASM(no2:

  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_sub_u32    s28, s27, 1                ; M - 1
  s_add_u32    s32, s29, 1
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s12, s10, s36
  s_addc_u32   s13, s11, s37
  s_add_u32    s32, s29, 2
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s14, s10, s36
  s_addc_u32   s15, s11, s37
  s_add_u32    s32, s29, 3
  s_min_u32    s32, s32, s28
  s_mul_i32    s36, s32, s25
  s_mul_hi_u32 s37, s32, s25
  s_add_u32    s34, s10, s36
  s_addc_u32   s35, s11, s37
  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  s_sub_u32    s28, s27, s29              ; m_rem = M - m0
  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v2, 0
  v_mov_b32_e32     v3, 0
  v_mov_b32_e32     v4, 0
  v_lshrrev_b32_e32 v5,  3, v0            ; blk32 = tid >> 3 (0..7)
  v_and_b32_e32     v7,  7, v0            ; sub = tid & 7 (0..7)
  v_mul_lo_u32      v6,  v5, 34           ; d_off = blk32 * 34
  v_lshlrev_b32_e32 v7,  2, v7
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; qs_off = blk32 * 34 + 2 + sub * 4
  v_lshlrev_b32_e32 v28, 4, v0            ; x_off = tid * 16 (0..1008)
  s_mov_b32         s32, 0                ; blk_base = 0
)ASM" + pfx + R"ASM(loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(red
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(next
  global_load_u16  v29,      v6,  s[8:9]
  global_load_b32  v30,      v7,  s[8:9]
  global_load_b128 v[12:15], v28, s[10:11]
  global_load_b128 v[16:19], v28, s[12:13]
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(ld2
  global_load_b128 v[20:23], v28, s[14:15]
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(ld3
  global_load_b128 v[24:27], v28, s[34:35]
  s_waitcnt vmcnt(3)
  s_branch )ASM" + pfx + R"ASM(deq
)ASM" + pfx + R"ASM(ld3:
  s_waitcnt vmcnt(2)
  s_branch )ASM" + pfx + R"ASM(deq
)ASM" + pfx + R"ASM(ld2:
  s_waitcnt vmcnt(1)
)ASM" + pfx + R"ASM(deq:
  v_cvt_f32_f16_e32 v29, v29
  v_bfe_i32         v8,  v30, 0,  8
  v_bfe_i32         v9,  v30, 8,  8
  v_bfe_i32         v10, v30, 16, 8
  v_bfe_i32         v11, v30, 24, 8
  v_cvt_f32_i32_e32 v8,  v8
  v_cvt_f32_i32_e32 v9,  v9
  v_cvt_f32_i32_e32 v10, v10
  v_cvt_f32_i32_e32 v11, v11
  v_mul_f32_e32     v8,  v8,  v29
  v_mul_f32_e32     v9,  v9,  v29
  v_mul_f32_e32     v10, v10, v29
  v_mul_f32_e32     v11, v11, v29
  v_fmac_f32_e32 v1, v8,  v12
  v_fmac_f32_e32 v1, v9,  v13
  v_fmac_f32_e32 v1, v10, v14
  v_fmac_f32_e32 v1, v11, v15
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(c2
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(c3
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v2, v10, v18
  v_fmac_f32_e32 v2, v11, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v8,  v20
  v_fmac_f32_e32 v3, v9,  v21
  v_fmac_f32_e32 v3, v10, v22
  v_fmac_f32_e32 v3, v11, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v8,  v24
  v_fmac_f32_e32 v4, v9,  v25
  v_fmac_f32_e32 v4, v10, v26
  v_fmac_f32_e32 v4, v11, v27
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(c3:
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v2, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v2, v10, v18
  v_fmac_f32_e32 v2, v11, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v3, v8,  v20
  v_fmac_f32_e32 v3, v9,  v21
  v_fmac_f32_e32 v3, v10, v22
  v_fmac_f32_e32 v3, v11, v23
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(c2:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v2, v8,  v16
  v_fmac_f32_e32 v2, v9,  v17
  v_fmac_f32_e32 v2, v10, v18
  v_fmac_f32_e32 v2, v11, v19
)ASM" + pfx + R"ASM(next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v5,  8,    v5
  v_add_nc_u32_e32 v6,  272,  v6
  v_add_nc_u32_e32 v7,  272,  v7
  v_add_nc_u32_e32 v28, 1024, v28
  s_add_u32        s32, s32,  8
  s_branch )ASM" + pfx + R"ASM(loop

)ASM" + pfx + R"ASM(red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v8,  v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v9,  v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v10, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v11, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v8\n";
        s += "  v_add_f32_e32 v2, v2, v9\n";
        s += "  v_add_f32_e32 v3, v3, v10\n";
        s += "  v_add_f32_e32 v4, v4, v11\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(wskip
  v_mov_b32_e32 v12, 0
  ds_store_b128 v12, v[1:4]
)ASM" + pfx + R"ASM(wskip:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v12, 0
  ds_load_b128  v[5:8], v12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8

  global_store_b32 v12, v1, s[30:31]
  s_cmp_lt_u32 s28, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v2, s[30:31]
  s_cmp_lt_u32 s28, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v3, s[30:31]
  s_cmp_lt_u32 s28, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  global_store_b32 v12, v4, s[30:31]
)ASM" + pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}

// 15. Pipelined 4-row-in-flight 2-lane global_load_b64 DP4A Q4_1 / Q5_0 / Q5_1 matvec & MoE mat_id kernels (qk=32)!
//     mode: 0 = Q4_1 (20 B: d, m, qs[16]), 1 = Q5_0 (22 B: d, qh[4], qs[16]), 2 = Q5_1 (24 B: d, m, qh[4], qs[16])
//     32 lanes = 16 blocks/wave (512 elems/iter, or 64 blocks = 2048 elems/iter with 4-wave Split-K)!
static inline void append_mul_mat_w32_q45_01_dp4a(std::string & s, const char * name,
                                                  int mode, bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 48, 48, false, false, 0, false, splitk4);

    const int blk_sz  = (mode == 0) ? 20 : ((mode == 1) ? 22 : 24);
    const int qs_base = (mode == 0) ? 4  : ((mode == 1) ? 6  : 8);
    const int qh_off  = (mode == 1) ? 2  : 4;
    const bool has_m  = (mode != 1);
    const bool is_q5  = (mode != 0);

    char init_buf[1024];
    std::snprintf(init_buf, sizeof(init_buf),
        "  v_lshrrev_b32_e32 v5, 1, v0             ; blk = lane >> 1 (0..15)\n"
        "%s"
        "  v_and_b32_e32     v6, 1, v0             ; sub = lane & 1 (0..1)\n"
        "  v_mul_lo_u32      v7, v5, %d            ; w_d_off = blk * blk_sz\n"
        "  v_lshlrev_b32_e32 v8, 3, v6             ; sub * 8 (0 or 8)\n"
        "  v_add_nc_u32_e32  v9, %d, v8            ; qs_base + sub * 8\n"
        "  v_add_nc_u32_e32  v9, v7, v9            ; w_qs_off\n"
        "  v_mul_lo_u32      v10, v5, 48           ; x_blk_off = blk * 48 (2 x Q8_16)\n"
        "  v_add_nc_u32_e32  v11, v10, v8          ; x_q0_off\n",
        splitk4 ? "  s_lshl_b32        s26, s29, 4\n  v_add_nc_u32_e32  v5, s26, v5\n"
                : "  s_mov_b32         s26, 0\n",
        blk_sz, qs_base);
    s += init_buf;

    s += pfx + "loop:\n"
         "  s_cmp_lt_u32 s26, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v5\n"
         "  s_and_saveexec_b32 s27, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "next\n"
         "  ; Issue x b64 loads + ALL 4 rows' b64 weight loads simultaneously!\n"
         "  global_load_b64 v[12:13], v11, s[34:35]\n"
         "  global_load_b64 v[14:15], v10, s[34:35] offset:16\n"
         "  global_load_b64 v[16:17], v11, s[34:35] offset:24\n"
         "  global_load_b64 v[18:19], v10, s[34:35] offset:40\n";

    static const char * kRowPtr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    static const char * kAcc[4]    = { "v1", "v2", "v3", "v4" };
    const int loads_per_row = is_q5 ? 3 : 2;
    for (int r = 0; r < 4; ++r) {
        char tmp[256];
        if (has_m) {
            std::snprintf(tmp, sizeof(tmp), "  global_load_b32 v%d, v7, %s\n", 20 + r, kRowPtr[r]);
        } else {
            std::snprintf(tmp, sizeof(tmp), "  global_load_u16 v%d, v7, %s\n", 20 + r, kRowPtr[r]);
        }
        s += tmp;
        if (is_q5) {
            std::snprintf(tmp, sizeof(tmp), "  global_load_b32 v%d, v7, %s offset:%d\n", 32 + r, kRowPtr[r], qh_off);
            s += tmp;
        }
        std::snprintf(tmp, sizeof(tmp), "  global_load_b64 v[%d:%d], v9, %s\n", 24 + 2 * r, 25 + 2 * r, kRowPtr[r]);
        s += tmp;
    }

    for (int r = 0; r < 4; ++r) {
        char rb[2048];
        const int wait_n = (3 - r) * loads_per_row;
        const int q0 = 24 + 2 * r;
        const int q1 = 25 + 2 * r;
        std::snprintf(rb, sizeof(rb), "  s_waitcnt vmcnt(%d)\n", wait_n);
        s += rb;
        if (r == 0) {
            s += "  v_add_f32_e32 v47, v15, v19             ; x0_s + x1_s (each is sum/4)\n"
                 "  v_add_f32_e32 v47, v47, v47             ; 2*(x0_s + x1_s) for 2 lanes/blk\n";
        }
        if (has_m) {
            std::snprintf(rb, sizeof(rb),
                "  v_and_b32_e32     v36, 0xffff, v%d\n"
                "  v_lshrrev_b32_e32 v37, 16, v%d\n"
                "  v_cvt_f32_f16_e32 v36, v36\n"
                "  v_cvt_f32_f16_e32 v37, v37\n",
                20 + r, 20 + r);
            s += rb;
        } else {
            std::snprintf(rb, sizeof(rb), "  v_cvt_f32_f16_e32 v36, v%d\n", 20 + r);
            s += rb;
        }
        std::snprintf(rb, sizeof(rb),
            "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n"
            "  v_and_b32_e32     v39, 0x0f0f0f0f, v%d\n"
            "  v_lshrrev_b32_e32 v40, 4, v%d\n"
            "  v_lshrrev_b32_e32 v41, 4, v%d\n"
            "  v_and_b32_e32     v40, 0x0f0f0f0f, v40\n"
            "  v_and_b32_e32     v41, 0x0f0f0f0f, v41\n",
            q0, q1, q0, q1);
        s += rb;
        if (is_q5) {
            std::snprintf(rb, sizeof(rb),
                "  v_lshrrev_b32_e32 v44, v8, v%d\n"
                "  v_and_b32_e32     v45, 15, v44\n"
                "  v_mul_lo_u32      v45, v45, 0x02040810\n"
                "  v_and_b32_e32     v45, 0x10101010, v45\n"
                "  v_or_b32_e32      v38, v38, v45\n"
                "  v_lshrrev_b32_e32 v45, 4, v44\n"
                "  v_and_b32_e32     v45, 15, v45\n"
                "  v_mul_lo_u32      v45, v45, 0x02040810\n"
                "  v_and_b32_e32     v45, 0x10101010, v45\n"
                "  v_or_b32_e32      v39, v39, v45\n"
                "  v_lshrrev_b32_e32 v45, 16, v44\n"
                "  v_and_b32_e32     v45, 15, v45\n"
                "  v_mul_lo_u32      v45, v45, 0x02040810\n"
                "  v_and_b32_e32     v45, 0x10101010, v45\n"
                "  v_or_b32_e32      v40, v40, v45\n"
                "  v_lshrrev_b32_e32 v45, 20, v44\n"
                "  v_and_b32_e32     v45, 15, v45\n"
                "  v_mul_lo_u32      v45, v45, 0x02040810\n"
                "  v_and_b32_e32     v45, 0x10101010, v45\n"
                "  v_or_b32_e32      v41, v41, v45\n",
                32 + r);
            s += rb;
        }
        s += "  v_dot4_i32_iu8    v42, v38, v12, 0   neg_lo:[1,1,0]\n"
             "  v_dot4_i32_iu8    v42, v39, v13, v42 neg_lo:[1,1,0]\n"
             "  v_dot4_i32_iu8    v43, v40, v16, 0   neg_lo:[1,1,0]\n"
             "  v_dot4_i32_iu8    v43, v41, v17, v43 neg_lo:[1,1,0]\n"
             "  v_cvt_f32_i32_e32 v42, v42\n"
             "  v_cvt_f32_i32_e32 v43, v43\n"
             "  v_mul_f32_e32     v42, v42, v14\n"
             "  v_fmac_f32_e32    v42, v43, v18\n";
        if (has_m) {
            std::snprintf(rb, sizeof(rb),
                "  v_fmac_f32_e32    %s, v36, v42\n"
                "  v_fmac_f32_e32    %s, v37, v47\n",
                kAcc[r], kAcc[r]);
            s += rb;
        } else {
            std::snprintf(rb, sizeof(rb),
                "  v_fmac_f32_e32    v42, 0xc1800000, v47\n"
                "  v_fmac_f32_e32    %s, v36, v42\n",
                kAcc[r]);
            s += rb;
        }
    }

    const int step_blk = splitk4 ? 64 : 16;
    const int step_x   = splitk4 ? 3072 : 768;
    char step_buf[512];
    std::snprintf(step_buf, sizeof(step_buf),
        "%snext:\n"
        "  s_mov_b32 exec_lo, s27\n"
        "  v_add_nc_u32_e32 v5,  %d, v5\n"
        "  v_add_nc_u32_e32 v7,  %d, v7\n"
        "  v_add_nc_u32_e32 v9,  %d, v9\n"
        "  v_add_nc_u32_e32 v10, %d, v10\n"
        "  v_add_nc_u32_e32 v11, %d, v11\n"
        "  s_add_u32        s26, s26, %d\n"
        "  s_branch %sloop\n\n",
        pfx.c_str(), step_blk, blk_sz * step_blk, blk_sz * step_blk, step_x, step_x, step_blk, pfx.c_str());
    s += step_buf;
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, 0);
}

// 15c. IQ4_NL (2-lane b64!) & IQ4_XS DP4A wave32 matvec / MoE mat_id / SwiGLU kernels!
static inline void append_iq4_lds_init(std::string & s, const std::string & pfx, bool wg128 = false) {
    s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s27, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "lut_ok\n"
         "  v_mov_b32_e32 v32, 0xbfad9881\n"
         "  v_mov_b32_e32 v33, 0xf6eaddcf\n"
         "  v_mov_b32_e32 v34, 0x26190d01\n"
         "  v_mov_b32_e32 v35, 0x71594535\n"
         "  v_mov_b32_e32 v36, 0\n"
         "  ds_store_b128 v36, v[32:35]\n"
         + pfx + "lut_ok:\n"
         "  s_mov_b32 exec_lo, s27\n"
         "  s_waitcnt lgkmcnt(0)\n"
         + std::string(wg128 ? "  s_barrier\n" : "");
}

// Batched 8-way LDS LUT lookup for both lo & hi nibbles of qs_v with ONE s_waitcnt lgkmcnt(0)!
// Uses v40..v47 in-place (ds_load_u8 overwrites its own address VGPR safely).
static inline void append_iq4_lut_pack_pair(std::string & s, const char * qs_v,
                                            const char * dst_lo, const char * dst_hi) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "  v_bfe_u32 v40, %s, 0,  4\n"
        "  v_bfe_u32 v41, %s, 8,  4\n"
        "  v_bfe_u32 v42, %s, 16, 4\n"
        "  v_bfe_u32 v43, %s, 24, 4\n"
        "  v_bfe_u32 v44, %s, 4,  4\n"
        "  v_bfe_u32 v45, %s, 12, 4\n"
        "  v_bfe_u32 v46, %s, 20, 4\n"
        "  v_bfe_u32 v47, %s, 28, 4\n"
        "  ds_load_u8 v40, v40\n"
        "  ds_load_u8 v41, v41\n"
        "  ds_load_u8 v42, v42\n"
        "  ds_load_u8 v43, v43\n"
        "  ds_load_u8 v44, v44\n"
        "  ds_load_u8 v45, v45\n"
        "  ds_load_u8 v46, v46\n"
        "  ds_load_u8 v47, v47\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_lshl_or_b32 %s, v41, 8,  v40\n"
        "  v_lshl_or_b32 %s, v42, 16, %s\n"
        "  v_lshl_or_b32 %s, v43, 24, %s\n"
        "  v_lshl_or_b32 %s, v45, 8,  v44\n"
        "  v_lshl_or_b32 %s, v46, 16, %s\n"
        "  v_lshl_or_b32 %s, v47, 24, %s\n",
        qs_v, qs_v, qs_v, qs_v, qs_v, qs_v, qs_v, qs_v,
        dst_lo, dst_lo, dst_lo, dst_lo, dst_lo,
        dst_hi, dst_hi, dst_hi, dst_hi, dst_hi);
    s += buf;
}

static inline void append_mul_mat_w32_iq4_nl_dp4a(std::string & s, const char * name,
                                                  bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 48, 48, false, false, 16, false, splitk4);
    append_iq4_lds_init(s, pfx, wg128);
    s += "  v_lshrrev_b32_e32 v5, 1, v0             ; blk = lane >> 1 (0..15)\n"
         + std::string(splitk4 ? "  s_lshl_b32        s26, s29, 4\n  v_add_nc_u32_e32  v5, s26, v5\n"
                               : "  s_mov_b32         s26, 0\n") +
         "  v_and_b32_e32     v6, 1, v0             ; sub = lane & 1 (0..1)\n"
         "  v_mul_lo_u32      v7, v5, 18            ; w_d_off = blk * 18\n"
         "  v_lshlrev_b32_e32 v8, 3, v6             ; sub * 8\n"
         "  v_add_nc_u32_e32  v9, 2, v8\n"
         "  v_add_nc_u32_e32  v9, v7, v9            ; w_qs_off\n"
         "  v_mul_lo_u32      v10, v5, 48           ; x_blk_off\n"
         "  v_add_nc_u32_e32  v11, v10, v8          ; x_q0_off\n"
         + pfx + "loop:\n"
         "  s_cmp_lt_u32 s26, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v5\n"
         "  s_and_saveexec_b32 s27, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "next\n"
         "  global_load_b64 v[12:13], v11, s[34:35]\n"
         "  global_load_b32 v14,      v10, s[34:35] offset:16\n"
         "  global_load_b64 v[16:17], v11, s[34:35] offset:24\n"
         "  global_load_b32 v18,      v10, s[34:35] offset:40\n";
    static const char * kRowPtr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    static const char * kAcc[4]    = { "v1", "v2", "v3", "v4" };
    for (int r = 0; r < 4; ++r) {
        char tmp[192];
        std::snprintf(tmp, sizeof(tmp),
            "  global_load_u16 v%d,      v7, %s\n"
            "  global_load_b64 v[%d:%d], v9, %s\n",
            20 + r, kRowPtr[r], 24 + 2 * r, 25 + 2 * r, kRowPtr[r]);
        s += tmp;
    }
    for (int r = 0; r < 4; ++r) {
        char tmp[512];
        std::snprintf(tmp, sizeof(tmp), "  s_waitcnt vmcnt(%d)\n  v_cvt_f32_f16_e32 v32, v%d\n", (3 - r) * 2, 20 + r);
        s += tmp;
        char qv0[16], qv1[16];
        std::snprintf(qv0, sizeof(qv0), "v%d", 24 + 2 * r);
        std::snprintf(qv1, sizeof(qv1), "v%d", 25 + 2 * r);
        append_iq4_lut_pack_pair(s, qv0, "v34", "v35");
        s += "  v_dot4_i32_iu8    v36, v34, v12, 0   neg_lo:[1,1,0]\n"
             "  v_dot4_i32_iu8    v37, v35, v16, 0   neg_lo:[1,1,0]\n";
        append_iq4_lut_pack_pair(s, qv1, "v34", "v35");
        std::snprintf(tmp, sizeof(tmp),
            "  v_dot4_i32_iu8    v36, v34, v13, v36 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v37, v35, v17, v37 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_cvt_f32_i32_e32 v37, v37\n"
            "  v_mul_f32_e32     v36, v36, v14\n"
            "  v_fmac_f32_e32    v36, v37, v18\n"
            "  v_fmac_f32_e32    %s,  v32, v36\n",
            kAcc[r]);
        s += tmp;
    }
    {
        char nladv[384];
        const int sb = splitk4 ? 64 : 16;
        const int sx = splitk4 ? 3072 : 768;
        std::snprintf(nladv, sizeof(nladv),
            "%snext:\n"
            "  s_mov_b32 exec_lo, s27\n"
            "  v_add_nc_u32_e32 v5,  %d, v5\n"
            "  v_add_nc_u32_e32 v7,  %d, v7\n"
            "  v_add_nc_u32_e32 v9,  %d, v9\n"
            "  v_add_nc_u32_e32 v10, %d, v10\n"
            "  v_add_nc_u32_e32 v11, %d, v11\n"
            "  s_add_u32        s26, s26, %d\n"
            "  s_branch %sloop\n\n",
            pfx.c_str(), sb, 18 * sb, 18 * sb, sx, sx, sb, pfx.c_str());
        s += nladv;
    }
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, 16);
}

static inline void append_mul_mat_w32_iq4_xs_dp4a(std::string & s, const char * name,
                                                  bool is_id, bool wg128, bool is_glu = false) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = (!is_id && wg128);
    s += "\n.kernel "; s += name; s += "\n";
    // 16-lane global_load_b64 IQ4_XS: 2 superblocks/wave = 8 superblocks (1088 B/row/iter with splitk4!)
    append_dp4a_prologue(s, pfx, is_id, wg128, 52, 48, is_glu, false, 16, false, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 272, 768);
    }
    append_iq4_lds_init(s, pfx, splitk4);
    s += "  v_lshrrev_b32_e32 v5,  4,  v0           ; hw = lane >> 4 (0 or 1)\n"
         "  v_and_b32_e32     v6,  15, v0           ; l16 = lane & 15 (0..15)\n"
         "  v_lshrrev_b32_e32 v8,  1,  v6           ; ib = l16 >> 1 (0..7)\n"
         "  v_and_b32_e32     v36, 1,  v6           ; sub = l16 & 1 (0 or 1)\n"
         "  v_mul_lo_u32      v7,  v5, 136          ; w_hdr_off = hw * 136\n"
         "  v_lshlrev_b32_e32 v9,  3,  v6           ; l16 * 8\n"
         "  v_add_nc_u32_e32  v9,  8,  v9\n"
         "  v_add_nc_u32_e32  v9,  v7, v9           ; w_qs_off = hw*136 + 8 + l16*8 (b64!)\n"
         "  v_mul_lo_u32      v10, v8, 48           ; ib * 48\n"
         "  v_mul_lo_u32      v37, v5, 384          ; hw * 384\n"
         "  v_add_nc_u32_e32  v10, v37, v10         ; x_blk_off\n"
         "  v_lshlrev_b32_e32 v36, 3,  v36          ; sub * 8\n"
         "  v_add_nc_u32_e32  v11, v10, v36         ; x_q0_off (b64!)\n"
         "  v_lshlrev_b32_e32 v18, 2,  v8           ; 4 * ib\n"
         "  v_lshlrev_b32_e32 v19, 1,  v8           ; 2 * ib\n"
         "  v_add_nc_u32_e32  v19, 16, v19          ; 16 + 2 * ib\n"
         + std::string(splitk4 ? "  s_lshl_b32        s26, s29, 1\n  v_add_nc_u32_e32  v5, s26, v5\n"
                               : "  s_mov_b32         s26, 0\n")
         + pfx + "loop:\n"
         "  s_cmp_lt_u32 s26, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v5\n"
         "  s_and_saveexec_b32 s27, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "next\n"
         "  global_load_b64 v[12:13], v11, s[34:35]\n"
         "  global_load_b32 v14,      v10, s[34:35] offset:16\n"
         "  global_load_b64 v[16:17], v11, s[34:35] offset:24\n"
         "  global_load_b32 v15,      v10, s[34:35] offset:40\n";
    static const char * kRowPtr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    static const char * kAcc[4]    = { "v1", "v2", "v3", "v4" };
    for (int r = 0; r < 4; ++r) {
        char tmp[192];
        std::snprintf(tmp, sizeof(tmp),
            "  global_load_b64 v[%d:%d], v7, %s\n"
            "  global_load_b64 v[%d:%d], v9, %s\n",
            20 + 2 * r, 21 + 2 * r, kRowPtr[r], 28 + 2 * r, 29 + 2 * r, kRowPtr[r]);
        s += tmp;
    }
    for (int r = 0; r < 4; ++r) {
        char tmp[768];
        int hlo = 20 + 2 * r, hhi = 21 + 2 * r, vq0 = 28 + 2 * r, vq1 = 29 + 2 * r;
        std::snprintf(tmp, sizeof(tmp),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_and_b32_e32     v36, 0xffff, v%d\n"
            "  v_cvt_f32_f16_e32 v36, v36\n"
            "  v_lshrrev_b32_e32 v37, v18, v%d\n"
            "  v_and_b32_e32     v37, 15, v37\n"
            "  v_lshrrev_b32_e32 v38, v19, v%d\n"
            "  v_and_b32_e32     v38, 3, v38\n"
            "  v_lshl_or_b32     v37, v38, 4, v37\n"
            "  v_subrev_nc_u32_e32 v37, 32, v37\n"
            "  v_cvt_f32_i32_e32 v37, v37\n"
            "  v_mul_f32_e32     v36, v36, v37\n",
            (3 - r) * 2, hlo, hhi, hlo);
        s += tmp;
        char qv0[16], qv1[16];
        std::snprintf(qv0, sizeof(qv0), "v%d", vq0);
        std::snprintf(qv1, sizeof(qv1), "v%d", vq1);
        append_iq4_lut_pack_pair(s, qv0, "v48", "v49");
        s += "  v_dot4_i32_iu8    v38, v48, v12, 0   neg_lo:[1,1,0]\n"
             "  v_dot4_i32_iu8    v39, v49, v16, 0   neg_lo:[1,1,0]\n";
        append_iq4_lut_pack_pair(s, qv1, "v48", "v49");
        std::snprintf(tmp, sizeof(tmp),
            "  v_dot4_i32_iu8    v38, v48, v13, v38 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v39, v49, v17, v39 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v38, v38\n"
            "  v_cvt_f32_i32_e32 v39, v39\n"
            "  v_mul_f32_e32     v38, v38, v14\n"
            "  v_fmac_f32_e32    v38, v39, v15\n"
            "  v_fmac_f32_e32    %s,  v36, v38\n",
            kAcc[r]);
        s += tmp;
    }
    {
        char xsadv[384];
        const int km = splitk4 ? 8 : 2;
        std::snprintf(xsadv, sizeof(xsadv),
            "%snext:\n"
            "  s_mov_b32 exec_lo, s27\n"
            "  v_add_nc_u32_e32 v5,  %d, v5\n"
            "  v_add_nc_u32_e32 v7,  %d, v7\n"
            "  v_add_nc_u32_e32 v9,  %d, v9\n"
            "  v_add_nc_u32_e32 v10, %d, v10\n"
            "  v_add_nc_u32_e32 v11, %d, v11\n"
            "  s_add_u32        s26, s26, %d\n"
            "  s_branch %sloop\n\n",
            pfx.c_str(), km, 136 * km, 136 * km, 384 * km, 384 * km, km, pfx.c_str());
        s += xsadv;
    }
    append_dp4a_epilogue(s, pfx, is_id, is_glu, false, splitk4, 16);
}

// 15b. get_rows_{q4_1,q5_0,q5_1}: WG=64, 1 thread per element, Grid={ceil(ne0/64), ne1, ne2}
static inline void append_get_rows_q45_01(std::string & s, const char * name, int mode) {
    const std::string pfx = std::string(".L") + name + "_";
    const int blk_sz  = (mode == 0) ? 20 : ((mode == 1) ? 22 : 24);
    const int qs_base = (mode == 0) ? 4  : ((mode == 1) ? 6  : 8);
    const int qh_off  = (mode == 1) ? 2  : 4;
    const bool has_m  = (mode != 1);
    const bool is_q5  = (mode != 0);

    char hdr[4096];
    std::snprintf(hdr, sizeof(hdr),
        "\n.kernel %s\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 16\n"
        "  .sgprs 32\n"
        "  .lds 0\n"
        "  .kernarg_size 56\n"
        "  .max_workgroup_size 64\n"
        "  .arg by_value 0 56\n\n"
        "  s_mov_b32   s20, s4\n"
        "  s_load_b128 s[4:7],   s[0:1], 0x0\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x10\n"
        "  s_load_b128 s[12:15], s[0:1], 0x20\n"
        "  s_load_b64  s[16:17], s[0:1], 0x30\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_lshl_add_u32 v1, s2, 6, v0\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s10, v1\n"
        "  s_and_saveexec_b32 s24, vcc_lo\n"
        "  s_cbranch_execz %sexit\n"
        "  s_mul_i32    s22, s20, s15\n"
        "  s_mul_hi_u32 s23, s20, s15\n"
        "  s_add_u32    s4,  s4, s22\n"
        "  s_addc_u32   s5,  s5, s23\n"
        "  s_mul_i32    s22, s20, s16\n"
        "  s_mul_hi_u32 s23, s20, s16\n"
        "  s_add_u32    s6,  s6, s22\n"
        "  s_addc_u32   s7,  s7, s23\n"
        "  s_mul_i32    s22, s20, s17\n"
        "  s_mul_hi_u32 s23, s20, s17\n"
        "  s_add_u32    s8,  s8, s22\n"
        "  s_addc_u32   s9,  s9, s23\n"
        "  s_mul_i32    s22, s3, s12\n"
        "  v_mov_b32_e32 v2, s22\n"
        "  global_load_b32 v2, v2, s[6:7]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_readfirstlane_b32 s21, v2\n"
        "  s_mul_i32    s22, s21, s11\n"
        "  s_mul_hi_u32 s23, s21, s11\n"
        "  s_add_u32    s4,  s4, s22\n"
        "  s_addc_u32   s5,  s5, s23\n"
        "  s_mul_i32    s22, s3, s13\n"
        "  s_mul_hi_u32 s23, s3, s13\n"
        "  s_add_u32    s8,  s8, s22\n"
        "  s_addc_u32   s9,  s9, s23\n"
        "  v_lshrrev_b32_e32 v2, 5, v1\n"
        "  v_and_b32_e32     v3, 31, v1\n"
        "  v_and_b32_e32     v4, 15, v3\n"
        "  v_lshrrev_b32_e32 v5, 4, v3\n"
        "  v_mul_lo_u32      v6, v2, %d\n"
        "  v_add_nc_u32_e32  v7, %d, v4\n"
        "  v_add_nc_u32_e32  v7, v6, v7\n"
        "  global_load_u16   v8, v6, s[4:5]\n"
        "  global_load_u8    v9, v7, s[4:5]\n",
        name, pfx.c_str(), blk_sz, qs_base);
    s += hdr;
    if (has_m) s += "  global_load_u16 v10, v6, s[4:5] offset:2\n";
    if (is_q5) {
        char qb[128];
        std::snprintf(qb, sizeof(qb),
            "  global_load_u16 v11, v6, s[4:5] offset:%d\n"
            "  global_load_u16 v12, v6, s[4:5] offset:%d\n",
            qh_off, qh_off + 2);
        s += qb;
    }
    s += "  s_waitcnt vmcnt(0)\n"
         "  v_cvt_f32_f16_e32 v8, v8\n"
         "  v_lshlrev_b32_e32 v13, 2, v5\n"
         "  v_lshrrev_b32_e32 v9, v13, v9\n"
         "  v_and_b32_e32     v9, 15, v9\n";
    if (is_q5) {
        s += "  v_cmp_ne_u32_e32 vcc_lo, 0, v5\n"
             "  v_cndmask_b32_e32 v11, v11, v12, vcc_lo\n"
             "  v_lshrrev_b32_e32 v11, v4, v11\n"
             "  v_and_b32_e32     v11, 1, v11\n"
             "  v_lshl_or_b32     v9,  v11, 4, v9\n";
    }
    if (has_m) {
        s += "  v_cvt_f32_f16_e32 v10, v10\n"
             "  v_cvt_f32_u32_e32 v9,  v9\n"
             "  v_fmac_f32_e32    v10, v9, v8\n"
             "  v_lshlrev_b32_e32 v14, 2, v1\n"
             "  global_store_b32  v14, v10, s[8:9]\n";
    } else {
        s += "  v_subrev_nc_u32_e32 v9, 16, v9\n"
             "  v_cvt_f32_i32_e32 v9,  v9\n"
             "  v_mul_f32_e32     v9,  v9, v8\n"
             "  v_lshlrev_b32_e32 v14, 2, v1\n"
             "  global_store_b32  v14, v9, s[8:9]\n";
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// 16. ssm_scan_f32: Register-resident zero-LDS wave32 Mamba-2 SSM_SCAN (d_state <= 128, A->ne[0]==1, K >= 1)!
//     Grid = { nr (dim), nh (n_head), ns (n_seqs) }, WG = { 32, 1, 1 }, LDS = 0.
//     State s0[0..nc-1] stays in VGPRs v[1:4] across ALL nt tokens!
static inline void append_ssm_scan_f32(std::string & s) {
    s += R"ASM(
.kernel ssm_scan_f32
  .workgroup_id x y z
  .vgprs 32
  .sgprs 72
  .lds 0
  .kernarg_size 160
  .max_workgroup_size 32
  .arg by_value 0 160

  s_mov_b32   s56, s2                     ; i1 = wg_x
  s_mov_b32   s57, s3                     ; h  = wg_y
  s_mov_b32   s58, s4                     ; i3 = wg_z

  s_load_b128 s[8:11],  s[0:1], 0x00      ; s0_va, x_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dt_va, A_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; B_va, C_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; ids_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; s_dst_va, nc, nr
  s_load_b128 s[28:31], s[0:1], 0x50      ; nh, heads_per_group, nt, ns
  s_load_b128 s[32:35], s[0:1], 0x60      ; K, ids_nb0, s0_nb1, s0_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; s0_nb3, x_nb1, x_nb2, x_nb3
  s_load_b128 s[40:43], s[0:1], 0x80      ; dt_nb1, dt_nb2, B_nb1, B_nb2
  s_load_b128 s[44:47], s[0:1], 0x90      ; B_nb3, C_nb1, C_nb2, C_nb3
  s_waitcnt lgkmcnt(0)

  ; g = h / heads_per_group -> s59
  s_mov_b32    s59, s57
  s_cmp_le_u32 s29, 1
  s_cbranch_scc1 .Lssms_gok
  v_cvt_f32_u32_e32 v5, s57
  v_cvt_f32_u32_e32 v6, s29
  v_rcp_f32_e32     v6, v6
  v_mul_f32_e32     v5, v5, v6
  v_cvt_u32_f32_e32 v5, v5
  v_readfirstlane_b32 s59, v5
  s_mul_i32    s60, s59, s29
  s_cmp_gt_u32 s60, s57
  s_cbranch_scc0 .Lssms_gchk
  s_sub_u32    s59, s59, 1
  s_sub_u32    s60, s60, s29
.Lssms_gchk:
  s_add_u32    s61, s60, s29
  s_cmp_le_u32 s61, s57
  s_cbranch_scc0 .Lssms_gok
  s_add_u32    s59, s59, 1
.Lssms_gok:

  ; Load seq_id = ids[i3] coherently -> s60, and A_h = A[h] -> s61
  s_mul_i32     s62, s58, s33
  v_mov_b32_e32 v5,  s62
  s_lshl_b32    s63, s57, 2
  v_mov_b32_e32 v6,  s63
  global_load_b32 v5, v5, s[20:21]
  global_load_b32 v6, v6, s[14:15]
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s60, v5             ; seq_id
  v_readfirstlane_b32 s61, v6             ; A_h (float)

  ; s0_ptr = s0_va + seq_id*s0_nb3 + h*s0_nb2 + i1*s0_nb1 -> s[8:9]
  s_mul_i32    s62, s60, s36
  s_mul_hi_u32 s63, s60, s36
  s_add_u32    s8,  s8, s62
  s_addc_u32   s9,  s9, s63
  s_mul_i32    s62, s57, s35
  s_mul_hi_u32 s63, s57, s35
  s_add_u32    s8,  s8, s62
  s_addc_u32   s9,  s9, s63
  s_mul_i32    s62, s56, s34
  s_mul_hi_u32 s63, s56, s34
  s_add_u32    s8,  s8, s62
  s_addc_u32   s9,  s9, s63

  ; s_dst_ptr = s_dst_va + i3*s0_nb3 + h*s0_nb2 + i1*s0_nb1 -> s[24:25]
  s_mul_i32    s62, s58, s36
  s_mul_hi_u32 s63, s58, s36
  s_add_u32    s24, s24, s62
  s_addc_u32   s25, s25, s63
  s_mul_i32    s62, s57, s35
  s_mul_hi_u32 s63, s57, s35
  s_add_u32    s24, s24, s62
  s_addc_u32   s25, s25, s63
  s_mul_i32    s62, s56, s34
  s_mul_hi_u32 s63, s56, s34
  s_add_u32    s24, s24, s62
  s_addc_u32   s25, s25, s63

  ; x_ptr = x_va + i3*x_nb3 + h*x_nb1 + i1*4 -> s[10:11]
  s_mul_i32    s62, s58, s39
  s_mul_hi_u32 s63, s58, s39
  s_add_u32    s10, s10, s62
  s_addc_u32   s11, s11, s63
  s_mul_i32    s62, s57, s37
  s_mul_hi_u32 s63, s57, s37
  s_add_u32    s10, s10, s62
  s_addc_u32   s11, s11, s63
  s_lshl_b32   s62, s56, 2
  s_lshr_b32   s63, s56, 30
  s_add_u32    s10, s10, s62
  s_addc_u32   s11, s11, s63

  ; dt_ptr = dt_va + i3*dt_nb2 + h*4 -> s[12:13]
  s_mul_i32    s62, s58, s41
  s_mul_hi_u32 s63, s58, s41
  s_add_u32    s12, s12, s62
  s_addc_u32   s13, s13, s63
  s_lshl_b32   s62, s57, 2
  s_lshr_b32   s63, s57, 30
  s_add_u32    s12, s12, s62
  s_addc_u32   s13, s13, s63

  ; B_ptr = B_va + i3*B_nb3 + g*B_nb1 -> s[16:17]
  s_mul_i32    s62, s58, s44
  s_mul_hi_u32 s63, s58, s44
  s_add_u32    s16, s16, s62
  s_addc_u32   s17, s17, s63
  s_mul_i32    s62, s59, s42
  s_mul_hi_u32 s63, s59, s42
  s_add_u32    s16, s16, s62
  s_addc_u32   s17, s17, s63

  ; C_ptr = C_va + i3*C_nb3 + g*C_nb1 -> s[18:19]
  s_mul_i32    s62, s58, s47
  s_mul_hi_u32 s63, s58, s47
  s_add_u32    s18, s18, s62
  s_addc_u32   s19, s19, s63
  s_mul_i32    s62, s59, s45
  s_mul_hi_u32 s63, s59, s45
  s_add_u32    s18, s18, s62
  s_addc_u32   s19, s19, s63

  ; y_tok_stride = nh * nr * 4 -> s50; y_ptr = dst_va + i3*nt*y_tok_stride + (h*nr + i1)*4 -> s[22:23]
  s_mul_i32    s50, s28, s27
  s_lshl_b32   s50, s50, 2
  s_mul_i32    s62, s58, s30              ; i3 * nt
  s_mul_i32    s63, s62, s50
  s_mul_hi_u32 s64, s62, s50
  s_add_u32    s22, s22, s63
  s_addc_u32   s23, s23, s64
  s_mul_i32    s62, s57, s27
  s_add_u32    s62, s62, s56
  s_lshl_b32   s63, s62, 2
  s_lshr_b32   s64, s62, 30
  s_add_u32    s22, s22, s63
  s_addc_u32   s23, s23, s64

  ; Lane byte offsets for 4 state slots: v20 = lane*4, v21 = (lane+32)*4, v22 = (lane+64)*4, v23 = (lane+96)*4
  v_lshlrev_b32_e32 v20, 2, v0
  v_add_nc_u32_e32  v21, 128, v20
  v_add_nc_u32_e32  v22, 256, v20
  v_add_nc_u32_e32  v23, 384, v20
  ; Active masks for 4 slots in s52..s55 (each slot has lane + k*32 < nc)
  v_cmp_gt_u32_e32  vcc_lo, s26, v0
  s_mov_b32         s52, vcc_lo
  v_add_nc_u32_e32  v24, 32, v0
  v_cmp_gt_u32_e32  vcc_lo, s26, v24
  s_mov_b32         s53, vcc_lo
  v_add_nc_u32_e32  v24, 64, v0
  v_cmp_gt_u32_e32  vcc_lo, s26, v24
  s_mov_b32         s54, vcc_lo
  v_add_nc_u32_e32  v24, 96, v0
  v_cmp_gt_u32_e32  vcc_lo, s26, v24
  s_mov_b32         s55, vcc_lo

  ; Load initial state s0[0..nc-1] ONCE into v[1:4]!
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32 s65, exec_lo
  s_mov_b32 exec_lo, s52
  s_cbranch_execz .Lssms_ld1
  global_load_b32 v1, v20, s[8:9]
.Lssms_ld1:
  s_mov_b32 exec_lo, s53
  s_cbranch_execz .Lssms_ld2
  global_load_b32 v2, v21, s[8:9]
.Lssms_ld2:
  s_mov_b32 exec_lo, s54
  s_cbranch_execz .Lssms_ld3
  global_load_b32 v3, v22, s[8:9]
.Lssms_ld3:
  s_mov_b32 exec_lo, s55
  s_cbranch_execz .Lssms_ld4
  global_load_b32 v4, v23, s[8:9]
.Lssms_ld4:
  s_mov_b32 exec_lo, s65
  s_waitcnt vmcnt(0)

  ; Token loop t = 0 .. nt-1 (s51)
  s_mov_b32 s51, 0
.Lssms_tloop:
  s_cmp_lt_u32 s51, s30
  s_cbranch_scc0 .Lssms_save

  ; Load scalar dt and x coherently (all lanes read offset 0)
  v_mov_b32_e32 v25, 0
  global_load_b32 v26, v25, s[12:13]      ; dt_val
  global_load_b32 v27, v25, s[10:11]      ; x_val
  ; Also issue B & C loads for all active slots right away!
  s_mov_b32 exec_lo, s52
  s_cbranch_execz .Lssms_bc1
  global_load_b32 v6,  v20, s[16:17]
  global_load_b32 v10, v20, s[18:19]
.Lssms_bc1:
  s_mov_b32 exec_lo, s53
  s_cbranch_execz .Lssms_bc2
  global_load_b32 v7,  v21, s[16:17]
  global_load_b32 v11, v21, s[18:19]
.Lssms_bc2:
  s_mov_b32 exec_lo, s54
  s_cbranch_execz .Lssms_bc3
  global_load_b32 v8,  v22, s[16:17]
  global_load_b32 v12, v22, s[18:19]
.Lssms_bc3:
  s_mov_b32 exec_lo, s55
  s_cbranch_execz .Lssms_bc4
  global_load_b32 v9,  v23, s[16:17]
  global_load_b32 v13, v23, s[18:19]
.Lssms_bc4:
  s_mov_b32 exec_lo, s65
  s_waitcnt vmcnt(0)

  ; dt_sp = (dt_val > 20.0f) ? dt_val : log2(1 + exp2(dt_val * log2(e))) * ln(2)
  v_mul_f32_e32     v28, 0x3fb8aa3b, v26
  v_exp_f32_e32     v28, v28
  v_add_f32_e32     v28, 1.0, v28
  v_log_f32_e32     v28, v28
  v_mul_f32_e32     v28, 0x3f317218, v28
  v_cmp_lt_f32_e32  vcc_lo, 0x41a00000, v26
  v_cndmask_b32_e32 v28, v28, v26, vcc_lo ; v28 = dt_sp
  ; dA = exp2((dt_sp * A_h) * log2(e)) -> v29; x_dt = x_val * dt_sp -> v30
  v_mul_f32_e32     v29, s61, v28
  v_mul_f32_e32     v29, 0x3fb8aa3b, v29
  v_exp_f32_e32     v29, v29
  v_mul_f32_e32     v30, v27, v28

  ; Update state s[0..3] & dot with C[0..3] -> v5
  v_mov_b32_e32 v5, 0
  s_mov_b32 exec_lo, s52
  s_cbranch_execz .Lssms_u1
  v_mul_f32_e32  v1, v1, v29
  v_fmac_f32_e32 v1, v6, v30
  v_fmac_f32_e32 v5, v1, v10
.Lssms_u1:
  s_mov_b32 exec_lo, s53
  s_cbranch_execz .Lssms_u2
  v_mul_f32_e32  v2, v2, v29
  v_fmac_f32_e32 v2, v7, v30
  v_fmac_f32_e32 v5, v2, v11
.Lssms_u2:
  s_mov_b32 exec_lo, s54
  s_cbranch_execz .Lssms_u3
  v_mul_f32_e32  v3, v3, v29
  v_fmac_f32_e32 v3, v8, v30
  v_fmac_f32_e32 v5, v3, v12
.Lssms_u3:
  s_mov_b32 exec_lo, s55
  s_cbranch_execz .Lssms_u4
  v_mul_f32_e32  v4, v4, v29
  v_fmac_f32_e32 v4, v9, v30
  v_fmac_f32_e32 v5, v4, v13
.Lssms_u4:
  s_mov_b32 exec_lo, s65

  ; Wave32 reduction of v5 -> lane 0 stores y!
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v31, v5 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v5, v5, v31\n";
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s66, vcc_lo
  s_cbranch_execz .Lssms_ynext
  global_store_b32 v25, v5, s[22:23]
.Lssms_ynext:
  s_mov_b32 exec_lo, s66

  ; Snapshot for speculative rollback when K > 1: slot = nt - 1 - t
  s_cmp_le_u32 s32, 1
  s_cbranch_scc1 .Lssms_tnext
  s_sub_u32 s62, s30, 1
  s_sub_u32 s62, s62, s51                 ; slot = nt - 1 - t
  s_cmp_eq_u32 s62, 0
  s_cbranch_scc1 .Lssms_tnext
  s_cmp_ge_u32 s62, s32
  s_cbranch_scc1 .Lssms_tnext
  ; snap_ptr = s_dst_ptr + (slot * ns) * s0_nb3 -> s[68:69]
  s_mul_i32    s63, s62, s31
  s_mul_i32    s68, s63, s36
  s_mul_hi_u32 s69, s63, s36
  s_add_u32    s68, s24, s68
  s_addc_u32   s69, s25, s69
  s_mov_b32 exec_lo, s52
  s_cbranch_execz .Lssms_sn1
  global_store_b32 v20, v1, s[68:69]
.Lssms_sn1:
  s_mov_b32 exec_lo, s53
  s_cbranch_execz .Lssms_sn2
  global_store_b32 v21, v2, s[68:69]
.Lssms_sn2:
  s_mov_b32 exec_lo, s54
  s_cbranch_execz .Lssms_sn3
  global_store_b32 v22, v3, s[68:69]
.Lssms_sn3:
  s_mov_b32 exec_lo, s55
  s_cbranch_execz .Lssms_sn4
  global_store_b32 v23, v4, s[68:69]
.Lssms_sn4:
  s_mov_b32 exec_lo, s65

.Lssms_tnext:
  s_add_u32  s10, s10, s38                ; x_ptr += x_nb2
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s40                ; dt_ptr += dt_nb1
  s_addc_u32 s13, s13, 0
  s_add_u32  s16, s16, s43                ; B_ptr += B_nb2
  s_addc_u32 s17, s17, 0
  s_add_u32  s18, s18, s46                ; C_ptr += C_nb2
  s_addc_u32 s19, s19, 0
  s_add_u32  s22, s22, s50                ; y_ptr += y_tok_stride
  s_addc_u32 s23, s23, 0
  s_add_u32  s51, s51, 1
  s_branch .Lssms_tloop

.Lssms_save:
  s_mov_b32 exec_lo, s52
  s_cbranch_execz .Lssms_sv1
  global_store_b32 v20, v1, s[24:25]
.Lssms_sv1:
  s_mov_b32 exec_lo, s53
  s_cbranch_execz .Lssms_sv2
  global_store_b32 v21, v2, s[24:25]
.Lssms_sv2:
  s_mov_b32 exec_lo, s54
  s_cbranch_execz .Lssms_sv3
  global_store_b32 v22, v3, s[24:25]
.Lssms_sv3:
  s_mov_b32 exec_lo, s55
  s_cbranch_execz .Lssms_sv4
  global_store_b32 v23, v4, s[24:25]
.Lssms_sv4:
  s_mov_b32 exec_lo, s65
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 19. Wave32 Zero-LDS Double-Buffered Q8_0 x F32 matvec (4 rows/wave, b64 qs!)
//     Zero quantize_q8_16, zero s_barrier, zero LDS, 8 blocks (256 elems)/iter!
//     wg128=true -> 16 rows/WG (4 waves sharing L1 x), wg128=false -> 4 rows/WG.
// =============================================================================
static inline void append_mul_mat_w32_q8_0_f32(std::string & s, const char * name, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, false, wg128, 46, 48);

    // Geometry: 32 lanes = 8 block_q8_0 (256 elems). 4 lanes/block, 8 int8s/lane (b64!).
    //   blk = lane >> 2 (0..7), sub = lane & 3 (0..3)
    //   v6 = d_off  = blk * 34         (+272 per 8-block chunk)
    //   v7 = qs_off = blk * 34 + 2 + sub * 8 (+272 per 8-block chunk)
    //   v5 = x_off  = lane * 32        (+1024 per 8-block chunk, 2x b128 = 8 F32)
    s += R"ASM(  v_lshrrev_b32_e32 v43, 2,  v0           ; blk (0..7)
  v_and_b32_e32     v42, 3,  v0           ; sub (0..3)
  v_mul_lo_u32      v6,  v43, 34          ; d_off = blk * 34
  v_lshlrev_b32_e32 v42, 3,  v42          ; sub * 8
  v_add_nc_u32_e32  v7,  2,  v42
  v_add_nc_u32_e32  v7,  v6, v7           ; qs_off = blk*34 + 2 + sub*8
  v_lshlrev_b32_e32 v5,  5,  v0           ; x_off = lane * 32
  s_and_b32         s26, s16, 0xfffffff8  ; s26 = n_blocks & ~7
  s_mov_b32         s25, 0
  s_cmp_eq_u32      s26, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(tail
)ASM";

    auto emit_w_loads = [&](int d0, int q0) {
        char buf[640];
        std::snprintf(buf, sizeof(buf),
            "  global_load_u16  v%d,      v6, s[8:9]\n"
            "  global_load_b64  v[%d:%d], v7, s[8:9]\n"
            "  global_load_u16  v%d,      v6, s[10:11]\n"
            "  global_load_b64  v[%d:%d], v7, s[10:11]\n"
            "  global_load_u16  v%d,      v6, s[12:13]\n"
            "  global_load_b64  v[%d:%d], v7, s[12:13]\n"
            "  global_load_u16  v%d,      v6, s[14:15]\n"
            "  global_load_b64  v[%d:%d], v7, s[14:15]\n"
            "  v_add_nc_u32_e32 v6,  272, v6\n"
            "  v_add_nc_u32_e32 v7,  272, v7\n"
            "  s_add_u32        s25, s25, 8\n",
            d0+0, q0+0, q0+1, d0+1, q0+2, q0+3,
            d0+2, q0+4, q0+5, d0+3, q0+6, q0+7);
        s += buf;
    };

    auto emit_q8_compute = [&](int d0, int q0) {
        for (int r = 0; r < 4; ++r) {
            int vd = d0 + r;
            int vq0 = q0 + r * 2;
            int vq1 = vq0 + 1;
            char buf[1536];
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v40, v%d\n"
                "  v_bfe_i32         v41, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_mul_f32_e32     v42, v41, v8\n"
                "  v_bfe_i32         v41, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_fmac_f32_e32    v42, v41, v9\n"
                "  v_bfe_i32         v41, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_fmac_f32_e32    v42, v41, v10\n"
                "  v_bfe_i32         v41, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_fmac_f32_e32    v42, v41, v11\n"
                "  v_bfe_i32         v41, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_fmac_f32_e32    v42, v41, v12\n"
                "  v_bfe_i32         v41, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_fmac_f32_e32    v42, v41, v13\n"
                "  v_bfe_i32         v41, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_fmac_f32_e32    v42, v41, v14\n"
                "  v_bfe_i32         v41, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_fmac_f32_e32    v42, v41, v15\n"
                "  v_fmac_f32_e32    v%d, v40, v42\n",
                vd, vq0, vq0, vq0, vq0, vq1, vq1, vq1, vq1, r + 1);
            s += buf;
        }
    };

    // Prologue: prefetch W_A (v16..v19, v20..v27)
    emit_w_loads(16, 20);
    s += pfx + "qloop:\n"
         "  global_load_b128 v[8:11],  v5, s[34:35]\n"
         "  global_load_b128 v[12:15], v5, s[34:35] offset:16\n"
         "  v_add_nc_u32_e32 v5, 1024, v5\n"
         "  s_cmp_lt_u32     s25, s26\n"
         "  s_cbranch_scc0 " + pfx + "epi_a\n";
    // Prefetch W_B (v28..v31, v32..v39) while waiting ONLY for W_A + x_A!
    emit_w_loads(28, 32);
    s += "  s_waitcnt vmcnt(8)\n";
    emit_q8_compute(16, 20);

    s += "  global_load_b128 v[8:11],  v5, s[34:35]\n"
         "  global_load_b128 v[12:15], v5, s[34:35] offset:16\n"
         "  v_add_nc_u32_e32 v5, 1024, v5\n"
         "  s_cmp_lt_u32     s25, s26\n"
         "  s_cbranch_scc0 " + pfx + "epi_b\n";
    emit_w_loads(16, 20);
    s += "  s_waitcnt vmcnt(8)\n";
    emit_q8_compute(28, 32);
    s += "  s_branch " + pfx + "qloop\n\n"
         + pfx + "epi_a:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_q8_compute(16, 20);
    s += "  s_branch " + pfx + "tail\n\n"
         + pfx + "epi_b:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_q8_compute(28, 32);
    s += "\n" + pfx + "tail:\n"
         "  s_cmp_lt_u32     s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_add_nc_u32_e32 v43, s25, v43\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v43\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "tail_done\n"
         "  global_load_b128 v[8:11],  v5, s[34:35]\n"
         "  global_load_b128 v[12:15], v5, s[34:35] offset:16\n"
         "  global_load_u16  v16,      v6, s[8:9]\n"
         "  global_load_b64  v[20:21], v7, s[8:9]\n"
         "  global_load_u16  v17,      v6, s[10:11]\n"
         "  global_load_b64  v[22:23], v7, s[10:11]\n"
         "  global_load_u16  v18,      v6, s[12:13]\n"
         "  global_load_b64  v[24:25], v7, s[12:13]\n"
         "  global_load_u16  v19,      v6, s[14:15]\n"
         "  global_load_b64  v[26:27], v7, s[14:15]\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_q8_compute(16, 20);
    s += pfx + "tail_done:\n"
         "  s_mov_b32 exec_lo, s24\n\n";
    append_dp4a_epilogue(s, pfx, false);
}

// =============================================================================
// 20. IQ2_XS & IQ3_XXS x Q8_16 DP4A wave32 matvec (4 rows/wave, VRAM L1 LUT!)
//     LUT buffer in s[46:47]:
//       +0    : iq2xs_grid[512]   (4096 B, 8 B/entry, all bytes in {8,25,43} > 0)
//       +4096 : ksigns64[128]     (1024 B, 8 B/entry, 0x00/0xff per byte)
//       +5120 : iq3xxs_grid[256]  (1024 B, 4 B/entry, all bytes in {4..62} > 0)
//     Since all grid bytes > 0, 4-byte sign negation is exact carry-free:
//       g = (g ^ m) + (m & 0x01010101)
// =============================================================================
static inline void append_mul_mat_w32_iq2_xs_dp4a(std::string & s, const char * name,
                                                  bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    const int km = splitk4 ? 4 : 1;
    const int lds_lut = 5120; // 4096 B iq2xs_grid + 1024 B ksigns64 in LDS (both wg128 & wg32!)
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 64, 52, false, false, lds_lut, true, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 74, 384);
        // Cooperatively load 5120 B LUT (iq2xs_grid @ 0 + ksigns64 @ 4096) into LDS across 128 threads!
        s += "  v_lshl_add_u32    v20, s29, 5, v0     ; tid = wave_id*32 + lane (0..127)\n"
             "  v_lshlrev_b32_e32 v21, 4, v20         ; tid * 16 (0..2032)\n"
             "  v_lshlrev_b32_e32 v22, 3, v20         ; tid * 8 (0..1016)\n"
             "  v_add_nc_u32_e32  v23, 4096, v22      ; 4096 + tid * 8\n"
             "  global_load_b128  v[24:27], v21, s[46:47]\n"
             "  global_load_b128  v[28:31], v21, s[46:47] offset:2048\n"
             "  global_load_b64   v[32:33], v23, s[46:47]\n"
             "  s_waitcnt vmcnt(0)\n"
             "  ds_store_b128     v21, v[24:27]\n"
             "  ds_store_b128     v21, v[28:31] offset:2048\n"
             "  ds_store_b64      v22, v[32:33] offset:4096\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n";
    } else {
        // Wave32 preload of 5120 B LUT into LDS (10 x b128, single wave32 -> no s_barrier needed!)
        s += "  v_lshlrev_b32_e32 v21, 4, v0          ; lane * 16 (0..496)\n";
        for (int c = 0; c < 8; c += 2) {
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  global_load_b128 v[24:27], v21, s[46:47] offset:%d\n"
                "  global_load_b128 v[28:31], v21, s[46:47] offset:%d\n"
                "  s_waitcnt vmcnt(0)\n"
                "  ds_store_b128    v21, v[24:27] offset:%d\n"
                "  ds_store_b128    v21, v[28:31] offset:%d\n",
                c * 512, (c + 1) * 512, c * 512, (c + 1) * 512);
            s += lb;
        }
        s += "  v_add_nc_u32_e32  v22, 4096, v21\n"
             "  global_load_b128  v[24:27], v22, s[46:47] offset:0\n"
             "  global_load_b128  v[28:31], v22, s[46:47] offset:512\n"
             "  s_waitcnt vmcnt(0)\n"
             "  ds_store_b128     v21, v[24:27] offset:4096\n"
             "  ds_store_b128     v21, v[28:31] offset:4608\n"
             "  s_waitcnt lgkmcnt(0)\n";
    }

    s += R"ASM(  v_lshrrev_b32_e32 v36, 1,  v0           ; ib16 = lane >> 1 (0..15)
  v_mul_lo_u32      v37, v36, 24          ; ib16 * 24
  v_and_b32_e32     v38, 1,  v0           ; half = lane & 1
  v_lshlrev_b32_e32 v38, 3,  v38          ; half * 8
  v_add_nc_u32_e32  v5,  v37, v38         ; x_qs_off
  v_add_nc_u32_e32  v40, 16,  v37         ; x_d_off
  v_mov_b32_e32     v6,  0                ; d_off
  v_lshlrev_b32_e32 v7,  1,  v0
  v_add_nc_u32_e32  v7,  2,  v7           ; q16_off = 2 + 2*lane
  v_lshrrev_b32_e32 v8,  2,  v0
  v_add_nc_u32_e32  v8,  66, v8           ; sc_off = 66 + (lane >> 2)
  v_and_b32_e32     v9,  1,  v36
  v_lshlrev_b32_e32 v9,  2,  v9           ; nib_sh = ((lane >> 1) & 1) * 4
  s_mov_b32         s43, 0x3e800000       ; 0.25f
  s_mov_b32         s44, 0x00000ff8       ; (511 << 3) grid byte-offset mask
  s_mov_b32         s45, 0x01010101       ; 2's complement sign mask
)ASM" + std::string(splitk4 ? "  s_mov_b32         s25, s29\n" : "  s_mov_b32         s25, 0\n")
      + "  s_cmp_lt_u32      s25, s16\n"
        "  s_cbranch_scc0 " + pfx + "reduce\n";

    auto emit_iq2xs_ld = [&](int bank) {
        const int xb = bank == 0 ? 12 : 44;
        const int db = bank == 0 ? 16 : 48;
        const int qb = bank == 0 ? 20 : 52;
        const int sb = bank == 0 ? 24 : 56;
        char lbuf[1024];
        std::snprintf(lbuf, sizeof(lbuf),
            "  global_load_b64   v[%d:%d], v5,  s[34:35]\n"
            "  global_load_b32   v%d,      v40, s[34:35]\n"
            "  global_load_u16   v%d,      v6,  s[8:9]\n"
            "  global_load_u16   v%d,      v7,  s[8:9]\n"
            "  global_load_u8    v%d,      v8,  s[8:9]\n"
            "  global_load_u16   v%d,      v6,  s[10:11]\n"
            "  global_load_u16   v%d,      v7,  s[10:11]\n"
            "  global_load_u8    v%d,      v8,  s[10:11]\n"
            "  global_load_u16   v%d,      v6,  s[12:13]\n"
            "  global_load_u16   v%d,      v7,  s[12:13]\n"
            "  global_load_u8    v%d,      v8,  s[12:13]\n"
            "  global_load_u16   v%d,      v6,  s[14:15]\n"
            "  global_load_u16   v%d,      v7,  s[14:15]\n"
            "  global_load_u8    v%d,      v8,  s[14:15]\n"
            "  s_add_u32  s34, s34, %d\n  s_addc_u32 s35, s35, 0\n"
            "  s_add_u32  s8,  s8,  %d\n  s_addc_u32 s9,  s9,  0\n"
            "  s_add_u32  s10, s10, %d\n  s_addc_u32 s11, s11, 0\n"
            "  s_add_u32  s12, s12, %d\n  s_addc_u32 s13, s13, 0\n"
            "  s_add_u32  s14, s14, %d\n  s_addc_u32 s15, s15, 0\n"
            "  s_add_u32  s25, s25, %d\n",
            xb, xb+1, xb+2,
            db, qb, sb, db+1, qb+1, sb+1, db+2, qb+2, sb+2, db+3, qb+3, sb+3,
            384 * km, 74 * km, 74 * km, 74 * km, 74 * km, km);
        s += lbuf;
    };
    auto emit_iq2xs_comp = [&](int bank, int vwait) {
        const int xb = bank == 0 ? 12 : 44;
        const int db = bank == 0 ? 16 : 48;
        const int qb = bank == 0 ? 20 : 52;
        const int sb = bank == 0 ? 24 : 56;
        char w0[128];
        std::snprintf(w0, sizeof(w0),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_mul_f32_e32 v%d, s43, v%d\n",
            vwait, xb + 2, xb + 2);
        s += w0;
        for (int pair = 0; pair < 2; ++pair) {
            int r0 = pair * 2;
            int r1 = r0 + 1;
            char buf[3584];
            std::snprintf(buf, sizeof(buf),
                "  v_lshlrev_b32_e32 v36, 3,   v%d\n"
                "  v_and_b32_e32     v36, s44, v36\n"
                "  v_lshrrev_b32_e32 v37, 9,   v%d\n"
                "  v_lshlrev_b32_e32 v37, 3,   v37\n"
                "  v_lshlrev_b32_e32 v38, 3,   v%d\n"
                "  v_and_b32_e32     v38, s44, v38\n"
                "  v_lshrrev_b32_e32 v39, 9,   v%d\n"
                "  v_lshlrev_b32_e32 v39, 3,   v39\n"
                "  ds_load_b64       v[28:29], v36\n"
                "  ds_load_b64       v[30:31], v37 offset:4096\n"
                "  ds_load_b64       v[32:33], v38\n"
                "  ds_load_b64       v[34:35], v39 offset:4096\n"
                "  s_waitcnt lgkmcnt(2)\n"
                "  v_xor_b32_e32     v28, v28, v30\n"
                "  v_and_b32_e32     v30, s45, v30\n"
                "  v_add_nc_u32_e32  v28, v28, v30\n"
                "  v_xor_b32_e32     v29, v29, v31\n"
                "  v_and_b32_e32     v31, s45, v31\n"
                "  v_add_nc_u32_e32  v29, v29, v31\n"
                "  v_dot4_i32_iu8    v36, v28, v%d, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v29, v%d, v36 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_lshrrev_b32_e32 v37, v9,  v%d\n"
                "  v_and_b32_e32     v37, 15,  v37\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_add_f32_e32     v37, 0.5, v37\n"
                "  v_cvt_f32_f16_e32 v38, v%d\n"
                "  v_mul_f32_e32     v37, v38, v37\n"
                "  v_mul_f32_e32     v37, v37, v%d\n"
                "  v_fmac_f32_e32    v%d, v37, v36\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_xor_b32_e32     v32, v32, v34\n"
                "  v_and_b32_e32     v34, s45, v34\n"
                "  v_add_nc_u32_e32  v32, v32, v34\n"
                "  v_xor_b32_e32     v33, v33, v35\n"
                "  v_and_b32_e32     v35, s45, v35\n"
                "  v_add_nc_u32_e32  v33, v33, v35\n"
                "  v_dot4_i32_iu8    v36, v32, v%d, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v33, v%d, v36 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_lshrrev_b32_e32 v37, v9,  v%d\n"
                "  v_and_b32_e32     v37, 15,  v37\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_add_f32_e32     v37, 0.5, v37\n"
                "  v_cvt_f32_f16_e32 v38, v%d\n"
                "  v_mul_f32_e32     v37, v38, v37\n"
                "  v_mul_f32_e32     v37, v37, v%d\n"
                "  v_fmac_f32_e32    v%d, v37, v36\n",
                qb+r0, qb+r0, qb+r1, qb+r1,
                xb, xb+1, sb+r0, db+r0, xb+2, r0+1,
                xb, xb+1, sb+r1, db+r1, xb+2, r1+1);
            s += buf;
        }
    };

    emit_iq2xs_ld(0);
    s += pfx + "qloop:\n"
         "  s_cmp_lt_u32 s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "last0\n";
    emit_iq2xs_ld(1);
    emit_iq2xs_comp(0, 14);
    s += "  s_cmp_lt_u32 s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "last1\n";
    emit_iq2xs_ld(0);
    emit_iq2xs_comp(1, 14);
    s += "  s_branch " + pfx + "qloop\n\n"
         + pfx + "last0:\n";
    emit_iq2xs_comp(0, 0);
    s += "  s_branch " + pfx + "reduce\n\n"
         + pfx + "last1:\n";
    emit_iq2xs_comp(1, 0);
    s += "\n";
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, lds_lut);
}

static inline void append_mul_mat_w32_iq3_xxs_dp4a(std::string & s, const char * name,
                                                   bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    const int km = splitk4 ? 4 : 1;
    // 2048 B LDS LUT: ksigns64[128] @ 0..1023 + iq3xxs_grid[256] @ 1024..2047 (both wg128 & wg32!)
    // Eliminates ALL 12 global LUT loads/iter & 4 global LUT vmcnt stalls + enables 2-stage K-loop pipelining!
    const int lds_lut = 2048;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 64, 52, false, false, lds_lut, true, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 98, 384);
        // 128 threads x 1 b128 = 2048 B contiguous [ksigns64 @ +4096, iq3xxs_grid @ +5120]!
        s += "  v_lshl_add_u32    v20, s29, 5, v0     ; tid (0..127)\n"
             "  v_lshlrev_b32_e32 v21, 4, v20         ; tid * 16 (0..2032)\n"
             "  v_add_nc_u32_e32  v22, 4096, v21      ; lut_va + 4096 + tid * 16\n"
             "  global_load_b128  v[24:27], v22, s[46:47]\n"
             "  s_waitcnt vmcnt(0)\n"
             "  ds_store_b128     v21, v[24:27]\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n";
    } else {
        // Wave32 preload: 32 threads x 4 b128 = 2048 B (single wave32 -> no s_barrier!)
        s += "  v_lshlrev_b32_e32 v21, 4, v0          ; lane * 16 (0..496)\n"
             "  v_add_nc_u32_e32  v22, 4096, v21\n"
             "  global_load_b128  v[24:27], v22, s[46:47] offset:0\n"
             "  global_load_b128  v[28:31], v22, s[46:47] offset:512\n"
             "  global_load_b128  v[32:35], v22, s[46:47] offset:1024\n"
             "  global_load_b128  v[36:39], v22, s[46:47] offset:1536\n"
             "  s_waitcnt vmcnt(0)\n"
             "  ds_store_b128     v21, v[24:27] offset:0\n"
             "  ds_store_b128     v21, v[28:31] offset:512\n"
             "  ds_store_b128     v21, v[32:35] offset:1024\n"
             "  ds_store_b128     v21, v[36:39] offset:1536\n"
             "  s_waitcnt lgkmcnt(0)\n";
    }

    // block_iq3_xxs (98 B, 256 elems): d@0 (2B), qs[64]@2, scales_and_signs[8]@66 (32B)
    // Lane t (0..31) owns qs[2*t..2*t+1] (u16@2+2*t) and aux32@66+4*(t>>2).
    //   sign_sh = (t & 3) * 7 -> v9
    s += R"ASM(  v_lshrrev_b32_e32 v36, 1,  v0           ; ib16 = lane >> 1
  v_mul_lo_u32      v37, v36, 24
  v_and_b32_e32     v38, 1,  v0
  v_lshlrev_b32_e32 v38, 3,  v38
  v_add_nc_u32_e32  v5,  v37, v38         ; x_qs_off
  v_add_nc_u32_e32  v40, 16,  v37         ; x_d_off
  v_mov_b32_e32     v6,  0                ; d_off
  v_lshlrev_b32_e32 v7,  1,  v0
  v_add_nc_u32_e32  v7,  2,  v7           ; q16_off = 2 + 2*lane
  v_lshrrev_b32_e32 v8,  2,  v0
  v_lshlrev_b32_e32 v8,  2,  v8
  v_add_nc_u32_e32  v8,  66, v8           ; aux_off = 66 + 4*(lane >> 2)
  v_and_b32_e32     v9,  3,  v0
  v_mul_lo_u32      v9,  v9, 7            ; sign_sh = (lane & 3) * 7
  s_mov_b32         s44, 0x000003fc       ; (255 << 2) grid byte-offset mask
  s_mov_b32         s45, 0x01010101       ; 2's complement sign mask
)ASM" + std::string(splitk4 ? "  s_mov_b32         s25, s29\n" : "  s_mov_b32         s25, 0\n")
      + "  s_cmp_lt_u32      s25, s16\n"
        "  s_cbranch_scc0 " + pfx + "reduce\n";

    auto emit_iq3xxs_ld = [&](int bank) {
        const int xb = bank == 0 ? 12 : 44;
        const int db = bank == 0 ? 16 : 48;
        const int qb = bank == 0 ? 20 : 52;
        const int ab = bank == 0 ? 24 : 56;
        char lbuf[1024];
        std::snprintf(lbuf, sizeof(lbuf),
            "  global_load_b64   v[%d:%d], v5,  s[34:35]\n"
            "  global_load_b32   v%d,      v40, s[34:35]\n"
            "  global_load_u16   v%d,      v6,  s[8:9]\n"
            "  global_load_u16   v%d,      v7,  s[8:9]\n"
            "  global_load_b32   v%d,      v8,  s[8:9]\n"
            "  global_load_u16   v%d,      v6,  s[10:11]\n"
            "  global_load_u16   v%d,      v7,  s[10:11]\n"
            "  global_load_b32   v%d,      v8,  s[10:11]\n"
            "  global_load_u16   v%d,      v6,  s[12:13]\n"
            "  global_load_u16   v%d,      v7,  s[12:13]\n"
            "  global_load_b32   v%d,      v8,  s[12:13]\n"
            "  global_load_u16   v%d,      v6,  s[14:15]\n"
            "  global_load_u16   v%d,      v7,  s[14:15]\n"
            "  global_load_b32   v%d,      v8,  s[14:15]\n"
            "  s_add_u32  s34, s34, %d\n  s_addc_u32 s35, s35, 0\n"
            "  s_add_u32  s8,  s8,  %d\n  s_addc_u32 s9,  s9,  0\n"
            "  s_add_u32  s10, s10, %d\n  s_addc_u32 s11, s11, 0\n"
            "  s_add_u32  s12, s12, %d\n  s_addc_u32 s13, s13, 0\n"
            "  s_add_u32  s14, s14, %d\n  s_addc_u32 s15, s15, 0\n"
            "  s_add_u32  s25, s25, %d\n",
            xb, xb+1, xb+2,
            db, qb, ab, db+1, qb+1, ab+1, db+2, qb+2, ab+2, db+3, qb+3, ab+3,
            384 * km, 98 * km, 98 * km, 98 * km, 98 * km, km);
        s += lbuf;
    };
    auto emit_iq3xxs_comp = [&](int bank, int vwait) {
        const int xb = bank == 0 ? 12 : 44;
        const int db = bank == 0 ? 16 : 48;
        const int qb = bank == 0 ? 20 : 52;
        const int ab = bank == 0 ? 24 : 56;
        char w0[128];
        std::snprintf(w0, sizeof(w0),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_mul_f32_e32 v%d, 0.5, v%d\n",
            vwait, xb + 2, xb + 2);
        s += w0;
        for (int pair = 0; pair < 2; ++pair) {
            int r0 = pair * 2;
            int r1 = r0 + 1;
            char buf[4096];
            std::snprintf(buf, sizeof(buf),
                "  v_lshlrev_b32_e32 v36, 2,   v%d\n"
                "  v_and_b32_e32     v36, s44, v36\n"
                "  v_lshrrev_b32_e32 v37, 6,   v%d\n"
                "  v_and_b32_e32     v37, s44, v37\n"
                "  v_bfe_u32         v38, v%d, v9, 7\n"
                "  v_lshlrev_b32_e32 v38, 3,   v38\n"
                "  ds_load_b32       v28,      v36 offset:1024\n"
                "  ds_load_b32       v29,      v37 offset:1024\n"
                "  ds_load_b64       v[30:31], v38\n"
                "  v_lshlrev_b32_e32 v36, 2,   v%d\n"
                "  v_and_b32_e32     v36, s44, v36\n"
                "  v_lshrrev_b32_e32 v37, 6,   v%d\n"
                "  v_and_b32_e32     v37, s44, v37\n"
                "  v_bfe_u32         v38, v%d, v9, 7\n"
                "  v_lshlrev_b32_e32 v38, 3,   v38\n"
                "  ds_load_b32       v32,      v36 offset:1024\n"
                "  ds_load_b32       v33,      v37 offset:1024\n"
                "  ds_load_b64       v[34:35], v38\n"
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_xor_b32_e32     v28, v28, v30\n"
                "  v_and_b32_e32     v30, s45, v30\n"
                "  v_add_nc_u32_e32  v28, v28, v30\n"
                "  v_xor_b32_e32     v29, v29, v31\n"
                "  v_and_b32_e32     v31, s45, v31\n"
                "  v_add_nc_u32_e32  v29, v29, v31\n"
                "  v_dot4_i32_iu8    v36, v28, v%d, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v29, v%d, v36 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_lshrrev_b32_e32 v37, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_add_f32_e32     v37, 0.5, v37\n"
                "  v_cvt_f32_f16_e32 v38, v%d\n"
                "  v_mul_f32_e32     v37, v38, v37\n"
                "  v_mul_f32_e32     v37, v37, v%d\n"
                "  v_fmac_f32_e32    v%d, v37, v36\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_xor_b32_e32     v32, v32, v34\n"
                "  v_and_b32_e32     v34, s45, v34\n"
                "  v_add_nc_u32_e32  v32, v32, v34\n"
                "  v_xor_b32_e32     v33, v33, v35\n"
                "  v_and_b32_e32     v35, s45, v35\n"
                "  v_add_nc_u32_e32  v33, v33, v35\n"
                "  v_dot4_i32_iu8    v36, v32, v%d, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v33, v%d, v36 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_lshrrev_b32_e32 v37, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_add_f32_e32     v37, 0.5, v37\n"
                "  v_cvt_f32_f16_e32 v38, v%d\n"
                "  v_mul_f32_e32     v37, v38, v37\n"
                "  v_mul_f32_e32     v37, v37, v%d\n"
                "  v_fmac_f32_e32    v%d, v37, v36\n",
                qb+r0, qb+r0, ab+r0,
                qb+r1, qb+r1, ab+r1,
                xb, xb+1, ab+r0, db+r0, xb+2, r0+1,
                xb, xb+1, ab+r1, db+r1, xb+2, r1+1);
            s += buf;
        }
    };

    emit_iq3xxs_ld(0);
    s += pfx + "qloop:\n"
         "  s_cmp_lt_u32 s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "last0\n";
    emit_iq3xxs_ld(1);
    emit_iq3xxs_comp(0, 14);
    s += "  s_cmp_lt_u32 s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "last1\n";
    emit_iq3xxs_ld(0);
    emit_iq3xxs_comp(1, 14);
    s += "  s_branch " + pfx + "qloop\n\n"
         + pfx + "last0:\n";
    emit_iq3xxs_comp(0, 0);
    s += "  s_branch " + pfx + "reduce\n\n"
         + pfx + "last1:\n";
    emit_iq3xxs_comp(1, 0);
    s += "\n";
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, lds_lut);
}

// =============================================================================
// 20b. Q2_0, IQ2_XXS, IQ2_S, IQ3_S, IQ1_S, IQ1_M x Q8_16 DP4A wave32/wg128!
//      Expanded VRAM LUT buffer in s[46:47] (64 KiB):
//        +0     : iq2xs_grid[512]   (4096 B, 8 B/entry, >0)
//        +4096  : ksigns64[128]     (1024 B, 8 B/entry, 0x00/0xff)
//        +5120  : iq3xxs_grid[256]  (1024 B, 4 B/entry, >0)
//        +6144  : iq2xxs_grid[256]  (2048 B, 8 B/entry, >0)
//        +8192  : iq2s_grid[1024]   (8192 B, 8 B/entry, >0)
//        +16384 : iq3s_grid[512]    (2048 B, 4 B/entry, >0)
//        +18432 : iq1s_grid[2048]   (16384 B, 8 B/entry, signed int8 in {-1,0,+1})
//        +34816 : q2_0_lut[256]     (1024 B, 4 B/entry, signed int8 (q-1) in {-1,0,+1,+2})
//        +35840 : signs256[256]     (2048 B, 8 B/entry, 0x00/0xff for bits 0..7)
// =============================================================================
static inline void append_mul_mat_w32_q2_0_dp4a(std::string & s, const char * name,
                                                bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 44, 52, false, false, 0, true, splitk4);
    // block_q2_0 (18 B, QK2_0=64 elems): d@0 (u16), qs[16]@2 (4 elems/byte).
    // 4 lanes/block: blk = lane >> 2 (0..7), sub = lane & 3 (0..3) -> 16 elems = 1 Q8_16 blk!
    s += "  v_lshrrev_b32_e32 v5, 2, v0             ; blk = lane >> 2 (0..7)\n"
         + std::string(splitk4 ? "  s_lshl_b32        s26, s29, 3\n  v_add_nc_u32_e32  v5, s26, v5\n"
                               : "  s_mov_b32         s26, 0\n") +
         "  v_and_b32_e32     v6, 3, v0             ; sub = lane & 3 (0..3)\n"
         "  v_mul_lo_u32      v7, v5, 18            ; w_d_off = blk * 18\n"
         "  v_lshlrev_b32_e32 v8, 2, v6             ; sub * 4\n"
         "  v_add_nc_u32_e32  v9, 2, v8\n"
         "  v_add_nc_u32_e32  v9, v7, v9            ; w_qs_off = blk*18 + 2 + sub*4\n"
         "  v_mul_lo_u32      v10, v5, 96           ; blk * 96\n"
         "  v_mul_lo_u32      v11, v6, 24           ; sub * 24\n"
         "  v_add_nc_u32_e32  v10, v10, v11         ; x_blk16_off\n"
         + pfx + "loop:\n"
         "  s_cmp_lt_u32 s26, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v5\n"
         "  s_and_saveexec_b32 s27, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "next\n"
         "  global_load_b128 v[12:15], v10, s[34:35]\n"
         "  global_load_b32  v16,      v10, s[34:35] offset:16\n";
    static const char * kRowPtr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    for (int r = 0; r < 4; ++r) {
        char tmp[192];
        std::snprintf(tmp, sizeof(tmp),
            "  global_load_u16 v%d, v7, %s\n"
            "  global_load_b32 v%d, v9, %s\n",
            20 + r, kRowPtr[r], 24 + r, kRowPtr[r]);
        s += tmp;
    }
    s += "  s_waitcnt vmcnt(0)\n";
    for (int r = 0; r < 4; ++r) {
        char buf[1536];
        std::snprintf(buf, sizeof(buf),
            "  v_bfe_u32         v36, v%d, 0,  8\n"
            "  v_lshlrev_b32_e32 v36, 2,   v36\n"
            "  v_add_nc_u32_e32  v36, 34816, v36\n"
            "  v_bfe_u32         v37, v%d, 8,  8\n"
            "  v_lshlrev_b32_e32 v37, 2,   v37\n"
            "  v_add_nc_u32_e32  v37, 34816, v37\n"
            "  v_bfe_u32         v38, v%d, 16, 8\n"
            "  v_lshlrev_b32_e32 v38, 2,   v38\n"
            "  v_add_nc_u32_e32  v38, 34816, v38\n"
            "  v_bfe_u32         v39, v%d, 24, 8\n"
            "  v_lshlrev_b32_e32 v39, 2,   v39\n"
            "  v_add_nc_u32_e32  v39, 34816, v39\n"
            "  global_load_b32   v28, v36, s[46:47]\n"
            "  global_load_b32   v29, v37, s[46:47]\n"
            "  global_load_b32   v30, v38, s[46:47]\n"
            "  global_load_b32   v31, v39, s[46:47]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_dot4_i32_iu8    v36, v28, v12, 0   neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v29, v13, v36 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v30, v14, v36 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v31, v15, v36 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_cvt_f32_f16_e32 v37, v%d\n"
            "  v_mul_f32_e32     v37, v37, v16\n"
            "  v_fmac_f32_e32    v%d, v37, v36\n",
            24 + r, 24 + r, 24 + r, 24 + r, 20 + r, 1 + r);
        s += buf;
    }
    {
        char adv[384];
        const int sb = splitk4 ? 32 : 8;
        std::snprintf(adv, sizeof(adv),
            "%snext:\n"
            "  s_mov_b32 exec_lo, s27\n"
            "  v_add_nc_u32_e32 v5,  %d, v5\n"
            "  v_add_nc_u32_e32 v7,  %d, v7\n"
            "  v_add_nc_u32_e32 v9,  %d, v9\n"
            "  v_add_nc_u32_e32 v10, %d, v10\n"
            "  s_add_u32        s26, s26, %d\n"
            "  s_branch %sloop\n\n",
            pfx.c_str(), sb, 18 * sb, 18 * sb, 96 * sb, sb, pfx.c_str());
        s += adv;
    }
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, 0);
}

static inline void append_mul_mat_w32_iq2_xxs_dp4a(std::string & s, const char * name,
                                                   bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    const int km = splitk4 ? 4 : 1;
    // 3072 B LDS LUT: ksigns64[128] @ 0..1023 + iq2xxs_grid[256] @ 1024..3071 (both wg128 & wg32!)
    // Eliminates ALL 8 global LUT loads/iter & 4 global LUT vmcnt stalls + enables 2-stage K-loop pipelining!
    const int lds_lut = 3072;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 64, 52, false, false, lds_lut, true, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 66, 384);
        // 128 threads: 1 x b64 (ksigns64 @ +4096) + 1 x b128 (iq2xxs_grid @ +6144)!
        s += "  v_lshl_add_u32    v20, s29, 5, v0     ; tid (0..127)\n"
             "  v_lshlrev_b32_e32 v21, 3, v20         ; tid * 8  (0..1016)\n"
             "  v_lshlrev_b32_e32 v22, 4, v20         ; tid * 16 (0..2032)\n"
             "  v_add_nc_u32_e32  v23, 4096, v21      ; lut + 4096 + tid*8\n"
             "  v_add_nc_u32_e32  v24, 6144, v22      ; lut + 6144 + tid*16\n"
             "  global_load_b64   v[28:29], v23, s[46:47]\n"
             "  global_load_b128  v[32:35], v24, s[46:47]\n"
             "  s_waitcnt vmcnt(0)\n"
             "  ds_store_b64      v21, v[28:29]\n"
             "  ds_store_b128     v22, v[32:35] offset:1024\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n";
    } else {
        // Wave32 preload: 2 x b128 (ksigns64) + 4 x b128 (iq2xxs_grid), single wave32 -> no s_barrier!
        s += "  v_lshlrev_b32_e32 v21, 4, v0          ; lane * 16 (0..496)\n"
             "  v_add_nc_u32_e32  v23, 4096, v21\n"
             "  v_add_nc_u32_e32  v24, 6144, v21\n"
             "  global_load_b128  v[28:31], v23, s[46:47] offset:0\n"
             "  global_load_b128  v[32:35], v23, s[46:47] offset:512\n"
             "  global_load_b128  v[36:39], v24, s[46:47] offset:0\n"
             "  global_load_b128  v[44:47], v24, s[46:47] offset:512\n"
             "  global_load_b128  v[48:51], v24, s[46:47] offset:1024\n"
             "  global_load_b128  v[52:55], v24, s[46:47] offset:1536\n"
             "  s_waitcnt vmcnt(0)\n"
             "  ds_store_b128     v21, v[28:31] offset:0\n"
             "  ds_store_b128     v21, v[32:35] offset:512\n"
             "  ds_store_b128     v21, v[36:39] offset:1024\n"
             "  ds_store_b128     v21, v[44:47] offset:1536\n"
             "  ds_store_b128     v21, v[48:51] offset:2048\n"
             "  ds_store_b128     v21, v[52:55] offset:2560\n"
             "  s_waitcnt lgkmcnt(0)\n";
    }
    // block_iq2_xxs (66 B, 256 elems): d@0 (u16), 8x(grid4@2+8*ib32, aux1@6+8*ib32)
    s += R"ASM(  v_lshrrev_b32_e32 v36, 1,  v0           ; ib16 = lane >> 1
  v_mul_lo_u32      v37, v36, 24
  v_and_b32_e32     v38, 1,  v0
  v_lshlrev_b32_e32 v38, 3,  v38
  v_add_nc_u32_e32  v5,  v37, v38         ; x_qs_off
  v_add_nc_u32_e32  v40, 16,  v37         ; x_d_off
  v_mov_b32_e32     v6,  0                ; d_off
  v_lshrrev_b32_e32 v36, 2,  v0           ; ib32 = lane >> 2
  v_lshlrev_b32_e32 v37, 3,  v36          ; 8 * ib32
  v_and_b32_e32     v38, 3,  v0           ; l = lane & 3
  v_add_nc_u32_e32  v7,  2,  v37
  v_add_nc_u32_e32  v7,  v7, v38          ; g_off = 2 + 8*ib32 + l
  v_add_nc_u32_e32  v8,  6,  v37          ; aux1_off = 6 + 8*ib32
  v_mul_lo_u32      v9,  v38, 7           ; sign_sh = 7 * l
  s_mov_b32         s43, 0x3e800000       ; 0.25f
  s_mov_b32         s45, 0x01010101       ; 2's complement sign mask
)ASM" + std::string(splitk4 ? "  s_mov_b32         s25, s29\n" : "  s_mov_b32         s25, 0\n")
      + "  s_cmp_lt_u32      s25, s16\n"
        "  s_cbranch_scc0 " + pfx + "reduce\n";

    auto emit_iq2xxs_ld = [&](int bank) {
        const int xb = bank == 0 ? 12 : 44;
        const int db = bank == 0 ? 16 : 48;
        const int gb = bank == 0 ? 20 : 52;
        const int ab = bank == 0 ? 24 : 56;
        char lbuf[1024];
        std::snprintf(lbuf, sizeof(lbuf),
            "  global_load_b64   v[%d:%d], v5,  s[34:35]\n"
            "  global_load_b32   v%d,      v40, s[34:35]\n"
            "  global_load_u16   v%d,      v6,  s[8:9]\n"
            "  global_load_u8    v%d,      v7,  s[8:9]\n"
            "  global_load_b32   v%d,      v8,  s[8:9]\n"
            "  global_load_u16   v%d,      v6,  s[10:11]\n"
            "  global_load_u8    v%d,      v7,  s[10:11]\n"
            "  global_load_b32   v%d,      v8,  s[10:11]\n"
            "  global_load_u16   v%d,      v6,  s[12:13]\n"
            "  global_load_u8    v%d,      v7,  s[12:13]\n"
            "  global_load_b32   v%d,      v8,  s[12:13]\n"
            "  global_load_u16   v%d,      v6,  s[14:15]\n"
            "  global_load_u8    v%d,      v7,  s[14:15]\n"
            "  global_load_b32   v%d,      v8,  s[14:15]\n"
            "  s_add_u32  s34, s34, %d\n  s_addc_u32 s35, s35, 0\n"
            "  s_add_u32  s8,  s8,  %d\n  s_addc_u32 s9,  s9,  0\n"
            "  s_add_u32  s10, s10, %d\n  s_addc_u32 s11, s11, 0\n"
            "  s_add_u32  s12, s12, %d\n  s_addc_u32 s13, s13, 0\n"
            "  s_add_u32  s14, s14, %d\n  s_addc_u32 s15, s15, 0\n"
            "  s_add_u32  s25, s25, %d\n",
            xb, xb+1, xb+2,
            db, gb, ab, db+1, gb+1, ab+1, db+2, gb+2, ab+2, db+3, gb+3, ab+3,
            384 * km, 66 * km, 66 * km, 66 * km, 66 * km, km);
        s += lbuf;
    };
    auto emit_iq2xxs_comp = [&](int bank, int vwait) {
        const int xb = bank == 0 ? 12 : 44;
        const int db = bank == 0 ? 16 : 48;
        const int gb = bank == 0 ? 20 : 52;
        const int ab = bank == 0 ? 24 : 56;
        char w0[128];
        std::snprintf(w0, sizeof(w0),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_mul_f32_e32 v%d, s43, v%d\n",
            vwait, xb + 2, xb + 2);
        s += w0;
        for (int pair = 0; pair < 2; ++pair) {
            int r0 = pair * 2, r1 = r0 + 1;
            char buf[3072];
            std::snprintf(buf, sizeof(buf),
                "  v_lshlrev_b32_e32 v36, 3,    v%d\n"
                "  v_bfe_u32         v37, v%d,  v9, 7\n"
                "  v_lshlrev_b32_e32 v37, 3,    v37\n"
                "  v_lshlrev_b32_e32 v38, 3,    v%d\n"
                "  v_bfe_u32         v39, v%d,  v9, 7\n"
                "  v_lshlrev_b32_e32 v39, 3,    v39\n"
                "  ds_load_b64       v[28:29], v36 offset:1024\n"
                "  ds_load_b64       v[30:31], v37\n"
                "  ds_load_b64       v[32:33], v38 offset:1024\n"
                "  ds_load_b64       v[34:35], v39\n"
                "  s_waitcnt lgkmcnt(2)\n"
                "  v_xor_b32_e32     v28, v28, v30\n"
                "  v_and_b32_e32     v30, s45, v30\n"
                "  v_add_nc_u32_e32  v28, v28, v30\n"
                "  v_xor_b32_e32     v29, v29, v31\n"
                "  v_and_b32_e32     v31, s45, v31\n"
                "  v_add_nc_u32_e32  v29, v29, v31\n"
                "  v_dot4_i32_iu8    v36, v28, v%d, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v29, v%d, v36 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_lshrrev_b32_e32 v37, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_add_f32_e32     v37, 0.5, v37\n"
                "  v_cvt_f32_f16_e32 v38, v%d\n"
                "  v_mul_f32_e32     v37, v38, v37\n"
                "  v_mul_f32_e32     v37, v37, v%d\n"
                "  v_fmac_f32_e32    v%d, v37, v36\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_xor_b32_e32     v32, v32, v34\n"
                "  v_and_b32_e32     v34, s45, v34\n"
                "  v_add_nc_u32_e32  v32, v32, v34\n"
                "  v_xor_b32_e32     v33, v33, v35\n"
                "  v_and_b32_e32     v35, s45, v35\n"
                "  v_add_nc_u32_e32  v33, v33, v35\n"
                "  v_dot4_i32_iu8    v36, v32, v%d, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v33, v%d, v36 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_lshrrev_b32_e32 v37, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_add_f32_e32     v37, 0.5, v37\n"
                "  v_cvt_f32_f16_e32 v38, v%d\n"
                "  v_mul_f32_e32     v37, v38, v37\n"
                "  v_mul_f32_e32     v37, v37, v%d\n"
                "  v_fmac_f32_e32    v%d, v37, v36\n",
                gb + r0, ab + r0, gb + r1, ab + r1,
                xb, xb + 1, ab + r0, db + r0, xb + 2, r0 + 1,
                xb, xb + 1, ab + r1, db + r1, xb + 2, r1 + 1);
            s += buf;
        }
    };

    emit_iq2xxs_ld(0);
    s += pfx + "qloop:\n"
         "  s_cmp_lt_u32 s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "last0\n";
    emit_iq2xxs_ld(1);
    emit_iq2xxs_comp(0, 14);
    s += "  s_cmp_lt_u32 s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "last1\n";
    emit_iq2xxs_ld(0);
    emit_iq2xxs_comp(1, 14);
    s += "  s_branch " + pfx + "qloop\n\n"
         + pfx + "last0:\n";
    emit_iq2xxs_comp(0, 0);
    s += "  s_branch " + pfx + "reduce\n\n"
         + pfx + "last1:\n";
    emit_iq2xxs_comp(1, 0);
    s += "\n";
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, lds_lut);
}

static inline void append_mul_mat_w32_iq2_s_dp4a(std::string & s, const char * name,
                                                 bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 48, 52, false, false, 0, true, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 82, 384);
    }
    // block_iq2_s (82 B, 256 elems): d@0 (u16), qs[32]@2, signs[32]@34, qh[8]@66, scales[8]@74
    s += R"ASM(  v_lshrrev_b32_e32 v36, 1,  v0           ; ib16 = lane >> 1
  v_mul_lo_u32      v37, v36, 24
  v_and_b32_e32     v38, 1,  v0
  v_lshlrev_b32_e32 v38, 3,  v38
  v_add_nc_u32_e32  v5,  v37, v38         ; x_qs_off
  v_add_nc_u32_e32  v40, 16,  v37         ; x_d_off
  v_mov_b32_e32     v6,  0                ; d_off
  v_add_nc_u32_e32  v7,  2,   v0          ; qs_off = 2 + lane
  v_add_nc_u32_e32  v8,  34,  v0          ; signs_off = 34 + lane
  v_lshrrev_b32_e32 v38, 2,   v0          ; ib32 = lane >> 2
  v_add_nc_u32_e32  v10, 66,  v38         ; qh_off = 66 + ib32
  v_add_nc_u32_e32  v11, 74,  v38         ; sc_off = 74 + ib32
  v_and_b32_e32     v9,  3,   v0
  v_lshlrev_b32_e32 v9,  1,   v9          ; qh_sh = 2 * l
  v_and_b32_e32     v41, 1,   v36
  v_lshlrev_b32_e32 v41, 2,   v41         ; sc_sh = ((lane >> 1) & 1) * 4
)ASM" + std::string(splitk4 ? "  s_mov_b32         s25, s29\n" : "  s_mov_b32         s25, 0\n") + pfx + R"ASM(qloop:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_b64   v[12:13], v5,  s[34:35]
  global_load_b32   v14,      v40, s[34:35]
)ASM";
    static const char * kRowPtr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    for (int r = 0; r < 4; ++r) {
        char buf[1600];
        std::snprintf(buf, sizeof(buf),
            "  global_load_u16   v16, v6,  %s\n"
            "  global_load_u8    v17, v7,  %s\n"
            "  global_load_u8    v18, v8,  %s\n"
            "  global_load_u8    v19, v10, %s\n"
            "  global_load_u8    v20, v11, %s\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshrrev_b32_e32 v36, v9,  v19\n"
            "  v_and_b32_e32     v36, 3,   v36\n"
            "  v_lshl_or_b32     v36, v36, 8, v17\n"
            "  v_lshlrev_b32_e32 v36, 3,   v36\n"
            "  v_add_nc_u32_e32  v36, 8192, v36\n"
            "  v_lshlrev_b32_e32 v37, 3,   v18\n"
            "  v_add_nc_u32_e32  v37, 35840, v37\n"
            "  global_load_b64   v[28:29], v36, s[46:47]\n"
            "  global_load_b64   v[30:31], v37, s[46:47]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_xor_b32_e32     v28, v28, v30\n"
            "  v_and_b32_e32     v30, 0x01010101, v30\n"
            "  v_add_nc_u32_e32  v28, v28, v30\n"
            "  v_xor_b32_e32     v29, v29, v31\n"
            "  v_and_b32_e32     v31, 0x01010101, v31\n"
            "  v_add_nc_u32_e32  v29, v29, v31\n"
            "  v_dot4_i32_iu8    v36, v28, v12, 0   neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v29, v13, v36 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_lshrrev_b32_e32 v37, v41, v20\n"
            "  v_and_b32_e32     v37, 15,  v37\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_add_f32_e32     v37, 0.5, v37\n"
            "  v_cvt_f32_f16_e32 v38, v16\n"
            "  v_mul_f32_e32     v37, v38, v37\n"
            "  v_mul_f32_e32     v37, 0x3e800000, v37\n"
            "  v_mul_f32_e32     v37, v37, v14\n"
            "  v_fmac_f32_e32    v%d, v37, v36\n",
            kRowPtr[r], kRowPtr[r], kRowPtr[r], kRowPtr[r], kRowPtr[r], r + 1);
        s += buf;
    }
    {
        char a2[384];
        const int km = splitk4 ? 4 : 1;
        std::snprintf(a2, sizeof(a2),
            "  v_add_nc_u32_e32  v6,  %d, v6\n"
            "  v_add_nc_u32_e32  v7,  %d, v7\n"
            "  v_add_nc_u32_e32  v8,  %d, v8\n"
            "  v_add_nc_u32_e32  v10, %d, v10\n"
            "  v_add_nc_u32_e32  v11, %d, v11\n"
            "  v_add_nc_u32_e32  v5,  %d, v5\n"
            "  v_add_nc_u32_e32  v40, %d, v40\n"
            "  s_add_u32         s25, s25, %d\n"
            "  s_branch %sqloop\n\n",
            82 * km, 82 * km, 82 * km, 82 * km, 82 * km, 384 * km, 384 * km, km, pfx.c_str());
        s += a2;
    }
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, 0);
}

static inline void append_mul_mat_w32_iq3_s_dp4a(std::string & s, const char * name,
                                                 bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 48, 52, false, false, 0, true, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 110, 384);
    }
    // block_iq3_s (110 B, 256 elems): d@0 (u16), qs[64]@2, qh[8]@66, signs[32]@74, scales[4]@106
    s += R"ASM(  v_lshrrev_b32_e32 v36, 1,  v0           ; ib16 = lane >> 1
  v_mul_lo_u32      v37, v36, 24
  v_and_b32_e32     v38, 1,  v0
  v_lshlrev_b32_e32 v38, 3,  v38
  v_add_nc_u32_e32  v5,  v37, v38         ; x_qs_off
  v_add_nc_u32_e32  v40, 16,  v37         ; x_d_off
  v_mov_b32_e32     v6,  0                ; d_off
  v_lshlrev_b32_e32 v7,  1,   v0
  v_add_nc_u32_e32  v7,  2,   v7          ; qs16_off = 2 + 2*lane
  v_lshrrev_b32_e32 v38, 2,   v0          ; ib32 = lane >> 2
  v_add_nc_u32_e32  v8,  66,  v38         ; qh_off = 66 + ib32
  v_add_nc_u32_e32  v10, 74,  v0          ; signs_off = 74 + lane
  v_lshrrev_b32_e32 v39, 3,   v0          ; ib32 >> 1
  v_add_nc_u32_e32  v11, 106, v39         ; sc_off = 106 + (lane >> 3)
  v_and_b32_e32     v9,  3,   v0
  v_lshlrev_b32_e32 v9,  1,   v9          ; qh_sh = 2 * l
  v_and_b32_e32     v41, 1,   v38
  v_lshlrev_b32_e32 v41, 2,   v41         ; sc_sh = (ib32 & 1) * 4
)ASM" + std::string(splitk4 ? "  s_mov_b32         s25, s29\n" : "  s_mov_b32         s25, 0\n") + pfx + R"ASM(qloop:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_b64   v[12:13], v5,  s[34:35]
  global_load_b32   v14,      v40, s[34:35]
)ASM";
    static const char * kRowPtr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    for (int r = 0; r < 4; ++r) {
        char buf[1800];
        std::snprintf(buf, sizeof(buf),
            "  global_load_u16   v16, v6,  %s\n"
            "  global_load_u16   v17, v7,  %s\n"
            "  global_load_u8    v18, v8,  %s\n"
            "  global_load_u8    v19, v10, %s\n"
            "  global_load_u8    v20, v11, %s\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshrrev_b32_e32 v36, v9,  v18\n"
            "  v_and_b32_e32     v37, 1,   v36\n"
            "  v_and_b32_e32     v38, 255, v17\n"
            "  v_lshl_or_b32     v37, v37, 8, v38\n"
            "  v_lshlrev_b32_e32 v37, 2,   v37\n"
            "  v_add_nc_u32_e32  v37, 16384, v37\n"
            "  v_lshrrev_b32_e32 v36, 1,   v36\n"
            "  v_and_b32_e32     v36, 1,   v36\n"
            "  v_lshrrev_b32_e32 v38, 8,   v17\n"
            "  v_lshl_or_b32     v36, v36, 8, v38\n"
            "  v_lshlrev_b32_e32 v36, 2,   v36\n"
            "  v_add_nc_u32_e32  v36, 16384, v36\n"
            "  v_lshlrev_b32_e32 v39, 3,   v19\n"
            "  v_add_nc_u32_e32  v39, 35840, v39\n"
            "  global_load_b32   v28,      v37, s[46:47]\n"
            "  global_load_b32   v29,      v36, s[46:47]\n"
            "  global_load_b64   v[30:31], v39, s[46:47]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_xor_b32_e32     v28, v28, v30\n"
            "  v_and_b32_e32     v30, 0x01010101, v30\n"
            "  v_add_nc_u32_e32  v28, v28, v30\n"
            "  v_xor_b32_e32     v29, v29, v31\n"
            "  v_and_b32_e32     v31, 0x01010101, v31\n"
            "  v_add_nc_u32_e32  v29, v29, v31\n"
            "  v_dot4_i32_iu8    v36, v28, v12, 0   neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v29, v13, v36 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_lshrrev_b32_e32 v37, v41, v20\n"
            "  v_and_b32_e32     v37, 15,  v37\n"
            "  v_lshl_or_b32     v37, v37, 1, 1\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_cvt_f32_f16_e32 v38, v16\n"
            "  v_mul_f32_e32     v37, v38, v37\n"
            "  v_mul_f32_e32     v37, v37, v14\n"
            "  v_fmac_f32_e32    v%d, v37, v36\n",
            kRowPtr[r], kRowPtr[r], kRowPtr[r], kRowPtr[r], kRowPtr[r], r + 1);
        s += buf;
    }
    {
        char a2[384];
        const int km = splitk4 ? 4 : 1;
        std::snprintf(a2, sizeof(a2),
            "  v_add_nc_u32_e32  v6,  %d, v6\n"
            "  v_add_nc_u32_e32  v7,  %d, v7\n"
            "  v_add_nc_u32_e32  v8,  %d, v8\n"
            "  v_add_nc_u32_e32  v10, %d, v10\n"
            "  v_add_nc_u32_e32  v11, %d, v11\n"
            "  v_add_nc_u32_e32  v5,  %d, v5\n"
            "  v_add_nc_u32_e32  v40, %d, v40\n"
            "  s_add_u32         s25, s25, %d\n"
            "  s_branch %sqloop\n\n",
            110 * km, 110 * km, 110 * km, 110 * km, 110 * km, 384 * km, 384 * km, km, pfx.c_str());
        s += a2;
    }
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, 0);
}

static inline void append_mul_mat_w32_iq1_s_dp4a(std::string & s, const char * name,
                                                 bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 44, 52, false, false, 0, true, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 50, 384);
    }
    // block_iq1_s (50 B, 256 elems): d@0 (u16), qs[32]@2, qh[8]@34 (u16)
    s += R"ASM(  v_lshrrev_b32_e32 v36, 1,  v0           ; ib16 = lane >> 1
  v_mul_lo_u32      v37, v36, 24
  v_and_b32_e32     v38, 1,  v0
  v_lshlrev_b32_e32 v38, 3,  v38
  v_add_nc_u32_e32  v5,  v37, v38         ; x_qs_off
  v_add_nc_u32_e32  v40, 16,  v37         ; x_d_off
  v_mov_b32_e32     v6,  0                ; d_off
  v_add_nc_u32_e32  v7,  2,   v0          ; qs_off = 2 + lane
  v_lshrrev_b32_e32 v38, 2,   v0          ; ib = lane >> 2
  v_lshlrev_b32_e32 v38, 1,   v38         ; 2 * ib
  v_add_nc_u32_e32  v8,  34,  v38         ; qh_off = 34 + 2*ib
  v_and_b32_e32     v39, 3,   v0          ; l = lane & 3
  v_mul_lo_u32      v9,  v39, 3           ; qh_sh = 3 * l
)ASM" + std::string(splitk4 ? "  s_mov_b32         s25, s29\n" : "  s_mov_b32         s25, 0\n") + pfx + R"ASM(qloop:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_b64   v[12:13], v5,  s[34:35]
  global_load_b32   v14,      v40, s[34:35]
  global_load_u16   v16,      v6,  s[8:9]
  global_load_u8    v20,      v7,  s[8:9]
  global_load_u16   v24,      v8,  s[8:9]
  global_load_u16   v17,      v6,  s[10:11]
  global_load_u8    v21,      v7,  s[10:11]
  global_load_u16   v25,      v8,  s[10:11]
  global_load_u16   v18,      v6,  s[12:13]
  global_load_u8    v22,      v7,  s[12:13]
  global_load_u16   v26,      v8,  s[12:13]
  global_load_u16   v19,      v6,  s[14:15]
  global_load_u8    v23,      v7,  s[14:15]
  global_load_u16   v27,      v8,  s[14:15]
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v15, 0x01010101, v12, 0   neg_lo:[1,1,0]
  v_dot4_i32_iu8    v15, 0x01010101, v13, v15 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v15, v15
  v_mul_f32_e32     v15, 0x3e000000, v15  ; 0.125f * sum(x_qs[0..7])
)ASM";
    for (int pair = 0; pair < 2; ++pair) {
        int r0 = pair * 2, r1 = r0 + 1;
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  v_lshrrev_b32_e32 v36, v9, v%d\n"
            "  v_and_b32_e32     v36, 7,  v36\n"
            "  v_lshl_or_b32     v36, v36, 8, v%d\n"
            "  v_lshlrev_b32_e32 v36, 3,  v36\n"
            "  v_add_nc_u32_e32  v36, 18432, v36\n"
            "  v_lshrrev_b32_e32 v37, v9, v%d\n"
            "  v_and_b32_e32     v37, 7,  v37\n"
            "  v_lshl_or_b32     v37, v37, 8, v%d\n"
            "  v_lshlrev_b32_e32 v37, 3,  v37\n"
            "  v_add_nc_u32_e32  v37, 18432, v37\n"
            "  global_load_b64   v[28:29], v36, s[46:47]\n"
            "  global_load_b64   v[32:33], v37, s[46:47]\n"
            "  s_waitcnt vmcnt(1)\n"
            "  v_dot4_i32_iu8    v36, v28, v12, 0   neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v29, v13, v36 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_lshlrev_b32_e32 v38, 16, v%d\n"
            "  v_and_b32_e32     v38, 0x80000000, v38\n"
            "  v_xor_b32_e32     v38, v15, v38\n"
            "  v_add_f32_e32     v36, v36, v38\n"
            "  v_bfe_u32         v37, v%d, 12, 3\n"
            "  v_lshl_or_b32     v37, v37, 1, 1\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_cvt_f32_f16_e32 v38, v%d\n"
            "  v_mul_f32_e32     v37, v38, v37\n"
            "  v_mul_f32_e32     v37, v37, v14\n"
            "  v_fmac_f32_e32    v%d, v37, v36\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_dot4_i32_iu8    v36, v32, v12, 0   neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v33, v13, v36 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_lshlrev_b32_e32 v38, 16, v%d\n"
            "  v_and_b32_e32     v38, 0x80000000, v38\n"
            "  v_xor_b32_e32     v38, v15, v38\n"
            "  v_add_f32_e32     v36, v36, v38\n"
            "  v_bfe_u32         v37, v%d, 12, 3\n"
            "  v_lshl_or_b32     v37, v37, 1, 1\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_cvt_f32_f16_e32 v38, v%d\n"
            "  v_mul_f32_e32     v37, v38, v37\n"
            "  v_mul_f32_e32     v37, v37, v14\n"
            "  v_fmac_f32_e32    v%d, v37, v36\n",
            24 + r0, 20 + r0, 24 + r1, 20 + r1,
            24 + r0, 24 + r0, 16 + r0, r0 + 1,
            24 + r1, 24 + r1, 16 + r1, r1 + 1);
        s += buf;
    }
    {
        char a2[320];
        const int km = splitk4 ? 4 : 1;
        std::snprintf(a2, sizeof(a2),
            "  v_add_nc_u32_e32  v6,  %d, v6\n"
            "  v_add_nc_u32_e32  v7,  %d, v7\n"
            "  v_add_nc_u32_e32  v8,  %d, v8\n"
            "  v_add_nc_u32_e32  v5,  %d, v5\n"
            "  v_add_nc_u32_e32  v40, %d, v40\n"
            "  s_add_u32         s25, s25, %d\n"
            "  s_branch %sqloop\n\n",
            50 * km, 50 * km, 50 * km, 384 * km, 384 * km, km, pfx.c_str());
        s += a2;
    }
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, 0);
}

static inline void append_mul_mat_w32_iq1_m_dp4a(std::string & s, const char * name,
                                                 bool is_id, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool splitk4 = wg128;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_prologue(s, pfx, is_id, wg128, 48, 52, false, false, 0, true, splitk4);
    if (splitk4) {
        append_dp4a_splitk4_ptr_offset(s, 56, 384);
    }
    // block_iq1_m (56 B, 256 elems): qs[32]@0, qh[16]@32, scales[8]@48
    s += R"ASM(  v_lshrrev_b32_e32 v36, 1,  v0           ; ib16 = lane >> 1
  v_mul_lo_u32      v37, v36, 24
  v_and_b32_e32     v38, 1,  v0
  v_lshlrev_b32_e32 v38, 3,  v38
  v_add_nc_u32_e32  v5,  v37, v38         ; x_qs_off
  v_add_nc_u32_e32  v40, 16,  v37         ; x_d_off
  v_mov_b32_e32     v6,  v0               ; qs_off = lane
  v_add_nc_u32_e32  v7,  32,  v36         ; qh_off = 32 + (lane >> 1)
  v_mov_b32_e32     v8,  48               ; sc_off = 48
  v_and_b32_e32     v9,  1,   v0
  v_lshlrev_b32_e32 v9,  2,   v9          ; qh_nib_sh = (lane & 1) * 4
  v_lshrrev_b32_e32 v38, 2,   v0          ; ib = lane >> 2 (0..7)
  v_lshrrev_b32_e32 v42, 2,   v38         ; hi_word = ib >> 2 (0 or 1)
  v_and_b32_e32     v39, 2,   v38
  v_lshlrev_b32_e32 v39, 3,   v39         ; (ib & 2) ? 16 : 0
  v_and_b32_e32     v10, 1,   v38
  v_mul_lo_u32      v10, v10, 6           ; 6 * (ib & 1)
  v_add_nc_u32_e32  v41, v39, v10
  v_and_b32_e32     v11, 2,   v0          ; l & 2 (0 or 2)
  v_lshrrev_b32_e32 v11, 1,   v11         ; l >> 1 (0 or 1)
  v_mul_lo_u32      v11, v11, 3           ; 3 * (l >> 1)
  v_add_nc_u32_e32  v41, v41, v11         ; sc_bit_sh
)ASM" + std::string(splitk4 ? "  s_mov_b32         s25, s29\n" : "  s_mov_b32         s25, 0\n") + pfx + R"ASM(qloop:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_b64   v[12:13], v5,  s[34:35]
  global_load_b32   v14,      v40, s[34:35]
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v15, 0x01010101, v12, 0   neg_lo:[1,1,0]
  v_dot4_i32_iu8    v15, 0x01010101, v13, v15 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v15, v15
  v_mul_f32_e32     v15, 0x3e000000, v15  ; 0.125f * sum(x_qs[0..7])
)ASM";
    static const char * kRowPtr[4] = { "s[8:9]", "s[10:11]", "s[12:13]", "s[14:15]" };
    for (int r = 0; r < 4; ++r) {
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  global_load_u8    v16,      v6, %s\n"
            "  global_load_u8    v17,      v7, %s\n"
            "  global_load_b64   v[18:19], v8, %s\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshrrev_b32_e32 v36, v9,  v17\n"
            "  v_and_b32_e32     v37, 7,   v36\n"
            "  v_lshl_or_b32     v37, v37, 8, v16\n"
            "  v_lshlrev_b32_e32 v37, 3,   v37\n"
            "  v_add_nc_u32_e32  v37, 18432, v37\n"
            "  global_load_b64   v[28:29], v37, s[46:47]\n"
            "  v_bfe_u32         v20, v18, 12, 4\n"
            "  v_lshrrev_b32_e32 v21, 24,  v18\n"
            "  v_and_b32_e32     v21, 0x00f0, v21\n"
            "  v_or_b32_e32      v20, v20, v21\n"
            "  v_lshrrev_b32_e32 v21, 4,   v19\n"
            "  v_and_b32_e32     v21, 0x0f00, v21\n"
            "  v_or_b32_e32      v20, v20, v21\n"
            "  v_lshrrev_b32_e32 v21, 16,  v19\n"
            "  v_and_b32_e32     v21, 0xf000, v21\n"
            "  v_or_b32_e32      v20, v20, v21\n"
            "  v_cvt_f32_f16_e32 v20, v20\n"
            "  v_cmp_eq_u32_e32  vcc_lo, 0, v42\n"
            "  v_cndmask_b32_e32 v21, v19, v18, vcc_lo\n"
            "  v_lshrrev_b32_e32 v21, v41, v21\n"
            "  v_and_b32_e32     v21, 7,   v21\n"
            "  v_lshl_or_b32     v21, v21, 1, 1\n"
            "  v_cvt_f32_u32_e32 v21, v21\n"
            "  v_mul_f32_e32     v20, v20, v21\n"
            "  v_mul_f32_e32     v20, v20, v14\n"
            "  v_lshlrev_b32_e32 v38, 28,  v36\n"
            "  v_and_b32_e32     v38, 0x80000000, v38\n"
            "  v_xor_b32_e32     v38, v15, v38\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_dot4_i32_iu8    v36, v28, v12, 0   neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v36, v29, v13, v36 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_add_f32_e32     v36, v36, v38\n"
            "  v_fmac_f32_e32    v%d, v20, v36\n",
            kRowPtr[r], kRowPtr[r], kRowPtr[r], r + 1);
        s += buf;
    }
    {
        char a2[320];
        const int km = splitk4 ? 4 : 1;
        std::snprintf(a2, sizeof(a2),
            "  v_add_nc_u32_e32  v6,  %d, v6\n"
            "  v_add_nc_u32_e32  v7,  %d, v7\n"
            "  v_add_nc_u32_e32  v8,  %d, v8\n"
            "  v_add_nc_u32_e32  v5,  %d, v5\n"
            "  v_add_nc_u32_e32  v40, %d, v40\n"
            "  s_add_u32         s25, s25, %d\n"
            "  s_branch %sqloop\n\n",
            56 * km, 56 * km, 56 * km, 384 * km, 384 * km, km, pfx.c_str());
        s += a2;
    }
    append_dp4a_epilogue(s, pfx, is_id, false, false, splitk4, 0);
}

// =============================================================================
// 21. mul_mat_id_scale_f32: Apply per-tensor / per-expert / per-ch-exp scale_as
//     in-place to dst[N, n_used, n_tok] after GGML_OP_MUL_MAT_ID (src[3]).
//     Grid = { ceil(N/64), n_used, n_tok }, WG = { 64, 1, 1 }, LDS = 0.
// =============================================================================
static inline void append_mul_mat_id_scale_f32(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_scale_f32
  .workgroup_id x y z
  .vgprs 8
  .sgprs 28
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; dst_va, ids_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; scale_va, N, n_used
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_nb1, dst_nb2, ids_nb0, ids_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; scale_nb0, scale_nb1, mode, pad
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 6, v0            ; i0 = wg_x * 64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmids_exit

  ; expert = ids[wg_y, wg_z] -> s25
  s_mul_i32    s26, s3, s18
  s_mul_i32    s27, s4, s19
  s_add_u32    s26, s26, s27
  v_mov_b32_e32 v2, s26
  global_load_b32 v2, v2, s[10:11]
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s25, v2
  s_cmp_lt_i32 s25, 0
  s_cbranch_scc1 .Lmmids_exit

  ; dst_ptr = dst_va + wg_y*dst_nb1 + wg_z*dst_nb2 -> s[8:9]
  s_mul_i32    s26, s3, s16
  s_mul_hi_u32 s27, s3, s16
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27
  s_mul_i32    s26, s4, s17
  s_mul_hi_u32 s27, s4, s17
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27

  v_lshlrev_b32_e32 v2, 2, v1             ; dst byte off = i0 * 4
  global_load_b32   v3, v2, s[8:9]

  s_cmp_eq_u32 s22, 2
  s_cbranch_scc1 .Lmmids_ch
  ; mode 0 (per_tensor) or 1 (per_expert)
  s_mov_b32 s26, 0
  s_cmp_eq_u32 s22, 1
  s_cbranch_scc0 .Lmmids_ld_s
  s_mul_i32 s26, s25, s20
.Lmmids_ld_s:
  v_mov_b32_e32 v4, s26
  global_load_b32 v5, v4, s[12:13]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v3, v3, v5
  global_store_b32 v2, v3, s[8:9]
  s_branch .Lmmids_exit

.Lmmids_ch:
  s_mul_i32    s26, s25, s21
  s_mul_hi_u32 s27, s25, s21
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27
  v_mul_lo_u32 v4, v1, s20
  global_load_b32 v5, v4, s[12:13]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v3, v3, v5
  global_store_b32 v2, v3, s[8:9]

.Lmmids_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 17. flash_attn_sk8_d{128,256,512}: 8-Wave32 (WG=256) Split-KV Register-Resident FlashAttention-2!
//     Interleaved modulo-8 KV bitmask (0x01010101 << wave) gives 8x lower serial KV latency,
//     8x higher GPU occupancy on decode (N_Q=1), and 1 single s_barrier at the very end!
//     Supports DK,DV <= max_d (multiple of 4), F16/F32 K/V, F16 mask, ALiBi, softcap, sinks, rel bias.
static inline void append_flash_attn_sk8(std::string & s, const char * name, int max_d) {
    const std::string pfx = std::string(".L") + name + "_";
    const int n_chunks  = max_d / 128; // 1, 2, or 4
    const int lds_size  = 64 + 7 * max_d * 4; // 3648, 7232, or 14400
    const int vgprs     = 16 + 16 * n_chunks; // 32, 48, or 80
    const int sgprs     = (n_chunks == 1) ? 80 : ((n_chunks == 2) ? 84 : 88);
    const int lds_shift = (n_chunks == 1) ? 9  : ((n_chunks == 2) ? 10 : 11);
    const int q_base    = 16;
    const int o_base    = 16 + 4 * n_chunks;
    const int k_base    = 16 + 8 * n_chunks;
    const int v_base    = 16 + 12 * n_chunks;
    static const int kExecDk[4] = { 72, 78, 80, 82 };
    static const int kExecDv[4] = { 73, 79, 81, 83 };

    char buf[8192];
    std::snprintf(buf, sizeof(buf),
        "\n.kernel %s\n"
        "  .workgroup_id x y z\n"
        "  .vgprs %d\n"
        "  .sgprs %d\n"
        "  .lds %d\n"
        "  .kernarg_size 216\n"
        "  .max_workgroup_size 256\n"
        "  .arg by_value 0 216\n\n"
        "  s_mov_b32         s75, exec_lo\n"
        "  v_lshrrev_b32_e32 v1,  5,  v0          ; wave = tid >> 5 (0..7)\n"
        "  v_readfirstlane_b32 s76, v1            ; s_wave\n"
        "  v_and_b32_e32     v0,  31, v0          ; lane = tid & 31 (0..31)\n"
        "  s_mov_b32         s77, 0x01010101\n"
        "  s_lshl_b32        s77, s77, s76        ; s_wmask = 0x01010101 << wave\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x0      ; q_va, k_va\n"
        "  s_load_b128 s[12:15], s[0:1], 0x10     ; v_va, mask_va\n"
        "  s_load_b128 s[16:19], s[0:1], 0x20     ; sinks_va, dst_va\n"
        "  s_load_b128 s[20:23], s[0:1], 0x30     ; DK, DV, N_Q, N_KV\n"
        "  s_load_b128 s[24:27], s[0:1], 0x40     ; H_Q, gqa_ratio, flags, scale\n"
        "  s_load_b128 s[28:31], s[0:1], 0x50     ; softcap, inv_softcap, m0, m1\n"
        "  s_load_b128 s[32:35], s[0:1], 0x60     ; n_head_log2, q_nb1, q_nb2, q_nb3\n"
        "  s_load_b128 s[36:39], s[0:1], 0x70     ; k_nb1, k_nb2, k_nb3, v_nb1\n"
        "  s_load_b128 s[40:43], s[0:1], 0x80     ; v_nb2, v_nb3, m_nb1, m_nb2\n"
        "  s_load_b128 s[44:47], s[0:1], 0x90     ; m_nb3, m_ne2, m_ne3, dst_nb1\n"
        "  s_load_b128 s[48:51], s[0:1], 0xa0     ; dst_nb2, dst_nb3, sinks_nb0, sinks_nb1\n"
        "  s_load_b64  s[52:53], s[0:1], 0xb0     ; sinks_ne1, pad0\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  s_mov_b32 s54, 0\n"
        "  s_mov_b32 s55, s3\n"
        "%shkv_div:\n"
        "  s_cmp_ge_u32 s55, s25\n"
        "  s_cbranch_scc0 %shkv_done\n"
        "  s_sub_u32 s55, s55, s25\n"
        "  s_add_u32 s54, s54, 1\n"
        "  s_branch %shkv_div\n"
        "%shkv_done:\n"
        "  s_mul_i32    s56, s2, s33\n"
        "  s_mul_hi_u32 s57, s2, s33\n"
        "  s_add_u32    s8,  s8, s56\n"
        "  s_addc_u32   s9,  s9, s57\n"
        "  s_mul_i32    s56, s3, s34\n"
        "  s_mul_hi_u32 s57, s3, s34\n"
        "  s_add_u32    s8,  s8, s56\n"
        "  s_addc_u32   s9,  s9, s57\n"
        "  s_mul_i32    s56, s4, s35\n"
        "  s_mul_hi_u32 s57, s4, s35\n"
        "  s_add_u32    s8,  s8, s56\n"
        "  s_addc_u32   s9,  s9, s57\n"
        "  s_mul_i32    s56, s54, s37\n"
        "  s_mul_hi_u32 s57, s54, s37\n"
        "  s_add_u32    s10, s10, s56\n"
        "  s_addc_u32   s11, s11, s57\n"
        "  s_mul_i32    s56, s4,  s38\n"
        "  s_mul_hi_u32 s57, s4,  s38\n"
        "  s_add_u32    s10, s10, s56\n"
        "  s_addc_u32   s11, s11, s57\n"
        "  s_mul_i32    s56, s54, s40\n"
        "  s_mul_hi_u32 s57, s54, s40\n"
        "  s_add_u32    s12, s12, s56\n"
        "  s_addc_u32   s13, s13, s57\n"
        "  s_mul_i32    s56, s4,  s41\n"
        "  s_mul_hi_u32 s57, s4,  s41\n"
        "  s_add_u32    s12, s12, s56\n"
        "  s_addc_u32   s13, s13, s57\n"
        "  s_mul_i32    s56, s3, s47\n"
        "  s_mul_hi_u32 s57, s3, s47\n"
        "  s_add_u32    s18, s18, s56\n"
        "  s_addc_u32   s19, s19, s57\n"
        "  s_mul_i32    s56, s2, s48\n"
        "  s_mul_hi_u32 s57, s2, s48\n"
        "  s_add_u32    s18, s18, s56\n"
        "  s_addc_u32   s19, s19, s57\n"
        "  s_mul_i32    s56, s4, s49\n"
        "  s_mul_hi_u32 s57, s4, s49\n"
        "  s_add_u32    s18, s18, s56\n"
        "  s_addc_u32   s19, s19, s57\n",
        name, vgprs, sgprs, lds_size,
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += buf;

    std::snprintf(buf, sizeof(buf),
        "  s_and_b32    s63, s26, 4\n"
        "  s_cmp_eq_u32 s63, 0\n"
        "  s_cbranch_scc1 %snomask_ptr\n"
        "  s_mov_b32 s55, s3\n"
        "%sm2mod:\n"
        "  s_cmp_ge_u32 s55, s45\n"
        "  s_cbranch_scc0 %sm2done\n"
        "  s_sub_u32 s55, s55, s45\n"
        "  s_branch %sm2mod\n"
        "%sm2done:\n"
        "  s_mov_b32 s58, s4\n"
        "%sm3mod:\n"
        "  s_cmp_ge_u32 s58, s46\n"
        "  s_cbranch_scc0 %sm3done\n"
        "  s_sub_u32 s58, s58, s46\n"
        "  s_branch %sm3mod\n"
        "%sm3done:\n"
        "  s_mul_i32    s56, s2,  s42\n"
        "  s_mul_hi_u32 s57, s2,  s42\n"
        "  s_add_u32    s14, s14, s56\n"
        "  s_addc_u32   s15, s15, s57\n"
        "  s_mul_i32    s56, s55, s43\n"
        "  s_mul_hi_u32 s57, s55, s43\n"
        "  s_add_u32    s14, s14, s56\n"
        "  s_addc_u32   s15, s15, s57\n"
        "  s_mul_i32    s56, s58, s44\n"
        "  s_mul_hi_u32 s57, s58, s44\n"
        "  s_add_u32    s14, s14, s56\n"
        "  s_addc_u32   s15, s15, s57\n"
        "%snomask_ptr:\n"
        "  v_mov_b32_e32 v6, 0x3f800000\n"
        "  s_and_b32    s56, s26, 32\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %sslope_ok\n"
        "  s_cmp_lt_u32 s3, s32\n"
        "  s_cbranch_scc0 %salibi_hi\n"
        "  s_add_u32         s55, s3, 1\n"
        "  v_mov_b32_e32     v12, s30\n"
        "  s_branch %salibi_pow\n"
        "%salibi_hi:\n"
        "  s_sub_u32         s55, s3, s32\n"
        "  s_lshl_b32        s55, s55, 1\n"
        "  s_add_u32         s55, s55, 1\n"
        "  v_mov_b32_e32     v12, s31\n"
        "%salibi_pow:\n"
        "  v_log_f32_e32     v12, v12\n"
        "  v_cvt_f32_u32_e32 v13, s55\n"
        "  v_mul_f32_e32     v12, v12, v13\n"
        "  v_exp_f32_e32     v6,  v12\n"
        "%sslope_ok:\n"
        "  v_lshlrev_b32_e32 v1, 2, v0\n"
        "  v_lshlrev_b32_e32 v2, 4, v0\n"
        "  v_lshlrev_b32_e32 v3, 3, v0\n"
        "  s_and_b32         s61, s26, 1\n"
        "  s_and_b32         s62, s26, 2\n",
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += buf;

    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_cmp_gt_u32_e32 vcc_lo, s20, v1\n"
                "  s_and_b32        s%d, s75, vcc_lo\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s21, v1\n"
                "  s_and_b32        s%d, s75, vcc_lo\n",
                kExecDk[c], kExecDv[c]);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32 v12, %d, v1\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s20, v12\n"
                "  s_and_b32        s%d, s75, vcc_lo\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s21, v12\n"
                "  s_and_b32        s%d, s75, vcc_lo\n",
                c * 128, kExecDk[c], kExecDv[c]);
        }
        s += buf;
    }

    for (int c = 0; c < n_chunks; ++c) {
        for (int j = 0; j < 4; ++j) {
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n",
                q_base + 4 * c + j, o_base + 4 * c + j);
            s += buf;
        }
    }
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  global_load_b128 v[%d:%d], v2, s[8:9]\n",
                kExecDk[c], q_base + 4 * c, q_base + 4 * c + 3);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  global_load_b128 v[%d:%d], v2, s[8:9] offset:%d\n",
                kExecDk[c], q_base + 4 * c, q_base + 4 * c + 3, c * 512);
        }
        s += buf;
    }
    s += "  s_mov_b32 exec_lo, s75\n"
         "  s_waitcnt vmcnt(0)\n";

    std::snprintf(buf, sizeof(buf),
        "  s_and_b32    s56, s26, 64\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %snobias_ptr\n"
        "  s_load_b64   s[8:9],   s[0:1], 0xb8\n"
        "  s_load_b64   s[42:43], s[0:1], 0xc0\n"
        "  s_load_b128  s[44:47], s[0:1], 0xc8\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mul_i32    s55, s4, s22\n"
        "  s_add_u32    s55, s55, s2\n"
        "  s_mul_i32    s56, s55, s46\n"
        "  s_mul_hi_u32 s57, s55, s46\n"
        "  s_add_u32    s8,  s8,  s56\n"
        "  s_addc_u32   s9,  s9,  s57\n"
        "  s_mul_i32    s56, s3,  s45\n"
        "  s_mul_hi_u32 s57, s3,  s45\n"
        "  s_add_u32    s8,  s8,  s56\n"
        "  s_addc_u32   s9,  s9,  s57\n"
        "  s_mul_i32    s56, s55, s47\n"
        "  s_mul_hi_u32 s57, s55, s47\n"
        "  s_add_u32    s42, s42, s56\n"
        "  s_addc_u32   s43, s43, s57\n"
        "%snobias_ptr:\n"
        "  s_and_b32    s56, s26, 256\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %snokvr_ptr\n"
        "  s_load_b64   s[42:43], s[0:1], 0xb8\n"
        "  s_load_b128  s[44:47], s[0:1], 0xc8\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mov_b32 s55, s4\n"
        "%skvrmod:\n"
        "  s_cmp_ge_u32 s55, s46\n"
        "  s_cbranch_scc0 %skvrdone\n"
        "  s_sub_u32 s55, s55, s46\n"
        "  s_branch %skvrmod\n"
        "%skvrdone:\n"
        "  s_mul_i32    s56, s55, s45\n"
        "  s_mul_hi_u32 s57, s55, s45\n"
        "  s_add_u32    s42, s42, s56\n"
        "  s_addc_u32   s43, s43, s57\n"
        "%snokvr_ptr:\n"
        "  v_mov_b32_e32 v4, 0xff800000\n"
        "  v_mov_b32_e32 v5, 0\n"
        "  s_mov_b32     s60, 0\n\n"
        "%schunk_loop:\n"
        "  s_cmp_lt_u32 s60, s23\n"
        "  s_cbranch_scc0 %safter_kv\n"
        "  s_cmp_eq_u32 s63, 0\n"
        "  s_cbranch_scc0 %sload_mask\n"
        "  v_mov_b32_e32 v11, 0\n"
        "  s_sub_u32    s74, s23, s60\n"
        "  s_cmp_ge_u32 s74, 32\n"
        "  s_cbranch_scc1 %sfull_chunk\n"
        "  s_lshl_b32   s64, 1, s74\n"
        "  s_sub_u32    s64, s64, 1\n"
        "  s_branch %sapply_wmask\n"
        "%sfull_chunk:\n"
        "  s_mov_b32    s64, -1\n"
        "  s_branch %sapply_wmask\n"
        "%sload_mask:\n"
        "  v_add_nc_u32_e32  v12, s60, v0\n"
        "  v_mov_b32_e32     v11, 0xff800000\n"
        "  v_cmp_gt_u32_e32  vcc_lo, s23, v12\n"
        "  s_and_saveexec_b32 s74, vcc_lo\n"
        "  s_cbranch_execz %smask_done\n"
        "  v_lshlrev_b32_e32 v13, 1, v12\n"
        "  global_load_u16   v11, v13, s[14:15]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_cvt_f32_f16_e32 v11, v11\n"
        "  v_mul_f32_e32     v11, v11, v6\n"
        "  s_and_b32    s56, s26, 64\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %smask_done\n"
        "  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v11\n"
        "  s_and_saveexec_b32 s56, vcc_lo\n"
        "  s_cbranch_execz %sbias_mskip\n"
        "  v_lshlrev_b32_e32 v13, 2, v12\n"
        "  global_load_b32   v13, v13, s[42:43]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_cmp_gt_u32_e32  vcc_lo, s44, v13\n"
        "  s_and_saveexec_b32 s57, vcc_lo\n"
        "  s_cbranch_execz %sbias_bskip\n"
        "  v_lshlrev_b32_e32 v13, 2, v13\n"
        "  global_load_b32   v13, v13, s[8:9]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_add_f32_e32     v11, v11, v13\n"
        "%sbias_bskip:\n"
        "  s_mov_b32 exec_lo, s57\n"
        "%sbias_mskip:\n"
        "  s_mov_b32 exec_lo, s56\n"
        "%smask_done:\n"
        "  s_mov_b32 exec_lo, s74\n"
        "  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v11\n"
        "  s_and_b32 s64, s75, vcc_lo\n"
        "%sapply_wmask:\n"
        "  s_and_b32 s64, s64, s77\n\n"
        "%sbit_loop:\n"
        "  s_cmp_eq_u32 s64, 0\n"
        "  s_cbranch_scc1 %snext_chunk\n"
        "  s_ctz_i32_b32  s65, s64\n"
        "  s_sub_u32      s74, s64, 1\n"
        "  s_and_b32      s64, s64, s74\n"
        "  s_add_u32      s66, s60, s65\n"
        "  v_readlane_b32 s67, v11, s65\n"
        "  s_and_b32      s56, s26, 256\n"
        "  s_cmp_eq_u32   s56, 0\n"
        "  s_cbranch_scc1 %skvr_skip\n"
        "  s_lshl_b32     s56, s66, 2\n"
        "  s_load_b32     s66, s[42:43], s56\n"
        "  s_waitcnt      lgkmcnt(0)\n"
        "  s_cmp_lt_u32   s66, 0x80000000\n"
        "  s_cbranch_scc1 %skvr_skip\n"
        "  s_mov_b32      s66, 0\n"
        "%skvr_skip:\n"
        "  s_mul_i32    s56, s66, s36\n"
        "  s_mul_hi_u32 s57, s66, s36\n"
        "  s_add_u32    s68, s10, s56\n"
        "  s_addc_u32   s69, s11, s57\n"
        "  s_mul_i32    s56, s66, s39\n"
        "  s_mul_hi_u32 s57, s66, s39\n"
        "  s_add_u32    s70, s12, s56\n"
        "  s_addc_u32   s71, s13, s57\n",
        pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += buf;

    s += "  s_cmp_eq_u32 s61, 0\n  s_cbranch_scc1 " + pfx + "k_ld_f32\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[68:69]\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 1);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[68:69] offset:%d\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 1, c * 256);
        s += buf;
    }
    s += "  s_branch " + pfx + "v_ld\n" + pfx + "k_ld_f32:\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[68:69]\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 3);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[68:69] offset:%d\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 3, c * 512);
        s += buf;
    }
    s += pfx + "v_ld:\n  s_cmp_eq_u32 s62, 0\n  s_cbranch_scc1 " + pfx + "v_ld_f32\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[70:71]\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 1);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[70:71] offset:%d\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 1, c * 256);
        s += buf;
    }
    s += "  s_branch " + pfx + "kv_wait\n" + pfx + "v_ld_f32:\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[70:71]\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 3);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[70:71] offset:%d\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 3, c * 512);
        s += buf;
    }
    s += pfx + "kv_wait:\n  s_mov_b32 exec_lo, s75\n  s_waitcnt vmcnt(0)\n"
         "  v_mov_b32_e32 v7, 0\n";

    for (int c = 0; c < n_chunks; ++c) {
        const int qr = q_base + 4 * c, kr = k_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  s_mov_b32 exec_lo, s%d\n"
            "  s_cmp_eq_u32 s61, 0\n"
            "  s_cbranch_scc1 %sk%d_mac\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "%sk%d_mac:\n"
            "  %s v7, v%d, v%d\n"
            "  v_fmac_f32_e32 v7, v%d, v%d\n"
            "  v_fmac_f32_e32 v7, v%d, v%d\n"
            "  v_fmac_f32_e32 v7, v%d, v%d\n",
            kExecDk[c], pfx.c_str(), c,
            kr+3, kr+1, kr+2, kr+1, kr+1, kr+0, kr+0, kr+0, kr+1, kr+1, kr+3, kr+3,
            pfx.c_str(), c,
            (c == 0) ? "v_mul_f32_e32 " : "v_fmac_f32_e32", qr+0, kr+0,
            qr+1, kr+1, qr+2, kr+2, qr+3, kr+3);
        s += buf;
    }
    s += "  s_mov_b32 exec_lo, s75\n";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v14, v7 offset:"; s += kSwiz[st]; s += "\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_add_f32_e32 v7, v7, v14\n";
    }
    std::snprintf(buf, sizeof(buf),
        "  v_mul_f32_e32 v7, s27, v7\n"
        "  s_and_b32    s56, s26, 16\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %sno_softcap\n"
        "  v_mul_f32_e32    v7,  s29, v7\n"
        "  v_max_f32_e32    v7,  0xc1200000, v7\n"
        "  v_min_f32_e32    v7,  0x41200000, v7\n"
        "  v_mul_f32_e32    v8,  0x4038aa3b, v7\n"
        "  v_exp_f32_e32    v8,  v8\n"
        "  v_add_f32_e32    v9,  0x3f800000, v8\n"
        "  v_subrev_f32_e32 v8,  0x3f800000, v8\n"
        "  v_rcp_f32_e32    v9,  v9\n"
        "  v_mul_f32_e32    v7,  v8,  v9\n"
        "  v_mul_f32_e32    v7,  s28, v7\n"
        "%sno_softcap:\n"
        "  v_add_f32_e32 v7, s67, v7\n"
        "  v_max_f32_e32 v10, v4, v7\n"
        "  v_sub_f32_e32 v8,  v4, v10\n"
        "  v_mul_f32_e32 v8,  0x3fb8aa3b, v8\n"
        "  v_exp_f32_e32 v8,  v8\n"
        "  v_mov_b32_e32 v15, 0\n"
        "  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v4\n"
        "  v_cndmask_b32_e32 v8, v8, v15, vcc_lo\n"
        "  v_sub_f32_e32 v9,  v7, v10\n"
        "  v_mul_f32_e32 v9,  0x3fb8aa3b, v9\n"
        "  v_exp_f32_e32 v9,  v9\n"
        "  v_mul_f32_e32 v5,  v5, v8\n"
        "  v_add_f32_e32 v5,  v5, v9\n"
        "  v_mov_b32_e32 v4,  v10\n",
        pfx.c_str(), pfx.c_str());
    s += buf;

    for (int c = 0; c < n_chunks; ++c) {
        const int orr = o_base + 4 * c, vr = v_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  s_mov_b32 exec_lo, s%d\n"
            "  s_cmp_eq_u32 s62, 0\n"
            "  s_cbranch_scc1 %sv%d_mac\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "%sv%d_mac:\n"
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n",
            kExecDv[c], pfx.c_str(), c,
            vr+3, vr+1, vr+2, vr+1, vr+1, vr+0, vr+0, vr+0, vr+1, vr+1, vr+3, vr+3,
            pfx.c_str(), c,
            orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3,
            orr+0, vr+0,  orr+1, vr+1,  orr+2, vr+2,  orr+3, vr+3);
        s += buf;
    }
    s += "  s_mov_b32 exec_lo, s75\n  s_branch " + pfx + "bit_loop\n\n"
         + pfx + "next_chunk:\n"
         "  s_add_u32 s60, s60, 32\n"
         "  s_branch " + pfx + "chunk_loop\n\n"
         + pfx + "after_kv:\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s74, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "ms_skip\n"
         "  s_lshl_b32 s56, s76, 2\n"
         "  v_mov_b32_e32 v12, s56\n"
         "  ds_store_b32 v12, v4\n"
         "  ds_store_b32 v12, v5 offset:32\n"
         + pfx + "ms_skip:\n"
         "  s_mov_b32 exec_lo, s75\n"
         "  s_cmp_eq_u32 s76, 0\n"
         "  s_cbranch_scc1 " + pfx + "red_bar\n"
         "  s_sub_u32 s56, s76, 1\n";
    std::snprintf(buf, sizeof(buf),
        "  s_lshl_b32 s56, s56, %d\n"
        "  s_add_u32  s56, s56, 64\n"
        "  v_add_nc_u32_e32 v12, s56, v2\n",
        lds_shift);
    s += buf;
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  ds_store_b128 v12, v[%d:%d]\n", o_base + 4*c, o_base + 4*c + 3);
        else        std::snprintf(buf, sizeof(buf), "  ds_store_b128 v12, v[%d:%d] offset:%d\n", o_base + 4*c, o_base + 4*c + 3, c * 512);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "%sred_bar:\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_cmp_lg_u32 s76, 0\n"
        "  s_cbranch_scc1 %sexit\n"
        "  s_mov_b32 s58, 1\n"
        "  s_mov_b32 s59, 64\n"
        "%smerge_loop:\n"
        "  s_cmp_lt_u32 s58, 8\n"
        "  s_cbranch_scc0 %safter_merge\n"
        "  s_lshl_b32 s56, s58, 2\n"
        "  v_mov_b32_e32 v12, s56\n"
        "  ds_load_b32 v13, v12\n"
        "  ds_load_b32 v14, v12 offset:32\n"
        "  v_add_nc_u32_e32 v12, s59, v2\n",
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += buf;
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  ds_load_b128 v[%d:%d], v12\n", k_base + 4*c, k_base + 4*c + 3);
        else        std::snprintf(buf, sizeof(buf), "  ds_load_b128 v[%d:%d], v12 offset:%d\n", k_base + 4*c, k_base + 4*c + 3, c * 512);
        s += buf;
    }
    s += "  s_waitcnt lgkmcnt(0)\n"
         "  v_max_f32_e32 v10, v4, v13\n"
         "  v_sub_f32_e32 v8,  v4, v10\n"
         "  v_mul_f32_e32 v8,  0x3fb8aa3b, v8\n"
         "  v_exp_f32_e32 v8,  v8\n"
         "  v_mov_b32_e32 v15, 0\n"
         "  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v4\n"
         "  v_cndmask_b32_e32 v8, v8, v15, vcc_lo\n"
         "  v_sub_f32_e32 v9,  v13, v10\n"
         "  v_mul_f32_e32 v9,  0x3fb8aa3b, v9\n"
         "  v_exp_f32_e32 v9,  v9\n"
         "  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v13\n"
         "  v_cndmask_b32_e32 v9, v9, v15, vcc_lo\n"
         "  v_mul_f32_e32  v5, v5, v8\n"
         "  v_fmac_f32_e32 v5, v14, v9\n"
         "  v_mov_b32_e32  v4, v10\n";
    for (int c = 0; c < n_chunks; ++c) {
        const int orr = o_base + 4 * c, kr = k_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_mul_f32_e32  v%d, v%d, v8\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n",
            orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3,
            orr+0, kr+0,  orr+1, kr+1,  orr+2, kr+2,  orr+3, kr+3);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_add_u32 s58, s58, 1\n"
        "  s_add_u32 s59, s59, %d\n"
        "  s_branch %smerge_loop\n\n"
        "%safter_merge:\n"
        "  s_and_b32    s56, s26, 8\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %snormalize\n"
        "  s_mov_b32 s55, s2\n"
        "%ss1mod:\n"
        "  s_cmp_ge_u32 s55, s52\n"
        "  s_cbranch_scc0 %ss1done\n"
        "  s_sub_u32 s55, s55, s52\n"
        "  s_branch %ss1mod\n"
        "%ss1done:\n"
        "  s_mul_i32  s57, s3,  s50\n"
        "  s_mul_i32  s58, s55, s51\n"
        "  s_add_u32  s57, s57, s58\n"
        "  s_load_b32 s59, s[16:17], s57\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_mov_b32_e32 v7, s59\n"
        "  v_max_f32_e32 v10, v4, v7\n"
        "  v_sub_f32_e32 v8,  v4, v10\n"
        "  v_mul_f32_e32 v8,  0x3fb8aa3b, v8\n"
        "  v_exp_f32_e32 v8,  v8\n"
        "  v_mov_b32_e32 v15, 0\n"
        "  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v4\n"
        "  v_cndmask_b32_e32 v8, v8, v15, vcc_lo\n"
        "  v_sub_f32_e32 v9,  v7, v10\n"
        "  v_mul_f32_e32 v9,  0x3fb8aa3b, v9\n"
        "  v_exp_f32_e32 v9,  v9\n"
        "  v_mul_f32_e32 v5,  v5, v8\n"
        "  v_add_f32_e32 v5,  v5, v9\n",
        max_d * 4, pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += buf;
    for (int c = 0; c < n_chunks; ++c) {
        const int orr = o_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32 v%d, v%d, v8\n"
            "  v_mul_f32_e32 v%d, v%d, v8\n"
            "  v_mul_f32_e32 v%d, v%d, v8\n"
            "  v_mul_f32_e32 v%d, v%d, v8\n",
            orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3);
        s += buf;
    }
    s += pfx + "normalize:\n"
         "  v_rcp_f32_e32     v8, v5\n"
         "  v_mov_b32_e32     v15, 0\n"
         "  v_cmp_eq_f32_e32  vcc_lo, 0, v5\n"
         "  v_cndmask_b32_e32 v8, v8, v15, vcc_lo\n";
    for (int c = 0; c < n_chunks; ++c) {
        const int orr = o_base + 4 * c;
        if (c == 0) {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  global_store_b128 v2, v[%d:%d], s[18:19]\n",
                kExecDv[c], orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3, orr+0, orr+3);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  global_store_b128 v2, v[%d:%d], s[18:19] offset:%d\n",
                kExecDv[c], orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3, orr+0, orr+3, c * 512);
        }
        s += buf;
    }
    s += "  s_mov_b32 exec_lo, s75\n" + pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// 17b. flash_attn_q8_d{128,256}: 8-Q-Token Prefill FlashAttention-2 with LDS K/V Sharing + Causal Tile Skip!
//      8 Wave32s (WG=256) each own 1 Q-token (q_idx = wg_x*8 + wave) and cooperatively load
//      8 K/V rows into LDS (F32, 8x less K/V DRAM traffic, 8x less F16->F32 work, 0 split-KV merge!).
//      All-masked KV tiles (e.g. causal upper triangle) skip K/V global loads completely!
//      Grid = { ceil(N_Q/8), H_Q, B }, WG = { 256, 1, 1 }.
static inline void append_flash_attn_q8(std::string & s, const char * name, int max_d) {
    const std::string pfx = std::string(".L") + name + "_";
    const int n_chunks    = max_d / 128; // 1 or 2
    const int k_row_bytes = max_d * 4;   // 512 or 1024
    const int row_shift   = (n_chunks == 1) ? 9 : 10;
    const int sh_v_base   = 8 * k_row_bytes;       // 4096 or 8192
    const int sh_act_off  = 16 * k_row_bytes;      // 8192 or 16384
    const int lds_size    = sh_act_off + 32;       // 8224 or 16416
    const int vgprs       = 16 + 16 * n_chunks;    // 32 or 48
    const int sgprs       = 84;
    const int q_base      = 16;
    const int o_base      = 16 + 4 * n_chunks;
    const int k_base      = 16 + 8 * n_chunks;
    const int v_base      = 16 + 12 * n_chunks;
    static const int kExecDk[2] = { 72, 78 };
    static const int kExecDv[2] = { 73, 79 };

    char buf[8192];
    std::snprintf(buf, sizeof(buf),
        "\n.kernel %s\n"
        "  .workgroup_id x y z\n"
        "  .vgprs %d\n"
        "  .sgprs %d\n"
        "  .lds %d\n"
        "  .kernarg_size 216\n"
        "  .max_workgroup_size 256\n"
        "  .arg by_value 0 216\n\n"
        "  s_mov_b32         s75, exec_lo\n"
        "  v_lshrrev_b32_e32 v1,  5,  v0          ; wave = tid >> 5 (0..7)\n"
        "  v_readfirstlane_b32 s76, v1            ; s_wave\n"
        "  v_and_b32_e32     v0,  31, v0          ; lane = tid & 31 (0..31)\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x0      ; q_va, k_va\n"
        "  s_load_b128 s[12:15], s[0:1], 0x10     ; v_va, mask_va\n"
        "  s_load_b128 s[16:19], s[0:1], 0x20     ; sinks_va, dst_va\n"
        "  s_load_b128 s[20:23], s[0:1], 0x30     ; DK, DV, N_Q, N_KV\n"
        "  s_load_b128 s[24:27], s[0:1], 0x40     ; H_Q, gqa_ratio, flags, scale\n"
        "  s_load_b128 s[28:31], s[0:1], 0x50     ; softcap, inv_softcap, m0, m1\n"
        "  s_load_b128 s[32:35], s[0:1], 0x60     ; n_head_log2, q_nb1, q_nb2, q_nb3\n"
        "  s_load_b128 s[36:39], s[0:1], 0x70     ; k_nb1, k_nb2, k_nb3, v_nb1\n"
        "  s_load_b128 s[40:43], s[0:1], 0x80     ; v_nb2, v_nb3, m_nb1, m_nb2\n"
        "  s_load_b128 s[44:47], s[0:1], 0x90     ; m_nb3, m_ne2, m_ne3, dst_nb1\n"
        "  s_load_b128 s[48:51], s[0:1], 0xa0     ; dst_nb2, dst_nb3, sinks_nb0, sinks_nb1\n"
        "  s_load_b64  s[52:53], s[0:1], 0xb0     ; sinks_ne1, pad0\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  ; q_idx = wg_x * 8 + wave -> s58; q_valid = (q_idx < N_Q) -> s59\n"
        "  s_lshl_b32   s58, s2, 3\n"
        "  s_add_u32    s58, s58, s76\n"
        "  s_mov_b32    s59, 0\n"
        "  s_cmp_lt_u32 s58, s22\n"
        "  s_cbranch_scc0 %sqv_dn\n"
        "  s_mov_b32    s59, 1\n"
        "%sqv_dn:\n"
        "  s_mov_b32 s54, 0\n"
        "  s_mov_b32 s55, s3\n"
        "%shkv_div:\n"
        "  s_cmp_ge_u32 s55, s25\n"
        "  s_cbranch_scc0 %shkv_done\n"
        "  s_sub_u32 s55, s55, s25\n"
        "  s_add_u32 s54, s54, 1\n"
        "  s_branch %shkv_div\n"
        "%shkv_done:\n"
        "  ; K & V base pointers for (h_kv, batch)\n"
        "  s_mul_i32    s56, s54, s37\n"
        "  s_mul_hi_u32 s57, s54, s37\n"
        "  s_add_u32    s10, s10, s56\n"
        "  s_addc_u32   s11, s11, s57\n"
        "  s_mul_i32    s56, s4,  s38\n"
        "  s_mul_hi_u32 s57, s4,  s38\n"
        "  s_add_u32    s10, s10, s56\n"
        "  s_addc_u32   s11, s11, s57\n"
        "  s_mul_i32    s56, s54, s40\n"
        "  s_mul_hi_u32 s57, s54, s40\n"
        "  s_add_u32    s12, s12, s56\n"
        "  s_addc_u32   s13, s13, s57\n"
        "  s_mul_i32    s56, s4,  s41\n"
        "  s_mul_hi_u32 s57, s4,  s41\n"
        "  s_add_u32    s12, s12, s56\n"
        "  s_addc_u32   s13, s13, s57\n"
        "  ; Q & dst pointers for (q_idx, h_q, batch)\n"
        "  s_mul_i32    s56, s58, s33\n"
        "  s_mul_hi_u32 s57, s58, s33\n"
        "  s_add_u32    s8,  s8, s56\n"
        "  s_addc_u32   s9,  s9, s57\n"
        "  s_mul_i32    s56, s3, s34\n"
        "  s_mul_hi_u32 s57, s3, s34\n"
        "  s_add_u32    s8,  s8, s56\n"
        "  s_addc_u32   s9,  s9, s57\n"
        "  s_mul_i32    s56, s4, s35\n"
        "  s_mul_hi_u32 s57, s4, s35\n"
        "  s_add_u32    s8,  s8, s56\n"
        "  s_addc_u32   s9,  s9, s57\n"
        "  s_mul_i32    s56, s3,  s47\n"
        "  s_mul_hi_u32 s57, s3,  s47\n"
        "  s_add_u32    s18, s18, s56\n"
        "  s_addc_u32   s19, s19, s57\n"
        "  s_mul_i32    s56, s58, s48\n"
        "  s_mul_hi_u32 s57, s58, s48\n"
        "  s_add_u32    s18, s18, s56\n"
        "  s_addc_u32   s19, s19, s57\n"
        "  s_mul_i32    s56, s4,  s49\n"
        "  s_mul_hi_u32 s57, s4,  s49\n"
        "  s_add_u32    s18, s18, s56\n"
        "  s_addc_u32   s19, s19, s57\n",
        name, vgprs, sgprs, lds_size,
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += buf;

    std::snprintf(buf, sizeof(buf),
        "  s_and_b32    s63, s26, 4\n"
        "  s_cmp_eq_u32 s63, 0\n"
        "  s_cbranch_scc1 %snomask_ptr\n"
        "  s_mov_b32 s55, s3\n"
        "%sm2mod:\n"
        "  s_cmp_ge_u32 s55, s45\n"
        "  s_cbranch_scc0 %sm2done\n"
        "  s_sub_u32 s55, s55, s45\n"
        "  s_branch %sm2mod\n"
        "%sm2done:\n"
        "  s_mov_b32 s56, s4\n"
        "%sm3mod:\n"
        "  s_cmp_ge_u32 s56, s46\n"
        "  s_cbranch_scc0 %sm3done\n"
        "  s_sub_u32 s56, s56, s46\n"
        "  s_branch %sm3mod\n"
        "%sm3done:\n"
        "  s_mul_i32    s68, s58, s42\n"
        "  s_mul_hi_u32 s69, s58, s42\n"
        "  s_add_u32    s14, s14, s68\n"
        "  s_addc_u32   s15, s15, s69\n"
        "  s_mul_i32    s68, s55, s43\n"
        "  s_mul_hi_u32 s69, s55, s43\n"
        "  s_add_u32    s14, s14, s68\n"
        "  s_addc_u32   s15, s15, s69\n"
        "  s_mul_i32    s68, s56, s44\n"
        "  s_mul_hi_u32 s69, s56, s44\n"
        "  s_add_u32    s14, s14, s68\n"
        "  s_addc_u32   s15, s15, s69\n"
        "%snomask_ptr:\n"
        "  v_mov_b32_e32 v6, 0x3f800000\n"
        "  s_and_b32    s56, s26, 32\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %sslope_ok\n"
        "  s_cmp_lt_u32 s3, s32\n"
        "  s_cbranch_scc0 %salibi_hi\n"
        "  s_add_u32         s55, s3, 1\n"
        "  v_mov_b32_e32     v12, s30\n"
        "  s_branch %salibi_pow\n"
        "%salibi_hi:\n"
        "  s_sub_u32         s55, s3, s32\n"
        "  s_lshl_b32        s55, s55, 1\n"
        "  s_add_u32         s55, s55, 1\n"
        "  v_mov_b32_e32     v12, s31\n"
        "%salibi_pow:\n"
        "  v_log_f32_e32     v12, v12\n"
        "  v_cvt_f32_u32_e32 v13, s55\n"
        "  v_mul_f32_e32     v12, v12, v13\n"
        "  v_exp_f32_e32     v6,  v12\n"
        "%sslope_ok:\n"
        "  v_lshlrev_b32_e32 v1, 2, v0\n"
        "  v_lshlrev_b32_e32 v2, 4, v0\n"
        "  v_lshlrev_b32_e32 v3, 3, v0\n"
        "  s_lshl_b32        s56, s76, %d\n"
        "  v_add_nc_u32_e32  v7, s56, v2          ; lds_w_off = wave * k_row_bytes + lane * 16\n"
        "  s_and_b32         s61, s26, 1\n"
        "  s_and_b32         s62, s26, 2\n",
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        row_shift);
    s += buf;

    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_cmp_gt_u32_e32 vcc_lo, s20, v1\n"
                "  s_and_b32        s%d, s75, vcc_lo\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s21, v1\n"
                "  s_and_b32        s%d, s75, vcc_lo\n",
                kExecDk[c], kExecDv[c]);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32 v12, %d, v1\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s20, v12\n"
                "  s_and_b32        s%d, s75, vcc_lo\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s21, v12\n"
                "  s_and_b32        s%d, s75, vcc_lo\n",
                c * 128, kExecDk[c], kExecDv[c]);
        }
        s += buf;
    }

    for (int c = 0; c < n_chunks; ++c) {
        for (int j = 0; j < 4; ++j) {
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n",
                q_base + 4 * c + j, o_base + 4 * c + j);
            s += buf;
        }
    }
    s += "  s_cmp_eq_u32 s59, 0\n  s_cbranch_scc1 " + pfx + "q_loaded\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  global_load_b128 v[%d:%d], v2, s[8:9]\n",
                kExecDk[c], q_base + 4 * c, q_base + 4 * c + 3);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  global_load_b128 v[%d:%d], v2, s[8:9] offset:%d\n",
                kExecDk[c], q_base + 4 * c, q_base + 4 * c + 3, c * 512);
        }
        s += buf;
    }
    s += "  s_mov_b32 exec_lo, s75\n  s_waitcnt vmcnt(0)\n" + pfx + "q_loaded:\n"
         "  v_mov_b32_e32 v4, 0xff800000\n"
         "  v_mov_b32_e32 v5, 0\n"
         "  s_mov_b32     s60, 0\n\n";

    std::snprintf(buf, sizeof(buf),
        "%stile_loop:\n"
        "  s_cmp_lt_u32 s60, s23\n"
        "  s_cbranch_scc0 %safter_kv\n"
        "  ; Build 8-bit s_act (s64) for this wave's q_idx over kv_base..kv_base+7\n"
        "  s_mov_b32 s64, 0\n"
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %sact_store\n"
        "  s_cmp_eq_u32 s63, 0\n"
        "  s_cbranch_scc0 %sload_mask\n"
        "  v_mov_b32_e32 v11, 0\n"
        "  s_sub_u32    s74, s23, s60\n"
        "  s_cmp_ge_u32 s74, 8\n"
        "  s_cbranch_scc1 %sfull_tile\n"
        "  s_lshl_b32   s64, 1, s74\n"
        "  s_sub_u32    s64, s64, 1\n"
        "  s_branch %sact_store\n"
        "%sfull_tile:\n"
        "  s_mov_b32    s64, 255\n"
        "  s_branch %sact_store\n"
        "%sload_mask:\n"
        "  v_add_nc_u32_e32  v12, s60, v0\n"
        "  v_mov_b32_e32     v11, 0xff800000\n"
        "  v_cmp_gt_u32_e32  vcc_lo, 8, v0\n"
        "  s_mov_b32         s56, vcc_lo\n"
        "  v_cmp_gt_u32_e32  vcc_lo, s23, v12\n"
        "  s_and_b32         s56, s56, vcc_lo\n"
        "  s_and_saveexec_b32 s74, s56\n"
        "  s_cbranch_execz %smask_dn\n"
        "  v_lshlrev_b32_e32 v13, 1, v12\n"
        "  global_load_u16   v11, v13, s[14:15]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_cvt_f32_f16_e32 v11, v11\n"
        "  v_mul_f32_e32     v11, v11, v6\n"
        "%smask_dn:\n"
        "  s_mov_b32 exec_lo, s74\n"
        "  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v11\n"
        "  s_and_b32 s64, vcc_lo, 255\n"
        "%sact_store:\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
        "  s_and_saveexec_b32 s74, vcc_lo\n"
        "  s_cbranch_execz %sact_st_dn\n"
        "  s_lshl_b32    s56, s76, 2\n"
        "  v_mov_b32_e32 v12, s56\n"
        "  v_mov_b32_e32 v13, s64\n"
        "  ds_store_b32  v12, v13 offset:%d\n"
        "%sact_st_dn:\n"
        "  s_mov_b32 exec_lo, s74\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  ; Reduce s_any = OR(sh_act[0..7]) uniformly across all 8 waves!\n"
        "  v_mov_b32_e32 v10, 0\n"
        "  ds_load_b128  v[12:15], v10 offset:%d\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_or_b32_e32  v8,  v12, v13\n"
        "  v_or_b32_e32  v9,  v14, v15\n"
        "  v_or_b32_e32  v8,  v8,  v9\n"
        "  ds_load_b128  v[12:15], v10 offset:%d\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_or_b32_e32  v9,  v12, v13\n"
        "  v_or_b32_e32  v10, v14, v15\n"
        "  v_or_b32_e32  v9,  v9,  v10\n"
        "  v_or_b32_e32  v8,  v8,  v9\n"
        "  v_readfirstlane_b32 s66, v8\n"
        "  s_cmp_eq_u32 s66, 0\n"
        "  s_cbranch_scc1 %snext_tile\n\n"
        "  ; Cooperative load: wave w loads K[kv_base+w] and V[kv_base+w] iff bit w of s_any is set!\n"
        "  s_lshr_b32   s56, s66, s76\n"
        "  s_and_b32    s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %skv_ld_skip\n"
        "  s_add_u32    s55, s60, s76\n"
        "  s_mul_i32    s56, s55, s36\n"
        "  s_mul_hi_u32 s57, s55, s36\n"
        "  s_add_u32    s68, s10, s56\n"
        "  s_addc_u32   s69, s11, s57\n"
        "  s_mul_i32    s56, s55, s39\n"
        "  s_mul_hi_u32 s57, s55, s39\n"
        "  s_add_u32    s70, s12, s56\n"
        "  s_addc_u32   s71, s13, s57\n",
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), sh_act_off, pfx.c_str(),
        sh_act_off, sh_act_off + 16, pfx.c_str(), pfx.c_str());
    s += buf;

    for (int c = 0; c < n_chunks; ++c) {
        for (int j = 0; j < 4; ++j) {
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n",
                k_base + 4 * c + j, v_base + 4 * c + j);
            s += buf;
        }
    }
    s += "  s_cmp_eq_u32 s61, 0\n  s_cbranch_scc1 " + pfx + "k_ld_f32\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[68:69]\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 1);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[68:69] offset:%d\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 1, c * 256);
        s += buf;
    }
    s += "  s_branch " + pfx + "v_ld\n" + pfx + "k_ld_f32:\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[68:69]\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 3);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[68:69] offset:%d\n", kExecDk[c], k_base + 4*c, k_base + 4*c + 3, c * 512);
        s += buf;
    }
    s += pfx + "v_ld:\n  s_cmp_eq_u32 s62, 0\n  s_cbranch_scc1 " + pfx + "v_ld_f32\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[70:71]\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 1);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b64 v[%d:%d], v3, s[70:71] offset:%d\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 1, c * 256);
        s += buf;
    }
    s += "  s_branch " + pfx + "kv_wait\n" + pfx + "v_ld_f32:\n";
    for (int c = 0; c < n_chunks; ++c) {
        if (c == 0) std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[70:71]\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 3);
        else        std::snprintf(buf, sizeof(buf), "  s_mov_b32 exec_lo, s%d\n  global_load_b128 v[%d:%d], v2, s[70:71] offset:%d\n", kExecDv[c], v_base + 4*c, v_base + 4*c + 3, c * 512);
        s += buf;
    }
    s += pfx + "kv_wait:\n  s_mov_b32 exec_lo, s75\n  s_waitcnt vmcnt(0)\n";
    for (int c = 0; c < n_chunks; ++c) {
        const int kr = k_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_eq_u32 s61, 0\n"
            "  s_cbranch_scc1 %sk%d_st\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "%sk%d_st:\n"
            "  ds_store_b128 v7, v[%d:%d] offset:%d\n",
            pfx.c_str(), c,
            kr+3, kr+1, kr+2, kr+1, kr+1, kr+0, kr+0, kr+0, kr+1, kr+1, kr+3, kr+3,
            pfx.c_str(), c, kr, kr + 3, c * 512);
        s += buf;
    }
    for (int c = 0; c < n_chunks; ++c) {
        const int vr = v_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_eq_u32 s62, 0\n"
            "  s_cbranch_scc1 %sv%d_st\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "%sv%d_st:\n"
            "  ds_store_b128 v7, v[%d:%d] offset:%d\n",
            pfx.c_str(), c,
            vr+3, vr+1, vr+2, vr+1, vr+1, vr+0, vr+0, vr+0, vr+1, vr+1, vr+3, vr+3,
            pfx.c_str(), c, vr, vr + 3, sh_v_base + c * 512);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "%skv_ld_skip:\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n\n"
        "%sbit_loop:\n"
        "  s_cmp_eq_u32 s64, 0\n"
        "  s_cbranch_scc1 %stile_bar\n"
        "  s_ctz_i32_b32  s65, s64\n"
        "  s_sub_u32      s74, s64, 1\n"
        "  s_and_b32      s64, s64, s74\n"
        "  v_readlane_b32 s67, v11, s65\n"
        "  s_lshl_b32     s56, s65, %d\n"
        "  v_add_nc_u32_e32 v12, s56, v2\n",
        pfx.c_str(), pfx.c_str(), pfx.c_str(), row_shift);
    s += buf;

    for (int c = 0; c < n_chunks; ++c) {
        std::snprintf(buf, sizeof(buf), "  ds_load_b128 v[%d:%d], v12 offset:%d\n",
                      k_base + 4*c, k_base + 4*c + 3, c * 512);
        s += buf;
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    for (int c = 0; c < n_chunks; ++c) {
        const int qr = q_base + 4 * c, kr = k_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  %s v8, v%d, v%d\n"
            "  v_fmac_f32_e32 v8, v%d, v%d\n"
            "  v_fmac_f32_e32 v8, v%d, v%d\n"
            "  v_fmac_f32_e32 v8, v%d, v%d\n",
            (c == 0) ? "v_mul_f32_e32 " : "v_fmac_f32_e32",
            qr+0, kr+0, qr+1, kr+1, qr+2, kr+2, qr+3, kr+3);
        s += buf;
    }
    static const char * kSwizQ8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v14, v8 offset:"; s += kSwizQ8[st]; s += "\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_add_f32_e32 v8, v8, v14\n";
    }
    // Issue V LDS loads BEFORE online softmax exp2 so LDS latency is 100% hidden!
    for (int c = 0; c < n_chunks; ++c) {
        std::snprintf(buf, sizeof(buf), "  ds_load_b128 v[%d:%d], v12 offset:%d\n",
                      v_base + 4*c, v_base + 4*c + 3, sh_v_base + c * 512);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  v_mul_f32_e32 v8, s27, v8\n"
        "  s_and_b32    s56, s26, 16\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %sno_softcap\n"
        "  v_mul_f32_e32    v8,  s29, v8\n"
        "  v_max_f32_e32    v8,  0xc1200000, v8\n"
        "  v_min_f32_e32    v8,  0x41200000, v8\n"
        "  v_mul_f32_e32    v9,  0x4038aa3b, v8\n"
        "  v_exp_f32_e32    v9,  v9\n"
        "  v_add_f32_e32    v10, 0x3f800000, v9\n"
        "  v_subrev_f32_e32 v9,  0x3f800000, v9\n"
        "  v_rcp_f32_e32    v10, v10\n"
        "  v_mul_f32_e32    v8,  v9,  v10\n"
        "  v_mul_f32_e32    v8,  s28, v8\n"
        "%sno_softcap:\n"
        "  v_add_f32_e32 v8, s67, v8\n"
        "  v_max_f32_e32 v10, v4, v8\n"
        "  v_sub_f32_e32 v13, v4, v10\n"
        "  v_mul_f32_e32 v13, 0x3fb8aa3b, v13\n"
        "  v_exp_f32_e32 v13, v13\n"
        "  v_mov_b32_e32 v15, 0\n"
        "  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v4\n"
        "  v_cndmask_b32_e32 v13, v13, v15, vcc_lo\n"
        "  v_sub_f32_e32 v9,  v8, v10\n"
        "  v_mul_f32_e32 v9,  0x3fb8aa3b, v9\n"
        "  v_exp_f32_e32 v9,  v9\n"
        "  v_mul_f32_e32 v5,  v5, v13\n"
        "  v_add_f32_e32 v5,  v5, v9\n"
        "  v_mov_b32_e32 v4,  v10\n"
        "  s_waitcnt lgkmcnt(0)\n",
        pfx.c_str(), pfx.c_str());
    s += buf;

    for (int c = 0; c < n_chunks; ++c) {
        const int orr = o_base + 4 * c, vr = v_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32  v%d, v%d, v13\n"
            "  v_mul_f32_e32  v%d, v%d, v13\n"
            "  v_mul_f32_e32  v%d, v%d, v13\n"
            "  v_mul_f32_e32  v%d, v%d, v13\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n"
            "  v_fmac_f32_e32 v%d, v9,  v%d\n",
            orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3,
            orr+0, vr+0,  orr+1, vr+1,  orr+2, vr+2,  orr+3, vr+3);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_branch %sbit_loop\n\n"
        "%stile_bar:\n"
        "  s_barrier\n"
        "%snext_tile:\n"
        "  s_add_u32 s60, s60, 8\n"
        "  s_branch %stile_loop\n\n"
        "%safter_kv:\n"
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %sexit\n"
        "  s_and_b32    s56, s26, 8\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 %snormalize\n"
        "  s_mov_b32 s55, s58\n"
        "%ss1mod:\n"
        "  s_cmp_ge_u32 s55, s52\n"
        "  s_cbranch_scc0 %ss1done\n"
        "  s_sub_u32 s55, s55, s52\n"
        "  s_branch %ss1mod\n"
        "%ss1done:\n"
        "  s_mul_i32  s57, s3,  s50\n"
        "  s_mul_i32  s68, s55, s51\n"
        "  s_add_u32  s57, s57, s68\n"
        "  s_load_b32 s69, s[16:17], s57\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_mov_b32_e32 v8, s69\n"
        "  v_max_f32_e32 v10, v4, v8\n"
        "  v_sub_f32_e32 v13, v4, v10\n"
        "  v_mul_f32_e32 v13, 0x3fb8aa3b, v13\n"
        "  v_exp_f32_e32 v13, v13\n"
        "  v_mov_b32_e32 v15, 0\n"
        "  v_cmp_eq_u32_e32  vcc_lo, 0xff800000, v4\n"
        "  v_cndmask_b32_e32 v13, v13, v15, vcc_lo\n"
        "  v_sub_f32_e32 v9,  v8, v10\n"
        "  v_mul_f32_e32 v9,  0x3fb8aa3b, v9\n"
        "  v_exp_f32_e32 v9,  v9\n"
        "  v_mul_f32_e32 v5,  v5, v13\n"
        "  v_add_f32_e32 v5,  v5, v9\n",
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(),
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += buf;
    for (int c = 0; c < n_chunks; ++c) {
        const int orr = o_base + 4 * c;
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32 v%d, v%d, v13\n"
            "  v_mul_f32_e32 v%d, v%d, v13\n"
            "  v_mul_f32_e32 v%d, v%d, v13\n"
            "  v_mul_f32_e32 v%d, v%d, v13\n",
            orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3);
        s += buf;
    }
    s += pfx + "normalize:\n"
         "  v_rcp_f32_e32     v8, v5\n"
         "  v_mov_b32_e32     v15, 0\n"
         "  v_cmp_eq_f32_e32  vcc_lo, 0, v5\n"
         "  v_cndmask_b32_e32 v8, v8, v15, vcc_lo\n";
    for (int c = 0; c < n_chunks; ++c) {
        const int orr = o_base + 4 * c;
        if (c == 0) {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  global_store_b128 v2, v[%d:%d], s[18:19]\n",
                kExecDv[c], orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3, orr+0, orr+3);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  s_mov_b32 exec_lo, s%d\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  v_mul_f32_e32 v%d, v%d, v8\n"
                "  global_store_b128 v2, v[%d:%d], s[18:19] offset:%d\n",
                kExecDv[c], orr+0, orr+0, orr+1, orr+1, orr+2, orr+2, orr+3, orr+3, orr+0, orr+3, c * 512);
        }
        s += buf;
    }
    s += "  s_mov_b32 exec_lo, s75\n" + pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// 18. rms_norm_scale_w32_f32: Zero-LDS 1-Wave32 RMSNorm [+ scalar SCALE] for ne0 == 128 or 256!
//     Fuses GDN L2-norm (RMS_NORM + SCALE) on Qwen3.6/Qwen3.5/Qwen4 and accelerates gemma-4 V-norm!
//     Grid = { ne1, ne2, 1 }, WG = { 32, 1, 1 }, LDS = 0.
static inline void append_rms_norm_scale_w32_f32(std::string & s) {
    s += R"ASM(
.kernel rms_norm_scale_w32_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 28
  .lds 0
  .kernarg_size 48
  .max_workgroup_size 32
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0, nb01, nb1, eps
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb02, nb2, scale, pad
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s16, s3, s12
  s_mul_hi_u32 s17, s3, s12
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s2, s9
  s_mul_hi_u32 s17, s2, s9
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17

  s_mul_i32    s16, s3, s13
  s_mul_hi_u32 s17, s3, s13
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17
  s_mul_i32    s16, s2, s10
  s_mul_hi_u32 s17, s2, s10
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17

  v_lshlrev_b32_e32 v1, 4, v0             ; lane * 16 B
  global_load_b128  v[4:7], v1, s[4:5] slc
  s_cmp_eq_u32 s8, 256
  s_cbranch_scc1 .Lrnsw_256

  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v2, v4, v4
  v_mul_f32_e32  v3, v5, v5
  v_fmac_f32_e32 v2, v6, v6
  v_fmac_f32_e32 v3, v7, v7
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  v_mul_f32_e32  v2, 0x3c000000, v2       ; * (1/128)
  v_add_f32_e32  v2, s11, v2
  v_rsq_f32_e32  v2, v2
  v_mul_f32_e32  v2, s14, v2              ; inv_rms * scale
  v_mul_f32_e32  v4, v4, v2
  v_mul_f32_e32  v5, v5, v2
  v_mul_f32_e32  v6, v6, v2
  v_mul_f32_e32  v7, v7, v2
  global_store_b128 v1, v[4:7], s[6:7] slc
  s_endpgm

.Lrnsw_256:
  global_load_b128 v[8:11], v1, s[4:5] offset:512 slc
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v2, v4,  v4
  v_mul_f32_e32  v3, v5,  v5
  v_fmac_f32_e32 v2, v6,  v6
  v_fmac_f32_e32 v3, v7,  v7
  v_fmac_f32_e32 v2, v8,  v8
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v2, v10, v10
  v_fmac_f32_e32 v3, v11, v11
  v_add_f32_e32  v2, v2,  v3
  ds_swizzle_b32 v3, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  ds_swizzle_b32 v3, v2 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v2, v2, v3
  v_mul_f32_e32  v2, 0x3b800000, v2       ; * (1/256)
  v_add_f32_e32  v2, s11, v2
  v_rsq_f32_e32  v2, v2
  v_mul_f32_e32  v2, s14, v2
  v_mul_f32_e32  v4,  v4,  v2
  v_mul_f32_e32  v5,  v5,  v2
  v_mul_f32_e32  v6,  v6,  v2
  v_mul_f32_e32  v7,  v7,  v2
  v_mul_f32_e32  v8,  v8,  v2
  v_mul_f32_e32  v9,  v9,  v2
  v_mul_f32_e32  v10, v10, v2
  v_mul_f32_e32  v11, v11, v2
  global_store_b128 v1, v[4:7],  s[6:7] slc
  global_store_b128 v1, v[8:11], s[6:7] offset:512 slc
  s_endpgm
.end_kernel
)ASM";
}

// 19. rms_norm_rope_d{128,256}: Zero-LDS 1-Wave32 fused RMS_NORM + MUL + NEOX ROPE [+ SET_ROWS]!
//     Eliminates 72-128 Q/K launches+barriers on Qwen3-8B/14B/32B & 50 on gemma-4-26B!
//     Grid = { ne1 (n_heads), ne2 (n_tok), 1 }, WG = { 32, 1, 1 }, LDS = 0.
static inline void append_rms_norm_rope_w32(std::string & s, const char * name, int D) {
    const std::string pfx = std::string(".L") + name + "_";
    const int P = D / 64; // 2 (D=128) or 4 (D=256)
    const int xlo = 4;
    const int xhi = 4 + P;
    const int wlo = 4 + 2 * P;
    const int whi = 4 + 3 * P;
    const int sc  = 4 + 4 * P; // scratch: sc+0..sc+7
    const int vgprs = sc + 8;  // 20 (D=128) or 28 (D=256)
    const char * inv_d_hex = (D == 128) ? "0x3c000000" : "0x3b800000";

    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        "\n.kernel %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs %d\n"
        "  .sgprs 44\n"
        "  .lds 0\n"
        "  .kernarg_size 112\n"
        "  .max_workgroup_size 32\n"
        "  .arg by_value 0 112\n\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x0      ; src_va, w_va\n"
        "  s_load_b128 s[12:15], s[0:1], 0x10     ; pos_va, ff_va\n"
        "  s_load_b128 s[16:19], s[0:1], 0x20     ; dst_va, row_ids_va\n"
        "  s_load_b128 s[20:23], s[0:1], 0x30     ; nb01, nb02, nb1, nb2\n"
        "  s_load_b128 s[24:27], s[0:1], 0x40     ; row_ids_nb0, eps, log2_theta_scale, freq_scale\n"
        "  s_load_b128 s[28:31], s[0:1], 0x50     ; mscale, dst_type, w_nb1, w_nb2\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  ; src_va += s2*nb01 + s3*nb02\n"
        "  s_mul_i32    s32, s2, s20\n"
        "  s_mul_hi_u32 s33, s2, s20\n"
        "  s_add_u32    s8,  s8, s32\n"
        "  s_addc_u32   s9,  s9, s33\n"
        "  s_mul_i32    s32, s3, s21\n"
        "  s_mul_hi_u32 s33, s3, s21\n"
        "  s_add_u32    s8,  s8, s32\n"
        "  s_addc_u32   s9,  s9, s33\n"
        "  ; w_va += s2*w_nb1 + s3*w_nb2\n"
        "  s_mul_i32    s32, s2, s30\n"
        "  s_mul_hi_u32 s33, s2, s30\n"
        "  s_add_u32    s10, s10, s32\n"
        "  s_addc_u32   s11, s11, s33\n"
        "  s_mul_i32    s32, s3, s31\n"
        "  s_mul_hi_u32 s33, s3, s31\n"
        "  s_add_u32    s10, s10, s32\n"
        "  s_addc_u32   s11, s11, s33\n"
        "  ; pos = *(int32*)(pos_va + s3*4) -> s35\n"
        "  s_lshl_b32   s32, s3, 2\n"
        "  s_load_b32   s35, s[12:13], s32\n"
        "  ; dst_tok = (row_ids_va != 0) ? *(uint32*)(row_ids_va + s3*row_ids_nb0) : s3 -> s34\n"
        "  s_mov_b32    s34, s3\n"
        "  s_or_b32     s32, s18, s19\n"
        "  s_cmp_eq_u32 s32, 0\n"
        "  s_cbranch_scc1 %sdst_idx_ok\n"
        "  s_mul_i32    s32, s3, s24\n"
        "  s_load_b32   s34, s[18:19], s32\n"
        "%sdst_idx_ok:\n"
        "  s_or_b32     s36, s14, s15             ; has_ff\n"
        "  v_lshlrev_b32_e32 v1, 2, v0            ; lane * 4\n"
        "  v_lshlrev_b32_e32 v2, 1, v0            ; lane * 2\n",
        name, vgprs, pfx.c_str(), pfx.c_str());
    s += buf;

    for (int p = 0; p < P; ++p) {
        const int off_lo = p * 128;
        const int off_hi = D * 2 + p * 128;
        if (off_lo == 0) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32 v%d, v1, s[8:9]\n"
                "  global_load_b32 v%d, v1, s[8:9] offset:%d\n"
                "  global_load_b32 v%d, v1, s[10:11]\n"
                "  global_load_b32 v%d, v1, s[10:11] offset:%d\n",
                xlo + p, xhi + p, off_hi, wlo + p, whi + p, off_hi);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32 v%d, v1, s[8:9] offset:%d\n"
                "  global_load_b32 v%d, v1, s[8:9] offset:%d\n"
                "  global_load_b32 v%d, v1, s[10:11] offset:%d\n"
                "  global_load_b32 v%d, v1, s[10:11] offset:%d\n",
                xlo + p, off_lo, xhi + p, off_hi, wlo + p, off_lo, whi + p, off_hi);
        }
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mul_i32    s32, s2,  s22\n"
        "  s_mul_hi_u32 s33, s2,  s22\n"
        "  s_add_u32    s16, s16, s32\n"
        "  s_addc_u32   s17, s17, s33\n"
        "  s_mul_i32    s32, s34, s23\n"
        "  s_mul_hi_u32 s33, s34, s23\n"
        "  s_add_u32    s16, s16, s32\n"
        "  s_addc_u32   s17, s17, s33\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_mul_f32_e32 v%d, v%d, v%d\n",
        sc, xlo, xlo);
    s += buf;
    for (int p = 0; p < P; ++p) {
        if (p > 0) {
            std::snprintf(buf, sizeof(buf), "  v_fmac_f32_e32 v%d, v%d, v%d\n", sc, xlo + p, xlo + p);
            s += buf;
        }
        std::snprintf(buf, sizeof(buf), "  v_fmac_f32_e32 v%d, v%d, v%d\n", sc, xhi + p, xhi + p);
        s += buf;
    }
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32  v%d, v%d, v%d\n",
            sc + 1, sc, kSwiz[st], sc, sc, sc + 1);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  v_mul_f32_e32     v%d, %s, v%d\n"
        "  v_add_f32_e32     v%d, s25, v%d\n"
        "  v_rsq_f32_e32     v%d, v%d\n"
        "  v_cvt_f32_i32_e32 v%d, s35             ; (float)pos\n",
        sc, inv_d_hex, sc, sc, sc, sc, sc, sc + 1);
    s += buf;

    for (int p = 0; p < P; ++p) {
        const int off_lo   = p * 128;
        const int off_hi   = D * 2 + p * 128;
        const int off_lo16 = p * 64;
        const int off_hi16 = D + p * 64;
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  %s\n"
            "  v_cvt_f32_u32_e32 v%d, v%d\n"
            "  v_mul_f32_e32     v%d, s26, v%d\n"
            "  v_exp_f32_e32     v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  s_cmp_eq_u32 s36, 0\n"
            "  s_cbranch_scc1 %snoff_%d\n"
            "  global_load_b32   v%d, v1, s[14:15]%s\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_rcp_f32_e32     v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "%snoff_%d:\n"
            "  v_mul_f32_e32     v%d, s27, v%d\n"
            "  v_mul_f32_e32     v%d, 0x3e22f983, v%d\n"
            "  v_fract_f32_e32   v%d, v%d\n"
            "  v_cos_f32_e32     v%d, v%d\n"
            "  v_sin_f32_e32     v%d, v%d\n"
            "  v_mul_f32_e32     v%d, s28, v%d\n"
            "  v_mul_f32_e32     v%d, s28, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_sub_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v%d, v%d\n"
            "  s_cmp_eq_u32 s29, 0\n"
            "  s_cbranch_scc0 %sst16_%d\n"
            "  global_store_b32  v1, v%d, s[16:17]%s\n"
            "  global_store_b32  v1, v%d, s[16:17] offset:%d\n"
            "  s_branch %sstdone_%d\n"
            "%sst16_%d:\n"
            "  s_cmp_eq_u32 s29, 1\n"
            "  s_cbranch_scc0 %sstbf_%d\n"
            "  v_cvt_f16_f32_e32 v%d, v%d\n"
            "  v_cvt_f16_f32_e32 v%d, v%d\n"
            "  global_store_b16  v2, v%d, s[16:17]%s\n"
            "  global_store_b16  v2, v%d, s[16:17] offset:%d\n"
            "  s_branch %sstdone_%d\n"
            "%sstbf_%d:\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_and_b32_e32     v%d, 1,  v%d\n"
            "  v_add_nc_u32_e32  v%d, 0x7fff, v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_and_b32_e32     v%d, 1,  v%d\n"
            "  v_add_nc_u32_e32  v%d, 0x7fff, v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  global_store_b16  v2, v%d, s[16:17]%s\n"
            "  global_store_b16  v2, v%d, s[16:17] offset:%d\n"
            "%sstdone_%d:\n",
            xlo+p, xlo+p, sc, xhi+p, xhi+p, sc,
            xlo+p, xlo+p, wlo+p, xhi+p, xhi+p, whi+p,
            (p == 0) ? ("v_mov_b32_e32     v" + std::to_string(sc+2) + ", v0").c_str()
                     : ("v_add_nc_u32_e32  v" + std::to_string(sc+2) + ", " + std::to_string(p*32) + ", v0").c_str(),
            sc+2, sc+2,
            sc+2, sc+2,
            sc+2, sc+2,
            sc+2, sc+1, sc+2,
            pfx.c_str(), p,
            sc+3, (off_lo == 0) ? "" : (" offset:" + std::to_string(off_lo)).c_str(),
            sc+3, sc+3,
            sc+2, sc+2, sc+3,
            pfx.c_str(), p,
            sc+2, sc+2,
            sc+2, sc+2,
            sc+2, sc+2,
            sc+3, sc+2,
            sc+4, sc+2,
            sc+3, sc+3,
            sc+4, sc+4,
            sc+5, xlo+p, sc+3,
            sc+6, xhi+p, sc+4,
            sc+5, sc+5, sc+6,
            sc+6, xlo+p, sc+4,
            sc+6, xhi+p, sc+3,
            pfx.c_str(), p,
            sc+5, (off_lo == 0) ? "" : (" offset:" + std::to_string(off_lo)).c_str(),
            sc+6, off_hi,
            pfx.c_str(), p,
            pfx.c_str(), p,
            pfx.c_str(), p,
            sc+5, sc+5, sc+6, sc+6,
            sc+5, (off_lo16 == 0) ? "" : (" offset:" + std::to_string(off_lo16)).c_str(),
            sc+6, off_hi16,
            pfx.c_str(), p,
            pfx.c_str(), p,
            sc+7, sc+5, sc+7, sc+7, sc+7, sc+7, sc+5, sc+5, sc+7, sc+5, sc+5,
            sc+7, sc+6, sc+7, sc+7, sc+7, sc+7, sc+6, sc+6, sc+7, sc+6, sc+6,
            sc+5, (off_lo16 == 0) ? "" : (" offset:" + std::to_string(off_lo16)).c_str(),
            sc+6, off_hi16,
            pfx.c_str(), p);
        s += buf;
    }
    s += "  s_endpgm\n.end_kernel\n";
}

// Partial-RoPE (n_dims=64) NEOX / IMROPE fused RMS_NORM + MUL + ROPE [+ SET_ROWS] for D=128/256!
// Eliminates 40 rope_f32 launches + 40 barriers on Qwen4 (Qcur/Kcur/indexer_q/indexer_k)!
// Uses ka_rms_norm_rope_t (112 B): pad0=ne2, pad1=sec0, pad2=sec1, pad3=sec2|(mode<<16).
static inline void append_rms_norm_rope_p64_w32(std::string & s, const char * name, int D) {
    const std::string pfx = std::string(".L") + name + "_";
    const int P = D / 64; // 2 (D=128) or 4 (D=256)
    const int xlo = 4;
    const int xhi = 4 + P;
    const int wlo = 4 + 2 * P;
    const int whi = 4 + 3 * P;
    const int sc  = 4 + 4 * P; // scratch: sc+0..sc+7
    const int vgprs = sc + 8;  // 20 (D=128) or 28 (D=256)
    const char * inv_d_hex = (D == 128) ? "0x3c000000" : "0x3b800000";

    char buf[3072];
    std::snprintf(buf, sizeof(buf),
        "\n.kernel %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs %d\n"
        "  .sgprs 52\n"
        "  .lds 0\n"
        "  .kernarg_size 112\n"
        "  .max_workgroup_size 32\n"
        "  .arg by_value 0 112\n\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x0      ; src_va, w_va\n"
        "  s_load_b128 s[12:15], s[0:1], 0x10     ; pos_va, ff_va\n"
        "  s_load_b128 s[16:19], s[0:1], 0x20     ; dst_va, row_ids_va\n"
        "  s_load_b128 s[20:23], s[0:1], 0x30     ; nb01, nb02, nb1, nb2\n"
        "  s_load_b128 s[24:27], s[0:1], 0x40     ; row_ids_nb0, eps, log2_theta_scale, freq_scale\n"
        "  s_load_b128 s[28:31], s[0:1], 0x50     ; mscale, dst_type, w_nb1, w_nb2\n"
        "  s_load_b128 s[36:39], s[0:1], 0x60     ; ne2, sec0, sec1, sec2|(mode<<16)\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  ; src_va += s2*nb01 + s3*nb02\n"
        "  s_mul_i32    s32, s2, s20\n"
        "  s_mul_hi_u32 s33, s2, s20\n"
        "  s_add_u32    s8,  s8, s32\n"
        "  s_addc_u32   s9,  s9, s33\n"
        "  s_mul_i32    s32, s3, s21\n"
        "  s_mul_hi_u32 s33, s3, s21\n"
        "  s_add_u32    s8,  s8, s32\n"
        "  s_addc_u32   s9,  s9, s33\n"
        "  ; w_va += s2*w_nb1 + s3*w_nb2\n"
        "  s_mul_i32    s32, s2, s30\n"
        "  s_mul_hi_u32 s33, s2, s30\n"
        "  s_add_u32    s10, s10, s32\n"
        "  s_addc_u32   s11, s11, s33\n"
        "  s_mul_i32    s32, s3, s31\n"
        "  s_mul_hi_u32 s33, s3, s31\n"
        "  s_add_u32    s10, s10, s32\n"
        "  s_addc_u32   s11, s11, s33\n"
        "  ; Load p_t = *(int32*)(pos_va + s3*4) -> s35\n"
        "  s_lshl_b32   s32, s3, 2\n"
        "  s_load_b32   s35, s[12:13], s32\n"
        "  ; dst_tok = (row_ids_va != 0) ? *(uint32*)(row_ids_va + s3*row_ids_nb0) : s3 -> s34\n"
        "  s_mov_b32    s34, s3\n"
        "  s_or_b32     s40, s18, s19\n"
        "  s_cmp_eq_u32 s40, 0\n"
        "  s_cbranch_scc1 %sdst_idx_ok\n"
        "  s_mul_i32    s40, s3, s24\n"
        "  s_load_b32   s34, s[18:19], s40\n"
        "%sdst_idx_ok:\n"
        "  v_lshlrev_b32_e32 v1, 2, v0            ; lane * 4\n"
        "  v_lshlrev_b32_e32 v2, 1, v0            ; lane * 2\n",
        name, vgprs, pfx.c_str(), pfx.c_str());
    s += buf;

    // Load all D elements: p=0 is [0..31, 32..63] (rotated); p=1..P-1 are [64..D-1] (pass-through)
    for (int p = 0; p < P; ++p) {
        const int off_lo = p * 256;
        const int off_hi = p * 256 + 128;
        if (off_lo == 0) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32 v%d, v1, s[8:9]\n"
                "  global_load_b32 v%d, v1, s[8:9] offset:%d\n"
                "  global_load_b32 v%d, v1, s[10:11]\n"
                "  global_load_b32 v%d, v1, s[10:11] offset:%d\n",
                xlo + p, xhi + p, off_hi, wlo + p, whi + p, off_hi);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32 v%d, v1, s[8:9] offset:%d\n"
                "  global_load_b32 v%d, v1, s[8:9] offset:%d\n"
                "  global_load_b32 v%d, v1, s[10:11] offset:%d\n"
                "  global_load_b32 v%d, v1, s[10:11] offset:%d\n",
                xlo + p, off_lo, xhi + p, off_hi, wlo + p, off_lo, whi + p, off_hi);
        }
        s += buf;
    }

    // Advance dst_va and compute IMROPE pos per lane if mode == 40
    std::snprintf(buf, sizeof(buf),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mul_i32    s40, s2,  s22\n"
        "  s_mul_hi_u32 s41, s2,  s22\n"
        "  s_add_u32    s16, s16, s40\n"
        "  s_addc_u32   s17, s17, s41\n"
        "  s_mul_i32    s40, s34, s23\n"
        "  s_mul_hi_u32 s41, s34, s23\n"
        "  s_add_u32    s16, s16, s40\n"
        "  s_addc_u32   s17, s17, s41\n"
        "  v_mov_b32_e32 v%d, s35                 ; default pos = p_t\n"
        "  s_lshr_b32   s40, s39, 16              ; mode\n"
        "  s_cmp_eq_u32 s40, 40                   ; GGML_ROPE_TYPE_IMROPE?\n"
        "  s_cbranch_scc0 %spos_ready\n"
        "  s_lshl_b32   s40, s36, 2               ; ne2 * 4\n"
        "  s_add_u32    s32, s32, s40\n"
        "  s_load_b32   s42, s[12:13], s32        ; p_h\n"
        "  s_add_u32    s32, s32, s40\n"
        "  s_load_b32   s43, s[12:13], s32        ; p_w\n"
        "  s_add_u32    s32, s32, s40\n"
        "  s_load_b32   s44, s[12:13], s32        ; p_e\n"
        "  s_and_b32    s39, s39, 0xffff          ; sec2\n"
        "  s_add_u32    s45, s37, s38\n"
        "  s_add_u32    s45, s45, s39             ; sect_dims = sec0+sec1+sec2\n"
        "  v_mov_b32_e32 v%d, v0                  ; sector = lane (0..31)\n"
        "%ssmod:\n"
        "  v_cmp_le_u32_e32 vcc_lo, s45, v%d\n"
        "  s_and_saveexec_b32 s46, vcc_lo\n"
        "  s_cbranch_execz %ssmod_done\n"
        "  v_subrev_nc_u32_e32 v%d, s45, v%d\n"
        "  s_mov_b32 exec_lo, s46\n"
        "  s_branch %ssmod\n"
        "%ssmod_done:\n"
        "  s_mov_b32 exec_lo, s46\n"
        "  v_cvt_f32_u32_e32 v%d, v%d\n"
        "  v_mul_f32_e32     v%d, 0x3eaaaaab, v%d\n"
        "  v_cvt_u32_f32_e32 v%d, v%d\n"
        "  v_mul_lo_u32      v%d, v%d, 3\n"
        "  v_sub_nc_u32_e32  v%d, v%d, v%d\n"
        "  v_cmp_lt_u32_e32  vcc_lo, v%d, v%d\n"
        "  v_add_nc_u32_e32  v%d, 3, v%d\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_cmp_le_u32_e32  vcc_lo, 3, v%d\n"
        "  v_subrev_nc_u32_e32 v%d, 3, v%d\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo ; m = sector %% 3\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mul_i32 s46, s37, 3\n"
        "  s_mul_i32 s47, s38, 3\n"
        "  s_mul_i32 s48, s39, 3\n"
        "  v_mov_b32_e32 v%d, s44                 ; p_e\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n"
        "  s_mov_b32 s49, vcc_lo\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s46, v%d\n"
        "  s_and_b32 vcc_lo, s49, vcc_lo\n"
        "  v_mov_b32_e32 v%d, s35\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 1, v%d\n"
        "  s_mov_b32 s49, vcc_lo\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s47, v%d\n"
        "  s_and_b32 vcc_lo, s49, vcc_lo\n"
        "  v_mov_b32_e32 v%d, s42\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 2, v%d\n"
        "  s_mov_b32 s49, vcc_lo\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s48, v%d\n"
        "  s_and_b32 vcc_lo, s49, vcc_lo\n"
        "  v_mov_b32_e32 v%d, s43\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "%spos_ready:\n"
        "  v_cvt_f32_i32_e32 v%d, v%d             ; (float)pos\n"
        "  s_or_b32          s36, s14, s15        ; has_ff\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_mul_f32_e32 v%d, v%d, v%d\n",
        sc+1, pfx.c_str(),
        sc+2, pfx.c_str(), sc+2, pfx.c_str(), sc+2, sc+2, pfx.c_str(), pfx.c_str(),
        sc+3, sc+2, sc+3, sc+3, sc+3, sc+3, sc+4, sc+3, sc+5, sc+2, sc+4,
        sc+2, sc+4, sc+6, sc+5, sc+5, sc+5, sc+6, sc+5, sc+6, sc+5, sc+5, sc+5, sc+6,
        sc+1, sc+5, sc+2, sc+6, sc+1, sc+1, sc+6,
        sc+5, sc+2, sc+6, sc+1, sc+1, sc+6,
        sc+5, sc+2, sc+6, sc+1, sc+1, sc+6,
        pfx.c_str(), sc+1, sc+1, sc, xlo, xlo);
    s += buf;

    for (int p = 0; p < P; ++p) {
        if (p > 0) {
            std::snprintf(buf, sizeof(buf), "  v_fmac_f32_e32 v%d, v%d, v%d\n", sc, xlo + p, xlo + p);
            s += buf;
        }
        std::snprintf(buf, sizeof(buf), "  v_fmac_f32_e32 v%d, v%d, v%d\n", sc, xhi + p, xhi + p);
        s += buf;
    }
    static const char * kSwizP[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32  v%d, v%d, v%d\n",
            sc + 2, sc, kSwizP[st], sc, sc, sc + 2);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  v_mul_f32_e32     v%d, %s, v%d\n"
        "  v_add_f32_e32     v%d, s25, v%d\n"
        "  v_rsq_f32_e32     v%d, v%d\n",
        sc, inv_d_hex, sc, sc, sc, sc, sc);
    s += buf;

    // p=0: RMSNorm + scale + RoPE rotation on [0..31, 32..63]!
    // p=1..P-1: RMSNorm + scale ONLY (pass-through on [64..D-1])!
    for (int p = 0; p < P; ++p) {
        const int off_lo   = p * 256;
        const int off_hi   = p * 256 + 128;
        const int off_lo16 = p * 128;
        const int off_hi16 = p * 128 + 64;
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n",
            xlo+p, xlo+p, sc, xhi+p, xhi+p, sc,
            xlo+p, xlo+p, wlo+p, xhi+p, xhi+p, whi+p);
        s += buf;
        int out_lo = xlo + p;
        int out_hi = xhi + p;
        if (p == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_u32_e32 v%d, v0\n"
                "  v_mul_f32_e32     v%d, s26, v%d\n"
                "  v_exp_f32_e32     v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  s_cmp_eq_u32 s36, 0\n"
                "  s_cbranch_scc1 %snoff_0\n"
                "  global_load_b32   v%d, v1, s[14:15]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_rcp_f32_e32     v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "%snoff_0:\n"
                "  v_mul_f32_e32     v%d, s27, v%d\n"
                "  v_mul_f32_e32     v%d, 0x3e22f983, v%d\n"
                "  v_fract_f32_e32   v%d, v%d\n"
                "  v_cos_f32_e32     v%d, v%d\n"
                "  v_sin_f32_e32     v%d, v%d\n"
                "  v_mul_f32_e32     v%d, s28, v%d\n"
                "  v_mul_f32_e32     v%d, s28, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  v_sub_f32_e32     v%d, v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                sc+2, sc+2, sc+2, sc+2, sc+2, sc+2, sc+1, sc+2,
                pfx.c_str(), sc+3, sc+3, sc+3, sc+2, sc+2, sc+3, pfx.c_str(),
                sc+2, sc+2, sc+2, sc+2, sc+2, sc+2,
                sc+3, sc+2, sc+4, sc+2,
                sc+3, sc+3, sc+4, sc+4,
                sc+5, xlo, sc+3, sc+6, xhi, sc+4,
                sc+5, sc+5, sc+6,
                sc+6, xlo, sc+4, sc+6, xhi, sc+3);
            s += buf;
            out_lo = sc + 5;
            out_hi = sc + 6;
        }
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_eq_u32 s29, 0\n"
            "  s_cbranch_scc0 %sst16_%d\n"
            "  global_store_b32  v1, v%d, s[16:17]%s\n"
            "  global_store_b32  v1, v%d, s[16:17] offset:%d\n"
            "  s_branch %sstdone_%d\n"
            "%sst16_%d:\n"
            "  s_cmp_eq_u32 s29, 1\n"
            "  s_cbranch_scc0 %sstbf_%d\n"
            "  v_cvt_f16_f32_e32 v%d, v%d\n"
            "  v_cvt_f16_f32_e32 v%d, v%d\n"
            "  global_store_b16  v2, v%d, s[16:17]%s\n"
            "  global_store_b16  v2, v%d, s[16:17] offset:%d\n"
            "  s_branch %sstdone_%d\n"
            "%sstbf_%d:\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_and_b32_e32     v%d, 1,  v%d\n"
            "  v_add_nc_u32_e32  v%d, 0x7fff, v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  v_and_b32_e32     v%d, 1,  v%d\n"
            "  v_add_nc_u32_e32  v%d, 0x7fff, v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
            "  global_store_b16  v2, v%d, s[16:17]%s\n"
            "  global_store_b16  v2, v%d, s[16:17] offset:%d\n"
            "%sstdone_%d:\n",
            pfx.c_str(), p,
            out_lo, (off_lo == 0) ? "" : (" offset:" + std::to_string(off_lo)).c_str(),
            out_hi, off_hi, pfx.c_str(), p,
            pfx.c_str(), p, pfx.c_str(), p,
            sc+5, out_lo, sc+6, out_hi,
            sc+5, (off_lo16 == 0) ? "" : (" offset:" + std::to_string(off_lo16)).c_str(),
            sc+6, off_hi16, pfx.c_str(), p,
            pfx.c_str(), p,
            sc+7, out_lo, sc+7, sc+7, sc+7, sc+7, sc+5, out_lo, sc+7, sc+5, sc+5,
            sc+7, out_hi, sc+7, sc+7, sc+7, sc+7, sc+6, out_hi, sc+7, sc+6, sc+6,
            sc+5, (off_lo16 == 0) ? "" : (" offset:" + std::to_string(off_lo16)).c_str(),
            sc+6, off_hi16, pfx.c_str(), p);
        s += buf;
    }
    s += "  s_endpgm\n.end_kernel\n";
}

// 18b. Expert-grouped DP4A MoE kernels (M = 2..7 MTP verify!)
//      kind: 0=Q8_0, 1=Q4_K, 2=Q5_K, 3=Q6_K.
//      Uses moe_plan_t8 (40 B/task: [expert, cnt, slot_tok[0..7]]) + Q8_16 X.
//      WG=128 (4 wave32s, 1 output row/wave, grid={ceil(N/4), 1, max_tasks}).
//      Reads each unique expert weight row ONCE across all cnt <= 8 tokens in the task!
static inline void append_mul_mat_id_t8_dp4a(std::string & s, const char * name, int kind) {
    const std::string pfx = std::string(".L") + name + "_";
    const int lds_bytes = (kind == 4) ? 5120
                        : (kind == 5) ? 2048
                        : (kind == 6) ? 10240
                        : (kind == 8) ? 4096
                        : (kind == 7 || kind == 9) ? 16
                        : 0;
    const bool multi_row_lut = (kind >= 4);
    const bool paired_iq_lut = (kind == 4 || kind == 5);
    s += "\n.kernel "; s += name; s += "\n";
    s += "  .workgroup_id x y z\n";
    s += paired_iq_lut ? "  .vgprs 64\n" : "  .vgprs 56\n";
    s += multi_row_lut ? "  .sgprs 80\n" : "  .sgprs 72\n";
    if (lds_bytes > 0) {
        s += "  .lds " + std::to_string(lds_bytes) + "\n";
    }
    s += R"ASM(  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_mov_b32   s28, s4                     ; save wg_z (task idx)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va, src1_va (Q8_16)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va (tasks), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (n_blks), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0/ids_nb1 (or iq_lut_va), dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Uniform task header load + early-exit BEFORE LUT preload so empty moe_plan_t8 tasks do 0 LUT traffic
  s_mul_i32     s34, s28, 40
  s_mul_hi_u32  s35, s28, 40
  s_add_u32     s12, s12, s34
  s_addc_u32    s13, s13, s35
  s_load_b64    s[32:33], s[12:13], 0x0   ; expert(32), cnt(33)
  s_load_b128   s[40:43], s[12:13], 0x8   ; slot_tok[0..3]
  s_load_b128   s[44:47], s[12:13], 0x18  ; slot_tok[4..7]
  s_waitcnt lgkmcnt(0)
  s_mov_b32     s31, s32                  ; expert
  s_mov_b32     s32, s33                  ; cnt

  s_cmp_eq_u32  s32, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_cmp_ge_u32  s31, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
)ASM";
    if (kind == 4) {
        // Preload 5120 B IQ2_XS LUT (iq2xs_grid[512] @ 0 + ksigns64[128] @ 4096) into LDS
        s += R"ASM(  v_lshlrev_b32_e32 v21, 4, v0
  v_lshlrev_b32_e32 v22, 3, v0
  v_add_nc_u32_e32  v22, 4096, v22
  global_load_b128  v[24:27], v21, s[24:25]
  global_load_b128  v[28:31], v21, s[24:25] offset:2048
  global_load_b64   v[32:33], v22, s[24:25]
  s_waitcnt vmcnt(0)
  ds_store_b128     v21, v[24:27]
  ds_store_b128     v21, v[28:31] offset:2048
  ds_store_b64      v22, v[32:33]
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    } else if (kind == 5) {
        // Preload 2048 B IQ3_XXS LUT (ksigns64 @ 0..1023 + iq3xxs_grid @ 1024..2047) into LDS
        s += R"ASM(  v_lshlrev_b32_e32 v21, 4, v0
  v_add_nc_u32_e32  v22, 4096, v21
  global_load_b128  v[24:27], v22, s[24:25]
  s_waitcnt vmcnt(0)
  ds_store_b128     v21, v[24:27]
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    } else if (kind == 6) {
        // Preload 10240 B IQ2_S LUT (iq2s_grid[1024] @ 0..8191 + signs256[256] @ 8192..10239) into LDS
        s += R"ASM(  v_lshlrev_b32_e32 v21, 4, v0
  v_add_nc_u32_e32  v22, 8192, v21
  v_add_nc_u32_e32  v20, 4096, v22
  v_add_nc_u32_e32  v23, 35840, v21
  global_load_b128  v[24:27], v22, s[24:25]
  global_load_b128  v[28:31], v22, s[24:25] offset:2048
  global_load_b128  v[32:35], v20, s[24:25]
  global_load_b128  v[36:39], v20, s[24:25] offset:2048
  global_load_b128  v[40:43], v23, s[24:25]
  s_waitcnt vmcnt(0)
  ds_store_b128     v21, v[24:27]
  ds_store_b128     v21, v[28:31] offset:2048
  ds_store_b128     v21, v[32:35] offset:4096
  ds_store_b128     v21, v[36:39] offset:6144
  ds_store_b128     v21, v[40:43] offset:8192
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    } else if (kind == 8) {
        // Preload 4096 B IQ3_S LUT (iq3s_grid[512] @ 0..2047 + signs256[256] @ 2048..4095) into LDS
        s += R"ASM(  v_lshlrev_b32_e32 v21, 4, v0
  v_add_nc_u32_e32  v22, 16384, v21
  v_add_nc_u32_e32  v23, 35840, v21
  global_load_b128  v[24:27], v22, s[24:25]
  global_load_b128  v[28:31], v23, s[24:25]
  s_waitcnt vmcnt(0)
  ds_store_b128     v21, v[24:27]
  ds_store_b128     v21, v[28:31] offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    } else if (kind == 7 || kind == 9) {
        // Store 16 B kvalues_iq4nl LUT into LDS @ 0..15 (thread 0 of WG)
        s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
             "  s_and_saveexec_b32 s34, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "lut_ok\n"
             "  v_mov_b32_e32 v32, 0xbfad9881\n"
             "  v_mov_b32_e32 v33, 0xf6eaddcf\n"
             "  v_mov_b32_e32 v34, 0x26190d01\n"
             "  v_mov_b32_e32 v35, 0x71594535\n"
             "  v_mov_b32_e32 v36, 0\n"
             "  ds_store_b128 v36, v[32:35]\n"
             + pfx + "lut_ok:\n"
             "  s_mov_b32 exec_lo, s34\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n";
    }
    s += R"ASM(  v_lshrrev_b32_e32 v1, 5, v0             ; wave (0..3)
  v_readfirstlane_b32 s29, v1             ; s_wave
  v_and_b32_e32 v0, 31, v0                ; lane (0..31)
)ASM";
    if (multi_row_lut) {
        // 32 rows/WG (8 rows per wave) to amortize LDS LUT preload & empty-task launch by 8x
        s += R"ASM(  s_lshl_b32    s65, s2, 5
  s_add_u32     s65, s65, s29             ; row_base = wg_x*32 + wave
  s_cmp_ge_u32  s65, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; Save expert weight base s[66:67] and dst base s[68:69]
  s_mul_i32     s34, s31, s21
  s_mul_hi_u32  s35, s31, s21
  s_add_u32     s66, s8,  s34
  s_addc_u32    s67, s9,  s35
  s_mov_b32     s68, s14
  s_mov_b32     s69, s15

  ; Mask skip_zero bit from n_x
  s_and_b32     s19, s19, 0x7fffffff
)ASM";
    } else {
        s += R"ASM(  s_lshl_b32    s30, s2, 2
  s_add_u32     s30, s30, s29             ; row = wg_x*4 + wave
  s_cmp_ge_u32  s30, s17                  ; row >= N?
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; Weight row base: src0_va += expert * nb02 + row * nb01
  s_mul_i32     s34, s31, s21
  s_mul_hi_u32  s35, s31, s21
  s_add_u32     s8,  s8,  s34
  s_addc_u32    s9,  s9,  s35
  s_mul_i32     s34, s30, s20
  s_mul_hi_u32  s35, s30, s20
  s_add_u32     s8,  s8,  s34
  s_addc_u32    s9,  s9,  s35

  ; dst_va += row * 4
  s_lshl_b32    s34, s30, 2
  s_lshr_b32    s35, s30, 30
  s_add_u32     s14, s14, s34
  s_addc_u32    s15, s15, s35

  ; Mask skip_zero bit from n_x
  s_and_b32     s19, s19, 0x7fffffff
)ASM";
    }
    // Compute Q8_16 X row pointers s[48+2*t : 49+2*t] for t = 0..cnt-1
    for (int t = 0; t < 8; ++t) {
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf),
            "  s_cmp_le_u32 s32, %d\n"
            "  s_cbranch_scc1 %sxp_done\n"
            "  s_lshr_b32   s36, s%d, 8\n"
            "  s_and_b32    s37, s%d, 0xff\n"
            "  s_cmp_le_u32 s19, 1\n"
            "  s_cselect_b32 s37, 0, s37\n"
            "  s_mul_i32    s34, s36, s23\n"
            "  s_mul_hi_u32 s35, s36, s23\n"
            "  s_add_u32    s%d, s10, s34\n"
            "  s_addc_u32   s%d, s11, s35\n"
            "  s_mul_i32    s34, s37, s22\n"
            "  s_mul_hi_u32 s35, s37, s22\n"
            "  s_add_u32    s%d, s%d, s34\n"
            "  s_addc_u32   s%d, s%d, s35\n",
            t, pfx.c_str(), 40 + t, 40 + t,
            48 + t * 2, 49 + t * 2,
            48 + t * 2, 48 + t * 2, 49 + t * 2, 49 + t * 2);
        s += pbuf;
    }
    s += pfx + "xp_done:\n";
    if (paired_iq_lut) {
        // Compute lane-invariant X & W offsets and zero-literal constants ONCE across all 4 row pairs!
        const bool is_iq3 = (kind == 5);
        s += "  v_lshrrev_b32_e32 v27, 1,  v0           ; ib16 = lane >> 1 (0..15)\n"
             "  v_mul_lo_u32      v28, v27, 24          ; ib16 * 24\n"
             "  v_and_b32_e32     v29, 1,  v0           ; half = lane & 1\n"
             "  v_lshlrev_b32_e32 v29, 3,  v29          ; half * 8\n"
             "  v_add_nc_u32_e32  v60, v28, v29         ; x_qs_off_init\n"
             "  v_add_nc_u32_e32  v61, 16,  v28         ; x_d_off_init\n"
             "  v_mov_b32_e32     v19, 0                ; d_off\n"
             "  v_lshlrev_b32_e32 v20, 1,  v0\n"
             "  v_add_nc_u32_e32  v20, 2,  v20          ; q16_off = 2 + 2*lane\n";
        if (!is_iq3) {
            s += "  v_lshrrev_b32_e32 v21, 2,  v0\n"
                 "  v_add_nc_u32_e32  v21, 66, v21          ; sc_off = 66 + (lane >> 2)\n"
                 "  v_and_b32_e32     v22, 1,  v27\n"
                 "  v_lshlrev_b32_e32 v22, 2,  v22          ; nib_sh = ((lane >> 1) & 1) * 4\n"
                 "  s_mov_b32         s76, 0x00000ff8       ; (511 << 3) grid mask\n"
                 "  s_mov_b32         s77, 0x3e800000       ; 0.25f\n";
        } else {
            s += "  v_lshrrev_b32_e32 v21, 2,  v0\n"
                 "  v_lshlrev_b32_e32 v21, 2,  v21\n"
                 "  v_add_nc_u32_e32  v21, 66, v21          ; aux_off = 66 + 4*(lane >> 2)\n"
                 "  v_and_b32_e32     v22, 3,  v0\n"
                 "  v_mul_lo_u32      v22, v22, 7           ; sign_sh = (lane & 3) * 7\n"
                 "  s_mov_b32         s76, 0x000003fc       ; (255 << 2) grid mask\n"
                 "  s_mov_b32         s77, 0x3f000000       ; 0.5f\n";
        }
        s += "  s_mov_b32         s75, 0x01010101       ; 2's complement sign mask\n"
             "  s_mov_b32         s64, 0\n"
             + pfx + "rloop:\n"
             "  s_lshl_b32    s34, s64, 2\n"
             "  s_add_u32     s30, s65, s34           ; row0 = row_base + r_iter*4\n"
             "  s_cmp_ge_u32  s30, s17\n"
             "  s_cbranch_scc1 " + pfx + "exit\n"
             "  s_mul_i32     s34, s30, s20\n"
             "  s_mul_hi_u32  s35, s30, s20\n"
             "  s_add_u32     s8,  s66, s34\n"
             "  s_addc_u32    s9,  s67, s35\n"
             "  s_lshl_b32    s34, s30, 2\n"
             "  s_lshr_b32    s35, s30, 30\n"
             "  s_add_u32     s14, s68, s34\n"
             "  s_addc_u32    s15, s69, s35\n"
             "  ; Pair with row1 = row0 + 4 (clamped to row0 if >= N so 2 rows share X loads!)\n"
             "  s_add_u32     s36, s30, 4\n"
             "  s_cmp_lt_u32  s36, s17\n"
             "  s_cselect_b32 s74, 1, 0               ; has_row1\n"
             "  s_cselect_b32 s36, s36, s30           ; row1_safe\n"
             "  s_mul_i32     s34, s36, s20\n"
             "  s_mul_hi_u32  s35, s36, s20\n"
             "  s_add_u32     s70, s66, s34\n"
             "  s_addc_u32    s71, s67, s35\n"
             "  s_lshl_b32    s34, s36, 2\n"
             "  s_lshr_b32    s35, s36, 30\n"
             "  s_add_u32     s72, s68, s34\n"
             "  s_addc_u32    s73, s69, s35\n"
             "  v_mov_b32_e32 v17, v60\n"
             "  v_mov_b32_e32 v18, v61\n";
        for (int a = 1; a <= 16; ++a) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", a);
            s += zb;
        }
    } else if (multi_row_lut) {
        s += "  s_mov_b32     s64, 0\n"
             + pfx + "rloop:\n"
             "  s_lshl_b32    s34, s64, 2\n"
             "  s_add_u32     s30, s65, s34           ; row = row_base + r_iter*4\n"
             "  s_cmp_ge_u32  s30, s17\n"
             "  s_cbranch_scc1 " + pfx + "exit\n"
             "  s_mul_i32     s34, s30, s20\n"
             "  s_mul_hi_u32  s35, s30, s20\n"
             "  s_add_u32     s8,  s66, s34\n"
             "  s_addc_u32    s9,  s67, s35\n"
             "  s_lshl_b32    s34, s30, 2\n"
             "  s_lshr_b32    s35, s30, 30\n"
             "  s_add_u32     s14, s68, s34\n"
             "  s_addc_u32    s15, s69, s35\n"
             "  v_mov_b32_e32 v1, 0\n"
             "  v_mov_b32_e32 v2, 0\n"
             "  v_mov_b32_e32 v3, 0\n"
             "  v_mov_b32_e32 v4, 0\n"
             "  v_mov_b32_e32 v5, 0\n"
             "  v_mov_b32_e32 v6, 0\n"
             "  v_mov_b32_e32 v7, 0\n"
             "  v_mov_b32_e32 v8, 0\n";
    } else {
        s += "  v_mov_b32_e32 v1, 0\n"
             "  v_mov_b32_e32 v2, 0\n"
             "  v_mov_b32_e32 v3, 0\n"
             "  v_mov_b32_e32 v4, 0\n"
             "  v_mov_b32_e32 v5, 0\n"
             "  v_mov_b32_e32 v6, 0\n"
             "  v_mov_b32_e32 v7, 0\n"
             "  v_mov_b32_e32 v8, 0\n";
    }

    if (kind == 0) {
        // Q8_0: 4 blocks/iter (128 elems/wave)
        s += R"ASM(  v_lshrrev_b32_e32 v37, 3, v0            ; blk32 (0..3)
  v_and_b32_e32     v11, 7, v0            ; sub (0..7)
  v_mul_lo_u32      v10, v37, 34          ; d_off = blk32 * 34
  v_lshlrev_b32_e32 v11, 2, v11
  v_add_nc_u32_e32  v11, 2, v11
  v_add_nc_u32_e32  v11, v10, v11         ; qs_off
  v_lshrrev_b32_e32 v13, 2, v0            ; b16 (0..7)
  v_mul_lo_u32      v13, v13, 24          ; b16 * 24
  v_and_b32_e32     v12, 3, v0
  v_lshlrev_b32_e32 v12, 2, v12
  v_add_nc_u32_e32  v12, v13, v12         ; x_qs_off
  v_add_nc_u32_e32  v13, 16, v13          ; x_d_off
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_add_nc_u32_e32   v14, s33, v37
  v_cmp_gt_u32_e32   vcc_lo, s16, v14
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(next
  global_load_u16  v16, v10, s[8:9]
  global_load_b32  v17, v11, s[8:9]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16              ; d_w
  ; Fast pipelined paths for cnt == 1, 2, >=3!
  s_cmp_ge_u32 s32, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(q8_ge3
  s_cmp_eq_u32 s32, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(q8_eq2
  ; cnt == 1
  global_load_b32  v20, v12, s[48:49]
  global_load_b32  v21, v13, s[48:49]
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v18, v17, v20, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v16, v21
  v_fmac_f32_e32    v1,  v19, v18
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(q8_eq2:
  global_load_b32  v20, v12, s[48:49]
  global_load_b32  v21, v13, s[48:49]
  global_load_b32  v22, v12, s[50:51]
  global_load_b32  v23, v13, s[50:51]
  s_waitcnt vmcnt(2)
  v_dot4_i32_iu8    v18, v17, v20, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v16, v21
  v_fmac_f32_e32    v1,  v19, v18
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v18, v17, v22, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v16, v23
  v_fmac_f32_e32    v2,  v19, v18
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(q8_ge3:
  global_load_b32  v20, v12, s[48:49]
  global_load_b32  v21, v13, s[48:49]
  global_load_b32  v22, v12, s[50:51]
  global_load_b32  v23, v13, s[50:51]
  global_load_b32  v24, v12, s[52:53]
  global_load_b32  v25, v13, s[52:53]
  s_waitcnt vmcnt(4)
  v_dot4_i32_iu8    v18, v17, v20, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v16, v21
  v_fmac_f32_e32    v1,  v19, v18
  s_waitcnt vmcnt(2)
  v_dot4_i32_iu8    v18, v17, v22, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v16, v23
  v_fmac_f32_e32    v2,  v19, v18
  s_waitcnt vmcnt(0)
  v_dot4_i32_iu8    v18, v17, v24, 0 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v16, v25
  v_fmac_f32_e32    v3,  v19, v18
)ASM";
        for (int t = 3; t < 8; ++t) {
            char tbuf[384];
            std::snprintf(tbuf, sizeof(tbuf),
                "  s_cmp_le_u32 s32, %d\n"
                "  s_cbranch_scc1 %snext\n"
                "  global_load_b32  v20, v12, s[%d:%d]\n"
                "  global_load_b32  v21, v13, s[%d:%d]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_dot4_i32_iu8    v18, v17, v20, 0 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v18, v18\n"
                "  v_mul_f32_e32     v19, v16, v21\n"
                "  v_fmac_f32_e32    v%d, v19, v18\n",
                t, pfx.c_str(), 48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2, t + 1);
            s += tbuf;
        }
        s += pfx + R"ASM(next:
  s_mov_b32        exec_lo, s34
  v_add_nc_u32_e32 v10, 136, v10
  v_add_nc_u32_e32 v11, 136, v11
  v_add_nc_u32_e32 v12, 192, v12
  v_add_nc_u32_e32 v13, 192, v13
  s_add_u32        s33, s33, 4
  s_branch )ASM" + pfx + "qloop\n";
    } else if (kind == 1 || kind == 2) {
        // Q4_K (kind==1) or Q5_K (kind==2): 1 superblock/iter (256 elems/wave)
        const bool is_q5 = (kind == 2);
        s += R"ASM(  v_lshrrev_b32_e32 v27, 3,  v0           ; g (0..3)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16
  v_and_b32_e32     v45, 7,  v0           ; sub (0..7)
  v_lshrrev_b32_e32 v41, 2,  v45
  v_lshlrev_b32_e32 v42, 2,  v27
  v_add_nc_u32_e32  v41, v42, v41
  v_mul_lo_u32      v41, v41, 24
  v_and_b32_e32     v42, 3,  v45
  v_lshlrev_b32_e32 v42, 2,  v42
  v_add_nc_u32_e32  v18, v41, v42         ; x_lo_qs_off
  v_add_nc_u32_e32  v19, 16,  v41         ; x_lo_ds_off
  v_and_b32_e32     v10, 3,  v0
  v_lshlrev_b32_e32 v10, 2,  v10          ; hdr_off
  v_lshlrev_b32_e32 v11, 2,  v0           ; qs_off base
)ASM";
        if (is_q5) {
            s += R"ASM(  v_add_nc_u32_e32  v11, 48, v11
  v_lshlrev_b32_e32 v45, 2,  v45
  v_add_nc_u32_e32  v41, 16, v45          ; qh_off
  v_lshlrev_b32_e32 v42, 1,  v27          ; qh_sh0
  v_add_nc_u32_e32  v43, 1,  v42          ; qh_sh1
)ASM";
        } else {
            s += "  v_add_nc_u32_e32  v11, 16, v11\n";
        }
        s += "  s_mov_b32         s33, 0\n"
             + pfx + "qloop:\n"
             "  s_cmp_lt_u32  s33, s16\n"
             "  s_cbranch_scc0 " + pfx + "reduce\n"
             "  global_load_b32  v9,  v10, s[8:9]\n";
        if (is_q5) s += "  global_load_b32  v44, v41, s[8:9]\n";
        s += "  global_load_b32  v20, v11, s[8:9]\n"
             "  s_waitcnt vmcnt(0)\n"
             "  v_readlane_b32    s36, v9, 0\n"
             "  v_readlane_b32    s37, v9, 1\n"
             "  v_readlane_b32    s38, v9, 2\n"
             "  v_readlane_b32    s39, v9, 3\n"
             "  s_lshr_b32        s34, s36, 16\n"
             "  s_and_b32         s36, s36, 0xffff\n"
             "  v_cvt_f32_f16_e32 v32, s36\n"
             "  v_cvt_f32_f16_e32 v33, s34\n"
             "  v_lshrrev_b32_e64 v28, v26, s37\n"
             "  v_lshrrev_b32_e64 v29, v26, s38\n"
             "  v_lshrrev_b32_e64 v30, v26, s39\n"
             "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
             "  v_and_b32_e32     v34, 63, v28\n"
             "  v_and_b32_e32     v35, 63, v29\n"
             "  v_bfe_u32         v36, v28, 8, 6\n"
             "  v_bfe_u32         v37, v29, 8, 6\n"
             "  v_and_b32_e32     v38, 15, v30\n"
             "  v_bfe_u32         v39, v28, 6, 2\n"
             "  v_lshl_or_b32     v38, v39, 4, v38\n"
             "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
             "  v_bfe_u32         v38, v30, 4, 4\n"
             "  v_bfe_u32         v39, v29, 6, 2\n"
             "  v_lshl_or_b32     v38, v39, 4, v38\n"
             "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
             "  v_bfe_u32         v38, v30, 8, 4\n"
             "  v_bfe_u32         v39, v28, 14, 2\n"
             "  v_lshl_or_b32     v38, v39, 4, v38\n"
             "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
             "  v_bfe_u32         v38, v30, 12, 4\n"
             "  v_bfe_u32         v39, v29, 14, 2\n"
             "  v_lshl_or_b32     v38, v39, 4, v38\n"
             "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
             "  v_cvt_f32_u32_e32 v34, v34\n"
             "  v_cvt_f32_u32_e32 v35, v35\n"
             "  v_cvt_f32_u32_e32 v36, v36\n"
             "  v_cvt_f32_u32_e32 v37, v37\n"
             "  v_mul_f32_e32     v34, v32, v34\n"
             "  v_mul_f32_e32     v35, v33, v35\n"
             "  v_mul_f32_e32     v36, v32, v36\n"
             "  v_mul_f32_e32     v37, v33, v37\n"
             "  v_and_b32_e32     v21, 0x0f0f0f0f, v20\n"
             "  v_lshrrev_b32_e32 v22, 4, v20\n"
             "  v_and_b32_e32     v22, 0x0f0f0f0f, v22\n";
        if (is_q5) {
            s += "  v_lshrrev_b32_e32 v39, v42, v44\n"
                 "  v_and_b32_e32     v39, 0x01010101, v39\n"
                 "  v_lshl_or_b32     v21, v39, 4, v21\n"
                 "  v_lshrrev_b32_e32 v39, v43, v44\n"
                 "  v_and_b32_e32     v39, 0x01010101, v39\n"
                 "  v_lshl_or_b32     v22, v39, 4, v22\n";
        }
        for (int t = 0; t < 8; ++t) {
            char tbuf[1024];
            std::snprintf(tbuf, sizeof(tbuf),
                "%s"
                "  global_load_b32  v12,      v18, s[%d:%d]\n"
                "  global_load_b32  v13,      v18, s[%d:%d] offset:48\n"
                "  global_load_b64  v[14:15], v19, s[%d:%d]\n"
                "  global_load_b64  v[16:17], v19, s[%d:%d] offset:48\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_dot4_i32_iu8    v28, v21, v12, 0 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v28, v28\n"
                "  v_mul_f32_e32     v38, v34, v14\n"
                "  v_fmac_f32_e32    v%d, v38, v28\n"
                "  v_dot4_i32_iu8    v29, v22, v13, 0 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v29, v29\n"
                "  v_mul_f32_e32     v38, v36, v16\n"
                "  v_fmac_f32_e32    v%d, v38, v29\n"
                "  v_mul_f32_e32     v38, v35, v15\n"
                "  v_fmac_f32_e32    v38, v37, v17\n"
                "  v_sub_f32_e32     v%d, v%d, v38\n",
                (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "adv\n").c_str(),
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                t + 1, t + 1, t + 1, t + 1);
            s += tbuf;
        }
        const int blk_bytes = is_q5 ? 176 : 144;
        char adv[384];
        std::snprintf(adv, sizeof(adv),
            "%sadv:\n"
            "  v_add_nc_u32_e32  v10, %d, v10\n"
            "%s"
            "  v_add_nc_u32_e32  v11, %d, v11\n"
            "  v_add_nc_u32_e32  v18, 384, v18\n"
            "  v_add_nc_u32_e32  v19, 384, v19\n"
            "  s_add_u32         s33, s33, 1\n"
            "  s_branch %sqloop\n",
            pfx.c_str(), blk_bytes,
            is_q5 ? "  v_add_nc_u32_e32  v41, 176, v41\n" : "",
            blk_bytes, pfx.c_str());
        s += adv;
    } else if (kind == 4 || kind == 5) {
        // IQ2_XS (kind==4, 74 B/256) or IQ3_XXS (kind==5, 98 B/256):
        //   2 rows simultaneously per rloop iter (2x fewer X loads!), 2-stage software-pipelined
        //   W loads (Bank 0 v[23:28] & Bank 1 v[29:34]), batched X[0..min(cnt,4)-1] overlapped
        //   with LDS LUT dequant, and s_waitcnt vmcnt(6) keeping next block's 6 W loads in flight
        //   throughout ALL 2*cnt DP4As!
        const bool is_iq3 = (kind == 5);
        const int iq_blk_bytes = is_iq3 ? 98 : 74;
        auto emit_t8_iq_wld = [&](int bank) {
            const int b = bank == 0 ? 23 : 29;
            char wb[512];
            std::snprintf(wb, sizeof(wb),
                "  global_load_u16  v%d, v19, s[8:9]\n"
                "  global_load_u16  v%d, v20, s[8:9]\n"
                "  %s v%d, v21, s[8:9]\n"
                "  global_load_u16  v%d, v19, s[70:71]\n"
                "  global_load_u16  v%d, v20, s[70:71]\n"
                "  %s v%d, v21, s[70:71]\n"
                "  s_add_u32  s8,  s8,  %d\n  s_addc_u32 s9,  s9,  0\n"
                "  s_add_u32  s70, s70, %d\n  s_addc_u32 s71, s71, 0\n"
                "  s_add_u32  s33, s33, 1\n",
                b, b+1, is_iq3 ? "global_load_b32 " : "global_load_u8  ", b+2,
                b+3, b+4, is_iq3 ? "global_load_b32 " : "global_load_u8  ", b+5,
                iq_blk_bytes, iq_blk_bytes);
            s += wb;
        };
        auto emit_t8_iq_xbatch = [&](int t_start, const std::string & done_lbl) {
            for (int i = 0; i < 4; ++i) {
                const int t = t_start + i;
                const int xv = 41 + i * 3;
                char xb[384];
                std::snprintf(xb, sizeof(xb),
                    "%s"
                    "  global_load_b64  v[%d:%d], v17, s[%d:%d]\n"
                    "  global_load_b32  v%d,      v18, s[%d:%d]\n",
                    (i == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + done_lbl + "\n").c_str(),
                    xv, xv+1, 48 + t * 2, 49 + t * 2,
                    xv+2, 48 + t * 2, 49 + t * 2);
                s += xb;
            }
            s += done_lbl + ":\n";
        };
        auto emit_t8_iq_dotbatch = [&](int t_start, const std::string & done_lbl) {
            for (int i = 0; i < 4; ++i) {
                const int t = t_start + i;
                const int xv = 41 + i * 3;
                char db[768];
                std::snprintf(db, sizeof(db),
                    "%s"
                    "  v_dot4_i32_iu8    v57, v35, v%d, 0   neg_lo:[1,1,0]\n"
                    "  v_dot4_i32_iu8    v57, v36, v%d, v57 neg_lo:[1,1,0]\n"
                    "  v_dot4_i32_iu8    v58, v38, v%d, 0   neg_lo:[1,1,0]\n"
                    "  v_dot4_i32_iu8    v58, v39, v%d, v58 neg_lo:[1,1,0]\n"
                    "  v_cvt_f32_i32_e32 v57, v57\n"
                    "  v_cvt_f32_i32_e32 v58, v58\n"
                    "  v_mul_f32_e32     v59, v37, v%d\n"
                    "  v_fmac_f32_e32    v%d, v59, v57\n"
                    "  v_mul_f32_e32     v59, v40, v%d\n"
                    "  v_fmac_f32_e32    v%d, v59, v58\n",
                    (i == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + done_lbl + "\n").c_str(),
                    xv, xv+1, xv, xv+1,
                    xv+2, t + 1,
                    xv+2, t + 9);
                s += db;
            }
            s += done_lbl + ":\n";
        };
        auto emit_t8_iq_phase = [&](int phase) {
            const int cur_b = (phase == 0) ? 23 : 29;
            const int nxt_bank = 1 - phase;
            const std::string tag = pfx + ((phase == 0) ? "p0_" : "p1_");
            s += tag + "top:\n"
                 "  s_waitcnt vmcnt(0)\n";
            // 1) Issue LDS LUT loads for BOTH row0 & row1 (lgkmcnt decoupled from vmcnt!)
            if (!is_iq3) {
                char lut[1024];
                std::snprintf(lut, sizeof(lut),
                    "  v_lshlrev_b32_e32 v57, 3,   v%d\n"
                    "  v_and_b32_e32     v57, s76, v57\n"
                    "  v_lshrrev_b32_e32 v58, 9,   v%d\n"
                    "  v_lshlrev_b32_e32 v58, 3,   v58\n"
                    "  ds_load_b64       v[35:36], v57\n"
                    "  ds_load_b64       v[53:54], v58 offset:4096\n"
                    "  v_lshlrev_b32_e32 v57, 3,   v%d\n"
                    "  v_and_b32_e32     v57, s76, v57\n"
                    "  v_lshrrev_b32_e32 v58, 9,   v%d\n"
                    "  v_lshlrev_b32_e32 v58, 3,   v58\n"
                    "  ds_load_b64       v[38:39], v57\n"
                    "  ds_load_b64       v[55:56], v58 offset:4096\n",
                    cur_b + 1, cur_b + 1, cur_b + 4, cur_b + 4);
                s += lut;
            } else {
                char lut[1280];
                std::snprintf(lut, sizeof(lut),
                    "  v_lshlrev_b32_e32 v57, 2,   v%d\n"
                    "  v_and_b32_e32     v57, s76, v57\n"
                    "  v_lshrrev_b32_e32 v58, 6,   v%d\n"
                    "  v_and_b32_e32     v58, s76, v58\n"
                    "  v_bfe_u32         v59, v%d, v22, 7\n"
                    "  v_lshlrev_b32_e32 v59, 3,   v59\n"
                    "  ds_load_b32       v35,      v57 offset:1024\n"
                    "  ds_load_b32       v36,      v58 offset:1024\n"
                    "  ds_load_b64       v[53:54], v59\n"
                    "  v_lshlrev_b32_e32 v57, 2,   v%d\n"
                    "  v_and_b32_e32     v57, s76, v57\n"
                    "  v_lshrrev_b32_e32 v58, 6,   v%d\n"
                    "  v_and_b32_e32     v58, s76, v58\n"
                    "  v_bfe_u32         v59, v%d, v22, 7\n"
                    "  v_lshlrev_b32_e32 v59, 3,   v59\n"
                    "  ds_load_b32       v38,      v57 offset:1024\n"
                    "  ds_load_b32       v39,      v58 offset:1024\n"
                    "  ds_load_b64       v[55:56], v59\n",
                    cur_b + 1, cur_b + 1, cur_b + 2,
                    cur_b + 4, cur_b + 4, cur_b + 5);
                s += lut;
            }
            // 2) Overlap batched X[0..min(cnt,4)-1] global loads with LDS LUT fetch!
            emit_t8_iq_xbatch(0, tag + "x0_dn");
            // 3) If cnt <= 4 && s33 < s16, prefetch NEXT block's 6 W loads into alt W bank right now!
            s += "  s_mov_b32 s78, 0\n"
                 "  s_cmp_gt_u32 s32, 4\n"
                 "  s_cbranch_scc1 " + tag + "nopf0\n"
                 "  s_cmp_lt_u32 s33, s16\n"
                 "  s_cbranch_scc0 " + tag + "nopf0\n";
            emit_t8_iq_wld(nxt_bank);
            s += "  s_mov_b32 s78, 1\n"
                 + tag + "nopf0:\n";
            // 4) Compute BOTH rows' w_scale while LDS LUT completes, then apply 2's complement signs!
            if (!is_iq3) {
                char sc[768];
                std::snprintf(sc, sizeof(sc),
                    "  v_lshrrev_b32_e32 v37, v22, v%d\n"
                    "  v_and_b32_e32     v37, 15,  v37\n"
                    "  v_cvt_f32_u32_e32 v37, v37\n"
                    "  v_add_f32_e32     v37, 0.5, v37\n"
                    "  v_cvt_f32_f16_e32 v57, v%d\n"
                    "  v_mul_f32_e32     v37, v57, v37\n"
                    "  v_mul_f32_e32     v37, s77, v37\n"
                    "  v_lshrrev_b32_e32 v40, v22, v%d\n"
                    "  v_and_b32_e32     v40, 15,  v40\n"
                    "  v_cvt_f32_u32_e32 v40, v40\n"
                    "  v_add_f32_e32     v40, 0.5, v40\n"
                    "  v_cvt_f32_f16_e32 v58, v%d\n"
                    "  v_mul_f32_e32     v40, v58, v40\n"
                    "  v_mul_f32_e32     v40, s77, v40\n",
                    cur_b + 2, cur_b, cur_b + 5, cur_b + 3);
                s += sc;
            } else {
                char sc[768];
                std::snprintf(sc, sizeof(sc),
                    "  v_lshrrev_b32_e32 v37, 28,  v%d\n"
                    "  v_cvt_f32_u32_e32 v37, v37\n"
                    "  v_add_f32_e32     v37, 0.5, v37\n"
                    "  v_cvt_f32_f16_e32 v57, v%d\n"
                    "  v_mul_f32_e32     v37, v57, v37\n"
                    "  v_mul_f32_e32     v37, s77, v37\n"
                    "  v_lshrrev_b32_e32 v40, 28,  v%d\n"
                    "  v_cvt_f32_u32_e32 v40, v40\n"
                    "  v_add_f32_e32     v40, 0.5, v40\n"
                    "  v_cvt_f32_f16_e32 v58, v%d\n"
                    "  v_mul_f32_e32     v40, v58, v40\n"
                    "  v_mul_f32_e32     v40, s77, v40\n",
                    cur_b + 2, cur_b, cur_b + 5, cur_b + 3);
                s += sc;
            }
            s += "  s_waitcnt lgkmcnt(0)\n"
                 "  v_xor_b32_e32     v35, v35, v53\n"
                 "  v_and_b32_e32     v53, s75, v53\n"
                 "  v_add_nc_u32_e32  v35, v35, v53\n"
                 "  v_xor_b32_e32     v36, v36, v54\n"
                 "  v_and_b32_e32     v54, s75, v54\n"
                 "  v_add_nc_u32_e32  v36, v36, v54\n"
                 "  v_xor_b32_e32     v38, v38, v55\n"
                 "  v_and_b32_e32     v55, s75, v55\n"
                 "  v_add_nc_u32_e32  v38, v38, v55\n"
                 "  v_xor_b32_e32     v39, v39, v56\n"
                 "  v_and_b32_e32     v56, s75, v56\n"
                 "  v_add_nc_u32_e32  v39, v39, v56\n"
                 // 5) Wait ONLY for X[0..min(cnt,4)-1] (vmcnt(6) if next W is in flight, else vmcnt(0)!)
                 "  s_cmp_eq_u32 s78, 0\n"
                 "  s_cbranch_scc1 " + tag + "w0\n"
                 "  s_waitcnt vmcnt(6)\n"
                 "  s_branch " + tag + "wdn\n"
                 + tag + "w0:\n"
                 "  s_waitcnt vmcnt(0)\n"
                 + tag + "wdn:\n";
            // 6) Execute DP4As for tokens 0..min(cnt,4)-1 on BOTH rows while next W stays in flight!
            emit_t8_iq_dotbatch(0, tag + "d0_dn");
            // 7) If cnt > 4, load X[4..cnt-1] + prefetch next W (if s33 < s16) + compute tokens 4..cnt-1!
            s += "  s_cmp_le_u32 s32, 4\n"
                 "  s_cbranch_scc1 " + tag + "hi_dn\n";
            emit_t8_iq_xbatch(4, tag + "x4_dn");
            s += "  s_cmp_lt_u32 s33, s16\n"
                 "  s_cbranch_scc0 " + tag + "w4_0\n";
            emit_t8_iq_wld(nxt_bank);
            s += "  s_mov_b32 s78, 1\n"
                 "  s_waitcnt vmcnt(6)\n"
                 "  s_branch " + tag + "w4_dn\n"
                 + tag + "w4_0:\n"
                 "  s_waitcnt vmcnt(0)\n"
                 + tag + "w4_dn:\n";
            emit_t8_iq_dotbatch(4, tag + "d4_dn");
            s += tag + "hi_dn:\n"
                 "  v_add_nc_u32_e32  v17, 384, v17\n"
                 "  v_add_nc_u32_e32  v18, 384, v18\n"
                 "  s_cmp_eq_u32 s78, 0\n"
                 "  s_cbranch_scc1 " + pfx + "reduce\n";
            if (phase == 1) {
                s += "  s_branch " + pfx + "p0_top\n";
            }
        };

        s += "  s_mov_b32 s33, 0\n"
             "  s_cmp_lt_u32 s33, s16\n"
             "  s_cbranch_scc0 " + pfx + "reduce\n";
        emit_t8_iq_wld(0);
        emit_t8_iq_phase(0);
        emit_t8_iq_phase(1);
    } else if (kind == 6 || kind == 8) {
        // IQ2_S (kind==6, 82 B/256) or IQ3_S (kind==8, 110 B/256): 1 superblock/iter, LDS LUT
        const bool is_iq3s = (kind == 8);
        s += R"ASM(  v_lshrrev_b32_e32 v27, 1,  v0           ; ib16 = lane >> 1 (0..15)
  v_mul_lo_u32      v28, v27, 24          ; ib16 * 24
  v_and_b32_e32     v29, 1,  v0           ; half = lane & 1
  v_lshlrev_b32_e32 v29, 3,  v29          ; half * 8
  v_add_nc_u32_e32  v18, v28, v29         ; x_qs_off
  v_add_nc_u32_e32  v19, 16,  v28         ; x_d_off
  v_mov_b32_e32     v20, 0                ; d_off
  v_lshrrev_b32_e32 v38, 2,   v0          ; ib32 = lane >> 2
  v_and_b32_e32     v41, 3,   v0
  v_lshlrev_b32_e32 v41, 1,   v41         ; qh_sh = 2 * (lane & 3)
)ASM";
        if (!is_iq3s) {
            s += R"ASM(  v_add_nc_u32_e32  v21, 2,   v0          ; qs_off = 2 + lane
  v_add_nc_u32_e32  v22, 34,  v0          ; signs_off = 34 + lane
  v_add_nc_u32_e32  v23, 66,  v38         ; qh_off = 66 + ib32
  v_add_nc_u32_e32  v40, 74,  v38         ; sc_off = 74 + ib32
  v_and_b32_e32     v42, 1,   v27
  v_lshlrev_b32_e32 v42, 2,   v42         ; sc_sh = ((lane >> 1) & 1) * 4
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_u16  v24, v20, s[8:9]
  global_load_u8   v25, v21, s[8:9]
  global_load_u8   v26, v22, s[8:9]
  global_load_u8   v38, v23, s[8:9]
  global_load_u8   v39, v40, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v28, v41, v38
  v_and_b32_e32     v28, 3,   v28
  v_lshl_or_b32     v28, v28, 8, v25
  v_lshlrev_b32_e32 v28, 3,   v28         ; grid_lds (0..8184)
  v_lshlrev_b32_e32 v29, 3,   v26
  v_add_nc_u32_e32  v29, 8192, v29        ; sign_lds (8192..10232)
  ds_load_b64       v[30:31], v28
  ds_load_b64       v[32:33], v29
  v_lshrrev_b32_e32 v34, v42, v39
  v_and_b32_e32     v34, 15,  v34
  v_cvt_f32_u32_e32 v34, v34
  v_add_f32_e32     v34, 0.5, v34
  v_cvt_f32_f16_e32 v35, v24
  v_mul_f32_e32     v34, v35, v34
  v_mul_f32_e32     v34, 0x3e800000, v34  ; w_scale = d * (0.5 + ls) * 0.25
  s_waitcnt lgkmcnt(0)
)ASM";
        } else {
            s += R"ASM(  v_lshlrev_b32_e32 v21, 1,   v0
  v_add_nc_u32_e32  v21, 2,   v21         ; qs16_off = 2 + 2*lane
  v_add_nc_u32_e32  v22, 66,  v38         ; qh_off = 66 + ib32
  v_add_nc_u32_e32  v23, 74,  v0          ; signs_off = 74 + lane
  v_lshrrev_b32_e32 v40, 3,   v0
  v_add_nc_u32_e32  v40, 106, v40         ; sc_off = 106 + (lane >> 3)
  v_and_b32_e32     v42, 1,   v38
  v_lshlrev_b32_e32 v42, 2,   v42         ; sc_sh = (ib32 & 1) * 4
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_u16  v24, v20, s[8:9]
  global_load_u16  v25, v21, s[8:9]
  global_load_u8   v26, v22, s[8:9]
  global_load_u8   v38, v23, s[8:9]
  global_load_u8   v39, v40, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v27, v41, v26
  v_and_b32_e32     v28, 1,   v27
  v_and_b32_e32     v29, 255, v25
  v_lshl_or_b32     v28, v28, 8, v29
  v_lshlrev_b32_e32 v28, 2,   v28         ; grid0_lds (0..2044)
  v_lshrrev_b32_e32 v27, 1,   v27
  v_and_b32_e32     v27, 1,   v27
  v_lshrrev_b32_e32 v29, 8,   v25
  v_lshl_or_b32     v27, v27, 8, v29
  v_lshlrev_b32_e32 v27, 2,   v27         ; grid1_lds (0..2044)
  v_lshlrev_b32_e32 v29, 3,   v38
  v_add_nc_u32_e32  v29, 2048, v29        ; sign_lds (2048..4088)
  ds_load_b32       v30,      v28
  ds_load_b32       v31,      v27
  ds_load_b64       v[32:33], v29
  v_lshrrev_b32_e32 v34, v42, v39
  v_and_b32_e32     v34, 15,  v34
  v_lshl_or_b32     v34, v34, 1, 1
  v_cvt_f32_u32_e32 v34, v34
  v_cvt_f32_f16_e32 v35, v24
  v_mul_f32_e32     v34, v35, v34         ; w_scale = d * (1 + 2*ls)
  s_waitcnt lgkmcnt(0)
)ASM";
        }
        s += R"ASM(  v_xor_b32_e32     v30, v30, v32
  v_and_b32_e32     v32, 0x01010101, v32
  v_add_nc_u32_e32  v30, v30, v32
  v_xor_b32_e32     v31, v31, v33
  v_and_b32_e32     v33, 0x01010101, v33
  v_add_nc_u32_e32  v31, v31, v33
)ASM";
        for (int t = 0; t < 8; ++t) {
            char tbuf[768];
            std::snprintf(tbuf, sizeof(tbuf),
                "%s"
                "  global_load_b64   v[12:13], v18, s[%d:%d]\n"
                "  global_load_b32   v14,      v19, s[%d:%d]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_dot4_i32_iu8    v36, v30, v12, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v31, v13, v36 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_mul_f32_e32     v37, v34, v14\n"
                "  v_fmac_f32_e32    v%d, v37, v36\n",
                (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "adv\n").c_str(),
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                t + 1);
            s += tbuf;
        }
        const int iq_blk_bytes = is_iq3s ? 110 : 82;
        char adv[384];
        std::snprintf(adv, sizeof(adv),
            "%sadv:\n"
            "  v_add_nc_u32_e32  v20, %d, v20\n"
            "  v_add_nc_u32_e32  v21, %d, v21\n"
            "  v_add_nc_u32_e32  v22, %d, v22\n"
            "  v_add_nc_u32_e32  v23, %d, v23\n"
            "  v_add_nc_u32_e32  v40, %d, v40\n"
            "  v_add_nc_u32_e32  v18, 384, v18\n"
            "  v_add_nc_u32_e32  v19, 384, v19\n"
            "  s_add_u32         s33, s33, 1\n"
            "  s_branch %sqloop\n",
            pfx.c_str(), iq_blk_bytes, iq_blk_bytes, iq_blk_bytes, iq_blk_bytes, iq_blk_bytes, pfx.c_str());
        s += adv;
    } else if (kind == 7) {
        // IQ4_NL (kind==7, 18 B/32): 16 blocks/iter (512 elems/wave), 16 B LDS LUT @ 0
        s += R"ASM(  v_lshrrev_b32_e32 v25, 1, v0            ; blk = lane >> 1 (0..15)
  v_and_b32_e32     v26, 1, v0            ; sub = lane & 1 (0..1)
  v_mul_lo_u32      v20, v25, 18          ; w_d_off = blk * 18
  v_lshlrev_b32_e32 v26, 3, v26           ; sub * 8
  v_add_nc_u32_e32  v21, 2, v26
  v_add_nc_u32_e32  v21, v20, v21         ; w_qs_off
  v_mul_lo_u32      v18, v25, 48          ; x_blk_off = blk * 48
  v_add_nc_u32_e32  v19, v18, v26         ; x_q0_off
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_add_nc_u32_e32   v27, s33, v25
  v_cmp_gt_u32_e32   vcc_lo, s16, v27
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(adv
  global_load_u16  v22,      v20, s[8:9]
  global_load_b64  v[28:29], v21, s[8:9]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v22, v22
)ASM";
        append_iq4_lut_pack_pair(s, "v28", "v30", "v31");
        append_iq4_lut_pack_pair(s, "v29", "v32", "v33");
        for (int t = 0; t < 8; ++t) {
            char tbuf[896];
            std::snprintf(tbuf, sizeof(tbuf),
                "%s"
                "  global_load_b64   v[12:13], v19, s[%d:%d]\n"
                "  global_load_b32   v14,      v18, s[%d:%d] offset:16\n"
                "  global_load_b64   v[16:17], v19, s[%d:%d] offset:24\n"
                "  global_load_b32   v15,      v18, s[%d:%d] offset:40\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_dot4_i32_iu8    v36, v30, v12, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v37, v31, v16, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v32, v13, v36 neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v37, v33, v17, v37 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_mul_f32_e32     v36, v36, v14\n"
                "  v_fmac_f32_e32    v36, v37, v15\n"
                "  v_fmac_f32_e32    v%d, v22, v36\n",
                (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "adv\n").c_str(),
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                t + 1);
            s += tbuf;
        }
        s += pfx + R"ASM(adv:
  s_mov_b32        exec_lo, s70
  v_add_nc_u32_e32 v20, 288, v20
  v_add_nc_u32_e32 v21, 288, v21
  v_add_nc_u32_e32 v18, 768, v18
  v_add_nc_u32_e32 v19, 768, v19
  s_add_u32        s33, s33, 16
  s_branch )ASM" + pfx + "qloop\n";
    } else if (kind == 9) {
        // IQ4_XS (kind==9, 136 B/256): 2 superblocks/iter (512 elems/wave), 16 B LDS LUT @ 0
        s += R"ASM(  v_lshrrev_b32_e32 v22, 4,  v0           ; hw = lane >> 4 (0..1)
  v_and_b32_e32     v26, 15, v0           ; l16 = lane & 15
  v_lshrrev_b32_e32 v27, 1,  v26          ; ib = l16 >> 1 (0..7)
  v_and_b32_e32     v36, 1,  v26          ; sub = l16 & 1 (0..1)
  v_mul_lo_u32      v20, v22, 136         ; w_hdr_off = hw * 136
  v_lshlrev_b32_e32 v21, 3,  v26          ; l16 * 8
  v_add_nc_u32_e32  v21, 8,  v21
  v_add_nc_u32_e32  v21, v20, v21         ; w_qs_off
  v_mul_lo_u32      v18, v27, 48          ; ib * 48
  v_mul_lo_u32      v37, v22, 384         ; hw * 384
  v_add_nc_u32_e32  v18, v37, v18         ; x_blk_off
  v_lshlrev_b32_e32 v36, 3,  v36          ; sub * 8
  v_add_nc_u32_e32  v19, v18, v36         ; x_q0_off
  v_lshlrev_b32_e32 v23, 2,  v27          ; 4 * ib
  v_lshlrev_b32_e32 v24, 1,  v27          ; 2 * ib
  v_add_nc_u32_e32  v24, 16, v24          ; 16 + 2 * ib
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_add_nc_u32_e32   v27, s33, v22
  v_cmp_gt_u32_e32   vcc_lo, s16, v27
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(adv
  global_load_b64  v[25:26], v20, s[8:9]
  global_load_b64  v[28:29], v21, s[8:9]
  s_waitcnt vmcnt(0)
  v_and_b32_e32     v34, 0xffff, v25
  v_cvt_f32_f16_e32 v34, v34
  v_lshrrev_b32_e32 v36, v23, v26
  v_and_b32_e32     v36, 15,  v36
  v_lshrrev_b32_e32 v37, v24, v25
  v_and_b32_e32     v37, 3,   v37
  v_lshl_or_b32     v36, v37, 4, v36
  v_subrev_nc_u32_e32 v36, 32, v36
  v_cvt_f32_i32_e32 v36, v36
  v_mul_f32_e32     v34, v34, v36
)ASM";
        append_iq4_lut_pack_pair(s, "v28", "v30", "v31");
        append_iq4_lut_pack_pair(s, "v29", "v32", "v33");
        for (int t = 0; t < 8; ++t) {
            char tbuf[896];
            std::snprintf(tbuf, sizeof(tbuf),
                "%s"
                "  global_load_b64   v[12:13], v19, s[%d:%d]\n"
                "  global_load_b32   v14,      v18, s[%d:%d] offset:16\n"
                "  global_load_b64   v[16:17], v19, s[%d:%d] offset:24\n"
                "  global_load_b32   v15,      v18, s[%d:%d] offset:40\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_dot4_i32_iu8    v36, v30, v12, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v37, v31, v16, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v36, v32, v13, v36 neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v37, v33, v17, v37 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v36, v36\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_mul_f32_e32     v36, v36, v14\n"
                "  v_fmac_f32_e32    v36, v37, v15\n"
                "  v_fmac_f32_e32    v%d, v34, v36\n",
                (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "adv\n").c_str(),
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                t + 1);
            s += tbuf;
        }
        s += pfx + R"ASM(adv:
  s_mov_b32        exec_lo, s70
  v_add_nc_u32_e32 v20, 272, v20
  v_add_nc_u32_e32 v21, 272, v21
  v_add_nc_u32_e32 v18, 768, v18
  v_add_nc_u32_e32 v19, 768, v19
  s_add_u32        s33, s33, 2
  s_branch )ASM" + pfx + "qloop\n";
    } else {
        // Q6_K (kind == 3): 1 superblock/iter (256 elems/wave)
        s += R"ASM(  v_lshrrev_b32_e32 v20, 4,  v0
  v_bfe_u32         v21, v0, 3, 1
  v_and_b32_e32     v22, 7,  v0
  v_lshlrev_b32_e32 v23, 3,  v20
  v_lshlrev_b32_e32 v24, 1,  v21
  v_lshrrev_b32_e32 v25, 2,  v22
  v_add_nc_u32_e32  v23, v23, v24
  v_add_nc_u32_e32  v23, v23, v25
  v_mul_lo_u32      v23, v23, 24
  v_and_b32_e32     v24, 3,  v22
  v_lshlrev_b32_e32 v24, 2,  v24
  v_add_nc_u32_e32  v18, v23, v24         ; x_lo_qs_off
  v_add_nc_u32_e32  v19, 16,  v23         ; x_lo_ds_off
  v_lshlrev_b32_e32 v22, 2,  v22
  v_lshlrev_b32_e32 v24, 2,  v0           ; ql_off
  v_lshlrev_b32_e32 v25, 5,  v20
  v_add_nc_u32_e32  v25, v25, v22
  v_add_nc_u32_e32  v25, 128, v25         ; qh_off
  v_min_u32_e32     v23, 8,   v0
  v_lshlrev_b32_e32 v23, 1,   v23
  v_add_nc_u32_e32  v23, 192, v23         ; hdr_off
  v_lshlrev_b32_e32 v28, 2,  v20
  v_add_nc_u32_e32  v28, v28, v21
  v_add_nc_u32_e32  v29, 2,  v28
  v_lshlrev_b32_e32 v28, 2,  v28
  v_lshlrev_b32_e32 v29, 2,  v29
  v_lshrrev_b32_e32 v30, 4,  v22
  v_lshlrev_b32_e32 v30, 3,  v30
  v_lshlrev_b32_e32 v10, 1,  v21          ; qh_sh0
  v_add_nc_u32_e32  v11, 4,  v10          ; qh_sh1
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_u16  v20, v23, s[8:9]
  global_load_b32  v21, v24, s[8:9]
  global_load_b32  v22, v25, s[8:9]
  s_waitcnt vmcnt(0)
  v_readlane_b32    s36, v20, 8
  ds_bpermute_b32   v38, v28, v20
  ds_bpermute_b32   v39, v29, v20
  v_cvt_f32_f16_e32 v40, s36
  s_waitcnt lgkmcnt(0)
  v_bfe_i32         v38, v38, v30, 8
  v_bfe_i32         v39, v39, v30, 8
  v_cvt_f32_i32_e32 v38, v38
  v_cvt_f32_i32_e32 v39, v39
  v_mul_f32_e32     v38, v40, v38         ; d * sc_lo
  v_mul_f32_e32     v39, v40, v39         ; d * sc_hi
  v_lshrrev_b32_e32 v41, v10, v22
  v_and_b32_e32     v41, 0x03030303, v41
  v_and_b32_e32     v42, 0x0f0f0f0f, v21
  v_lshl_or_b32     v42, v41, 4, v42      ; w_lo
  v_lshrrev_b32_e32 v43, v11, v22
  v_and_b32_e32     v43, 0x03030303, v43
  v_lshrrev_b32_e32 v44, 4, v21
  v_and_b32_e32     v44, 0x0f0f0f0f, v44
  v_lshl_or_b32     v44, v43, 4, v44      ; w_hi
)ASM";
        for (int t = 0; t < 8; ++t) {
            char tbuf[1024];
            std::snprintf(tbuf, sizeof(tbuf),
                "%s"
                "  global_load_b32  v12,      v18, s[%d:%d]\n"
                "  global_load_b32  v13,      v18, s[%d:%d] offset:96\n"
                "  global_load_b64  v[14:15], v19, s[%d:%d]\n"
                "  global_load_b64  v[16:17], v19, s[%d:%d] offset:96\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_mul_f32_e32    v15, 0xc2000000, v15\n"
                "  v_mul_f32_e32    v17, 0xc2000000, v17\n"
                "  v_dot4_i32_iu8   v40, v42, v12, 0 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v40, v40\n"
                "  v_fma_f32        v40, v40, v14, v15\n"
                "  v_fmac_f32_e32   v%d, v38, v40\n"
                "  v_dot4_i32_iu8   v45, v44, v13, 0 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v45, v45\n"
                "  v_fma_f32        v45, v45, v16, v17\n"
                "  v_fmac_f32_e32   v%d, v39, v45\n",
                (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "adv\n").c_str(),
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                t + 1, t + 1);
            s += tbuf;
        }
        s += pfx + R"ASM(adv:
  v_add_nc_u32_e32  v23, 210, v23
  v_add_nc_u32_e32  v24, 210, v24
  v_add_nc_u32_e32  v25, 210, v25
  v_add_nc_u32_e32  v18, 384, v18
  v_add_nc_u32_e32  v19, 384, v19
  s_add_u32         s33, s33, 1
  s_branch )ASM" + pfx + "qloop\n";
    }

    // Wave32 butterfly reduction + lane-0 stores for t = 0..cnt-1
    const std::string red_done = multi_row_lut ? (pfx + "rnext") : (pfx + "exit");
    s += pfx + "reduce:\n  v_mov_b32_e32 v46, 0\n";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int t = 0; t < 8; ++t) {
        if (t > 0) {
            s += "  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + red_done + "\n";
        }
        if (paired_iq_lut) {
            // Batched 2-row butterfly reduction (half as many lgkmcnt stalls!)
            for (int st = 0; st < 5; ++st) {
                char rbuf[256];
                std::snprintf(rbuf, sizeof(rbuf),
                    "  ds_swizzle_b32 v47, v%d offset:%s\n"
                    "  ds_swizzle_b32 v48, v%d offset:%s\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_add_f32_e32  v%d, v%d, v47\n"
                    "  v_add_f32_e32  v%d, v%d, v48\n",
                    t + 1, kSwiz[st], t + 9, kSwiz[st],
                    t + 1, t + 1, t + 9, t + 9);
                s += rbuf;
            }
            char stbuf[768];
            std::snprintf(stbuf, sizeof(stbuf),
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s38, vcc_lo\n"
                "  s_lshr_b32   s36, s%d, 8\n"
                "  s_and_b32    s37, s%d, 0xff\n"
                "  s_mul_i32    s34, s36, s27\n"
                "  s_mul_hi_u32 s35, s36, s27\n"
                "  s_mul_i32    s36, s37, s26\n"
                "  s_mul_hi_u32 s37, s37, s26\n"
                "  s_add_u32    s34, s34, s36\n"
                "  s_addc_u32   s35, s35, s37\n"
                "  s_add_u32    s36, s14, s34\n"
                "  s_addc_u32   s37, s15, s35\n"
                "  global_store_b32 v46, v%d, s[36:37]\n"
                "  s_cmp_eq_u32 s74, 0\n"
                "  s_cbranch_scc1 %sst1_sk_%d\n"
                "  s_add_u32    s36, s72, s34\n"
                "  s_addc_u32   s37, s73, s35\n"
                "  global_store_b32 v46, v%d, s[36:37]\n"
                "%sst1_sk_%d:\n"
                "  s_mov_b32 exec_lo, s38\n",
                40 + t, 40 + t, t + 1, pfx.c_str(), t, t + 9, pfx.c_str(), t);
            s += stbuf;
        } else {
            for (int st = 0; st < 5; ++st) {
                char rbuf[160];
                std::snprintf(rbuf, sizeof(rbuf),
                    "  ds_swizzle_b32 v47, v%d offset:%s\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_add_f32_e32  v%d, v%d, v47\n",
                    t + 1, kSwiz[st], t + 1, t + 1);
                s += rbuf;
            }
            char stbuf[512];
            std::snprintf(stbuf, sizeof(stbuf),
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s38, vcc_lo\n"
                "  s_lshr_b32   s36, s%d, 8\n"
                "  s_and_b32    s37, s%d, 0xff\n"
                "  s_mul_i32    s34, s36, s27\n"
                "  s_mul_hi_u32 s35, s36, s27\n"
                "  s_add_u32    s34, s14, s34\n"
                "  s_addc_u32   s35, s15, s35\n"
                "  s_mul_i32    s36, s37, s26\n"
                "  s_mul_hi_u32 s37, s37, s26\n"
                "  s_add_u32    s34, s34, s36\n"
                "  s_addc_u32   s35, s35, s37\n"
                "  global_store_b32 v46, v%d, s[34:35]\n"
                "  s_mov_b32 exec_lo, s38\n",
                40 + t, 40 + t, t + 1);
            s += stbuf;
        }
    }
    if (multi_row_lut) {
        s += pfx + "rnext:\n";
        s += paired_iq_lut ? "  s_add_u32    s64, s64, 2\n"
                           : "  s_add_u32    s64, s64, 1\n";
        s += "  s_cmp_lt_u32 s64, 8\n"
             "  s_cbranch_scc1 " + pfx + "rloop\n";
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// 15. Batch T1: M=5..8 single-weight-read kernels (Q8_0 F32, BF16/F16, Q4_K/Q5_K/Q6_K DP4A),
//     Fused MoE Down + Weighted Sum (Q4_K/Q5_K/Q6_K DP4A),
//     Fused Expert-Grouped MoE Gate+Up+SwiGLU (t8_glu Q8_0/Q4_K/Q5_K/Q6_K DP4A).
// =============================================================================

static inline void append_dp4a_m8_prologue(std::string & s, const std::string & pfx, int vgprs, int sgprs) {
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
        "  .workgroup_id x y z\n"
        "  .vgprs %d\n"
        "  .sgprs %d\n"
        "  .lds 0\n"
        "  .kernarg_size 64\n"
        "  .max_workgroup_size 32\n"
        "  .arg by_value 0 64\n\n",
        vgprs, sgprs);
    s += hdr;
    s += R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (Q8_16)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s29, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s29, s23
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(noz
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
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zdone
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
)ASM" + pfx + R"ASM(zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 )ASM" + pfx + R"ASM(zdone
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch )ASM" + pfx + R"ASM(zdiv
)ASM" + pfx + R"ASM(zdone:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM" + pfx + R"ASM(noz:

  ; w_ptr = src0 + row * nb01 -> s[8:9]
  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; dst_ptr = dst + m0 * nb1 + row * 4 -> s[30:31]
  s_mul_i32    s32, s29, s22
  s_mul_hi_u32 s33, s29, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 8 token Q8_16 pointers: s[10:11]=x0, s[12:13]=x1, s[14:15]=x2, s[34:35]=x3,
  ;                          s[48:49]=x4, s[50:51]=x5, s[52:53]=x6, s[54:55]=x7
  s_sub_u32    s24, s23, 1                ; M - 1
)ASM";
    const int x_dst[7] = { 12, 14, 34, 48, 50, 52, 54 };
    for (int t = 1; t <= 7; ++t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  s_add_u32    s25, s29, %d\n"
            "  s_min_u32    s25, s25, s24\n"
            "  s_mul_i32    s32, s25, s21\n"
            "  s_mul_hi_u32 s33, s25, s21\n"
            "  s_add_u32    s%d, s10, s32\n"
            "  s_addc_u32   s%d, s11, s33\n",
            t, x_dst[t - 1], x_dst[t - 1] + 1);
        s += buf;
    }
    s += R"ASM(  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_sub_u32    s26, s23, s29              ; m_rem = M - m0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
)ASM";
}

static inline void append_dp4a_m8_epilogue(std::string & s, const std::string & pfx) {
    s += pfx + "reduce:\n";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    s += "  s_cmp_lt_u32 s26, 5\n  s_cbranch_scc1 " + pfx + "store\n";
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v5 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v6 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v7 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v8 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v5, v5, v32\n";
        s += "  v_add_f32_e32 v6, v6, v33\n";
        s += "  v_add_f32_e32 v7, v7, v34\n";
        s += "  v_add_f32_e32 v8, v8, v35\n";
    }
    s += pfx + "store:\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n"
         "  v_mov_b32_e32 v32, 0\n"
         "  global_store_b32 v32, v1, s[30:31]\n";
    for (int t = 2; t <= 8; ++t) {
        char buf[224];
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_lt_u32  s26, %d\n"
            "  s_cbranch_scc1 %sexit\n"
            "  s_add_u32     s30, s30, s22\n"
            "  s_addc_u32    s31, s31, 0\n"
            "  global_store_b32 v32, v%d, s[30:31]\n",
            t, pfx.c_str(), t);
        s += buf;
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// 15a. Q4_K / Q5_K x 8 tokens Q8_16 DP4A: 16-lane b64 (2 superblocks/wave, 2x double-buffered x, m_rem early exit!)
static inline void append_mul_mat_w32_q45_K_m8_dp4a(std::string & s, const char * name, bool is_q5) {
    const std::string pfx = std::string(".L") + name + "_";
    const int blk_bytes = is_q5 ? 176 : 144;
    const int qs_base   = is_q5 ? 48  : 16;
    s += "\n.kernel "; s += name; s += "\n";
    append_dp4a_m8_prologue(s, pfx, is_q5 ? 64 : 56, 64);
    {
        char gbuf[1536];
        std::snprintf(gbuf, sizeof(gbuf),
            "  v_lshrrev_b32_e32 v46, 4,  v0           ; hw = lane >> 4 (my_sb init)\n"
            "  v_and_b32_e32     v42, 15, v0           ; l16 = lane & 15\n"
            "  v_lshrrev_b32_e32 v27, 2,  v42          ; g\n"
            "  v_and_b32_e32     v26, 1,  v27\n"
            "  v_lshlrev_b32_e32 v26, 4,  v26          ; sh\n"
            "  v_and_b32_e32     v43, 3,  v42          ; sub\n"
            "  v_lshrrev_b32_e32 v44, 1,  v43\n"
            "  v_lshlrev_b32_e32 v45, 2,  v27\n"
            "  v_add_nc_u32_e32  v44, v45, v44\n"
            "  v_mul_lo_u32      v44, v44, 24\n"
            "  v_mul_lo_u32      v45, v46, 384\n"
            "  v_add_nc_u32_e32  v44, v45, v44\n"
            "  v_and_b32_e32     v45, 1,  v43\n"
            "  v_lshlrev_b32_e32 v45, 3,  v45\n"
            "  v_add_nc_u32_e32  v10, v44, v45         ; x_lo_qs_off (b64)\n"
            "  v_add_nc_u32_e32  v11, 16,  v44         ; x_lo_ds_off (b64)\n"
            "  v_mul_lo_u32      v45, v46, %d\n"
            "  v_lshlrev_b32_e32 v40, 2,  v43\n"
            "  v_add_nc_u32_e32  v40, v45, v40         ; hdr_off\n"
            "  v_lshlrev_b32_e32 v41, 3,  v42\n"
            "  v_add_nc_u32_e32  v41, %d,  v41\n"
            "  v_add_nc_u32_e32  v41, v45, v41         ; qs_off (b64)\n",
            blk_bytes, qs_base);
        s += gbuf;
    }
    if (is_q5) {
        s += "  v_lshlrev_b32_e32 v58, 3,  v43\n"
             "  v_add_nc_u32_e32  v58, 16, v58\n"
             "  v_add_nc_u32_e32  v58, v45, v58         ; qh_off (b64)\n"
             "  v_lshlrev_b32_e32 v59, 1,  v27          ; qh_sh0\n"
             "  v_add_nc_u32_e32  v60, 1,  v59          ; qh_sh1\n";
    }
    s += "  v_lshlrev_b32_e32 v42, 6,  v46\n"
         "  v_add_nc_u32_e32  v43, 4,  v42\n"
         "  v_add_nc_u32_e32  v44, 8,  v42\n"
         "  v_add_nc_u32_e32  v45, 12, v42\n"
         "  s_mov_b32         s25, 0\n"
         + pfx + "qloop:\n"
         "  s_cmp_lt_u32  s25, s16\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v46\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "qnext\n"
         "  global_load_b32  v9,       v40, s[8:9]\n";
    if (is_q5) {
        s += "  global_load_b64  v[56:57], v58, s[8:9]\n";
    }
    s += "  global_load_b64  v[20:21], v41, s[8:9]\n"
         "  global_load_b64  v[12:13], v10, s[10:11]\n"
         "  global_load_b64  v[14:15], v10, s[10:11] offset:48\n"
         "  global_load_b64  v[16:17], v11, s[10:11]\n"
         "  global_load_b64  v[18:19], v11, s[10:11] offset:48\n"
         "  s_waitcnt vmcnt(4)\n"
         "  ds_bpermute_b32   v32, v42, v9\n"
         "  ds_bpermute_b32   v28, v43, v9\n"
         "  ds_bpermute_b32   v29, v44, v9\n"
         "  ds_bpermute_b32   v30, v45, v9\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_lshrrev_b32_e32 v33, 16, v32\n"
         "  v_and_b32_e32     v32, 0xffff, v32\n"
         "  v_cvt_f32_f16_e32 v32, v32\n"
         "  v_cvt_f32_f16_e32 v33, v33\n"
         "  v_lshrrev_b32_e32 v28, v26, v28\n"
         "  v_lshrrev_b32_e32 v29, v26, v29\n"
         "  v_lshrrev_b32_e32 v30, v26, v30\n"
         "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
         "  v_and_b32_e32     v34, 63, v28\n"
         "  v_and_b32_e32     v35, 63, v29\n"
         "  v_bfe_u32         v36, v28, 8, 6\n"
         "  v_bfe_u32         v37, v29, 8, 6\n"
         "  v_and_b32_e32     v38, 15, v30\n"
         "  v_bfe_u32         v39, v28, 6, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
         "  v_bfe_u32         v38, v30, 4, 4\n"
         "  v_bfe_u32         v39, v29, 6, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
         "  v_bfe_u32         v38, v30, 8, 4\n"
         "  v_bfe_u32         v39, v28, 14, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
         "  v_bfe_u32         v38, v30, 12, 4\n"
         "  v_bfe_u32         v39, v29, 14, 2\n"
         "  v_lshl_or_b32     v38, v39, 4, v38\n"
         "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
         "  v_cvt_f32_u32_e32 v34, v34\n"
         "  v_cvt_f32_u32_e32 v35, v35\n"
         "  v_cvt_f32_u32_e32 v36, v36\n"
         "  v_cvt_f32_u32_e32 v37, v37\n"
         "  v_mul_f32_e32     v34, v32, v34\n"
         "  v_mul_f32_e32     v35, v33, v35\n"
         "  v_mul_f32_e32     v36, v32, v36\n"
         "  v_mul_f32_e32     v37, v33, v37\n"
         "  v_and_b32_e32     v22, 0x0f0f0f0f, v20\n"
         "  v_and_b32_e32     v23, 0x0f0f0f0f, v21\n"
         "  v_lshrrev_b32_e32 v24, 4, v20\n"
         "  v_and_b32_e32     v24, 0x0f0f0f0f, v24\n"
         "  v_lshrrev_b32_e32 v25, 4, v21\n"
         "  v_and_b32_e32     v25, 0x0f0f0f0f, v25\n";
    if (is_q5) {
        s += "  v_lshrrev_b32_e32 v39, v59, v56\n"
             "  v_and_b32_e32     v39, 0x01010101, v39\n"
             "  v_lshl_or_b32     v22, v39, 4, v22\n"
             "  v_lshrrev_b32_e32 v39, v59, v57\n"
             "  v_and_b32_e32     v39, 0x01010101, v39\n"
             "  v_lshl_or_b32     v23, v39, 4, v23\n"
             "  v_lshrrev_b32_e32 v39, v60, v56\n"
             "  v_and_b32_e32     v39, 0x01010101, v39\n"
             "  v_lshl_or_b32     v24, v39, 4, v24\n"
             "  v_lshrrev_b32_e32 v39, v60, v57\n"
             "  v_and_b32_e32     v39, 0x01010101, v39\n"
             "  v_lshl_or_b32     v25, v39, 4, v25\n";
    }
    static const char * kXReg8[8] = {
        "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]",
        "s[48:49]", "s[50:51]", "s[52:53]", "s[54:55]"
    };
    auto emit_m8_dot = [&](int cur, int t) {
        char dbuf[768];
        std::snprintf(dbuf, sizeof(dbuf),
            "  v_dot4_i32_iu8    v28, v22, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v28, v23, v%d, v28 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v28, v28\n"
            "  v_mul_f32_e32     v38, v34, v%d\n"
            "  v_fmac_f32_e32    v%d, v38, v28\n"
            "  v_dot4_i32_iu8    v29, v24, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v29, v25, v%d, v29 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v29, v29\n"
            "  v_mul_f32_e32     v38, v36, v%d\n"
            "  v_fmac_f32_e32    v%d, v38, v29\n"
            "  v_mul_f32_e32     v38, v35, v%d\n"
            "  v_fmac_f32_e32    v38, v37, v%d\n"
            "  v_add_f32_e32     v38, v38, v38\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            cur, cur + 1, cur + 4, t + 1,
            cur + 2, cur + 3, cur + 6, t + 1,
            cur + 5, cur + 7, t + 1, t + 1);
        s += dbuf;
    };
    for (int t = 0; t < 8; ++t) {
        const int cur = (t & 1) ? 48 : 12;
        const int nxt = (t & 1) ? 12 : 48;
        if (t < 7) {
            char pbuf[1024];
            std::snprintf(pbuf, sizeof(pbuf),
                "  s_cmp_le_u32 s26, %d\n"
                "  s_cbranch_scc1 %st%d_last\n"
                "  global_load_b64  v[%d:%d], v10, %s\n"
                "  global_load_b64  v[%d:%d], v10, %s offset:48\n"
                "  global_load_b64  v[%d:%d], v11, %s\n"
                "  global_load_b64  v[%d:%d], v11, %s offset:48\n"
                "  s_waitcnt vmcnt(4)\n",
                t + 1, pfx.c_str(), t,
                nxt, nxt + 1, kXReg8[t + 1], nxt + 2, nxt + 3, kXReg8[t + 1],
                nxt + 4, nxt + 5, kXReg8[t + 1], nxt + 6, nxt + 7, kXReg8[t + 1]);
            s += pbuf;
            emit_m8_dot(cur, t);
            s += "  s_branch " + pfx + "t" + std::to_string(t) + "_next\n"
                 + pfx + "t" + std::to_string(t) + "_last:\n"
                 "  s_waitcnt vmcnt(0)\n";
            emit_m8_dot(cur, t);
            s += "  s_branch " + pfx + "qnext\n"
                 + pfx + "t" + std::to_string(t) + "_next:\n";
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
            emit_m8_dot(cur, t);
        }
    }
    char adv[384];
    if (is_q5) {
        std::snprintf(adv, sizeof(adv),
            "%sqnext:\n"
            "  s_mov_b32         exec_lo, s24\n"
            "  v_add_nc_u32_e32  v46, 2,   v46\n"
            "  v_add_nc_u32_e32  v40, %d,  v40\n"
            "  v_add_nc_u32_e32  v58, %d,  v58\n"
            "  v_add_nc_u32_e32  v41, %d,  v41\n"
            "  v_add_nc_u32_e32  v10, 768, v10\n"
            "  v_add_nc_u32_e32  v11, 768, v11\n"
            "  s_add_u32         s25, s25, 2\n"
            "  s_branch %sqloop\n\n",
            pfx.c_str(), 2 * blk_bytes, 2 * blk_bytes, 2 * blk_bytes, pfx.c_str());
    } else {
        std::snprintf(adv, sizeof(adv),
            "%sqnext:\n"
            "  s_mov_b32         exec_lo, s24\n"
            "  v_add_nc_u32_e32  v46, 2,   v46\n"
            "  v_add_nc_u32_e32  v40, %d,  v40\n"
            "  v_add_nc_u32_e32  v41, %d,  v41\n"
            "  v_add_nc_u32_e32  v10, 768, v10\n"
            "  v_add_nc_u32_e32  v11, 768, v11\n"
            "  s_add_u32         s25, s25, 2\n"
            "  s_branch %sqloop\n\n",
            pfx.c_str(), 2 * blk_bytes, 2 * blk_bytes, pfx.c_str());
    }
    s += adv;
    append_dp4a_m8_epilogue(s, pfx);
}

// 15b. Q6_K x 8 tokens Q8_16 DP4A (pipelined ping-pong X loads -> zero vmcnt(0) stalls per block!)
static inline void append_mul_mat_w32_q6_K_m8_dp4a(std::string & s) {
    const std::string pfx = ".Lmul_mat_w32_q6_K_m8_dp4a_";
    s += "\n.kernel mul_mat_w32_q6_K_m8_dp4a\n";
    append_dp4a_m8_prologue(s, pfx, 56, 64);
    s += R"ASM(  v_lshrrev_b32_e32 v20, 4,  v0
  v_bfe_u32         v21, v0, 3, 1
  v_and_b32_e32     v22, 7,  v0
  v_lshlrev_b32_e32 v23, 3,  v20
  v_lshlrev_b32_e32 v24, 1,  v21
  v_lshrrev_b32_e32 v25, 2,  v22
  v_add_nc_u32_e32  v23, v23, v24
  v_add_nc_u32_e32  v23, v23, v25
  v_mul_lo_u32      v23, v23, 24
  v_and_b32_e32     v24, 3,  v22
  v_lshlrev_b32_e32 v24, 2,  v24
  v_add_nc_u32_e32  v18, v23, v24         ; x_lo_qs_off
  v_add_nc_u32_e32  v19, 16,  v23         ; x_lo_ds_off
  v_lshlrev_b32_e32 v22, 2,  v22
  v_lshlrev_b32_e32 v24, 2,  v0           ; ql_off
  v_lshlrev_b32_e32 v25, 5,  v20
  v_add_nc_u32_e32  v25, v25, v22
  v_add_nc_u32_e32  v25, 128, v25         ; qh_off
  v_min_u32_e32     v23, 8,   v0
  v_lshlrev_b32_e32 v23, 1,   v23
  v_add_nc_u32_e32  v23, 192, v23         ; hdr_off
  v_lshlrev_b32_e32 v28, 2,  v20
  v_add_nc_u32_e32  v28, v28, v21
  v_add_nc_u32_e32  v29, 2,  v28
  v_lshlrev_b32_e32 v28, 2,  v28
  v_lshlrev_b32_e32 v29, 2,  v29
  v_lshrrev_b32_e32 v30, 4,  v22
  v_lshlrev_b32_e32 v30, 3,  v30
  v_lshlrev_b32_e32 v10, 1,  v21          ; qh_sh0
  v_add_nc_u32_e32  v11, 4,  v10          ; qh_sh1
  s_mov_b32         s25, 0
.Lmul_mat_w32_q6_K_m8_dp4a_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmul_mat_w32_q6_K_m8_dp4a_reduce
  global_load_u16  v20, v23, s[8:9]
  global_load_b32  v21, v24, s[8:9]
  global_load_b32  v22, v25, s[8:9]
  global_load_b32  v12,      v18, s[10:11]
  global_load_b32  v13,      v18, s[10:11] offset:96
  global_load_b64  v[14:15], v19, s[10:11]
  global_load_b64  v[16:17], v19, s[10:11] offset:96
  s_waitcnt vmcnt(4)
  v_readlane_b32    s36, v20, 8
  ds_bpermute_b32   v38, v28, v20
  ds_bpermute_b32   v39, v29, v20
  v_cvt_f32_f16_e32 v40, s36
  s_waitcnt lgkmcnt(0)
  v_bfe_i32         v38, v38, v30, 8
  v_bfe_i32         v39, v39, v30, 8
  v_cvt_f32_i32_e32 v38, v38
  v_cvt_f32_i32_e32 v39, v39
  v_mul_f32_e32     v38, v40, v38         ; d * sc_lo
  v_mul_f32_e32     v39, v40, v39         ; d * sc_hi
  v_lshrrev_b32_e32 v41, v10, v22
  v_and_b32_e32     v41, 0x03030303, v41
  v_and_b32_e32     v42, 0x0f0f0f0f, v21
  v_lshl_or_b32     v42, v41, 4, v42      ; w_lo
  v_lshrrev_b32_e32 v43, v11, v22
  v_and_b32_e32     v43, 0x03030303, v43
  v_lshrrev_b32_e32 v44, 4, v21
  v_and_b32_e32     v44, 0x0f0f0f0f, v44
  v_lshl_or_b32     v44, v43, 4, v44      ; w_hi
)ASM";
    static const char * kXReg8[8] = {
        "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]",
        "s[48:49]", "s[50:51]", "s[52:53]", "s[54:55]"
    };
    auto emit_q6_dot = [&](int cur, int t) {
        char dbuf[1024];
        std::snprintf(dbuf, sizeof(dbuf),
            "  v_mul_f32_e32    v%d, 0xc2000000, v%d\n"
            "  v_mul_f32_e32    v%d, 0xc2000000, v%d\n"
            "  v_dot4_i32_iu8   v40, v42, v%d, 0 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v40, v40\n"
            "  v_fma_f32        v40, v40, v%d, v%d\n"
            "  v_fmac_f32_e32   v%d, v38, v40\n"
            "  v_dot4_i32_iu8   v45, v44, v%d, 0 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v45, v45\n"
            "  v_fma_f32        v45, v45, v%d, v%d\n"
            "  v_fmac_f32_e32   v%d, v39, v45\n",
            cur + 3, cur + 3, cur + 5, cur + 5,
            cur + 0, cur + 2, cur + 3, t + 1,
            cur + 1, cur + 4, cur + 5, t + 1);
        s += dbuf;
    };
    for (int t = 0; t < 8; ++t) {
        const int cur = (t & 1) ? 46 : 12;
        const int nxt = (t & 1) ? 12 : 46;
        if (t < 7) {
            char pbuf[1024];
            std::snprintf(pbuf, sizeof(pbuf),
                "  s_cmp_le_u32 s26, %d\n"
                "  s_cbranch_scc1 %st%d_last\n"
                "  global_load_b32  v%d,      v18, %s\n"
                "  global_load_b32  v%d,      v18, %s offset:96\n"
                "  global_load_b64  v[%d:%d], v19, %s\n"
                "  global_load_b64  v[%d:%d], v19, %s offset:96\n"
                "  s_waitcnt vmcnt(4)\n",
                t + 1, pfx.c_str(), t,
                nxt + 0, kXReg8[t + 1], nxt + 1, kXReg8[t + 1],
                nxt + 2, nxt + 3, kXReg8[t + 1], nxt + 4, nxt + 5, kXReg8[t + 1]);
            s += pbuf;
            emit_q6_dot(cur, t);
            s += "  s_branch " + pfx + "t" + std::to_string(t) + "_next\n"
                 + pfx + "t" + std::to_string(t) + "_last:\n"
                 "  s_waitcnt vmcnt(0)\n";
            emit_q6_dot(cur, t);
            s += "  s_branch " + pfx + "adv\n"
                 + pfx + "t" + std::to_string(t) + "_next:\n";
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
            emit_q6_dot(cur, t);
        }
    }
    s += R"ASM(.Lmul_mat_w32_q6_K_m8_dp4a_adv:
  v_add_nc_u32_e32  v23, 210, v23
  v_add_nc_u32_e32  v24, 210, v24
  v_add_nc_u32_e32  v25, 210, v25
  v_add_nc_u32_e32  v18, 384, v18
  v_add_nc_u32_e32  v19, 384, v19
  s_add_u32         s25, s25, 1
  s_branch .Lmul_mat_w32_q6_K_m8_dp4a_qloop

)ASM";
    append_dp4a_m8_epilogue(s, pfx);
}

// 15b2. mul_mat_w32_r2_q8_0_m8_dp4a: 1-wave32 (ZERO LDS, ZERO s_barrier), 2 rows x up to 8 tokens Q8_0 DP4A!
//       Uses ka_mul_mat_t (64 B) with Q8_16 X. Grid = { div_ceil(N, 2), div_ceil(M, 8), ne2 }.
static inline void append_mul_mat_w32_r2_q8_0_m8_dp4a(std::string & s) {
    s += "\n.kernel mul_mat_w32_r2_q8_0_m8_dp4a\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 40
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0 (Q8_0), src1 (Q8_16)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmr2q8m8d_exit
  s_lshl_b32   s29, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s29, s23
  s_cbranch_scc1 .Lmmr2q8m8d_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmr2q8m8d_noz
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
  s_cbranch_scc1 .Lmmr2q8m8d_zdone
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmr2q8m8d_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmr2q8m8d_zdone
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmr2q8m8d_zdiv
.Lmmr2q8m8d_zdone:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmr2q8m8d_noz:

  ; 2 clamped weight rows: s[8:9] (r0), s[56:57] (min(r0+1, N-1))
  s_sub_u32    s39, s17, s28              ; n_rem = N - r0
  s_sub_u32    s32, s17, 1                ; N - 1
  s_add_u32    s33, s28, 1
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s20
  s_mul_hi_u32 s37, s33, s20
  s_add_u32    s56, s8,  s36
  s_addc_u32   s57, s9,  s37
  s_mul_i32    s36, s28, s20
  s_mul_hi_u32 s37, s28, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37

  ; dst += m0*nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s29, s22
  s_mul_hi_u32 s33, s29, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 8 clamped X pointers
  s_sub_u32    s27, s23, 1                ; M - 1
)ASM";
    const int x_dst[7] = { 12, 14, 34, 48, 50, 52, 54 };
    for (int t = 1; t <= 7; ++t) {
        char xb[512];
        std::snprintf(xb, sizeof(xb),
            "  s_add_u32    s32, s29, %d\n"
            "  s_min_u32    s32, s32, s27\n"
            "  s_mul_i32    s36, s32, s21\n"
            "  s_mul_hi_u32 s37, s32, s21\n"
            "  s_add_u32    s%d, s10, s36\n"
            "  s_addc_u32   s%d, s11, s37\n",
            t, x_dst[t - 1], x_dst[t - 1] + 1);
        s += xb;
    }
    s += R"ASM(  s_mul_i32    s36, s29, s21
  s_mul_hi_u32 s37, s29, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  s_sub_u32    s26, s23, s29              ; m_rem = M - m0
)ASM";
    for (int v = 1; v <= 16; ++v) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    s += R"ASM(  v_lshrrev_b32_e32 v33, 3, v0            ; blk32 = lane >> 3 (0..3)
  v_and_b32_e32     v35, 7, v0            ; sub = lane & 7 (0..7)
  v_mul_lo_u32      v34, v33, 34          ; d_off = blk32 * 34
  v_lshlrev_b32_e32 v35, 2, v35
  v_add_nc_u32_e32  v35, 2, v35
  v_add_nc_u32_e32  v35, v34, v35         ; qs_off = blk32 * 34 + 2 + sub * 4
  v_lshrrev_b32_e32 v25, 2, v0            ; b16 = lane >> 2 (0..7)
  v_mul_lo_u32      v25, v25, 24
  v_and_b32_e32     v26, 3, v0
  v_lshlrev_b32_e32 v26, 2, v26
  v_add_nc_u32_e32  v36, v25, v26         ; x_qs_off
  v_add_nc_u32_e32  v37, 16,  v25         ; x_d_off
  s_mov_b32         s46, 0
.Lmmr2q8m8d_loop:
  s_cmp_lt_u32 s46, s16
  s_cbranch_scc0 .Lmmr2q8m8d_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v33
  s_and_saveexec_b32 s47, vcc_lo
  s_cbranch_execz .Lmmr2q8m8d_next
  global_load_u16  v17, v34, s[8:9]
  global_load_b32  v18, v35, s[8:9]
  global_load_u16  v19, v34, s[56:57]
  global_load_b32  v20, v35, s[56:57]
  global_load_b32  v21, v36, s[10:11]
  global_load_b32  v22, v37, s[10:11]
  s_waitcnt vmcnt(2)
  v_cvt_f32_f16_e32 v17, v17              ; d0
  v_cvt_f32_f16_e32 v19, v19              ; d1
)ASM";
    static const char * kXReg8[8] = {
        "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]",
        "s[48:49]", "s[50:51]", "s[52:53]", "s[54:55]"
    };
    auto emit_r2_dot = [&](int xb, int t) {
        char db[1024];
        std::snprintf(db, sizeof(db),
            "  v_dot4_i32_iu8    v25, v18, v%d, 0 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v26, v20, v%d, 0 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v25, v25\n"
            "  v_cvt_f32_i32_e32 v26, v26\n"
            "  v_mul_f32_e32     v27, v17, v%d\n"
            "  v_mul_f32_e32     v28, v19, v%d\n"
            "  v_fmac_f32_e32    v%d, v27, v25\n"
            "  v_fmac_f32_e32    v%d, v28, v26\n",
            xb, xb, xb + 1, xb + 1, t + 1, t + 9);
        s += db;
    };
    for (int t = 0; t < 8; ++t) {
        const int cur = (t & 1) ? 23 : 21;
        const int nxt = (t & 1) ? 21 : 23;
        if (t < 7) {
            char pb[512];
            std::snprintf(pb, sizeof(pb),
                "  s_cmp_le_u32 s26, %d\n"
                "  s_cbranch_scc1 .Lmmr2q8m8d_t%d_last\n"
                "  global_load_b32  v%d, v36, %s\n"
                "  global_load_b32  v%d, v37, %s\n"
                "  s_waitcnt vmcnt(2)\n",
                t + 1, t, nxt, kXReg8[t + 1], nxt + 1, kXReg8[t + 1]);
            s += pb;
            emit_r2_dot(cur, t);
            s += "  s_branch .Lmmr2q8m8d_t" + std::to_string(t) + "_next\n"
                 ".Lmmr2q8m8d_t" + std::to_string(t) + "_last:\n"
                 "  s_waitcnt vmcnt(0)\n";
            emit_r2_dot(cur, t);
            s += "  s_branch .Lmmr2q8m8d_next\n"
                 ".Lmmr2q8m8d_t" + std::to_string(t) + "_next:\n";
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
            emit_r2_dot(cur, t);
        }
    }
    s += R"ASM(.Lmmr2q8m8d_next:
  s_mov_b32        exec_lo, s47
  v_add_nc_u32_e32 v33, 4,   v33
  v_add_nc_u32_e32 v34, 136, v34
  v_add_nc_u32_e32 v35, 136, v35
  v_add_nc_u32_e32 v36, 192, v36
  v_add_nc_u32_e32 v37, 192, v37
  s_add_u32        s46, s46, 4
  s_branch .Lmmr2q8m8d_loop

.Lmmr2q8m8d_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    auto emit_swiz4 = [&](int b) {
        for (int st = 0; st < 5; ++st) {
            char sb[1024];
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v25, v%d offset:%s\n"
                "  ds_swizzle_b32 v26, v%d offset:%s\n"
                "  ds_swizzle_b32 v27, v%d offset:%s\n"
                "  ds_swizzle_b32 v28, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v25\n"
                "  v_add_f32_e32 v%d, v%d, v26\n"
                "  v_add_f32_e32 v%d, v%d, v27\n"
                "  v_add_f32_e32 v%d, v%d, v28\n",
                b+0, kSwiz[st], b+1, kSwiz[st], b+2, kSwiz[st], b+3, kSwiz[st],
                b+0, b+0, b+1, b+1, b+2, b+2, b+3, b+3);
            s += sb;
        }
    };
    emit_swiz4(1);
    s += "  s_cmp_lt_u32 s26, 5\n  s_cbranch_scc1 .Lmmr2q8m8d_r1\n";
    emit_swiz4(5);
    s += ".Lmmr2q8m8d_r1:\n  s_cmp_lt_u32 s39, 2\n  s_cbranch_scc1 .Lmmr2q8m8d_st\n";
    emit_swiz4(9);
    s += "  s_cmp_lt_u32 s26, 5\n  s_cbranch_scc1 .Lmmr2q8m8d_st\n";
    emit_swiz4(13);
    s += R"ASM(.Lmmr2q8m8d_st:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s47, vcc_lo
  s_cbranch_execz .Lmmr2q8m8d_exit
  v_mov_b32_e32 v25, 0
)ASM";
    for (int t = 0; t < 8; ++t) {
        char tb[512];
        std::snprintf(tb, sizeof(tb),
            "%s"
            "  global_store_b32 v25, v%d, s[30:31]\n"
            "  s_cmp_lt_u32 s39, 2\n"
            "  s_cbranch_scc1 .Lmmr2q8m8d_st%d\n"
            "  global_store_b32 v25, v%d, s[30:31] offset:4\n"
            ".Lmmr2q8m8d_st%d:\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            (t == 0) ? "" : ("  s_cmp_lt_u32 s26, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lmmr2q8m8d_exit\n").c_str(),
            t + 1, t, t + 9, t);
        s += tb;
    }
    s += ".Lmmr2q8m8d_exit:\n  s_endpgm\n.end_kernel\n";
}

// 15b2b. mul_mat_w32_r2_q4_K_m8_dp4a: 1-wave32 (ZERO LDS, ZERO s_barrier), 2 rows x up to 8 tokens Q4_K DP4A!
//        Shares Q8_16 X loads across 2 rows of Q4_K weights! Grid = { div_ceil(N, 2), div_ceil(M, 8), ne2 }.
static inline void append_mul_mat_w32_r2_q4_K_m8_dp4a(std::string & s) {
    s += "\n.kernel mul_mat_w32_r2_q4_K_m8_dp4a\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 80
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0 (Q4_K), src1 (Q8_16)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmr2q4m8d_exit
  s_lshl_b32   s29, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s29, s23
  s_cbranch_scc1 .Lmmr2q4m8d_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmr2q4m8d_noz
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
  s_cbranch_scc1 .Lmmr2q4m8d_zdone
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmr2q4m8d_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmr2q4m8d_zdone
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmr2q4m8d_zdiv
.Lmmr2q4m8d_zdone:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmr2q4m8d_noz:

  ; 2 clamped weight rows: s[8:9] (r0), s[56:57] (min(r0+1, N-1))
  s_sub_u32    s39, s17, s28              ; n_rem = N - r0
  s_sub_u32    s32, s17, 1                ; N - 1
  s_add_u32    s33, s28, 1
  s_min_u32    s33, s33, s32
  s_mul_i32    s36, s33, s20
  s_mul_hi_u32 s37, s33, s20
  s_add_u32    s56, s8,  s36
  s_addc_u32   s57, s9,  s37
  s_mul_i32    s36, s28, s20
  s_mul_hi_u32 s37, s28, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37

  ; dst += m0*nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s29, s22
  s_mul_hi_u32 s33, s29, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 8 clamped X pointers
  s_sub_u32    s27, s23, 1                ; M - 1
)ASM";
    const int x_dst[7] = { 12, 14, 34, 48, 50, 52, 54 };
    for (int t = 1; t <= 7; ++t) {
        char xb[512];
        std::snprintf(xb, sizeof(xb),
            "  s_add_u32    s32, s29, %d\n"
            "  s_min_u32    s32, s32, s27\n"
            "  s_mul_i32    s36, s32, s21\n"
            "  s_mul_hi_u32 s37, s32, s21\n"
            "  s_add_u32    s%d, s10, s36\n"
            "  s_addc_u32   s%d, s11, s37\n",
            t, x_dst[t - 1], x_dst[t - 1] + 1);
        s += xb;
    }
    s += R"ASM(  s_mul_i32    s36, s29, s21
  s_mul_hi_u32 s37, s29, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  s_sub_u32    s26, s23, s29              ; m_rem = M - m0
)ASM";
    for (int v = 1; v <= 16; ++v) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
        s += zb;
    }
    s += R"ASM(  v_lshrrev_b32_e32 v53, 4,  v0           ; hw = lane >> 4 (my_sb init)
  v_and_b32_e32     v60, 15, v0           ; l16 = lane & 15
  v_lshrrev_b32_e32 v54, 2,  v60          ; g (0..3)
  v_and_b32_e32     v55, 1,  v54
  v_lshlrev_b32_e32 v55, 4,  v55          ; sh (0 or 16)
  v_and_b32_e32     v61, 3,  v60          ; sub (0..3)
  v_lshrrev_b32_e32 v62, 1,  v61
  v_lshlrev_b32_e32 v63, 2,  v54
  v_add_nc_u32_e32  v62, v63, v62
  v_mul_lo_u32      v62, v62, 24
  v_mul_lo_u32      v63, v53, 384
  v_add_nc_u32_e32  v62, v63, v62
  v_and_b32_e32     v63, 1,  v61
  v_lshlrev_b32_e32 v63, 3,  v63
  v_add_nc_u32_e32  v49, v62, v63         ; x_lo_qs_off (b64)
  v_add_nc_u32_e32  v50, 16,  v62         ; x_lo_ds_off (b64)
  v_mul_lo_u32      v63, v53, 144
  v_lshlrev_b32_e32 v51, 2,  v61
  v_add_nc_u32_e32  v51, v63, v51         ; hdr_off
  v_lshlrev_b32_e32 v52, 3,  v60
  v_add_nc_u32_e32  v52, 16,  v52
  v_add_nc_u32_e32  v52, v63, v52         ; qs_off (b64)
  v_lshlrev_b32_e32 v56, 6,  v53
  v_add_nc_u32_e32  v57, 4,  v56
  v_add_nc_u32_e32  v58, 8,  v56
  v_add_nc_u32_e32  v59, 12, v56

  s_mov_b32         s46, 0
.Lmmr2q4m8d_loop:
  s_cmp_lt_u32 s46, s16
  s_cbranch_scc0 .Lmmr2q4m8d_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v53
  s_and_saveexec_b32 s47, vcc_lo
  s_cbranch_execz .Lmmr2q4m8d_next
  global_load_b32  v60,      v51, s[8:9]
  global_load_b64  v[61:62], v52, s[8:9]
  global_load_b32  v63,      v51, s[56:57]
  global_load_b64  v[64:65], v52, s[56:57]
  global_load_b64  v[17:18], v49, s[10:11]
  global_load_b64  v[19:20], v49, s[10:11] offset:48
  global_load_b64  v[21:22], v50, s[10:11]
  global_load_b64  v[23:24], v50, s[10:11] offset:48
  s_waitcnt vmcnt(4)
)ASM";
    // Unpack row 0 (hdr=v60, qs=v[61:62]) -> nibbles v[33:36], scales v[37:40]
    // Unpack row 1 (hdr=v63, qs=v[64:65]) -> nibbles v[41:44], scales v[45:48]
    auto emit_unpack_row = [&](int vhdr, int vqs, int vnib, int vsc) {
        char ub[2048];
        std::snprintf(ub, sizeof(ub),
            "  ds_bpermute_b32   v66, v56, v%d\n"
            "  ds_bpermute_b32   v68, v57, v%d\n"
            "  ds_bpermute_b32   v69, v58, v%d\n"
            "  ds_bpermute_b32   v70, v59, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshrrev_b32_e32 v67, 16, v66\n"
            "  v_and_b32_e32     v66, 0xffff, v66\n"
            "  v_cvt_f32_f16_e32 v66, v66\n"
            "  v_cvt_f32_f16_e32 v67, v67\n"
            "  v_lshrrev_b32_e32 v68, v55, v68\n"
            "  v_lshrrev_b32_e32 v69, v55, v69\n"
            "  v_lshrrev_b32_e32 v70, v55, v70\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v54\n"
            "  v_and_b32_e32     v%d, 63, v68\n"
            "  v_and_b32_e32     v%d, 63, v69\n"
            "  v_bfe_u32         v%d, v68, 8, 6\n"
            "  v_bfe_u32         v%d, v69, 8, 6\n"
            "  v_and_b32_e32     v71, 15, v70\n"
            "  v_bfe_u32         v72, v68, 6, 2\n"
            "  v_lshl_or_b32     v71, v72, 4, v71\n"
            "  v_cndmask_b32_e32 v%d, v71, v%d, vcc_lo\n"
            "  v_bfe_u32         v71, v70, 4, 4\n"
            "  v_bfe_u32         v72, v69, 6, 2\n"
            "  v_lshl_or_b32     v71, v72, 4, v71\n"
            "  v_cndmask_b32_e32 v%d, v71, v%d, vcc_lo\n"
            "  v_bfe_u32         v71, v70, 8, 4\n"
            "  v_bfe_u32         v72, v68, 14, 2\n"
            "  v_lshl_or_b32     v71, v72, 4, v71\n"
            "  v_cndmask_b32_e32 v%d, v71, v%d, vcc_lo\n"
            "  v_bfe_u32         v71, v70, 12, 4\n"
            "  v_bfe_u32         v72, v69, 14, 2\n"
            "  v_lshl_or_b32     v71, v72, 4, v71\n"
            "  v_cndmask_b32_e32 v%d, v71, v%d, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v%d, v%d\n"
            "  v_cvt_f32_u32_e32 v%d, v%d\n"
            "  v_cvt_f32_u32_e32 v%d, v%d\n"
            "  v_cvt_f32_u32_e32 v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v66, v%d\n"
            "  v_mul_f32_e32     v%d, v67, v%d\n"
            "  v_mul_f32_e32     v%d, v66, v%d\n"
            "  v_mul_f32_e32     v%d, v67, v%d\n"
            "  v_and_b32_e32     v%d, 0x0f0f0f0f, v%d\n"
            "  v_and_b32_e32     v%d, 0x0f0f0f0f, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
            "  v_and_b32_e32     v%d, 0x0f0f0f0f, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
            "  v_and_b32_e32     v%d, 0x0f0f0f0f, v%d\n",
            vhdr, vhdr, vhdr, vhdr,
            vsc+0, vsc+1, vsc+2, vsc+3,
            vsc+0, vsc+0, vsc+1, vsc+1, vsc+2, vsc+2, vsc+3, vsc+3,
            vsc+0, vsc+0, vsc+1, vsc+1, vsc+2, vsc+2, vsc+3, vsc+3,
            vsc+0, vsc+0, vsc+1, vsc+1, vsc+2, vsc+2, vsc+3, vsc+3,
            vnib+0, vqs+0, vnib+1, vqs+1,
            vnib+2, vqs+0, vnib+2, vnib+2,
            vnib+3, vqs+1, vnib+3, vnib+3);
        s += ub;
    };
    emit_unpack_row(60, 61, 33, 37);
    emit_unpack_row(63, 64, 41, 45);

    static const char * kXReg8[8] = {
        "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]",
        "s[48:49]", "s[50:51]", "s[52:53]", "s[54:55]"
    };
    auto emit_r2_dot = [&](int cur, int t) {
        char db[1536];
        std::snprintf(db, sizeof(db),
            "  v_dot4_i32_iu8    v66, v33, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v66, v34, v%d, v66 neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v67, v35, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v67, v36, v%d, v67 neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v68, v41, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v68, v42, v%d, v68 neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v69, v43, v%d, 0   neg_lo:[0,1,0]\n"
            "  v_dot4_i32_iu8    v69, v44, v%d, v69 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v66, v66\n"
            "  v_cvt_f32_i32_e32 v67, v67\n"
            "  v_cvt_f32_i32_e32 v68, v68\n"
            "  v_cvt_f32_i32_e32 v69, v69\n"
            "  v_mul_f32_e32     v70, v37, v%d\n"
            "  v_fmac_f32_e32    v%d, v70, v66\n"
            "  v_mul_f32_e32     v70, v39, v%d\n"
            "  v_fmac_f32_e32    v%d, v70, v67\n"
            "  v_mul_f32_e32     v70, v38, v%d\n"
            "  v_fmac_f32_e32    v70, v40, v%d\n"
            "  v_add_f32_e32     v70, v70, v70\n"
            "  v_sub_f32_e32     v%d, v%d, v70\n"
            "  v_mul_f32_e32     v71, v45, v%d\n"
            "  v_fmac_f32_e32    v%d, v71, v68\n"
            "  v_mul_f32_e32     v71, v47, v%d\n"
            "  v_fmac_f32_e32    v%d, v71, v69\n"
            "  v_mul_f32_e32     v71, v46, v%d\n"
            "  v_fmac_f32_e32    v71, v48, v%d\n"
            "  v_add_f32_e32     v71, v71, v71\n"
            "  v_sub_f32_e32     v%d, v%d, v71\n",
            cur, cur+1, cur+2, cur+3,
            cur, cur+1, cur+2, cur+3,
            cur+4, t+1, cur+6, t+1, cur+5, cur+7, t+1, t+1,
            cur+4, t+9, cur+6, t+9, cur+5, cur+7, t+9, t+9);
        s += db;
    };
    for (int t = 0; t < 8; ++t) {
        const int cur = (t & 1) ? 25 : 17;
        const int nxt = (t & 1) ? 17 : 25;
        if (t < 7) {
            char pb[768];
            std::snprintf(pb, sizeof(pb),
                "  s_cmp_le_u32 s26, %d\n"
                "  s_cbranch_scc1 .Lmmr2q4m8d_t%d_last\n"
                "  global_load_b64  v[%d:%d], v49, %s\n"
                "  global_load_b64  v[%d:%d], v49, %s offset:48\n"
                "  global_load_b64  v[%d:%d], v50, %s\n"
                "  global_load_b64  v[%d:%d], v50, %s offset:48\n"
                "  s_waitcnt vmcnt(4)\n",
                t + 1, t,
                nxt, nxt+1, kXReg8[t+1], nxt+2, nxt+3, kXReg8[t+1],
                nxt+4, nxt+5, kXReg8[t+1], nxt+6, nxt+7, kXReg8[t+1]);
            s += pb;
            emit_r2_dot(cur, t);
            s += "  s_branch .Lmmr2q4m8d_t" + std::to_string(t) + "_next\n"
                 ".Lmmr2q4m8d_t" + std::to_string(t) + "_last:\n"
                 "  s_waitcnt vmcnt(0)\n";
            emit_r2_dot(cur, t);
            s += "  s_branch .Lmmr2q4m8d_next\n"
                 ".Lmmr2q4m8d_t" + std::to_string(t) + "_next:\n";
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
            emit_r2_dot(cur, t);
        }
    }
    s += R"ASM(.Lmmr2q4m8d_next:
  s_mov_b32        exec_lo, s47
  v_add_nc_u32_e32 v53, 2,   v53
  v_add_nc_u32_e32 v51, 288, v51
  v_add_nc_u32_e32 v52, 288, v52
  v_add_nc_u32_e32 v49, 768, v49
  v_add_nc_u32_e32 v50, 768, v50
  s_add_u32        s46, s46, 2
  s_branch .Lmmr2q4m8d_loop

.Lmmr2q4m8d_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    auto emit_swiz4 = [&](int b) {
        for (int st = 0; st < 5; ++st) {
            char sb[1024];
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v66, v%d offset:%s\n"
                "  ds_swizzle_b32 v67, v%d offset:%s\n"
                "  ds_swizzle_b32 v68, v%d offset:%s\n"
                "  ds_swizzle_b32 v69, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v66\n"
                "  v_add_f32_e32 v%d, v%d, v67\n"
                "  v_add_f32_e32 v%d, v%d, v68\n"
                "  v_add_f32_e32 v%d, v%d, v69\n",
                b+0, kSwiz[st], b+1, kSwiz[st], b+2, kSwiz[st], b+3, kSwiz[st],
                b+0, b+0, b+1, b+1, b+2, b+2, b+3, b+3);
            s += sb;
        }
    };
    emit_swiz4(1);
    s += "  s_cmp_lt_u32 s26, 5\n  s_cbranch_scc1 .Lmmr2q4m8d_r1\n";
    emit_swiz4(5);
    s += ".Lmmr2q4m8d_r1:\n  s_cmp_lt_u32 s39, 2\n  s_cbranch_scc1 .Lmmr2q4m8d_st\n";
    emit_swiz4(9);
    s += "  s_cmp_lt_u32 s26, 5\n  s_cbranch_scc1 .Lmmr2q4m8d_st\n";
    emit_swiz4(13);
    s += R"ASM(.Lmmr2q4m8d_st:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s47, vcc_lo
  s_cbranch_execz .Lmmr2q4m8d_exit
  v_mov_b32_e32 v66, 0
)ASM";
    for (int t = 0; t < 8; ++t) {
        char tb[512];
        std::snprintf(tb, sizeof(tb),
            "%s"
            "  global_store_b32 v66, v%d, s[30:31]\n"
            "  s_cmp_lt_u32 s39, 2\n"
            "  s_cbranch_scc1 .Lmmr2q4m8d_st%d\n"
            "  global_store_b32 v66, v%d, s[30:31] offset:4\n"
            ".Lmmr2q4m8d_st%d:\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            (t == 0) ? "" : ("  s_cmp_lt_u32 s26, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lmmr2q4m8d_exit\n").c_str(),
            t + 1, t, t + 9, t);
        s += tb;
    }
    s += ".Lmmr2q4m8d_exit:\n  s_endpgm\n.end_kernel\n";
}

// 15b3. dflash2_conv_f32: Fused DFlash2 dynamic causal grouped depthwise conv (replaces 19-node graph!).
//       Uses ka_dflash2_conv_t (64 B). Grid = { div_ceil(H, 64), n_tokens, 1 }, WG = 64, ZERO LDS.
static inline void append_dflash2_conv_f32(std::string & s) {
    s += R"ASM(
.kernel dflash2_conv_f32
  .workgroup_id x y
  .vgprs 12
  .sgprs 40
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; hidden_va[8:9], dynamic_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; base_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; H(16), n_tokens(17), block_size(18), group_shift(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_groups(20), K(21), side(22), dyn_nb1(23)
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s3, s17
  s_cbranch_scc1 .Ldf2c_exit
  v_lshl_add_u32 v1, s2, 6, v0            ; c = wg_x * 64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Ldf2c_exit

  ; pos_in_blk = wg_y % block_size -> s24
  s_mov_b32    s24, s3
  s_cmp_lt_u32 s3, s18
  s_cbranch_scc1 .Ldf2c_pos_ok
  v_cvt_f32_u32_e32 v2, s3
  v_cvt_f32_u32_e32 v3, s18
  v_rcp_f32_e32     v3, v3
  v_mul_f32_e32     v2, v2, v3
  v_cvt_u32_f32_e32 v2, v2
  v_readfirstlane_b32 s25, v2
  s_mul_i32         s25, s25, s18
  s_cmp_gt_u32      s25, s3
  s_cbranch_scc0 .Ldf2c_pos_lo
  s_sub_u32         s25, s25, s18
.Ldf2c_pos_lo:
  s_sub_u32         s24, s3, s25
  s_cmp_ge_u32      s24, s18
  s_cbranch_scc0 .Ldf2c_pos_ok
  s_sub_u32         s24, s24, s18
.Ldf2c_pos_ok:

  ; H_bytes = H * 4 -> s30; ng_bytes = n_groups * 4 -> s31
  s_lshl_b32   s30, s16, 2
  s_lshl_b32   s31, s20, 2

  ; hid_row = hidden_va + t * H_bytes -> s[28:29]
  s_mul_i32    s32, s3, s30
  s_mul_hi_u32 s33, s3, s30
  s_add_u32    s28, s8,  s32
  s_addc_u32   s29, s9,  s33
  ; dst_row = dst_va + t * H_bytes -> s[14:15]
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33

  ; dyn_row = dynamic_va + t * dyn_nb1 + side * K * ng_bytes -> s[26:27]
  s_mul_i32    s32, s3, s23
  s_mul_hi_u32 s33, s3, s23
  s_add_u32    s26, s10, s32
  s_addc_u32   s27, s11, s33
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Ldf2c_dyn_ok
  s_mul_i32    s32, s21, s31
  s_mul_i32    s32, s32, s22
  s_add_u32    s26, s26, s32
  s_addc_u32   s27, s27, 0
.Ldf2c_dyn_ok:

  ; n_iters = min(K, pos_in_blk + 1) -> s34
  s_add_u32    s34, s24, 1
  s_min_u32    s34, s34, s21

  v_lshlrev_b32_e32 v2, 2,   v1           ; c_off = c * 4
  v_lshrrev_b32_e32 v3, s19, v1           ; g = c >> group_shift
  v_lshlrev_b32_e32 v3, 2,   v3           ; g_off = g * 4
  v_mov_b32_e32     v4, 0                 ; acc = 0.0f
  s_mov_b32         s32, 0
.Ldf2c_loop:
  s_cmp_lt_u32 s32, s34
  s_cbranch_scc0 .Ldf2c_store
  global_load_b32 v5, v3, s[26:27]        ; dyn[g, tap, side, t]
  global_load_b32 v6, v2, s[12:13]        ; base[c, tap, side]
  global_load_b32 v7, v2, s[28:29]        ; hidden[c, t - tap]
  s_waitcnt vmcnt(0)
  v_add_f32_e32   v5, v5, v6
  v_fmac_f32_e32  v4, v5, v7
  s_add_u32       s26, s26, s31
  s_addc_u32      s27, s27, 0
  s_add_u32       s12, s12, s30
  s_addc_u32      s13, s13, 0
  s_sub_u32       s28, s28, s30
  s_subb_u32      s29, s29, 0
  s_add_u32       s32, s32, 1
  s_branch .Ldf2c_loop

.Ldf2c_store:
  global_store_b32 v2, v4, s[14:15]
.Ldf2c_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 15c. mul_mat_w32_{bf16,f16}_m8: 2-wave (WG=64) BF16/F16 weight-reuse matmul (1 row x 8 tokens)
static inline void append_mul_mat_w32_16b_m8(std::string & s, const char * name, bool is_bf16) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 40
  .sgprs 56
  .lds 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K, N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12                   ; dst_lo
  s_mov_b32    s31, s13                   ; dst_hi
  s_mov_b32    s24, s16                   ; nb01
  s_mov_b32    s25, s17                   ; nb11
  s_mov_b32    s26, s18                   ; nb1
  s_mov_b32    s27, s19                   ; M
  s_mov_b32    s16, s14                   ; K
  s_mov_b32    s17, s15                   ; N

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s29, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(i2_ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 )ASM" + pfx + R"ASM(i2_ok
  s_sub_u32    s32, s32, 1
)ASM" + pfx + R"ASM(i2_ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
)ASM" + pfx + R"ASM(no2:

  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_sub_u32    s28, s27, 1                ; M - 1
)ASM";
    const int x_dst[7] = { 12, 14, 34, 38, 40, 42, 44 };
    for (int t = 1; t <= 7; ++t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  s_add_u32    s32, s29, %d\n"
            "  s_min_u32    s32, s32, s28\n"
            "  s_mul_i32    s36, s32, s25\n"
            "  s_mul_hi_u32 s37, s32, s25\n"
            "  s_add_u32    s%d, s10, s36\n"
            "  s_addc_u32   s%d, s11, s37\n",
            t, x_dst[t - 1], x_dst[t - 1] + 1);
        s += buf;
    }
    s += R"ASM(  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  s_sub_u32    s28, s27, s29              ; m_rem = M - m0
  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v2, 0
  v_mov_b32_e32     v3, 0
  v_mov_b32_e32     v4, 0
  v_mov_b32_e32     v5, 0
  v_mov_b32_e32     v6, 0
  v_mov_b32_e32     v7, 0
  v_mov_b32_e32     v8, 0
  v_lshlrev_b32_e32 v9,  2, v0            ; elem = tid * 4 (0..252)
  v_lshlrev_b32_e32 v28, 4, v0            ; x_off = tid * 16 (0..1008)
  v_lshlrev_b32_e32 v10, 3, v0            ; w_off = tid * 8  (0..504)
  s_mov_b32         s32, 0
)ASM" + pfx + R"ASM(loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(red
  v_cmp_gt_u32_e32 vcc_lo, s16, v9
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(next
  global_load_b64  v[32:33], v10, s[8:9]
  global_load_b128 v[12:15], v28, s[10:11]
  global_load_b128 v[16:19], v28, s[12:13]
  global_load_b128 v[20:23], v28, s[14:15]
  global_load_b128 v[24:27], v28, s[34:35]
  s_waitcnt vmcnt(3)
)ASM";
    if (is_bf16) {
        s += R"ASM(  v_and_b32_e32     v35, 0xffff0000, v33
  v_lshlrev_b32_e32 v34, 16, v33
  v_and_b32_e32     v33, 0xffff0000, v32
  v_lshlrev_b32_e32 v32, 16, v32
)ASM";
    } else {
        s += R"ASM(  v_lshrrev_b32_e32 v35, 16, v33
  v_cvt_f32_f16_e32 v35, v35
  v_cvt_f32_f16_e32 v34, v33
  v_lshrrev_b32_e32 v33, 16, v32
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v32, v32
)ASM";
    }
    s += R"ASM(  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v1, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v1, v35, v15
  s_cmp_lt_u32 s28, 5
  s_cbranch_scc1 )ASM" + pfx + R"ASM(le4
  ; Pipelined M=5..8: issue X4..X7 immediately after X0..X3 are consumed -> ZERO second stall!
  global_load_b128 v[12:15], v28, s[38:39]
  s_cmp_lt_u32 s28, 6
  s_cbranch_scc1 )ASM" + pfx + R"ASM(p5
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  global_load_b128 v[16:19], v28, s[40:41]
  s_cmp_lt_u32 s28, 7
  s_cbranch_scc1 )ASM" + pfx + R"ASM(p6
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  global_load_b128 v[20:23], v28, s[42:43]
  s_cmp_lt_u32 s28, 8
  s_cbranch_scc1 )ASM" + pfx + R"ASM(p7
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  global_load_b128 v[24:27], v28, s[44:45]
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v7, v32, v20
  v_fmac_f32_e32 v7, v33, v21
  v_fmac_f32_e32 v7, v34, v22
  v_fmac_f32_e32 v7, v35, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8, v32, v24
  v_fmac_f32_e32 v8, v33, v25
  v_fmac_f32_e32 v8, v34, v26
  v_fmac_f32_e32 v8, v35, v27
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(p7:
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v7, v32, v20
  v_fmac_f32_e32 v7, v33, v21
  v_fmac_f32_e32 v7, v34, v22
  v_fmac_f32_e32 v7, v35, v23
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(p6:
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(p5:
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(le4:
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
)ASM" + pfx + R"ASM(next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v9,  256,  v9
  v_add_nc_u32_e32 v28, 1024, v28
  v_add_nc_u32_e32 v10, 512,  v10
  s_add_u32        s32, s32,  256
  s_branch )ASM" + pfx + R"ASM(loop

)ASM" + pfx + R"ASM(red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v12\n";
        s += "  v_add_f32_e32 v2, v2, v13\n";
        s += "  v_add_f32_e32 v3, v3, v14\n";
        s += "  v_add_f32_e32 v4, v4, v15\n";
    }
    s += "  s_cmp_lt_u32 s28, 5\n  s_cbranch_scc1 " + pfx + "lds_red\n";
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v5 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v6 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v7 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v8 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v5, v5, v12\n";
        s += "  v_add_f32_e32 v6, v6, v13\n";
        s += "  v_add_f32_e32 v7, v7, v14\n";
        s += "  v_add_f32_e32 v8, v8, v15\n";
    }
    s += pfx + R"ASM(lds_red:
  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(wskip
  v_mov_b32_e32 v12, 0
  ds_store_b128 v12, v[1:4]
  ds_store_b128 v12, v[5:8] offset:16
)ASM" + pfx + R"ASM(wskip:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v12, 0
  ds_load_b128  v[16:19], v12
  ds_load_b128  v[20:23], v12 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v5, v5, v20
  v_add_f32_e32 v6, v6, v21
  v_add_f32_e32 v7, v7, v22
  v_add_f32_e32 v8, v8, v23

  global_store_b32 v12, v1, s[30:31]
)ASM";
    for (int t = 2; t <= 8; ++t) {
        char buf[224];
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_lt_u32 s28, %d\n"
            "  s_cbranch_scc1 %sexit\n"
            "  s_add_u32  s30, s30, s26\n"
            "  s_addc_u32 s31, s31, 0\n"
            "  global_store_b32 v12, v%d, s[30:31]\n",
            t, pfx.c_str(), t);
        s += buf;
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// 15d. mul_mat_w32_q8_0_m8_f32: 2-wave (WG=64) Q8_0 x F32 weight-reuse matmul (1 row x 8 tokens)
//      Reads 1.9 GB of Q8_0 weights ONCE for M=5..8 (eliminates 2x weight-read cliff at pp5..pp8!)
static inline void append_mul_mat_w32_q8_0_m8_f32(std::string & s) {
    const std::string pfx = ".Lmul_mat_w32_q8_0_m8_f32_";
    s += "\n.kernel mul_mat_w32_q8_0_m8_f32\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 40
  .sgprs 56
  .lds 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1 (F32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K (n_blks), N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M (pad)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12                   ; dst_lo
  s_mov_b32    s31, s13                   ; dst_hi
  s_mov_b32    s24, s16                   ; nb01
  s_mov_b32    s25, s17                   ; nb11
  s_mov_b32    s26, s18                   ; nb1
  s_mov_b32    s27, s19                   ; M
  s_mov_b32    s16, s14                   ; K (n_blks)
  s_mov_b32    s17, s15                   ; N

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s29, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(i2_ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 )ASM" + pfx + R"ASM(i2_ok
  s_sub_u32    s32, s32, 1
)ASM" + pfx + R"ASM(i2_ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
)ASM" + pfx + R"ASM(no2:

  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_sub_u32    s28, s27, 1                ; M - 1
)ASM";
    const int x_dst[7] = { 12, 14, 34, 38, 40, 42, 44 };
    for (int t = 1; t <= 7; ++t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  s_add_u32    s32, s29, %d\n"
            "  s_min_u32    s32, s32, s28\n"
            "  s_mul_i32    s36, s32, s25\n"
            "  s_mul_hi_u32 s37, s32, s25\n"
            "  s_add_u32    s%d, s10, s36\n"
            "  s_addc_u32   s%d, s11, s37\n",
            t, x_dst[t - 1], x_dst[t - 1] + 1);
        s += buf;
    }
    s += R"ASM(  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37

  s_sub_u32    s28, s27, s29              ; m_rem = M - m0
  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v2, 0
  v_mov_b32_e32     v3, 0
  v_mov_b32_e32     v4, 0
  v_mov_b32_e32     v5, 0
  v_mov_b32_e32     v6, 0
  v_mov_b32_e32     v7, 0
  v_mov_b32_e32     v8, 0
  v_lshrrev_b32_e32 v9,  3, v0            ; blk32 = tid >> 3 (0..7)
  v_and_b32_e32     v11, 7, v0            ; sub = tid & 7 (0..7)
  v_mul_lo_u32      v10, v9, 34           ; d_off = blk32 * 34
  v_lshlrev_b32_e32 v11, 2, v11
  v_add_nc_u32_e32  v11, 2, v11
  v_add_nc_u32_e32  v11, v10, v11         ; qs_off = blk32 * 34 + 2 + sub * 4
  v_lshlrev_b32_e32 v28, 4, v0            ; x_off = tid * 16 (0..1008)
  s_mov_b32         s32, 0
)ASM" + pfx + R"ASM(loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(red
  v_cmp_gt_u32_e32 vcc_lo, s16, v9
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(next
  global_load_u16  v29,      v10, s[8:9]
  global_load_b32  v30,      v11, s[8:9]
  global_load_b128 v[12:15], v28, s[10:11]
  global_load_b128 v[16:19], v28, s[12:13]
  global_load_b128 v[20:23], v28, s[14:15]
  global_load_b128 v[24:27], v28, s[34:35]
  s_waitcnt vmcnt(3)
  v_cvt_f32_f16_e32 v29, v29
  v_bfe_i32         v32, v30, 0,  8
  v_bfe_i32         v33, v30, 8,  8
  v_bfe_i32         v34, v30, 16, 8
  v_bfe_i32         v35, v30, 24, 8
  v_cvt_f32_i32_e32 v32, v32
  v_cvt_f32_i32_e32 v33, v33
  v_cvt_f32_i32_e32 v34, v34
  v_cvt_f32_i32_e32 v35, v35
  v_mul_f32_e32     v32, v32, v29
  v_mul_f32_e32     v33, v33, v29
  v_mul_f32_e32     v34, v34, v29
  v_mul_f32_e32     v35, v35, v29
  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v1, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v1, v35, v15
  s_cmp_lt_u32 s28, 5
  s_cbranch_scc1 )ASM" + pfx + R"ASM(le4
  ; Pipelined M=5..8: issue X4..X7 immediately after X0..X3 are consumed -> ZERO second stall!
  global_load_b128 v[12:15], v28, s[38:39]
  s_cmp_lt_u32 s28, 6
  s_cbranch_scc1 )ASM" + pfx + R"ASM(p5
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  global_load_b128 v[16:19], v28, s[40:41]
  s_cmp_lt_u32 s28, 7
  s_cbranch_scc1 )ASM" + pfx + R"ASM(p6
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  global_load_b128 v[20:23], v28, s[42:43]
  s_cmp_lt_u32 s28, 8
  s_cbranch_scc1 )ASM" + pfx + R"ASM(p7
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  global_load_b128 v[24:27], v28, s[44:45]
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v7, v32, v20
  v_fmac_f32_e32 v7, v33, v21
  v_fmac_f32_e32 v7, v34, v22
  v_fmac_f32_e32 v7, v35, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8, v32, v24
  v_fmac_f32_e32 v8, v33, v25
  v_fmac_f32_e32 v8, v34, v26
  v_fmac_f32_e32 v8, v35, v27
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(p7:
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v7, v32, v20
  v_fmac_f32_e32 v7, v33, v21
  v_fmac_f32_e32 v7, v34, v22
  v_fmac_f32_e32 v7, v35, v23
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(p6:
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(p5:
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_branch )ASM" + pfx + R"ASM(next
)ASM" + pfx + R"ASM(le4:
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
)ASM" + pfx + R"ASM(next:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v9,  8,    v9
  v_add_nc_u32_e32 v10, 272,  v10
  v_add_nc_u32_e32 v11, 272,  v11
  v_add_nc_u32_e32 v28, 1024, v28
  s_add_u32        s32, s32,  8
  s_branch )ASM" + pfx + R"ASM(loop

)ASM" + pfx + R"ASM(red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v12\n";
        s += "  v_add_f32_e32 v2, v2, v13\n";
        s += "  v_add_f32_e32 v3, v3, v14\n";
        s += "  v_add_f32_e32 v4, v4, v15\n";
    }
    s += "  s_cmp_lt_u32 s28, 5\n  s_cbranch_scc1 " + pfx + "lds_red\n";
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v5 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v6 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v7 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v8 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v5, v5, v12\n";
        s += "  v_add_f32_e32 v6, v6, v13\n";
        s += "  v_add_f32_e32 v7, v7, v14\n";
        s += "  v_add_f32_e32 v8, v8, v15\n";
    }
    s += pfx + R"ASM(lds_red:
  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(wskip
  v_mov_b32_e32 v12, 0
  ds_store_b128 v12, v[1:4]
  ds_store_b128 v12, v[5:8] offset:16
)ASM" + pfx + R"ASM(wskip:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v12, 0
  ds_load_b128  v[16:19], v12
  ds_load_b128  v[20:23], v12 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v5, v5, v20
  v_add_f32_e32 v6, v6, v21
  v_add_f32_e32 v7, v7, v22
  v_add_f32_e32 v8, v8, v23

  global_store_b32 v12, v1, s[30:31]
)ASM";
    for (int t = 2; t <= 8; ++t) {
        char buf[224];
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_lt_u32 s28, %d\n"
            "  s_cbranch_scc1 %sexit\n"
            "  s_add_u32  s30, s30, s26\n"
            "  s_addc_u32 s31, s31, 0\n"
            "  global_store_b32 v12, v%d, s[30:31]\n",
            t, pfx.c_str(), t);
        s += buf;
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// 15e. Fused MoE Down + Expert Weighted Sum: mul_mat_id_wsum_{q4_K,q5_K,q6_K}_dp4a
//      2-wave Split-K (WG=64), 2 rows/WG (grid={ceil(N/2), n_tok, 1}), ka_mul_mat_id_wsum_t (96 B).
//      Eliminates intermediate [N, n_used, n_tok] DRAM round-trip + dsv4_moe_wsum launch + barrier!
static inline void append_mul_mat_id_wsum_dp4a_prologue(std::string & s, const std::string & pfx,
                                                        int vgprs, int blk_bytes) {
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
        "  .workgroup_id x y\n"
        "  .vgprs %d\n"
        "  .sgprs 64\n"
        "  .lds 8\n"
        "  .kernarg_size 96\n"
        "  .max_workgroup_size 64\n"
        "  .arg by_value 0 96\n\n",
        vgprs);
    s += hdr;
    s += R"ASM(  s_load_b64  s[42:43], s[0:1], 0x0       ; src0_base
  s_load_b64  s[44:45], s[0:1], 0x8       ; src1_base (Q8_16)
  s_load_b64  s[46:47], s[0:1], 0x10      ; ids
  s_load_b64  s[48:49], s[0:1], 0x18      ; w
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst
  s_load_b128 s[16:19], s[0:1], 0x28      ; K_sb, N, n_expert, n_used
  s_load_b128 s[20:23], s[0:1], 0x38      ; n_x, nb01, nb02, nb11
  s_load_b128 s[24:27], s[0:1], 0x48      ; nb12, ids_nb0, ids_nb1, w_nb1
  s_load_b32  s29,      s[0:1], 0x58      ; dst_nb1
  s_waitcnt lgkmcnt(0)

  v_lshrrev_b32_e32   v1, 5, v0           ; wave_id (0 or 1)
  v_readfirstlane_b32 s41, v1             ; s41 = wave_id
  v_and_b32_e32       v0, 31, v0          ; lane (0..31)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; dst_ptr = dst + tok*dst_nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s29
  s_mul_hi_u32 s33, s3, s29
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; Advance src1_base, ids, w by tok (s3) + src1_base by wave_id*384
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s44, s44, s32
  s_addc_u32   s45, s45, s33
  s_mul_i32    s32, s41, 384
  s_add_u32    s44, s44, s32
  s_addc_u32   s45, s45, 0

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33

  s_mul_i32    s32, s3, s27
  s_mul_hi_u32 s33, s3, s27
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  ; Precompute r0*nb01 + wave_id*blk_bytes -> {s50, s54}, r1*nb01 + wave_id*blk_bytes -> {s51, s55}
  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36
  s_mul_i32    s32, s41, )ASM" + std::to_string(blk_bytes) + R"ASM(
  s_mul_i32    s50, s28, s21
  s_mul_hi_u32 s54, s28, s21
  s_add_u32    s50, s50, s32
  s_addc_u32   s54, s54, 0
  s_mul_i32    s51, s37, s21
  s_mul_hi_u32 s55, s37, s21
  s_add_u32    s51, s51, s32
  s_addc_u32   s55, s55, 0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
)ASM";
}

static inline void append_mul_mat_id_wsum_dp4a_epilogue(std::string & s, const std::string & pfx) {
    s += pfx + "reduce:\n";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
    }
    s += "  s_cmp_eq_u32 s41, 1\n"
         "  s_cbranch_scc0 " + pfx + "w0wait\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s32, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "w1done\n"
         "  v_mov_b32_e32 v32, 0\n"
         "  ds_store_b64 v32, v[1:2]\n"
         + pfx + "w1done:\n"
         "  s_mov_b32 exec_lo, s32\n"
         + pfx + "w0wait:\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n"
         "  s_cmp_eq_u32 s41, 0\n"
         "  s_cbranch_scc0 " + pfx + "exit\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s32, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n"
         "  v_mov_b32_e32 v32, 0\n"
         "  ds_load_b64 v[3:4], v32\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_add_f32_e32 v1, v1, v3\n"
         "  v_add_f32_e32 v2, v2, v4\n"
         "  global_store_b32 v32, v1, s[30:31]\n"
         "  s_add_u32 s33, s28, 1\n"
         "  s_cmp_lt_u32 s33, s17\n"
         "  s_cbranch_scc0 " + pfx + "exit\n"
         "  global_store_b32 v32, v2, s[30:31] offset:4\n"
         + pfx + "exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

static inline void append_mul_mat_id_wsum_q45_K_dp4a(std::string & s, const char * name, bool is_q5) {
    const std::string pfx = is_q5 ? ".Lwsq5_" : ".Lwsq4_";
    const int blk_bytes = is_q5 ? 176 : 144;
    s += "\n.kernel "; s += name; s += "\n";
    if (!is_q5) {
        // Ultra-fast Q4_K 16-lane global_load_b128, WG=32 (1 wave = 2 superblocks!), 4 rows/wave, 0 LDS, 0 s_barrier!
        // ZERO ds_bpermute, ZERO lgkmcnt stalls, ZERO v_cmp in loop!
        // Grid = { ceil(N/4), n_tok, 1 }, WG = 32, LDS = 0, VGPRs = 64, SGPRs = 64.
        s += R"ASM(  .workgroup_id x y
  .vgprs 64
  .sgprs 64
  .lds 0
  .kernarg_size 96
  .max_workgroup_size 32
  .arg by_value 0 96

  s_load_b64  s[42:43], s[0:1], 0x0       ; src0_base
  s_load_b64  s[44:45], s[0:1], 0x8       ; src1_base (Q8_16)
  s_load_b64  s[46:47], s[0:1], 0x10      ; ids
  s_load_b64  s[48:49], s[0:1], 0x18      ; w
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst
  s_load_b128 s[16:19], s[0:1], 0x28      ; K_sb, N, n_expert, n_used
  s_load_b128 s[20:23], s[0:1], 0x38      ; n_x, nb01, nb02, nb11
  s_load_b128 s[24:27], s[0:1], 0x48      ; nb12, ids_nb0, ids_nb1, w_nb1
  s_load_b32  s29,      s[0:1], 0x58      ; dst_nb1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; r0 = wg_x * 4
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lwsq4_exit

  ; dst_ptr = dst + tok*dst_nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s29
  s_mul_hi_u32 s33, s3, s29
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; Advance src1_base, ids, w by tok (s3)
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s44, s44, s32
  s_addc_u32   s45, s45, s33
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33
  s_mul_i32    s32, s3, s27
  s_mul_hi_u32 s33, s3, s27
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  ; Precompute 4 clamped row byte offsets: r0..r3 * nb01 -> {s50,s54}, {s51,s55}, {s52,s56}, {s53,s57}
  s_sub_u32    s36, s17, 1
  s_mul_i32    s50, s28, s21
  s_mul_hi_u32 s54, s28, s21
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36
  s_mul_i32    s51, s37, s21
  s_mul_hi_u32 s55, s37, s21
  s_add_u32    s37, s28, 2
  s_min_u32    s37, s37, s36
  s_mul_i32    s52, s37, s21
  s_mul_hi_u32 s56, s37, s21
  s_add_u32    s37, s28, 3
  s_min_u32    s37, s37, s36
  s_mul_i32    s53, s37, s21
  s_mul_hi_u32 s57, s37, s21

  ; 16-lane global_load_b128 lane mapping (2 superblocks/wave, invariant across sloop & kloop!)
  v_lshrrev_b32_e32 v18, 4,  v0           ; hw  = lane >> 4 (0 or 1)
  v_and_b32_e32     v19, 15, v0           ; l16 = lane & 15 (0..15)
  v_lshrrev_b32_e32 v28, 1,  v19          ; sub = l16 >> 1  (0..7)
  v_and_b32_e32     v29, 1,  v19          ; half = l16 & 1  (0 or 1)
  v_lshrrev_b32_e32 v30, 1,  v28          ; g   = sub >> 1  (0..3)
  v_and_b32_e32     v31, 1,  v28
  v_lshlrev_b32_e32 v31, 2,  v31          ; nibble_sh
  v_and_b32_e32     v9,  3,  v28
  v_lshlrev_b32_e32 v9,  3,  v9           ; sh8
  v_lshrrev_b32_e32 v20, 2,  v28
  v_lshl_add_u32    v10, v20, 1, v9       ; sh8h
  v_lshl_add_u32    v11, v20, 2, v9       ; sh8m
  v_mul_lo_u32      v21, v18, 384
  v_mul_lo_u32      v22, v19, 24
  v_add_nc_u32_e32  v5,  v21, v22         ; x_qs_off (b128)
  v_add_nc_u32_e32  v6,  16,  v5          ; x_ds_off (b64)
  v_mul_lo_u32      v7,  v18, 144         ; hdr_off  (b128)
  v_lshlrev_b32_e32 v30, 5,  v30
  v_lshlrev_b32_e32 v29, 4,  v29
  v_add_nc_u32_e32  v8,  16, v30
  v_add_nc_u32_e32  v8,  v8, v29
  v_add_nc_u32_e32  v8,  v7, v8           ; qs_off   (b128)
  s_mov_b32         vcc_lo, 0x00ff00ff

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32     s40, 0

.Lwsq4_sloop:
  s_cmp_lt_u32 s40, s19
  s_cbranch_scc0 .Lwsq4_reduce
  s_mul_i32  s32, s40, s25
  s_load_b32 s58, s[46:47], s32
  s_lshl_b32 s33, s40, 2
  s_load_b32 s59, s[48:49], s33
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s58, s18
  s_cbranch_scc1 .Lwsq4_snext

  ; expert_base = src0_base + eid * nb02 -> s[60:61]
  s_mul_i32    s32, s58, s22
  s_mul_hi_u32 s33, s58, s22
  s_add_u32    s60, s42, s32
  s_addc_u32   s61, s43, s33
  s_add_u32    s8,  s60, s50
  s_addc_u32   s9,  s61, s54
  s_add_u32    s10, s60, s51
  s_addc_u32   s11, s61, s55
  s_add_u32    s12, s60, s52
  s_addc_u32   s13, s61, s56
  s_add_u32    s14, s60, s53
  s_addc_u32   s15, s61, s57

  s_mov_b32    s34, s44
  s_mov_b32    s35, s45
  s_cmp_gt_u32 s20, 1
  s_cbranch_scc0 .Lwsq4_xok
  s_mul_i32    s32, s40, s23
  s_mul_hi_u32 s33, s40, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lwsq4_xok:
  v_mov_b32_e32 v56, 0
  v_mov_b32_e32 v57, 0
  v_mov_b32_e32 v58, 0
  v_mov_b32_e32 v59, 0
  s_mov_b32     s41, 0
  s_mov_b32     s39, 1

.Lwsq4_kloop:
  s_cmp_lt_u32 s39, s16
  s_cbranch_scc0 .Lwsq4_ktail1
)ASM";
        auto emit_ws_b128 = [&]() {
            s += "  global_load_b128 v[12:15], v5, s[34:35]\n"
                 "  global_load_b64  v[16:17], v6, s[34:35]\n"
                 "  global_load_b128 v[20:23], v7, s[8:9]\n"
                 "  global_load_b128 v[24:27], v8, s[8:9]\n"
                 "  global_load_b128 v[32:35], v7, s[10:11]\n"
                 "  global_load_b128 v[36:39], v8, s[10:11]\n"
                 "  global_load_b128 v[40:43], v7, s[12:13]\n"
                 "  global_load_b128 v[44:47], v8, s[12:13]\n"
                 "  global_load_b128 v[48:51], v7, s[14:15]\n"
                 "  global_load_b128 v[52:55], v8, s[14:15]\n";
            const int hbase[4] = { 20, 32, 40, 48 };
            const int qbase[4] = { 24, 36, 44, 52 };
            const int wwait[4] = { 6,  4,  2,  0 };
            for (int r = 0; r < 4; ++r) {
                int h = hbase[r], q = qbase[r], acc = 56 + r;
                char buf[2048];
                int pos = 0;
                pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                    "  s_waitcnt vmcnt(%d)\n", wwait[r]);
                if (r == 0) {
                    pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                        "  v_mul_f32_e32     v17, 0xc0800000, v17\n");
                }
                pos += std::snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                    "  v_cndmask_b32_e32 v18, v%d, v%d, vcc_lo\n"
                    "  v_cndmask_b32_e32 v19, v%d, v%d, vcc_lo\n"
                    "  v_lshrrev_b32_e32 v18, v9,  v18\n"
                    "  v_lshrrev_b32_e32 v19, v11, v19\n"
                    "  v_and_b32_e32     v18, 15,  v18\n"
                    "  v_and_b32_e32     v19, 15,  v19\n"
                    "  v_lshrrev_b32_e32 v28, v10, v%d\n"
                    "  v_lshrrev_b32_e32 v29, v10, v%d\n"
                    "  v_and_b32_e32     v28, 48,  v28\n"
                    "  v_and_b32_e32     v29, 48,  v29\n"
                    "  v_or_b32_e32      v18, v18, v28\n"
                    "  v_or_b32_e32      v19, v19, v29\n"
                    "  v_cvt_f32_u32_e32 v18, v18\n"
                    "  v_cvt_f32_u32_e32 v19, v19\n"
                    "  v_lshrrev_b32_e32 v28, 16,  v%d\n"
                    "  v_and_b32_e32     v29, 0xffff, v%d\n"
                    "  v_cvt_f32_f16_e32 v29, v29\n"
                    "  v_cvt_f32_f16_e32 v28, v28\n"
                    "  v_mul_f32_e32     v18, v29, v18\n"
                    "  v_mul_f32_e32     v19, v28, v19\n"
                    "  v_mul_f32_e32     v18, v18, v16\n"
                    "  v_fmac_f32_e32    v%d, v19, v17\n"
                    "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                    "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                    "  v_dot4_i32_iu8    v30, v28, v12, 0   neg_lo:[0,1,0]\n"
                    "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                    "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                    "  v_dot4_i32_iu8    v30, v28, v13, v30 neg_lo:[0,1,0]\n"
                    "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                    "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                    "  v_dot4_i32_iu8    v30, v28, v14, v30 neg_lo:[0,1,0]\n"
                    "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                    "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                    "  v_dot4_i32_iu8    v30, v28, v15, v30 neg_lo:[0,1,0]\n"
                    "  v_cvt_f32_i32_e32 v30, v30\n"
                    "  v_fmac_f32_e32    v%d, v18, v30\n",
                    h + 3, h + 1, h + 3, h + 2,
                    h + 1, h + 2, h, h, acc,
                    q, q + 1, q + 2, q + 3, acc);
                s += buf;
            }
        };
        emit_ws_b128();
        s += R"ASM(  s_add_u32  s8,  s8,  288
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 288
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, 288
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, 288
  s_addc_u32 s15, s15, 0
  s_add_u32  s34, s34, 768
  s_addc_u32 s35, s35, 0
  s_add_u32  s41, s41, 2
  s_add_u32  s39, s39, 2
  s_branch .Lwsq4_kloop

.Lwsq4_ktail1:
  s_cmp_lt_u32 s41, s16
  s_cbranch_scc0 .Lwsq4_sacc
  s_mov_b32 exec_lo, 0x0000ffff
)ASM";
        emit_ws_b128();
        s += R"ASM(  s_mov_b32 exec_lo, 0xffffffff

.Lwsq4_sacc:
  v_fmac_f32_e32 v1, s59, v56
  v_fmac_f32_e32 v2, s59, v57
  v_fmac_f32_e32 v3, s59, v58
  v_fmac_f32_e32 v4, s59, v59
.Lwsq4_snext:
  s_add_u32 s40, s40, 1
  s_branch .Lwsq4_sloop

.Lwsq4_reduce:
)ASM";
        static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lwsq4_exit
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_add_u32 s33, s28, 1
  s_cmp_lt_u32 s33, s17
  s_cbranch_scc0 .Lwsq4_exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_add_u32 s33, s28, 2
  s_cmp_lt_u32 s33, s17
  s_cbranch_scc0 .Lwsq4_exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_add_u32 s33, s28, 3
  s_cmp_lt_u32 s33, s17
  s_cbranch_scc0 .Lwsq4_exit
  global_store_b32 v32, v4, s[30:31] offset:12
.Lwsq4_exit:
  s_endpgm
.end_kernel
)ASM";
        return;
    }
    append_mul_mat_id_wsum_dp4a_prologue(s, pfx, 52, blk_bytes);
    s += R"ASM(  v_lshrrev_b32_e32 v27, 3,  v0           ; g (0..3)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16
  v_and_b32_e32     v7,  7,  v0           ; sub (0..7)
  v_lshrrev_b32_e32 v41, 2,  v7
  v_lshlrev_b32_e32 v42, 2,  v27
  v_add_nc_u32_e32  v41, v42, v41
  v_mul_lo_u32      v41, v41, 24
  v_and_b32_e32     v42, 3,  v7
  v_lshlrev_b32_e32 v42, 2,  v42
  v_add_nc_u32_e32  v5,  v41, v42         ; x_lo_qs_off
  v_add_nc_u32_e32  v40, 16,  v41         ; x_lo_ds_off
  v_and_b32_e32     v6,  3,  v0
  v_lshlrev_b32_e32 v6,  2,  v6           ; hdr_off
  v_lshlrev_b32_e32 v8,  2,  v0           ; qs_off base
)ASM";
    if (is_q5) {
        s += R"ASM(  v_add_nc_u32_e32  v8,  48, v8
  v_lshlrev_b32_e32 v7,  2,  v7
  v_add_nc_u32_e32  v41, 16, v7           ; qh_off
  v_lshlrev_b32_e32 v42, 1,  v27          ; qh_sh0
  v_add_nc_u32_e32  v43, 1,  v42          ; qh_sh1
)ASM";
    } else {
        s += "  v_add_nc_u32_e32  v8,  16, v8\n";
    }
    s += "  s_mov_b32 s40, 0\n"
         + pfx + "sloop:\n"
         "  s_cmp_lt_u32 s40, s19\n"
         "  s_cbranch_scc0 " + pfx + "reduce\n"
         "  s_mul_i32  s32, s40, s25\n"
         "  s_load_b32 s58, s[46:47], s32\n"
         "  s_lshl_b32 s33, s40, 2\n"
         "  s_load_b32 s59, s[48:49], s33\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  s_cmp_ge_u32 s58, s18\n"
         "  s_cbranch_scc1 " + pfx + "snext\n"
         "  s_mul_i32    s32, s58, s22\n"
         "  s_mul_hi_u32 s33, s58, s22\n"
         "  s_add_u32    s60, s42, s32\n"
         "  s_addc_u32   s61, s43, s33\n"
         "  s_add_u32    s8,  s60, s50\n"
         "  s_addc_u32   s9,  s61, s54\n"
         "  s_add_u32    s10, s60, s51\n"
         "  s_addc_u32   s11, s61, s55\n"
         "  s_mov_b32    s34, s44\n"
         "  s_mov_b32    s35, s45\n"
         "  s_cmp_gt_u32 s20, 1\n"
         "  s_cbranch_scc0 " + pfx + "xok\n"
         "  s_mul_i32    s32, s40, s23\n"
         "  s_mul_hi_u32 s33, s40, s23\n"
         "  s_add_u32    s34, s34, s32\n"
         "  s_addc_u32   s35, s35, s33\n"
         + pfx + "xok:\n"
         "  v_mov_b32_e32 v3, 0\n"
         "  v_mov_b32_e32 v4, 0\n"
         "  s_mov_b32     s52, s41\n"
         + pfx + "kloop:\n"
         "  s_cmp_lt_u32 s52, s16\n"
         "  s_cbranch_scc0 " + pfx + "sacc\n"
         "  global_load_b32  v12,      v5,  s[34:35]\n"
         "  global_load_b32  v13,      v5,  s[34:35] offset:48\n"
         "  global_load_b64  v[14:15], v40, s[34:35]\n"
         "  global_load_b64  v[16:17], v40, s[34:35] offset:48\n"
         "  global_load_b32  v9,       v6,  s[8:9]\n";
    if (is_q5) s += "  global_load_b32  v44,      v41, s[8:9]\n";
    s += "  global_load_b32  v20,      v8,  s[8:9]\n"
         "  global_load_b32  v45,      v6,  s[10:11]\n";
    if (is_q5) s += "  global_load_b32  v47,      v41, s[10:11]\n";
    s += "  global_load_b32  v46,      v8,  s[10:11]\n";
    auto emit_row_dot = [&](int vhdr, int vqs, int vqh, int vacc, int wait_cnt) {
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_readlane_b32    s36, v%d, 0\n"
            "  v_readlane_b32    s37, v%d, 1\n"
            "  v_readlane_b32    s38, v%d, 2\n"
            "  v_readlane_b32    s39, v%d, 3\n"
            "  s_lshr_b32        s32, s36, 16\n"
            "  s_and_b32         s36, s36, 0xffff\n"
            "  v_cvt_f32_f16_e32 v32, s36\n"
            "  v_cvt_f32_f16_e32 v33, s32\n"
            "  v_lshrrev_b32_e64 v28, v26, s37\n"
            "  v_lshrrev_b32_e64 v29, v26, s38\n"
            "  v_lshrrev_b32_e64 v30, v26, s39\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
            "  v_and_b32_e32     v34, 63, v28\n"
            "  v_and_b32_e32     v35, 63, v29\n"
            "  v_bfe_u32         v36, v28, 8, 6\n"
            "  v_bfe_u32         v37, v29, 8, 6\n"
            "  v_and_b32_e32     v38, 15, v30\n"
            "  v_bfe_u32         v39, v28, 6, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 4, 4\n"
            "  v_bfe_u32         v39, v29, 6, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 8, 4\n"
            "  v_bfe_u32         v39, v28, 14, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 12, 4\n"
            "  v_bfe_u32         v39, v29, 14, 2\n"
            "  v_lshl_or_b32     v38, v39, 4, v38\n"
            "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_cvt_f32_u32_e32 v36, v36\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_mul_f32_e32     v34, v32, v34\n"
            "  v_mul_f32_e32     v35, v33, v35\n"
            "  v_mul_f32_e32     v36, v32, v36\n"
            "  v_mul_f32_e32     v37, v33, v37\n"
            "  v_and_b32_e32     v21, 0x0f0f0f0f, v%d\n"
            "  v_lshrrev_b32_e32 v22, 4, v%d\n"
            "  v_and_b32_e32     v22, 0x0f0f0f0f, v22\n",
            wait_cnt, vhdr, vhdr, vhdr, vhdr, vqs, vqs);
        s += buf;
        if (is_q5) {
            char q5b[320];
            std::snprintf(q5b, sizeof(q5b),
                "  v_lshrrev_b32_e32 v39, v42, v%d\n"
                "  v_and_b32_e32     v39, 0x01010101, v39\n"
                "  v_lshl_or_b32     v21, v39, 4, v21\n"
                "  v_lshrrev_b32_e32 v39, v43, v%d\n"
                "  v_and_b32_e32     v39, 0x01010101, v39\n"
                "  v_lshl_or_b32     v22, v39, 4, v22\n",
                vqh, vqh);
            s += q5b;
        }
        char dotb[512];
        std::snprintf(dotb, sizeof(dotb),
            "  v_dot4_i32_iu8    v28, v21, v12, 0 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v28, v28\n"
            "  v_mul_f32_e32     v38, v34, v14\n"
            "  v_fmac_f32_e32    v%d, v38, v28\n"
            "  v_dot4_i32_iu8    v29, v22, v13, 0 neg_lo:[0,1,0]\n"
            "  v_cvt_f32_i32_e32 v29, v29\n"
            "  v_mul_f32_e32     v38, v36, v16\n"
            "  v_fmac_f32_e32    v%d, v38, v29\n"
            "  v_mul_f32_e32     v38, v35, v15\n"
            "  v_fmac_f32_e32    v38, v37, v17\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            vacc, vacc, vacc, vacc);
        s += dotb;
    };
    emit_row_dot(9,  20, 44, 3, is_q5 ? 3 : 2);
    emit_row_dot(45, 46, 47, 4, 0);
    char kadv[768];
    std::snprintf(kadv, sizeof(kadv),
        "  s_add_u32  s8,  s8,  %d\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, %d\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 768\n"
        "  s_addc_u32 s35, s35, 0\n"
        "  s_add_u32  s52, s52, 2\n"
        "  s_branch %skloop\n"
        "%ssacc:\n"
        "  v_fmac_f32_e32 v1, s59, v3\n"
        "  v_fmac_f32_e32 v2, s59, v4\n"
        "%ssnext:\n"
        "  s_add_u32 s40, s40, 1\n"
        "  s_branch %ssloop\n\n",
        blk_bytes * 2, blk_bytes * 2,
        pfx.c_str(), pfx.c_str(), pfx.c_str(), pfx.c_str());
    s += kadv;
    append_mul_mat_id_wsum_dp4a_epilogue(s, pfx);
}

static inline void append_mul_mat_id_wsum_q6_K_dp4a(std::string & s) {
    const std::string pfx = ".Lmul_mat_id_wsum_q6_K_dp4a_";
    s += "\n.kernel mul_mat_id_wsum_q6_K_dp4a\n";
    append_mul_mat_id_wsum_dp4a_prologue(s, pfx, 48, 210);
    s += R"ASM(  v_lshrrev_b32_e32 v20, 4,  v0
  v_bfe_u32         v21, v0, 3, 1
  v_and_b32_e32     v22, 7,  v0
  v_lshlrev_b32_e32 v23, 3,  v20
  v_lshlrev_b32_e32 v24, 1,  v21
  v_lshrrev_b32_e32 v25, 2,  v22
  v_add_nc_u32_e32  v23, v23, v24
  v_add_nc_u32_e32  v23, v23, v25
  v_mul_lo_u32      v23, v23, 24
  v_and_b32_e32     v24, 3,  v22
  v_lshlrev_b32_e32 v24, 2,  v24
  v_add_nc_u32_e32  v5,  v23, v24         ; x_lo_qs_off
  v_add_nc_u32_e32  v9,  16,  v23         ; x_lo_ds_off
  v_lshlrev_b32_e32 v22, 2,  v22
  v_lshlrev_b32_e32 v7,  2,  v0           ; ql_off
  v_lshlrev_b32_e32 v8,  5,  v20
  v_add_nc_u32_e32  v8,  v8, v22
  v_add_nc_u32_e32  v8,  128, v8          ; qh_off
  v_min_u32_e32     v6,  8,   v0
  v_lshlrev_b32_e32 v6,  1,   v6
  v_add_nc_u32_e32  v6,  192, v6          ; hdr_off
  v_lshlrev_b32_e32 v28, 2,  v20
  v_add_nc_u32_e32  v28, v28, v21
  v_add_nc_u32_e32  v29, 2,  v28
  v_lshlrev_b32_e32 v28, 2,  v28
  v_lshlrev_b32_e32 v29, 2,  v29
  v_lshrrev_b32_e32 v30, 4,  v22
  v_lshlrev_b32_e32 v30, 3,  v30
  v_lshlrev_b32_e32 v10, 1,  v21          ; qh_sh0
  v_add_nc_u32_e32  v11, 4,  v10          ; qh_sh1

  s_mov_b32 s40, 0
.Lmul_mat_id_wsum_q6_K_dp4a_sloop:
  s_cmp_lt_u32 s40, s19
  s_cbranch_scc0 .Lmul_mat_id_wsum_q6_K_dp4a_reduce
  s_mul_i32  s32, s40, s25
  s_load_b32 s58, s[46:47], s32
  s_lshl_b32 s33, s40, 2
  s_load_b32 s59, s[48:49], s33
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s58, s18
  s_cbranch_scc1 .Lmul_mat_id_wsum_q6_K_dp4a_snext
  s_mul_i32    s32, s58, s22
  s_mul_hi_u32 s33, s58, s22
  s_add_u32    s60, s42, s32
  s_addc_u32   s61, s43, s33
  s_add_u32    s8,  s60, s50
  s_addc_u32   s9,  s61, s54
  s_add_u32    s10, s60, s51
  s_addc_u32   s11, s61, s55
  s_mov_b32    s34, s44
  s_mov_b32    s35, s45
  s_cmp_gt_u32 s20, 1
  s_cbranch_scc0 .Lmul_mat_id_wsum_q6_K_dp4a_xok
  s_mul_i32    s32, s40, s23
  s_mul_hi_u32 s33, s40, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmul_mat_id_wsum_q6_K_dp4a_xok:
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32     s52, s41
.Lmul_mat_id_wsum_q6_K_dp4a_kloop:
  s_cmp_lt_u32 s52, s16
  s_cbranch_scc0 .Lmul_mat_id_wsum_q6_K_dp4a_sacc
  global_load_b32  v12,      v5, s[34:35]
  global_load_b32  v13,      v5, s[34:35] offset:96
  global_load_b64  v[14:15], v9, s[34:35]
  global_load_b64  v[16:17], v9, s[34:35] offset:96
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_b32  v22, v8, s[8:9]
  global_load_u16  v23, v6, s[10:11]
  global_load_b32  v24, v7, s[10:11]
  global_load_b32  v25, v8, s[10:11]
  s_waitcnt vmcnt(3)
  v_mul_f32_e32    v15, 0xc2000000, v15
  v_mul_f32_e32    v17, 0xc2000000, v17
  v_readlane_b32    s36, v20, 8
  ds_bpermute_b32   v38, v28, v20
  ds_bpermute_b32   v39, v29, v20
  v_cvt_f32_f16_e32 v40, s36
  s_waitcnt lgkmcnt(0)
  v_bfe_i32         v38, v38, v30, 8
  v_bfe_i32         v39, v39, v30, 8
  v_cvt_f32_i32_e32 v38, v38
  v_cvt_f32_i32_e32 v39, v39
  v_mul_f32_e32     v38, v40, v38
  v_mul_f32_e32     v39, v40, v39
  v_lshrrev_b32_e32 v41, v10, v22
  v_and_b32_e32     v41, 0x03030303, v41
  v_and_b32_e32     v42, 0x0f0f0f0f, v21
  v_lshl_or_b32     v42, v41, 4, v42
  v_lshrrev_b32_e32 v43, v11, v22
  v_and_b32_e32     v43, 0x03030303, v43
  v_lshrrev_b32_e32 v44, 4, v21
  v_and_b32_e32     v44, 0x0f0f0f0f, v44
  v_lshl_or_b32     v44, v43, 4, v44
  v_dot4_i32_iu8    v40, v42, v12, 0 neg_lo:[0,1,0]
  v_cvt_f32_i32_e32 v40, v40
  v_fma_f32         v40, v40, v14, v15
  v_fmac_f32_e32    v3,  v38, v40
  v_dot4_i32_iu8    v45, v44, v13, 0 neg_lo:[0,1,0]
  v_cvt_f32_i32_e32 v45, v45
  v_fma_f32         v45, v45, v16, v17
  v_fmac_f32_e32    v3,  v39, v45
  s_waitcnt vmcnt(0)
  v_readlane_b32    s36, v23, 8
  ds_bpermute_b32   v38, v28, v23
  ds_bpermute_b32   v39, v29, v23
  v_cvt_f32_f16_e32 v40, s36
  s_waitcnt lgkmcnt(0)
  v_bfe_i32         v38, v38, v30, 8
  v_bfe_i32         v39, v39, v30, 8
  v_cvt_f32_i32_e32 v38, v38
  v_cvt_f32_i32_e32 v39, v39
  v_mul_f32_e32     v38, v40, v38
  v_mul_f32_e32     v39, v40, v39
  v_lshrrev_b32_e32 v41, v10, v25
  v_and_b32_e32     v41, 0x03030303, v41
  v_and_b32_e32     v42, 0x0f0f0f0f, v24
  v_lshl_or_b32     v42, v41, 4, v42
  v_lshrrev_b32_e32 v43, v11, v25
  v_and_b32_e32     v43, 0x03030303, v43
  v_lshrrev_b32_e32 v44, 4, v24
  v_and_b32_e32     v44, 0x0f0f0f0f, v44
  v_lshl_or_b32     v44, v43, 4, v44
  v_dot4_i32_iu8    v40, v42, v12, 0 neg_lo:[0,1,0]
  v_cvt_f32_i32_e32 v40, v40
  v_fma_f32         v40, v40, v14, v15
  v_fmac_f32_e32    v4,  v38, v40
  v_dot4_i32_iu8    v45, v44, v13, 0 neg_lo:[0,1,0]
  v_cvt_f32_i32_e32 v45, v45
  v_fma_f32         v45, v45, v16, v17
  v_fmac_f32_e32    v4,  v39, v45
  s_add_u32  s8,  s8,  420
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 420
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 768
  s_addc_u32 s35, s35, 0
  s_add_u32  s52, s52, 2
  s_branch .Lmul_mat_id_wsum_q6_K_dp4a_kloop
.Lmul_mat_id_wsum_q6_K_dp4a_sacc:
  v_fmac_f32_e32 v1, s59, v3
  v_fmac_f32_e32 v2, s59, v4
.Lmul_mat_id_wsum_q6_K_dp4a_snext:
  s_add_u32 s40, s40, 1
  s_branch .Lmul_mat_id_wsum_q6_K_dp4a_sloop

)ASM";
    append_mul_mat_id_wsum_dp4a_epilogue(s, pfx);
}

// 15f. Fused Expert-Grouped MoE Gate+Up+SwiGLU: mul_mat_id_t8_glu_{q8_0,q4_K,q5_K,q6_K}_dp4a
//      Uses moe_plan_t8 (40 B/task) + ka_mul_mat_id_glu_t (96 B) + Q8_16 X.
//      WG=128 (4 waves = 4 rows/WG, grid={ceil(N/4), 1, max_tasks}).
static inline void append_mul_mat_id_t8_glu_dp4a(std::string & s, const char * name, int kind) {
    const std::string pfx = ".Lt8g_" + std::to_string(kind) + "_";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 56
  .sgprs 72
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_mov_b32   s28, s4                     ; save wg_z (task idx)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va, up_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va (Q8_16), ids_va (tasks)
  s_load_b64  s[38:39], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; K (n_blks), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x38      ; nb_g1, nb_g2, nb_u1, nb_u2
  s_load_b64  s[24:25], s[0:1], 0x48      ; nb11, nb12
  s_load_b64  s[26:27], s[0:1], 0x58      ; dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  v_lshrrev_b32_e32 v1, 5, v0             ; wave (0..3)
  v_readfirstlane_b32 s29, v1             ; s_wave
  v_and_b32_e32 v0, 31, v0                ; lane (0..31)
  s_lshl_b32    s30, s2, 2
  s_add_u32     s30, s30, s29             ; row = wg_x*4 + wave
  s_cmp_ge_u32  s30, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; Load task header [expert, cnt] and slot_tok[0..7] from ids_va (s[14:15]) + wg_z * 40
  s_mul_i32     s34, s28, 40
  s_mul_hi_u32  s35, s28, 40
  s_add_u32     s14, s14, s34
  s_addc_u32    s15, s15, s35
  s_load_b64    s[32:33], s[14:15], 0x0   ; expert(32), cnt(33)
  s_load_b128   s[40:43], s[14:15], 0x8   ; slot_tok[0..3]
  s_load_b128   s[44:47], s[14:15], 0x18  ; slot_tok[4..7]
  s_waitcnt lgkmcnt(0)
  s_mov_b32     s31, s32                  ; expert
  s_mov_b32     s32, s33                  ; cnt

  s_cmp_eq_u32  s32, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  s_cmp_ge_u32  s31, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; gate_va += expert * nb_g2 + row * nb_g1
  s_mul_i32     s34, s31, s21
  s_mul_hi_u32  s35, s31, s21
  s_add_u32     s8,  s8,  s34
  s_addc_u32    s9,  s9,  s35
  s_mul_i32     s34, s30, s20
  s_mul_hi_u32  s35, s30, s20
  s_add_u32     s8,  s8,  s34
  s_addc_u32    s9,  s9,  s35

  ; up_va += expert * nb_u2 + row * nb_u1
  s_mul_i32     s34, s31, s23
  s_mul_hi_u32  s35, s31, s23
  s_add_u32     s10, s10, s34
  s_addc_u32    s11, s11, s35
  s_mul_i32     s34, s30, s22
  s_mul_hi_u32  s35, s30, s22
  s_add_u32     s10, s10, s34
  s_addc_u32    s11, s11, s35

  ; Move dst_va to s[14:15] and add row * 4
  s_lshl_b32    s34, s30, 2
  s_lshr_b32    s35, s30, 30
  s_add_u32     s14, s38, s34
  s_addc_u32    s15, s39, s35

  ; Mask skip_zero bit from n_x
  s_and_b32     s19, s19, 0x7fffffff
)ASM";
    // Compute Q8_16 X row pointers s[48+2*t : 49+2*t] from src1_va (s[12:13]), nb11 (s24), nb12 (s25)
    for (int t = 0; t < 8; ++t) {
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf),
            "  s_cmp_le_u32 s32, %d\n"
            "  s_cbranch_scc1 %sxp_done\n"
            "  s_lshr_b32   s36, s%d, 8\n"
            "  s_and_b32    s37, s%d, 0xff\n"
            "  s_cmp_le_u32 s19, 1\n"
            "  s_cselect_b32 s37, 0, s37\n"
            "  s_mul_i32    s34, s36, s25\n"
            "  s_mul_hi_u32 s35, s36, s25\n"
            "  s_add_u32    s%d, s12, s34\n"
            "  s_addc_u32   s%d, s13, s35\n"
            "  s_mul_i32    s34, s37, s24\n"
            "  s_mul_hi_u32 s35, s37, s24\n"
            "  s_add_u32    s%d, s%d, s34\n"
            "  s_addc_u32   s%d, s%d, s35\n",
            t, pfx.c_str(), 40 + t, 40 + t,
            48 + t * 2, 49 + t * 2,
            48 + t * 2, 48 + t * 2, 49 + t * 2, 49 + t * 2);
        s += pbuf;
    }
    s += pfx + "xp_done:\n";
    for (int t = 0; t < 8; ++t) {
        s += "  v_mov_b32_e32 v" + std::to_string(1 + t) + ", 0\n";
        s += "  v_mov_b32_e32 v" + std::to_string(48 + t) + ", 0\n";
    }

    if (kind == 0) {
        // Q8_0: 4 blocks/iter (128 elems/wave)
        s += R"ASM(  v_lshrrev_b32_e32 v37, 3, v0
  v_and_b32_e32     v11, 7, v0
  v_mul_lo_u32      v10, v37, 34
  v_lshlrev_b32_e32 v11, 2, v11
  v_add_nc_u32_e32  v11, 2, v11
  v_add_nc_u32_e32  v11, v10, v11
  v_lshrrev_b32_e32 v13, 2, v0
  v_mul_lo_u32      v13, v13, 24
  v_and_b32_e32     v12, 3, v0
  v_lshlrev_b32_e32 v12, 2, v12
  v_add_nc_u32_e32  v12, v13, v12
  v_add_nc_u32_e32  v13, 16, v13
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_add_nc_u32_e32   v14, s33, v37
  v_cmp_gt_u32_e32   vcc_lo, s16, v14
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(next
  global_load_u16  v16, v10, s[8:9]
  global_load_b32  v17, v11, s[8:9]
  global_load_u16  v26, v10, s[10:11]
  global_load_b32  v27, v11, s[10:11]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16              ; d_g
  v_cvt_f32_f16_e32 v26, v26              ; d_u
)ASM";
        for (int t = 0; t < 8; ++t) {
            char tbuf[640];
            std::snprintf(tbuf, sizeof(tbuf),
                "%s"
                "  global_load_b32  v20, v12, s[%d:%d]\n"
                "  global_load_b32  v21, v13, s[%d:%d]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_dot4_i32_iu8    v18, v17, v20, 0 neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v28, v27, v20, 0 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v18, v18\n"
                "  v_cvt_f32_i32_e32 v28, v28\n"
                "  v_mul_f32_e32     v19, v16, v21\n"
                "  v_mul_f32_e32     v29, v26, v21\n"
                "  v_fmac_f32_e32    v%d, v19, v18\n"
                "  v_fmac_f32_e32    v%d, v29, v28\n",
                (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "next\n").c_str(),
                48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                1 + t, 48 + t);
            s += tbuf;
        }
        s += pfx + R"ASM(next:
  s_mov_b32        exec_lo, s34
  v_add_nc_u32_e32 v10, 136, v10
  v_add_nc_u32_e32 v11, 136, v11
  v_add_nc_u32_e32 v12, 192, v12
  v_add_nc_u32_e32 v13, 192, v13
  s_add_u32        s33, s33, 4
  s_branch )ASM" + pfx + "qloop\n";
    } else if (kind == 1 || kind == 2) {
        const bool is_q5 = (kind == 2);
        s += R"ASM(  v_lshrrev_b32_e32 v27, 3,  v0
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26
  v_and_b32_e32     v45, 7,  v0
  v_lshrrev_b32_e32 v41, 2,  v45
  v_lshlrev_b32_e32 v42, 2,  v27
  v_add_nc_u32_e32  v41, v42, v41
  v_mul_lo_u32      v41, v41, 24
  v_and_b32_e32     v42, 3,  v45
  v_lshlrev_b32_e32 v42, 2,  v42
  v_add_nc_u32_e32  v18, v41, v42         ; x_lo_qs_off
  v_add_nc_u32_e32  v19, 16,  v41         ; x_lo_ds_off
  v_and_b32_e32     v10, 3,  v0
  v_lshlrev_b32_e32 v10, 2,  v10          ; hdr_off
  v_lshlrev_b32_e32 v11, 2,  v0           ; qs_off base
)ASM";
        if (is_q5) {
            s += R"ASM(  v_add_nc_u32_e32  v11, 48, v11
  v_lshlrev_b32_e32 v45, 2,  v45
  v_add_nc_u32_e32  v41, 16, v45          ; qh_off
  v_lshlrev_b32_e32 v42, 1,  v27          ; qh_sh0
  v_add_nc_u32_e32  v43, 1,  v42          ; qh_sh1
)ASM";
        } else {
            s += "  v_add_nc_u32_e32  v11, 16, v11\n";
        }
        s += "  s_mov_b32 s33, 0\n" + pfx + "qloop:\n"
             "  s_cmp_lt_u32 s33, s16\n"
             "  s_cbranch_scc0 " + pfx + "reduce\n";
        for (int pass = 0; pass < 2; ++pass) {
            const char * wptr = (pass == 0) ? "s[8:9]" : "s[10:11]";
            const int acc_base = (pass == 0) ? 1 : 48;
            const std::string done_lbl = (pass == 0) ? (pfx + "up_pass") : (pfx + "adv");
            if (pass == 1) s += pfx + "up_pass:\n";
            s += std::string("  global_load_b32 v9, v10, ") + wptr + "\n";
            if (is_q5) s += std::string("  global_load_b32 v44, v41, ") + wptr + "\n";
            s += std::string("  global_load_b32 v20, v11, ") + wptr + "\n"
                 "  s_waitcnt vmcnt(0)\n"
                 "  v_readlane_b32    s36, v9, 0\n"
                 "  v_readlane_b32    s37, v9, 1\n"
                 "  v_readlane_b32    s38, v9, 2\n"
                 "  v_readlane_b32    s39, v9, 3\n"
                 "  s_lshr_b32        s34, s36, 16\n"
                 "  s_and_b32         s36, s36, 0xffff\n"
                 "  v_cvt_f32_f16_e32 v32, s36\n"
                 "  v_cvt_f32_f16_e32 v33, s34\n"
                 "  v_lshrrev_b32_e64 v28, v26, s37\n"
                 "  v_lshrrev_b32_e64 v29, v26, s38\n"
                 "  v_lshrrev_b32_e64 v30, v26, s39\n"
                 "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
                 "  v_and_b32_e32     v34, 63, v28\n"
                 "  v_and_b32_e32     v35, 63, v29\n"
                 "  v_bfe_u32         v36, v28, 8, 6\n"
                 "  v_bfe_u32         v37, v29, 8, 6\n"
                 "  v_and_b32_e32     v38, 15, v30\n"
                 "  v_bfe_u32         v39, v28, 6, 2\n"
                 "  v_lshl_or_b32     v38, v39, 4, v38\n"
                 "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
                 "  v_bfe_u32         v38, v30, 4, 4\n"
                 "  v_bfe_u32         v39, v29, 6, 2\n"
                 "  v_lshl_or_b32     v38, v39, 4, v38\n"
                 "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
                 "  v_bfe_u32         v38, v30, 8, 4\n"
                 "  v_bfe_u32         v39, v28, 14, 2\n"
                 "  v_lshl_or_b32     v38, v39, 4, v38\n"
                 "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
                 "  v_bfe_u32         v38, v30, 12, 4\n"
                 "  v_bfe_u32         v39, v29, 14, 2\n"
                 "  v_lshl_or_b32     v38, v39, 4, v38\n"
                 "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
                 "  v_cvt_f32_u32_e32 v34, v34\n"
                 "  v_cvt_f32_u32_e32 v35, v35\n"
                 "  v_cvt_f32_u32_e32 v36, v36\n"
                 "  v_cvt_f32_u32_e32 v37, v37\n"
                 "  v_mul_f32_e32     v34, v32, v34\n"
                 "  v_mul_f32_e32     v35, v33, v35\n"
                 "  v_mul_f32_e32     v36, v32, v36\n"
                 "  v_mul_f32_e32     v37, v33, v37\n"
                 "  v_and_b32_e32     v21, 0x0f0f0f0f, v20\n"
                 "  v_lshrrev_b32_e32 v22, 4, v20\n"
                 "  v_and_b32_e32     v22, 0x0f0f0f0f, v22\n";
            if (is_q5) {
                s += "  v_lshrrev_b32_e32 v39, v42, v44\n"
                     "  v_and_b32_e32     v39, 0x01010101, v39\n"
                     "  v_lshl_or_b32     v21, v39, 4, v21\n"
                     "  v_lshrrev_b32_e32 v39, v43, v44\n"
                     "  v_and_b32_e32     v39, 0x01010101, v39\n"
                     "  v_lshl_or_b32     v22, v39, 4, v22\n";
            }
            for (int t = 0; t < 8; ++t) {
                char tbuf[1024];
                const int vacc = acc_base + t;
                std::snprintf(tbuf, sizeof(tbuf),
                    "%s"
                    "  global_load_b32  v12,      v18, s[%d:%d]\n"
                    "  global_load_b32  v13,      v18, s[%d:%d] offset:48\n"
                    "  global_load_b64  v[14:15], v19, s[%d:%d]\n"
                    "  global_load_b64  v[16:17], v19, s[%d:%d] offset:48\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "  v_dot4_i32_iu8    v28, v21, v12, 0 neg_lo:[0,1,0]\n"
                    "  v_cvt_f32_i32_e32 v28, v28\n"
                    "  v_mul_f32_e32     v38, v34, v14\n"
                    "  v_fmac_f32_e32    v%d, v38, v28\n"
                    "  v_dot4_i32_iu8    v29, v22, v13, 0 neg_lo:[0,1,0]\n"
                    "  v_cvt_f32_i32_e32 v29, v29\n"
                    "  v_mul_f32_e32     v38, v36, v16\n"
                    "  v_fmac_f32_e32    v%d, v38, v29\n"
                    "  v_mul_f32_e32     v38, v35, v15\n"
                    "  v_fmac_f32_e32    v38, v37, v17\n"
                    "  v_sub_f32_e32     v%d, v%d, v38\n",
                    (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + done_lbl + "\n").c_str(),
                    48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                    48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                    vacc, vacc, vacc, vacc);
                s += tbuf;
            }
        }
        const int blk_bytes = is_q5 ? 176 : 144;
        char adv[384];
        std::snprintf(adv, sizeof(adv),
            "%sadv:\n"
            "  v_add_nc_u32_e32  v10, %d, v10\n"
            "%s"
            "  v_add_nc_u32_e32  v11, %d, v11\n"
            "  v_add_nc_u32_e32  v18, 384, v18\n"
            "  v_add_nc_u32_e32  v19, 384, v19\n"
            "  s_add_u32         s33, s33, 1\n"
            "  s_branch %sqloop\n",
            pfx.c_str(), blk_bytes,
            is_q5 ? "  v_add_nc_u32_e32  v41, 176, v41\n" : "",
            blk_bytes, pfx.c_str());
        s += adv;
    } else {
        // Q6_K (kind == 3)
        s += R"ASM(  v_lshrrev_b32_e32 v20, 4,  v0
  v_bfe_u32         v21, v0, 3, 1
  v_and_b32_e32     v22, 7,  v0
  v_lshlrev_b32_e32 v23, 3,  v20
  v_lshlrev_b32_e32 v24, 1,  v21
  v_lshrrev_b32_e32 v25, 2,  v22
  v_add_nc_u32_e32  v23, v23, v24
  v_add_nc_u32_e32  v23, v23, v25
  v_mul_lo_u32      v23, v23, 24
  v_and_b32_e32     v24, 3,  v22
  v_lshlrev_b32_e32 v24, 2,  v24
  v_add_nc_u32_e32  v18, v23, v24
  v_add_nc_u32_e32  v19, 16,  v23
  v_lshlrev_b32_e32 v22, 2,  v22
  v_lshlrev_b32_e32 v24, 2,  v0
  v_lshlrev_b32_e32 v25, 5,  v20
  v_add_nc_u32_e32  v25, v25, v22
  v_add_nc_u32_e32  v25, 128, v25
  v_min_u32_e32     v23, 8,   v0
  v_lshlrev_b32_e32 v23, 1,   v23
  v_add_nc_u32_e32  v23, 192, v23
  v_lshlrev_b32_e32 v28, 2,  v20
  v_add_nc_u32_e32  v28, v28, v21
  v_add_nc_u32_e32  v29, 2,  v28
  v_lshlrev_b32_e32 v28, 2,  v28
  v_lshlrev_b32_e32 v29, 2,  v29
  v_lshrrev_b32_e32 v30, 4,  v22
  v_lshlrev_b32_e32 v30, 3,  v30
  v_lshlrev_b32_e32 v10, 1,  v21
  v_add_nc_u32_e32  v11, 4,  v10
  s_mov_b32         s33, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
)ASM";
        for (int pass = 0; pass < 2; ++pass) {
            const char * wptr = (pass == 0) ? "s[8:9]" : "s[10:11]";
            const int acc_base = (pass == 0) ? 1 : 48;
            const std::string done_lbl = (pass == 0) ? (pfx + "up_pass") : (pfx + "adv");
            if (pass == 1) s += pfx + "up_pass:\n";
            s += std::string("  global_load_u16 v20, v23, ") + wptr + "\n"
                 + "  global_load_b32 v21, v24, " + wptr + "\n"
                 + "  global_load_b32 v22, v25, " + wptr + "\n"
                 "  s_waitcnt vmcnt(0)\n"
                 "  v_readlane_b32    s36, v20, 8\n"
                 "  ds_bpermute_b32   v38, v28, v20\n"
                 "  ds_bpermute_b32   v39, v29, v20\n"
                 "  v_cvt_f32_f16_e32 v40, s36\n"
                 "  s_waitcnt lgkmcnt(0)\n"
                 "  v_bfe_i32         v38, v38, v30, 8\n"
                 "  v_bfe_i32         v39, v39, v30, 8\n"
                 "  v_cvt_f32_i32_e32 v38, v38\n"
                 "  v_cvt_f32_i32_e32 v39, v39\n"
                 "  v_mul_f32_e32     v38, v40, v38\n"
                 "  v_mul_f32_e32     v39, v40, v39\n"
                 "  v_lshrrev_b32_e32 v41, v10, v22\n"
                 "  v_and_b32_e32     v41, 0x03030303, v41\n"
                 "  v_and_b32_e32     v42, 0x0f0f0f0f, v21\n"
                 "  v_lshl_or_b32     v42, v41, 4, v42\n"
                 "  v_lshrrev_b32_e32 v43, v11, v22\n"
                 "  v_and_b32_e32     v43, 0x03030303, v43\n"
                 "  v_lshrrev_b32_e32 v44, 4, v21\n"
                 "  v_and_b32_e32     v44, 0x0f0f0f0f, v44\n"
                 "  v_lshl_or_b32     v44, v43, 4, v44\n";
            for (int t = 0; t < 8; ++t) {
                char tbuf[1024];
                const int vacc = acc_base + t;
                std::snprintf(tbuf, sizeof(tbuf),
                    "%s"
                    "  global_load_b32  v12,      v18, s[%d:%d]\n"
                    "  global_load_b32  v13,      v18, s[%d:%d] offset:96\n"
                    "  global_load_b64  v[14:15], v19, s[%d:%d]\n"
                    "  global_load_b64  v[16:17], v19, s[%d:%d] offset:96\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "  v_mul_f32_e32    v15, 0xc2000000, v15\n"
                    "  v_mul_f32_e32    v17, 0xc2000000, v17\n"
                    "  v_dot4_i32_iu8   v40, v42, v12, 0 neg_lo:[0,1,0]\n"
                    "  v_cvt_f32_i32_e32 v40, v40\n"
                    "  v_fma_f32        v40, v40, v14, v15\n"
                    "  v_fmac_f32_e32   v%d, v38, v40\n"
                    "  v_dot4_i32_iu8   v45, v44, v13, 0 neg_lo:[0,1,0]\n"
                    "  v_cvt_f32_i32_e32 v45, v45\n"
                    "  v_fma_f32        v45, v45, v16, v17\n"
                    "  v_fmac_f32_e32   v%d, v39, v45\n",
                    (t == 0) ? "" : ("  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + done_lbl + "\n").c_str(),
                    48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                    48 + t * 2, 49 + t * 2, 48 + t * 2, 49 + t * 2,
                    vacc, vacc);
                s += tbuf;
            }
        }
        s += pfx + R"ASM(adv:
  v_add_nc_u32_e32  v23, 210, v23
  v_add_nc_u32_e32  v24, 210, v24
  v_add_nc_u32_e32  v25, 210, v25
  v_add_nc_u32_e32  v18, 384, v18
  v_add_nc_u32_e32  v19, 384, v19
  s_add_u32         s33, s33, 1
  s_branch )ASM" + pfx + "qloop\n";
    }

    // Wave32 butterfly reduction for gate+up + fused SwiGLU + lane-0 stores for t = 0..cnt-1
    s += pfx + "reduce:\n  v_mov_b32_e32 v46, 0\n";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int t = 0; t < 8; ++t) {
        const int vg = 1 + t;
        const int vu = 48 + t;
        if (t > 0) {
            s += "  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "exit\n";
        }
        for (int st = 0; st < 5; ++st) {
            char rbuf[256];
            std::snprintf(rbuf, sizeof(rbuf),
                "  ds_swizzle_b32 v47, v%d offset:%s\n"
                "  ds_swizzle_b32 v45, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32  v%d, v%d, v47\n"
                "  v_add_f32_e32  v%d, v%d, v45\n",
                vg, kSwiz[st], vu, kSwiz[st], vg, vg, vu, vu);
            s += rbuf;
        }
        char stbuf[1024];
        std::snprintf(stbuf, sizeof(stbuf),
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s38, vcc_lo\n"
            "  v_mul_f32_e32 v47, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v47, v47\n"
            "  v_add_f32_e32 v47, 1.0, v47\n"
            "  v_rcp_f32_e32 v47, v47\n"
            "  v_mul_f32_e32 v47, v%d, v47\n"
            "  v_mul_f32_e32 v47, v47, v%d\n"
            "  s_lshr_b32   s36, s%d, 8\n"
            "  s_and_b32    s37, s%d, 0xff\n"
            "  s_mul_i32    s34, s36, s27\n"
            "  s_mul_hi_u32 s35, s36, s27\n"
            "  s_add_u32    s34, s14, s34\n"
            "  s_addc_u32   s35, s15, s35\n"
            "  s_mul_i32    s36, s37, s26\n"
            "  s_mul_hi_u32 s37, s37, s26\n"
            "  s_add_u32    s34, s34, s36\n"
            "  s_addc_u32   s35, s35, s37\n"
            "  global_store_b32 v46, v47, s[34:35]\n"
            "  s_mov_b32 exec_lo, s38\n",
            vg, vg, vu, 40 + t, 40 + t);
        s += stbuf;
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// 16. Batch T2: Decode micro-op killers (rms_norm_gated_sig_w32_f32,
//     hc_down_inject_silu_f32, hc_up_pre_q8_0_m8)
// =============================================================================

// 16a. rms_norm_gated_sig_w32_f32: Zero-LDS wave32 RMS_NORM + MUL(w) + SIGMOID(gate) + MUL
//      Uses ka_rms_norm_fused_t (88 B) with gate in res_va (0x08), gate strides in nb_r1/nb_r2 (0x40/0x44).
//      Supports ne0 == 128 or ne0 == 256. WG = 32, grid = { ne1, ne2, 1 }.
static inline void append_rms_norm_gated_sig_w32_f32(std::string & s) {
    s += R"ASM(
.kernel rms_norm_gated_sig_w32_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 32
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 32
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, gate_va (res_va)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va (unused), w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0, nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b64  s[20:21], s[0:1], 0x40      ; gate_nb1 (nb_r1), gate_nb2 (nb_r2)
  s_load_b64  s[24:25], s[0:1], 0x50      ; nb_w1, nb_w2
  s_waitcnt lgkmcnt(0)

  ; src += s3*nb02 + s2*nb01
  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27
  s_mul_i32    s26, s2, s15
  s_mul_hi_u32 s27, s2, s15
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  ; gate += s3*gate_nb2 + s2*gate_nb1
  s_mul_i32    s26, s3, s21
  s_mul_hi_u32 s27, s3, s21
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27
  s_mul_i32    s26, s2, s20
  s_mul_hi_u32 s27, s2, s20
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27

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

  v_lshlrev_b32_e32 v3, 4, v0
  s_cmp_eq_u32 s14, 256
  s_cbranch_scc1 .Lrgs_256

  ; ne0 == 128 (slc on streaming src/gate/dst; keep small w L2-cached; hide gate behind x*inv_rms*w!)
  global_load_b128 v[4:7],   v3, s[4:5] slc
  global_load_b128 v[16:19], v3, s[10:11]
  global_load_b128 v[12:15], v3, s[6:7] slc
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v1, v4, v4
  v_mul_f32_e32  v2, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v2, v7, v7
  v_add_f32_e32  v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_mul_f32_e32 v1, 0x3c000000, v1        ; 1/128
  v_add_f32_e32 v1, s17, v1
  v_rsq_f32_e32 v1, v1
  v_mul_f32_e32 v4, v4, v1
  v_mul_f32_e32 v5, v5, v1
  v_mul_f32_e32 v6, v6, v1
  v_mul_f32_e32 v7, v7, v1
  s_waitcnt vmcnt(1)
  v_mul_f32_e32 v4, v4, v16
  v_mul_f32_e32 v5, v5, v17
  v_mul_f32_e32 v6, v6, v18
  v_mul_f32_e32 v7, v7, v19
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
  v_mul_f32_e32 v4, v4, v12
  v_mul_f32_e32 v5, v5, v13
  v_mul_f32_e32 v6, v6, v14
  v_mul_f32_e32 v7, v7, v15
  global_store_b128 v3, v[4:7], s[12:13] slc
  s_endpgm

.Lrgs_256:
  global_load_b128 v[4:7],   v3, s[4:5] slc
  global_load_b128 v[8:11],  v3, s[4:5]   offset:512 slc
  global_load_b128 v[16:19], v3, s[10:11]
  global_load_b128 v[20:23], v3, s[10:11] offset:512
  global_load_b128 v[12:15], v3, s[6:7] slc
  global_load_b128 v[24:27], v3, s[6:7]   offset:512 slc
  s_waitcnt vmcnt(4)
  v_mul_f32_e32  v1, v4,  v4
  v_mul_f32_e32  v2, v5,  v5
  v_fmac_f32_e32 v1, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_add_f32_e32  v1, v1,  v2
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_mul_f32_e32 v1, 0x3b800000, v1        ; 1/256
  v_add_f32_e32 v1, s17, v1
  v_rsq_f32_e32 v1, v1
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  s_waitcnt vmcnt(2)
  v_mul_f32_e32 v4,  v4,  v16
  v_mul_f32_e32 v5,  v5,  v17
  v_mul_f32_e32 v6,  v6,  v18
  v_mul_f32_e32 v7,  v7,  v19
  v_mul_f32_e32 v8,  v8,  v20
  v_mul_f32_e32 v9,  v9,  v21
  v_mul_f32_e32 v10, v10, v22
  v_mul_f32_e32 v11, v11, v23
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v12, 0xbfb8aa3b, v12
  v_mul_f32_e32 v13, 0xbfb8aa3b, v13
  v_mul_f32_e32 v14, 0xbfb8aa3b, v14
  v_mul_f32_e32 v15, 0xbfb8aa3b, v15
  v_mul_f32_e32 v24, 0xbfb8aa3b, v24
  v_mul_f32_e32 v25, 0xbfb8aa3b, v25
  v_mul_f32_e32 v26, 0xbfb8aa3b, v26
  v_mul_f32_e32 v27, 0xbfb8aa3b, v27
  v_exp_f32_e32 v12, v12
  v_exp_f32_e32 v13, v13
  v_exp_f32_e32 v14, v14
  v_exp_f32_e32 v15, v15
  v_exp_f32_e32 v24, v24
  v_exp_f32_e32 v25, v25
  v_exp_f32_e32 v26, v26
  v_exp_f32_e32 v27, v27
  v_add_f32_e32 v12, 1.0, v12
  v_add_f32_e32 v13, 1.0, v13
  v_add_f32_e32 v14, 1.0, v14
  v_add_f32_e32 v15, 1.0, v15
  v_add_f32_e32 v24, 1.0, v24
  v_add_f32_e32 v25, 1.0, v25
  v_add_f32_e32 v26, 1.0, v26
  v_add_f32_e32 v27, 1.0, v27
  v_rcp_f32_e32 v12, v12
  v_rcp_f32_e32 v13, v13
  v_rcp_f32_e32 v14, v14
  v_rcp_f32_e32 v15, v15
  v_rcp_f32_e32 v24, v24
  v_rcp_f32_e32 v25, v25
  v_rcp_f32_e32 v26, v26
  v_rcp_f32_e32 v27, v27
  v_mul_f32_e32 v4,  v4,  v12
  v_mul_f32_e32 v5,  v5,  v13
  v_mul_f32_e32 v6,  v6,  v14
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v24
  v_mul_f32_e32 v9,  v9,  v25
  v_mul_f32_e32 v10, v10, v26
  v_mul_f32_e32 v11, v11, v27
  global_store_b128 v3, v[4:7],  s[12:13] slc
  global_store_b128 v3, v[8:11], s[12:13] offset:512 slc
  s_endpgm
.end_kernel
)ASM";
}

// 16b. hc_down_inject_silu_f32: Fused Qwen4 build_hc_mix F32 w_down_inject + scale(1/hc) + silu(lo)!
//      WG=64 (2 waves Split-K), grid={ N, 1, 1 }, handles M=1..8 in 1 single weight read!
//      Writes val = dot * scale to sc_dst, AND for row < n_lo writes silu(val) to silu_dst (+ alt_dst).
static inline void append_hc_down_inject_silu_f32(std::string & s) {
    s += R"ASM(
.kernel hc_down_inject_silu_f32
  .workgroup_id x
  .vgprs 40
  .sgprs 64
  .lds 32
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, x_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; sc_dst_va, silu_dst_va
  s_load_b64  s[16:17], s[0:1], 0x20      ; alt_dst_va
  s_load_b128 s[20:23], s[0:1], 0x28      ; K, N, n_lo, M
  s_load_b128 s[24:27], s[0:1], 0x38      ; w_nb1, x_nb1, sc_nb1, silu_nb1
  s_load_b64  s[28:29], s[0:1], 0x48      ; alt_nb1, scale
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s21                    ; row >= N?
  s_cbranch_scc1 .Lhcdi_exit

  ; w_va += row * w_nb1 -> s[8:9]
  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; Advance sc_dst, silu_dst, alt_dst by row * 4
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_or_b32     s34, s16, s17
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc1 .Lhcdi_noalt_off
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
.Lhcdi_noalt_off:

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0

  v_lshlrev_b32_e32 v9,  2, v0            ; elem = tid * 4 (0..252)
  v_lshlrev_b32_e32 v10, 4, v0            ; byte_off = tid * 16 (0..1008)
  s_mov_b32         s32, 0

  ; Fast M == 1 loop
  s_cmp_eq_u32 s23, 1
  s_cbranch_scc0 .Lhcdi_prep_m
.Lhcdi_loop1:
  s_cmp_lt_u32 s32, s20
  s_cbranch_scc0 .Lhcdi_red
  v_cmp_gt_u32_e32 vcc_lo, s20, v9
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdi_next1
  global_load_b128 v[32:35], v10, s[8:9]
  global_load_b128 v[12:15], v10, s[10:11]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v1, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v1, v35, v15
.Lhcdi_next1:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v9,  256,  v9
  v_add_nc_u32_e32 v10, 1024, v10
  s_add_u32        s32, s32,  256
  s_branch .Lhcdi_loop1

  ; M = 2..8: build clamped token pointers s[36:37]=x1 .. s[48:49]=x7
.Lhcdi_prep_m:
  s_sub_u32 s35, s23, 1                   ; M - 1
)ASM";
    const int xp[7] = { 36, 38, 40, 42, 44, 46, 48 };
    for (int t = 1; t <= 7; ++t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  s_min_u32    s34, %d, s35\n"
            "  s_mul_i32    s50, s34, s25\n"
            "  s_mul_hi_u32 s51, s34, s25\n"
            "  s_add_u32    s%d, s10, s50\n"
            "  s_addc_u32   s%d, s11, s51\n",
            t, xp[t - 1], xp[t - 1] + 1);
        s += buf;
    }
    s += R"ASM(.Lhcdi_loopm:
  s_cmp_lt_u32 s32, s20
  s_cbranch_scc0 .Lhcdi_red
  v_cmp_gt_u32_e32 vcc_lo, s20, v9
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdi_nextm
  global_load_b128 v[32:35], v10, s[8:9]
  global_load_b128 v[12:15], v10, s[10:11]
  global_load_b128 v[16:19], v10, s[36:37]
  s_cmp_lt_u32 s23, 3
  s_cbranch_scc1 .Lhcdi_m2
  global_load_b128 v[20:23], v10, s[38:39]
  s_cmp_lt_u32 s23, 4
  s_cbranch_scc1 .Lhcdi_m3
  global_load_b128 v[24:27], v10, s[40:41]
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v1, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v1, v35, v15
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v32, v24
  v_fmac_f32_e32 v4, v33, v25
  v_fmac_f32_e32 v4, v34, v26
  v_fmac_f32_e32 v4, v35, v27
  s_cmp_lt_u32 s23, 5
  s_cbranch_scc1 .Lhcdi_nextm
  global_load_b128 v[12:15], v10, s[42:43]
  s_cmp_lt_u32 s23, 6
  s_cbranch_scc1 .Lhcdi_m5
  global_load_b128 v[16:19], v10, s[44:45]
  s_cmp_lt_u32 s23, 7
  s_cbranch_scc1 .Lhcdi_m6
  global_load_b128 v[20:23], v10, s[46:47]
  s_cmp_lt_u32 s23, 8
  s_cbranch_scc1 .Lhcdi_m7
  global_load_b128 v[24:27], v10, s[48:49]
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v7, v32, v20
  v_fmac_f32_e32 v7, v33, v21
  v_fmac_f32_e32 v7, v34, v22
  v_fmac_f32_e32 v7, v35, v23
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8, v32, v24
  v_fmac_f32_e32 v8, v33, v25
  v_fmac_f32_e32 v8, v34, v26
  v_fmac_f32_e32 v8, v35, v27
  s_branch .Lhcdi_nextm
.Lhcdi_m7:
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v7, v32, v20
  v_fmac_f32_e32 v7, v33, v21
  v_fmac_f32_e32 v7, v34, v22
  v_fmac_f32_e32 v7, v35, v23
  s_branch .Lhcdi_nextm
.Lhcdi_m6:
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v6, v32, v16
  v_fmac_f32_e32 v6, v33, v17
  v_fmac_f32_e32 v6, v34, v18
  v_fmac_f32_e32 v6, v35, v19
  s_branch .Lhcdi_nextm
.Lhcdi_m5:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v5, v32, v12
  v_fmac_f32_e32 v5, v33, v13
  v_fmac_f32_e32 v5, v34, v14
  v_fmac_f32_e32 v5, v35, v15
  s_branch .Lhcdi_nextm
.Lhcdi_m3:
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v1, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v1, v35, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v3, v32, v20
  v_fmac_f32_e32 v3, v33, v21
  v_fmac_f32_e32 v3, v34, v22
  v_fmac_f32_e32 v3, v35, v23
  s_branch .Lhcdi_nextm
.Lhcdi_m2:
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v1, v32, v12
  v_fmac_f32_e32 v1, v33, v13
  v_fmac_f32_e32 v1, v34, v14
  v_fmac_f32_e32 v1, v35, v15
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v2, v32, v16
  v_fmac_f32_e32 v2, v33, v17
  v_fmac_f32_e32 v2, v34, v18
  v_fmac_f32_e32 v2, v35, v19
.Lhcdi_nextm:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v9,  256,  v9
  v_add_nc_u32_e32 v10, 1024, v10
  s_add_u32        s32, s32,  256
  s_branch .Lhcdi_loopm

.Lhcdi_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v12\n";
        s += "  v_add_f32_e32 v2, v2, v13\n";
        s += "  v_add_f32_e32 v3, v3, v14\n";
        s += "  v_add_f32_e32 v4, v4, v15\n";
    }
    s += "  s_cmp_lt_u32 s23, 5\n  s_cbranch_scc1 .Lhcdi_lds\n";
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v12, v5 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v13, v6 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v14, v7 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v15, v8 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v5, v5, v12\n";
        s += "  v_add_f32_e32 v6, v6, v13\n";
        s += "  v_add_f32_e32 v7, v7, v14\n";
        s += "  v_add_f32_e32 v8, v8, v15\n";
    }
    s += R"ASM(.Lhcdi_lds:
  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdi_wskip
  v_mov_b32_e32 v12, 0
  ds_store_b128 v12, v[1:4]
  ds_store_b128 v12, v[5:8] offset:16
.Lhcdi_wskip:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdi_exit
  v_mov_b32_e32 v12, 0
  ds_load_b128  v[16:19], v12
  ds_load_b128  v[20:23], v12 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v5, v5, v20
  v_add_f32_e32 v6, v6, v21
  v_add_f32_e32 v7, v7, v22
  v_add_f32_e32 v8, v8, v23
  ; Scale all 8
  v_mul_f32_e32 v1, s29, v1
  v_mul_f32_e32 v2, s29, v2
  v_mul_f32_e32 v3, s29, v3
  v_mul_f32_e32 v4, s29, v4
  v_mul_f32_e32 v5, s29, v5
  v_mul_f32_e32 v6, s29, v6
  v_mul_f32_e32 v7, s29, v7
  v_mul_f32_e32 v8, s29, v8
  ; Check if row < n_lo (s22): write sc_dst AND (if < n_lo) silu -> silu_dst (+ alt_dst)
  s_or_b32 s34, s16, s17
)ASM";
    for (int t = 1; t <= 8; ++t) {
        char buf[640];
        std::snprintf(buf, sizeof(buf),
            "%s"
            "  global_store_b32 v12, v%d, s[12:13]\n"
            "  s_cmp_lt_u32 s2, s22\n"
            "  s_cbranch_scc0 .Lhcdi_st%d\n"
            "  v_mul_f32_e32 v16, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v16, v16\n"
            "  v_add_f32_e32 v16, 1.0, v16\n"
            "  v_rcp_f32_e32 v16, v16\n"
            "  v_mul_f32_e32 v16, v%d, v16\n"
            "  global_store_b32 v12, v16, s[14:15]\n"
            "  s_cmp_eq_u32 s34, 0\n"
            "  s_cbranch_scc1 .Lhcdi_st%d\n"
            "  global_store_b32 v12, v16, s[16:17]\n"
            ".Lhcdi_st%d:\n"
            "  s_add_u32  s12, s12, s26\n"
            "  s_addc_u32 s13, s13, 0\n"
            "  s_add_u32  s14, s14, s27\n"
            "  s_addc_u32 s15, s15, 0\n"
            "  s_add_u32  s16, s16, s28\n"
            "  s_addc_u32 s17, s17, 0\n",
            (t == 1) ? "" : ("  s_cmp_lt_u32 s23, " + std::to_string(t) + "\n  s_cbranch_scc1 .Lhcdi_exit\n").c_str(),
            t, t, t, t, t, t);
        s += buf;
    }
    s += ".Lhcdi_exit:\n  s_endpgm\n.end_kernel\n";
}

// 16c. hc_up_pre_q8_0_m8: Zero-LDS wave32 Q8_0 hc_up + sigmoid + 4-stream mean across up to 8 tokens!
//      Eliminates 2x weight read of w_up on M=5..8 (pp5..pp8, MTP dmax>=4)!
static inline void append_hc_up_pre_q8_0_m8(std::string & s) {
    s += R"ASM(
.kernel hc_up_pre_q8_0_m8
  .workgroup_id x y
  .vgprs 56
  .sgprs 72
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 32
  .arg by_value 0 72

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, n_embd, w_nb1, lo_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_load_b32  s48,      s[0:1], 0x40      ; nt
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s49, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s49, s48
  s_cbranch_scc1 .Lhcup8_exit

  ; 8 token lo pointers: s[34:35]=lo0 .. s[60:61]=lo7 (via s[34:41], s[52:59])
  s_sub_u32    s50, s48, 1                ; nt - 1
)ASM";
    const int lo_s[7] = { 36, 38, 40, 52, 54, 56, 58 };
    for (int t = 1; t <= 7; ++t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  s_add_u32    s24, s49, %d\n"
            "  s_min_u32    s24, s24, s50\n"
            "  s_mul_i32    s25, s24, s19\n"
            "  s_mul_hi_u32 s26, s24, s19\n"
            "  s_add_u32    s%d, s10, s25\n"
            "  s_addc_u32   s%d, s11, s26\n",
            t, lo_s[t - 1], lo_s[t - 1] + 1);
        s += buf;
    }
    s += R"ASM(  s_mul_i32    s25, s49, s19
  s_mul_hi_u32 s26, s49, s19
  s_add_u32    s34, s10, s25
  s_addc_u32   s35, s11, s26
  s_sub_u32    s45, s48, s49              ; m_rem = nt - m0

  ; xn_col = xn_va + m0 * xn_nb2 + c * 4 -> s[28:29]
  s_mul_i32    s24, s49, s21
  s_mul_hi_u32 s25, s49, s21
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s28, s28, s24
  s_addc_u32   s29, s29, s25

  ; dst_ptr = dst_va + m0 * dst_nb1 + c * 4 -> s[30:31]
  s_mul_i32    s24, s49, s22
  s_mul_hi_u32 s25, s49, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s2, 2
  s_lshr_b32   s25, s2, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  ; w_row(c) -> s[8:9], stream stride = n_embd * w_nb1 -> s[42:43]
  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s42, s17, s18
  s_mul_hi_u32 s43, s17, s18

  ; 32 lanes = 8 Q8_0 blocks/iter
  v_lshrrev_b32_e32 v49, 2, v0
  v_and_b32_e32     v50, 3, v0
  v_mul_lo_u32      v51, v49, 34          ; base d_off
  v_lshlrev_b32_e32 v52, 3, v50
  v_add_nc_u32_e32  v52, 2, v52
  v_add_nc_u32_e32  v52, v51, v52         ; base qs_off
  v_lshlrev_b32_e32 v53, 5, v0            ; base x_off

  ; Per-token stream sums in v[40:47]
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0

  s_mov_b32 s44, 0
.Lhcup8_st:
  s_cmp_lt_u32 s44, 4
  s_cbranch_scc0 .Lhcup8_store
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v10, v51
  v_mov_b32_e32 v11, v52
  v_mov_b32_e32 v39, v53
  s_mov_b32     s26, 0

.Lhcup8_kloop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lhcup8_red
  global_load_u16 v28, v10, s[8:9]
  global_load_b32 v29, v11, s[8:9]
  global_load_b32 v30, v11, s[8:9] offset:4
  global_load_b128 v[12:15], v39, s[34:35]
  global_load_b128 v[16:19], v39, s[34:35] offset:16
  s_waitcnt vmcnt(2)
  v_cvt_f32_f16_e32 v28, v28
  v_bfe_i32 v20, v29, 0,  8
  v_bfe_i32 v21, v29, 8,  8
  v_bfe_i32 v22, v29, 16, 8
  v_bfe_i32 v23, v29, 24, 8
  v_bfe_i32 v24, v30, 0,  8
  v_bfe_i32 v25, v30, 8,  8
  v_bfe_i32 v26, v30, 16, 8
  v_bfe_i32 v27, v30, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_cvt_f32_i32_e32 v24, v24
  v_cvt_f32_i32_e32 v25, v25
  v_cvt_f32_i32_e32 v26, v26
  v_cvt_f32_i32_e32 v27, v27
  v_mul_f32_e32 v20, v28, v20
  v_mul_f32_e32 v21, v28, v21
  v_mul_f32_e32 v22, v28, v22
  v_mul_f32_e32 v23, v28, v23
  v_mul_f32_e32 v24, v28, v24
  v_mul_f32_e32 v25, v28, v25
  v_mul_f32_e32 v26, v28, v26
  v_mul_f32_e32 v27, v28, v27
)ASM";
    const int all_lo[8] = { 34, 36, 38, 40, 52, 54, 56, 58 };
    for (int t = 0; t < 8; ++t) {
        const bool use_a = (t % 2 == 0);
        const int cur_lo = use_a ? 12 : 31;
        const int nxt_lo = use_a ? 31 : 12;
        if (t == 0) {
            s += "  global_load_b128 v[31:34], v39, s[36:37]\n"
                 "  global_load_b128 v[35:38], v39, s[36:37] offset:16\n"
                 "  s_waitcnt vmcnt(2)\n";
        } else if (t < 7) {
            char pbuf[256];
            std::snprintf(pbuf, sizeof(pbuf),
                "  s_cmp_le_u32 s45, %d\n"
                "  s_cbranch_scc1 .Lhcup8_last%d\n"
                "  global_load_b128 v[%d:%d], v39, s[%d:%d]\n"
                "  global_load_b128 v[%d:%d], v39, s[%d:%d] offset:16\n"
                "  s_waitcnt vmcnt(2)\n",
                t + 1, t,
                nxt_lo, nxt_lo + 3, all_lo[t + 1], all_lo[t + 1] + 1,
                nxt_lo + 4, nxt_lo + 7, all_lo[t + 1], all_lo[t + 1] + 1);
            s += pbuf;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
        }
        for (int k = 0; k < 8; ++k) {
            char mbuf[64];
            std::snprintf(mbuf, sizeof(mbuf), "  v_fmac_f32_e32 v%d, v%d, v%d\n", t + 1, 20 + k, cur_lo + k);
            s += mbuf;
        }
        if (t > 0 && t < 7) {
            s += "  s_branch .Lhcup8_cont" + std::to_string(t) + "\n";
            s += ".Lhcup8_last" + std::to_string(t) + ":\n  s_waitcnt vmcnt(0)\n";
            for (int k = 0; k < 8; ++k) {
                char mbuf[64];
                std::snprintf(mbuf, sizeof(mbuf), "  v_fmac_f32_e32 v%d, v%d, v%d\n", t + 1, 20 + k, cur_lo + k);
                s += mbuf;
            }
            s += "  s_branch .Lhcup8_kadv\n.Lhcup8_cont" + std::to_string(t) + ":\n";
        }
    }
    s += R"ASM(.Lhcup8_kadv:
  v_add_nc_u32_e32 v10, 272,  v10
  v_add_nc_u32_e32 v11, 272,  v11
  v_add_nc_u32_e32 v39, 1024, v39
  s_add_u32        s26, s26,  8
  s_branch .Lhcup8_kloop

.Lhcup8_red:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
    s += "  s_cmp_lt_u32 s45, 5\n  s_cbranch_scc1 .Lhcup8_acc\n";
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v5 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v6 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v34, v7 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v35, v8 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v5, v5, v32\n";
        s += "  v_add_f32_e32 v6, v6, v33\n";
        s += "  v_add_f32_e32 v7, v7, v34\n";
        s += "  v_add_f32_e32 v8, v8, v35\n";
    }
    s += R"ASM(.Lhcup8_acc:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lhcup8_stnext
  v_mov_b32_e32 v32, 0
)ASM";
    for (int t = 0; t < 8; ++t) {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
            "%s"
            "  global_load_b32 v12, v32, s[28:29]\n"
            "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v%d, v%d\n"
            "  v_add_f32_e32 v%d, 1.0, v%d\n"
            "  v_rcp_f32_e32 v%d, v%d\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32 v%d, v%d, v12\n"
            "  v_add_nc_u32_e32 v32, s21, v32\n",
            (t == 0) ? "" : ("  s_cmp_lt_u32 s45, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lhcup8_stnext\n").c_str(),
            1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 40 + t, 1 + t);
        s += buf;
    }
    s += R"ASM(.Lhcup8_stnext:
  s_mov_b32 exec_lo, s27
  s_add_u32  s8,  s8,  s42
  s_addc_u32 s9,  s9,  s43
  s_add_u32  s28, s28, s20
  s_addc_u32 s29, s29, 0
  s_add_u32  s44, s44, 1
  s_branch .Lhcup8_st

.Lhcup8_store:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lhcup8_exit
  v_mov_b32_e32 v32, 0
)ASM";
    for (int t = 0; t < 8; ++t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "%s"
            "  v_mul_f32_e32 v%d, s23, v%d\n"
            "  global_store_b32 v32, v%d, s[30:31]\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            (t == 0) ? "" : ("  s_cmp_lt_u32 s45, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lhcup8_exit\n").c_str(),
            40 + t, 40 + t, 40 + t);
        s += buf;
    }
    s += ".Lhcup8_exit:\n  s_endpgm\n.end_kernel\n";
}

static inline void append_dp4a_kernels(std::string & s, bool is_gfx12 = false) {
    append_quantize_q8_16_f32(s);
    append_rms_norm_fused_w32_f32(s);
    append_rms_norm_fused_q8_16_f32(s);
    append_rms_norm_gated_sig_w32_f32(s);
    append_gate_mul_add_f32(s);
    append_hc_up_pre_q8_0(s);
    append_hc_up_pre_q8_0_m4(s);
    append_hc_up_pre_q8_0_m8(s);
    append_hc_up_pre_q8_0_dp4a_impl(s, false);
    append_hc_up_pre_q8_0_dp4a_impl(s, true);
    append_hc_down_silu_q8_0(s);
    append_hc_down_silu_q8_0_m4(s);
    append_hc_down_silu_q8_0_dp4a(s);
    append_hc_down_silu_q8_0_m4_dp4a(s);
    append_hc_down_inject_silu_f32(s);
    append_mul_mat_id_se_w32_q8_0(s);
    append_mul_mat_w32_r1_f32(s);
    append_mul_mat_w32_f32_m4(s);
    append_mul_mat_w32_16b_m4(s, "mul_mat_w32_bf16_m4", true);
    append_mul_mat_w32_16b_m4(s, "mul_mat_w32_f16_m4",  false);
    append_mul_mat_w32_16b_m8(s, "mul_mat_w32_bf16_m8", true);
    append_mul_mat_w32_16b_m8(s, "mul_mat_w32_f16_m8",  false);
    append_mul_mat_w32_q8_0_m4_f32(s);
    append_mul_mat_w32_r4_q8_0_m4_f32(s);
    append_mul_mat_glu_q8_0_m4(s);
    append_hc_down_inject_silu_q8_0_m4(s);
    append_mul_mat_w32_q8_0_m8_f32(s);
    append_mul_mat_wg256_r1_bf16(s);
    append_ssm_scan_f32(s);

    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_w32_q4_1_dp4a",    0, false, true);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_w32_r4_q4_1_dp4a", 0, false, false);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_id_w32_q4_1_dp4a", 0, true,  false);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_w32_q5_0_dp4a",    1, false, true);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_w32_r4_q5_0_dp4a", 1, false, false);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_id_w32_q5_0_dp4a", 1, true,  false);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_id_sk4_q5_0_dp4a", 1, true,  true);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_w32_q5_1_dp4a",    2, false, true);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_w32_r4_q5_1_dp4a", 2, false, false);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_id_w32_q5_1_dp4a", 2, true,  false);
    append_mul_mat_w32_q45_01_dp4a(s, "mul_mat_id_sk4_q5_1_dp4a", 2, true,  true);
    append_get_rows_q45_01(s, "get_rows_q4_1", 0);
    append_get_rows_q45_01(s, "get_rows_q5_0", 1);
    append_get_rows_q45_01(s, "get_rows_q5_1", 2);

    append_mul_mat_w32_q45_K_m4_dp4a(s, "mul_mat_w32_q4_K_m4_dp4a", false);
    append_mul_mat_w32_q45_K_m4_dp4a(s, "mul_mat_w32_q5_K_m4_dp4a", true);
    append_mul_mat_w32_q6_K_m4_dp4a(s);
    append_mul_mat_w32_q45_K_m8_dp4a(s, "mul_mat_w32_q4_K_m8_dp4a", false);
    append_mul_mat_w32_q45_K_m8_dp4a(s, "mul_mat_w32_q5_K_m8_dp4a", true);
    append_mul_mat_w32_q6_K_m8_dp4a(s);
    append_mul_mat_w32_r2_q8_0_m8_dp4a(s);
    append_mul_mat_w32_r2_q4_K_m8_dp4a(s);
    append_dflash2_conv_f32(s);
    append_mul_mat_w32_q8_0_m4_dp4a(s);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_q8_0_dp4a", 0);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_q4_K_dp4a", 1);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_q5_K_dp4a", 2);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_q6_K_dp4a", 3);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_iq2_xs_dp4a", 4);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_iq3_xxs_dp4a", 5);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_iq2_s_dp4a", 6);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_iq4_nl_dp4a", 7);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_iq3_s_dp4a", 8);
    append_mul_mat_id_t8_dp4a(s, "mul_mat_id_t8_iq4_xs_dp4a", 9);
    append_mul_mat_id_t8_glu_dp4a(s, "mul_mat_id_t8_glu_q8_0_dp4a", 0);
    append_mul_mat_id_t8_glu_dp4a(s, "mul_mat_id_t8_glu_q4_K_dp4a", 1);
    append_mul_mat_id_t8_glu_dp4a(s, "mul_mat_id_t8_glu_q5_K_dp4a", 2);
    append_mul_mat_id_t8_glu_dp4a(s, "mul_mat_id_t8_glu_q6_K_dp4a", 3);
    append_mul_mat_id_wsum_q45_K_dp4a(s, "mul_mat_id_wsum_q4_K_dp4a", false);
    append_mul_mat_id_wsum_q45_K_dp4a(s, "mul_mat_id_wsum_q5_K_dp4a", true);
    append_mul_mat_id_wsum_q6_K_dp4a(s);

    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_w32_q4_K_dp4a",         false, false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_w32_q4_K_hc_combine_dp4a", false, false, true, false, false, false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_w32_r4_q4_K_dp4a",      false, false, false);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_w32_q4_K_dp4a",      false, true,  false);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_sk4_q4_K_dp4a",      false, true,  true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_w32_q4_K_bias_dp4a", false, true,  false, false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_glu_q4_K_dp4a",         false, false, true,  true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_glu_q4_K_q8_dp4a",      false, false, false, true,  false, false, false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_glu_q4_K_dp4a",      false, true,  false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_sk4_glu_q4_K_dp4a",  false, true,  true,  true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_glu_q4_K_q8_dp4a",   false, true,  false, true,  false, false, false, true);

    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_w32_q5_K_dp4a",         true,  false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_w32_r4_q5_K_dp4a",      true,  false, false);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_w32_q5_K_dp4a",      true,  true,  false);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_sk4_q5_K_dp4a",      true,  true,  true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_w32_q5_K_bias_dp4a", true,  true,  false, false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_glu_q5_K_dp4a",         true,  false, true,  true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_geglu_q5_K_dp4a",       true,  false, true,  true, false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_glu_q5_K_dp4a",      true,  true,  false, true);
    append_mul_mat_w32_q45_K_dp4a(s, "mul_mat_id_sk4_glu_q5_K_dp4a",  true,  true,  true,  true);

    append_mul_mat_w32_q6_K_dp4a(s, "mul_mat_w32_q6_K_dp4a",        false, true);
    append_mul_mat_w32_q6_K_dp4a(s, "mul_mat_w32_r4_q6_K_dp4a",     false, false);
    append_mul_mat_w32_q6_K_dp4a(s, "mul_mat_id_w32_q6_K_dp4a",     true,  false);
    append_mul_mat_w32_q6_K_dp4a(s, "mul_mat_id_sk4_q6_K_dp4a",     true,  true);
    append_mul_mat_w32_q6_K_dp4a(s, "mul_mat_glu_q6_K_dp4a",        false, true,  true);
    append_mul_mat_w32_q6_K_dp4a(s, "mul_mat_id_glu_q6_K_dp4a",     true,  false, true);
    append_mul_mat_w32_q6_K_dp4a(s, "mul_mat_id_sk4_glu_q6_K_dp4a", true,  true,  true);

    append_mul_mat_w32_iq4_nl_dp4a(s, "mul_mat_w32_iq4_nl_dp4a",    false, true);
    append_mul_mat_w32_iq4_nl_dp4a(s, "mul_mat_w32_r4_iq4_nl_dp4a", false, false);
    append_mul_mat_w32_iq4_nl_dp4a(s, "mul_mat_id_w32_iq4_nl_dp4a", true,  false);
    append_mul_mat_w32_iq4_nl_dp4a(s, "mul_mat_id_sk4_iq4_nl_dp4a", true,  true);
    append_mul_mat_w32_iq4_xs_dp4a(s, "mul_mat_w32_iq4_xs_dp4a",    false, true,  false);
    append_mul_mat_w32_iq4_xs_dp4a(s, "mul_mat_w32_r4_iq4_xs_dp4a", false, false, false);
    append_mul_mat_w32_iq4_xs_dp4a(s, "mul_mat_id_w32_iq4_xs_dp4a", true,  false, false);
    append_mul_mat_w32_iq4_xs_dp4a(s, "mul_mat_glu_iq4_xs_dp4a",    false, true,  true);

    append_mul_mat_w32_iq2_xs_dp4a(s, "mul_mat_w32_iq2_xs_dp4a",    false, true);
    append_mul_mat_w32_iq2_xs_dp4a(s, "mul_mat_w32_r4_iq2_xs_dp4a", false, false);
    append_mul_mat_w32_iq2_xs_dp4a(s, "mul_mat_id_w32_iq2_xs_dp4a", true,  false);
    append_mul_mat_w32_iq2_xs_dp4a(s, "mul_mat_id_sk4_iq2_xs_dp4a", true,  true);
    append_mul_mat_w32_iq3_xxs_dp4a(s, "mul_mat_w32_iq3_xxs_dp4a",    false, true);
    append_mul_mat_w32_iq3_xxs_dp4a(s, "mul_mat_w32_r4_iq3_xxs_dp4a", false, false);
    append_mul_mat_w32_iq3_xxs_dp4a(s, "mul_mat_id_w32_iq3_xxs_dp4a", true,  false);
    append_mul_mat_w32_iq3_xxs_dp4a(s, "mul_mat_id_sk4_iq3_xxs_dp4a", true,  true);
    append_mul_mat_w32_q2_0_dp4a   (s, "mul_mat_w32_q2_0_dp4a",       false, true);
    append_mul_mat_w32_q2_0_dp4a   (s, "mul_mat_w32_r4_q2_0_dp4a",    false, false);
    append_mul_mat_w32_q2_0_dp4a   (s, "mul_mat_id_w32_q2_0_dp4a",    true,  false);
    append_mul_mat_w32_q2_0_dp4a   (s, "mul_mat_id_sk4_q2_0_dp4a",    true,  true);
    append_mul_mat_w32_iq2_xxs_dp4a(s, "mul_mat_w32_iq2_xxs_dp4a",    false, true);
    append_mul_mat_w32_iq2_xxs_dp4a(s, "mul_mat_w32_r4_iq2_xxs_dp4a", false, false);
    append_mul_mat_w32_iq2_xxs_dp4a(s, "mul_mat_id_w32_iq2_xxs_dp4a", true,  false);
    append_mul_mat_w32_iq2_xxs_dp4a(s, "mul_mat_id_sk4_iq2_xxs_dp4a", true,  true);
    append_mul_mat_w32_iq2_s_dp4a  (s, "mul_mat_w32_iq2_s_dp4a",      false, true);
    append_mul_mat_w32_iq2_s_dp4a  (s, "mul_mat_w32_r4_iq2_s_dp4a",   false, false);
    append_mul_mat_w32_iq2_s_dp4a  (s, "mul_mat_id_w32_iq2_s_dp4a",   true,  false);
    append_mul_mat_w32_iq2_s_dp4a  (s, "mul_mat_id_sk4_iq2_s_dp4a",   true,  true);
    append_mul_mat_w32_iq3_s_dp4a  (s, "mul_mat_w32_iq3_s_dp4a",      false, true);
    append_mul_mat_w32_iq3_s_dp4a  (s, "mul_mat_w32_r4_iq3_s_dp4a",   false, false);
    append_mul_mat_w32_iq3_s_dp4a  (s, "mul_mat_id_w32_iq3_s_dp4a",   true,  false);
    append_mul_mat_w32_iq3_s_dp4a  (s, "mul_mat_id_sk4_iq3_s_dp4a",   true,  true);
    append_mul_mat_w32_iq1_s_dp4a  (s, "mul_mat_w32_iq1_s_dp4a",      false, true);
    append_mul_mat_w32_iq1_s_dp4a  (s, "mul_mat_w32_r4_iq1_s_dp4a",   false, false);
    append_mul_mat_w32_iq1_s_dp4a  (s, "mul_mat_id_w32_iq1_s_dp4a",   true,  false);
    append_mul_mat_w32_iq1_s_dp4a  (s, "mul_mat_id_sk4_iq1_s_dp4a",   true,  true);
    append_mul_mat_w32_iq1_m_dp4a  (s, "mul_mat_w32_iq1_m_dp4a",      false, true);
    append_mul_mat_w32_iq1_m_dp4a  (s, "mul_mat_w32_r4_iq1_m_dp4a",   false, false);
    append_mul_mat_w32_iq1_m_dp4a  (s, "mul_mat_id_w32_iq1_m_dp4a",   true,  false);
    append_mul_mat_w32_iq1_m_dp4a  (s, "mul_mat_id_sk4_iq1_m_dp4a",   true,  true);
    append_mul_mat_id_scale_f32(s);

    append_mul_mat_w32_q8_0_f32(s, "mul_mat_w32_q8_0_f32",    true);
    append_mul_mat_w32_q8_0_f32(s, "mul_mat_w32_r4_q8_0_f32", false);
    append_mul_mat_w32_q8_0_dp4a(s, "mul_mat_w32_q8_0_dp4a",    false, true,  is_gfx12);
    append_mul_mat_w32_q8_0_dp4a(s, "mul_mat_w32_r4_q8_0_dp4a", false, false, is_gfx12);
    append_mul_mat_w32_q8_0_dp4a(s, "mul_mat_id_w32_q8_0_dp4a", true,  false, is_gfx12);

    // =========================================================================
    // Wave 1C-5A: mul_mat_glu_q8_0_q8_dp4a (WG=256, 16 rows/WG, DP4A + inline Q8_16!)
    // =========================================================================
    {
        const std::string pfx = ".Lmmgluq8q_";
        s += R"ASM(
.kernel mul_mat_glu_q8_0_q8_dp4a
  .workgroup_id x y
  .vgprs 56
  .sgprs 52
  .lds 64
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_16), dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(16), N(17), nb_g1(18), nb_u1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb11(20), nb1(21), q_out_lo(22), q_out_hi(23)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..7)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s40, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 4                 ; wg_x * 16
  s_lshl_b32   s29, s40, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmgluq8q_exit

  ; Advance src1_va, dst_va, q_out_va by wg_y (s3)
  s_mul_i32    s30, s3, s20
  s_mul_hi_u32 s31, s3, s20
  s_add_u32    s34, s12, s30
  s_addc_u32   s35, s13, s31              ; x_va
  s_mul_i32    s30, s3, s21
  s_mul_hi_u32 s31, s3, s21
  s_add_u32    s36, s14, s30
  s_addc_u32   s37, s15, s31              ; dst_va
  s_mov_b64    s[42:43], s[22:23]         ; q_out_va
  s_or_b32     s30, s42, s43
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lmmgluq8q_qadv_dn
  s_lshr_b32   s30, s17, 4
  s_mul_i32    s30, s30, 24
  s_mul_i32    s31, s3, s30
  s_mul_hi_u32 s32, s3, s30
  s_add_u32    s42, s42, s31
  s_addc_u32   s43, s43, s32
.Lmmgluq8q_qadv_dn:

  ; 4 row pointers: s[8:9]=gate_r0, s[10:11]=up_r0, s[12:13]=gate_r1, s[14:15]=up_r1
  s_add_u32    s29, s28, 1
  s_sub_u32    s30, s17, 1
  s_min_u32    s29, s29, s30              ; r1 clamped
  s_mul_i32    s30, s29, s18
  s_mul_hi_u32 s31, s29, s18
  s_add_u32    s12, s8,  s30
  s_addc_u32   s13, s9,  s31              ; gate_r1
  s_mul_i32    s30, s29, s19
  s_mul_hi_u32 s31, s29, s19
  s_add_u32    s14, s10, s30
  s_addc_u32   s15, s11, s31              ; up_r1
  s_mul_i32    s30, s28, s18
  s_mul_hi_u32 s31, s28, s18
  s_add_u32    s8,  s8,  s30
  s_addc_u32   s9,  s9,  s31              ; gate_r0
  s_mul_i32    s30, s28, s19
  s_mul_hi_u32 s31, s28, s19
  s_add_u32    s10, s10, s30
  s_addc_u32   s11, s11, s31              ; up_r0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v39, 2, v0            ; blk (0..7)
  v_and_b32_e32     v7,  3, v0            ; sub (0..3)
  v_mul_lo_u32      v6,  v39, 34          ; d_off
  v_lshlrev_b32_e32 v7,  3, v7
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; qs_off

  v_lshrrev_b32_e32 v9,  1, v0            ; ib16 (0..15)
  v_mul_lo_u32      v9,  v9, 24
  v_and_b32_e32     v10, 1, v0
  v_lshlrev_b32_e32 v10, 3, v10
  v_add_nc_u32_e32  v5,  v9, v10          ; x_qs_off
  v_add_nc_u32_e32  v8,  16, v9           ; x_d_off

  s_and_b32         s25, s16, 0xfffffff8
  s_mov_b32         s26, 0
  s_cmp_eq_u32      s25, 0
  s_cbranch_scc1 .Lmmgluq8q_tail8
)ASM";
        auto emit_ld = [&](int bank, bool adv) {
            const int xq = bank == 0 ? 12 : 36;
            const int xd = bank == 0 ? 14 : 38;
            const int db = bank == 0 ? 16 : 40;
            const int qb = bank == 0 ? 20 : 44;
            char b[768];
            std::snprintf(b, sizeof(b),
                "  global_load_b64  v[%d:%d], v5, s[34:35]\n"
                "  global_load_b32  v%d,      v8, s[34:35]\n"
                "  global_load_u16  v%d,      v6, s[8:9]   slc\n"
                "  global_load_b64  v[%d:%d], v7, s[8:9]   slc\n"
                "  global_load_u16  v%d,      v6, s[10:11] slc\n"
                "  global_load_b64  v[%d:%d], v7, s[10:11] slc\n"
                "  global_load_u16  v%d,      v6, s[12:13] slc\n"
                "  global_load_b64  v[%d:%d], v7, s[12:13] slc\n"
                "  global_load_u16  v%d,      v6, s[14:15] slc\n"
                "  global_load_b64  v[%d:%d], v7, s[14:15] slc\n",
                xq, xq+1, xd,
                db,   qb,   qb+1,
                db+1, qb+2, qb+3,
                db+2, qb+4, qb+5,
                db+3, qb+6, qb+7);
            s += b;
            if (adv) {
                s += "  s_add_u32  s34, s34, 384\n  s_addc_u32 s35, s35, 0\n"
                     "  s_add_u32  s8,  s8,  272\n  s_addc_u32 s9,  s9,  0\n"
                     "  s_add_u32  s10, s10, 272\n  s_addc_u32 s11, s11, 0\n"
                     "  s_add_u32  s12, s12, 272\n  s_addc_u32 s13, s13, 0\n"
                     "  s_add_u32  s14, s14, 272\n  s_addc_u32 s15, s15, 0\n"
                     "  s_add_u32  s26, s26, 8\n";
            }
        };
        auto emit_cp = [&](int bank, int base_w) {
            const int xq = bank == 0 ? 12 : 36;
            const int xd = bank == 0 ? 14 : 38;
            const int db = bank == 0 ? 16 : 40;
            const int qb = bank == 0 ? 20 : 44;
            for (int r = 0; r < 4; ++r) {
                char b[512];
                std::snprintf(b, sizeof(b),
                    "  s_waitcnt vmcnt(%d)\n"
                    "  v_cvt_f32_f16_e32 v9,  v%d\n"
                    "  v_dot4_i32_iu8    v10, v%d, v%d, 0   neg_lo:[1,1,0]\n"
                    "  v_dot4_i32_iu8    v10, v%d, v%d, v10 neg_lo:[1,1,0]\n"
                    "  v_cvt_f32_i32_e32 v10, v10\n"
                    "  v_mul_f32_e32     v9,  v9,  v%d\n"
                    "  v_fmac_f32_e32    v%d, v9,  v10\n",
                    base_w - 2 * r, db + r,
                    qb + 2 * r, xq, qb + 2 * r + 1, xq + 1, xd, r + 1);
                s += b;
            }
        };
        emit_ld(0, true);
        s += pfx + "loop16:\n"
             "  s_cmp_lt_u32 s26, s25\n"
             "  s_cbranch_scc0 " + pfx + "last0\n";
        emit_ld(1, true);
        emit_cp(0, 16);
        s += "  s_cmp_lt_u32 s26, s25\n"
             "  s_cbranch_scc0 " + pfx + "last1\n";
        emit_ld(0, true);
        emit_cp(1, 16);
        s += "  s_branch " + pfx + "loop16\n\n" +
             pfx + "last0:\n";
        emit_cp(0, 6);
        s += "  s_branch " + pfx + "tail8\n\n" +
             pfx + "last1:\n";
        emit_cp(1, 6);
        s += pfx + "tail8:\n"
             "  s_cmp_lt_u32 s26, s16\n"
             "  s_cbranch_scc0 " + pfx + "reduce\n"
             "  v_add_nc_u32_e32  v39, s26, v39\n"
             "  v_cmp_gt_u32_e32  vcc_lo, s16, v39\n"
             "  s_and_saveexec_b32 s27, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "tdone\n";
        emit_ld(0, false);
        emit_cp(0, 6);
        s += pfx + "tdone:\n"
             "  s_mov_b32 exec_lo, s27\n\n" +
             pfx + "reduce:\n"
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
             "  ds_swizzle_b32 v12, v1 offset:0x401f\n"
             "  ds_swizzle_b32 v13, v2 offset:0x401f\n"
             "  ds_swizzle_b32 v14, v3 offset:0x401f\n"
             "  ds_swizzle_b32 v15, v4 offset:0x401f\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_add_f32_e32 v1, v1, v12\n"
             "  v_add_f32_e32 v2, v2, v13\n"
             "  v_add_f32_e32 v3, v3, v14\n"
             "  v_add_f32_e32 v4, v4, v15\n"
             "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
             "  s_and_saveexec_b32 s27, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "st_dn\n"
             "  ; silu(v1)*v2 -> v1, silu(v3)*v4 -> v2\n"
             "  v_mul_f32_e32 v12, 0xbfb8aa3b, v1\n"
             "  v_mul_f32_e32 v13, 0xbfb8aa3b, v3\n"
             "  v_exp_f32_e32 v12, v12\n"
             "  v_exp_f32_e32 v13, v13\n"
             "  v_add_f32_e32 v12, 1.0, v12\n"
             "  v_add_f32_e32 v13, 1.0, v13\n"
             "  v_rcp_f32_e32 v12, v12\n"
             "  v_rcp_f32_e32 v13, v13\n"
             "  v_mul_f32_e32 v1,  v1,  v12\n"
             "  v_mul_f32_e32 v3,  v3,  v13\n"
             "  v_mul_f32_e32 v1,  v1,  v2\n"
             "  v_mul_f32_e32 v2,  v3,  v4\n"
             "  s_lshl_b32    s30, s28, 2\n"
             "  v_mov_b32_e32 v14, s30\n"
             "  global_store_b64 v14, v[1:2], s[36:37]\n"
             "  s_lshl_b32    s31, s40, 3\n"
             "  v_mov_b32_e32 v15, s31\n"
             "  ds_store_b64  v15, v[1:2]\n" +
             pfx + "st_dn:\n"
             "  s_mov_b32 exec_lo, s27\n"
             "  s_or_b32 s30, s42, s43\n"
             "  s_cmp_eq_u32 s30, 0\n"
             "  s_cbranch_scc1 " + pfx + "exit\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_barrier\n"
             "  s_cmp_eq_u32 s40, 0\n"
             "  s_cbranch_scc0 " + pfx + "exit\n"
             "  s_mov_b32 exec_lo, 0x0000ffff\n"
             "  v_lshlrev_b32_e32 v3, 2, v0\n"
             "  ds_load_b32 v4, v3\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_and_b32_e32 v5, 0x7fffffff, v4\n"
             "  v_mov_b32_e32 v6, v4\n";
        static const char * kSwQ8[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwQ8[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwQ8[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += "  v_rcp_f32_e32     v7,  v5\n"
             "  v_mul_f32_e32     v7,  0x42fe0000, v7\n"
             "  v_cmp_lt_f32_e32  vcc_lo, 0, v5\n"
             "  v_cndmask_b32_e32 v7,  0, v7, vcc_lo\n"
             "  v_mul_f32_e32     v12, 0x3c010204, v5\n"
             "  v_mul_f32_e32     v13, 0x3e800000, v6\n"
             "  v_mul_f32_e32     v8,  v4, v7\n"
             "  v_rndne_f32_e32   v8,  v8\n"
             "  v_cvt_i32_f32_e32 v8,  v8\n"
             "  v_and_b32_e32     v8,  0xff, v8\n"
             "  ds_swizzle_b32    v9,  v8 offset:0x041f\n"
             "  ds_swizzle_b32    v10, v8 offset:0x081f\n"
             "  ds_swizzle_b32    v11, v8 offset:0x0c1f\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  s_mul_i32         s24, s2, 24\n"
             "  v_mov_b32_e32     v14, s24\n"
             "  v_and_b32_e32     v15, 3, v0\n"
             "  v_cmp_eq_u32_e32  vcc_lo, 0, v15\n"
             "  s_and_saveexec_b32 s25, vcc_lo\n"
             "  v_lshl_or_b32     v8,  v9,  8,  v8\n"
             "  v_lshl_or_b32     v8,  v10, 16, v8\n"
             "  v_lshl_or_b32     v8,  v11, 24, v8\n"
             "  v_add_nc_u32_e32  v15, v14, v0\n"
             "  global_store_b32  v15, v8, s[42:43]\n"
             "  s_mov_b32         exec_lo, s25\n"
             "  v_cmp_eq_u32_e32  vcc_lo, 0, v0\n"
             "  s_and_saveexec_b32 s25, vcc_lo\n"
             "  global_store_b64  v14, v[12:13], s[42:43] offset:16\n"
             "  s_mov_b32         exec_lo, s25\n" +
             pfx + "exit:\n"
             "  s_endpgm\n.end_kernel\n\n";
    }

    append_get_rows_q5_K(s);
    append_get_rows_q4_K(s);
    append_get_rows_q6_K(s);
    append_get_rows_q2_K(s);
    append_get_rows_q3_K(s);
    append_top_k_large_f32(s);

    append_flash_attn_sk8(s, "flash_attn_sk8_d128", 128);
    append_flash_attn_sk8(s, "flash_attn_sk8_d256", 256);
    append_flash_attn_sk8(s, "flash_attn_sk8_d512", 512);
    append_flash_attn_q8(s, "flash_attn_q8_d128", 128);
    append_flash_attn_q8(s, "flash_attn_q8_d256", 256);
    append_rms_norm_scale_w32_f32(s);
    append_rms_norm_rope_w32(s, "rms_norm_rope_d128", 128);
    append_rms_norm_rope_w32(s, "rms_norm_rope_d256", 256);
    append_rms_norm_rope_p64_w32(s, "rms_norm_rope_d128_p64", 128);
    append_rms_norm_rope_p64_w32(s, "rms_norm_rope_d256_p64", 256);

    // =========================================================================
    // 17. Batch T3: Single-node Strix Halo tg128 throughput kernels
    //     (hc_down_inject_silu_q8_0, shexp_gate_mul_add_f32,
    //      rms_norm_fused_2048_f32, hc_combine_vec4_f32)
    // =========================================================================

    // 17a. hc_down_inject_silu_q8_0: Q8_0 w_down_inject [K, N] + scale + silu(lo) + hc_lo_bo mirror
    //      Uses ka_hc_down_inject_silu_f32_t (88 B) with K = K_blk (K / 32).
    //      WG=64 (2 waves Split-K, 16 Q8_0 blocks = 512 elems/iter), grid={ N, 1, 1 }, M=1..8.
    {
        s += R"ASM(
.kernel hc_down_inject_silu_q8_0
  .workgroup_id x
  .vgprs 48
  .sgprs 64
  .lds 32
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, x_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; sc_dst_va, silu_dst_va
  s_load_b64  s[16:17], s[0:1], 0x20      ; alt_dst_va
  s_load_b128 s[20:23], s[0:1], 0x28      ; K_blk, N, n_lo, M
  s_load_b128 s[24:27], s[0:1], 0x38      ; w_nb1, x_nb1, sc_nb1, silu_nb1
  s_load_b64  s[28:29], s[0:1], 0x48      ; alt_nb1, scale
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s21
  s_cbranch_scc1 .Lhcdiq_exit

  ; w_va += row * w_nb1 -> s[8:9]
  s_mul_i32    s32, s2, s24
  s_mul_hi_u32 s33, s2, s24
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; Advance sc_dst, silu_dst, alt_dst by row * 4
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_or_b32     s34, s16, s17
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc1 .Lhcdiq_noalt_off
  s_add_u32    s16, s16, s32
  s_addc_u32   s17, s17, s33
.Lhcdiq_noalt_off:

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0

  v_and_b32_e32     v29, 3,  v0           ; sub = tid & 3 (0..3)
  v_lshrrev_b32_e32 v28, 2,  v0           ; blk = tid >> 2 (0..15)
  v_mul_lo_u32      v9,  v28, 34          ; d_off = blk * 34
  v_lshlrev_b32_e32 v29, 3,  v29          ; sub * 8
  v_add_nc_u32_e32  v10, 2,  v29
  v_add_nc_u32_e32  v10, v9, v10          ; qs_off = blk*34 + 2 + sub*8
  v_lshlrev_b32_e32 v11, 5,  v0           ; x_off = tid * 32 (8 floats)
  s_mov_b32         s32, 0                ; base_blk = 0

  s_cmp_eq_u32 s23, 1
  s_cbranch_scc0 .Lhcdiq_prep_m
.Lhcdiq_loop1:
  s_cmp_lt_u32 s32, s20
  s_cbranch_scc0 .Lhcdiq_red
  v_cmp_gt_u32_e32 vcc_lo, s20, v28
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdiq_next1
  global_load_u16  v32,      v9,  s[8:9]
  global_load_b64  v[34:35], v10, s[8:9]
  global_load_b128 v[12:15], v11, s[10:11]
  global_load_b128 v[16:19], v11, s[10:11] offset:16
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v33, v32
  v_bfe_i32         v29, v34, 0,  8
  v_bfe_i32         v30, v34, 8,  8
  v_bfe_i32         v31, v34, 16, 8
  v_bfe_i32         v32, v34, 24, 8
  v_cvt_f32_i32_e32 v29, v29
  v_cvt_f32_i32_e32 v30, v30
  v_cvt_f32_i32_e32 v31, v31
  v_cvt_f32_i32_e32 v32, v32
  v_mul_f32_e32     v36, v29, v12
  v_mul_f32_e32     v37, v30, v13
  v_fmac_f32_e32    v36, v31, v14
  v_fmac_f32_e32    v37, v32, v15
  v_bfe_i32         v29, v35, 0,  8
  v_bfe_i32         v30, v35, 8,  8
  v_bfe_i32         v31, v35, 16, 8
  v_bfe_i32         v32, v35, 24, 8
  v_cvt_f32_i32_e32 v29, v29
  v_cvt_f32_i32_e32 v30, v30
  v_cvt_f32_i32_e32 v31, v31
  v_cvt_f32_i32_e32 v32, v32
  v_fmac_f32_e32    v36, v29, v16
  v_fmac_f32_e32    v37, v30, v17
  v_fmac_f32_e32    v36, v31, v18
  v_fmac_f32_e32    v37, v32, v19
  v_add_f32_e32     v36, v36, v37
  v_fmac_f32_e32    v1,  v33, v36
.Lhcdiq_next1:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v9,  544,  v9
  v_add_nc_u32_e32 v10, 544,  v10
  v_add_nc_u32_e32 v11, 2048, v11
  v_add_nc_u32_e32 v28, 16,   v28
  s_add_u32        s32, s32,  16
  s_branch .Lhcdiq_loop1

.Lhcdiq_prep_m:
  s_sub_u32 s35, s23, 1
)ASM";
        const int xp[7] = { 36, 38, 40, 42, 44, 46, 48 };
        for (int t = 1; t <= 7; ++t) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "  s_min_u32    s34, %d, s35\n"
                "  s_mul_i32    s50, s34, s25\n"
                "  s_mul_hi_u32 s51, s34, s25\n"
                "  s_add_u32    s%d, s10, s50\n"
                "  s_addc_u32   s%d, s11, s51\n",
                t, xp[t - 1], xp[t - 1] + 1);
            s += buf;
        }
        s += R"ASM(.Lhcdiq_loopm:
  s_cmp_lt_u32 s32, s20
  s_cbranch_scc0 .Lhcdiq_red
  v_cmp_gt_u32_e32 vcc_lo, s20, v28
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdiq_nextm
  global_load_u16  v32,      v9,  s[8:9]
  global_load_b64  v[34:35], v10, s[8:9]
  global_load_b128 v[12:15], v11, s[10:11]
  global_load_b128 v[16:19], v11, s[10:11] offset:16
  global_load_b128 v[20:23], v11, s[36:37]
  global_load_b128 v[24:27], v11, s[36:37] offset:16
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16_e32 v33, v32
  v_bfe_i32         v36, v34, 0,  8
  v_bfe_i32         v37, v34, 8,  8
  v_bfe_i32         v38, v34, 16, 8
  v_bfe_i32         v39, v34, 24, 8
  v_bfe_i32         v40, v35, 0,  8
  v_bfe_i32         v41, v35, 8,  8
  v_bfe_i32         v42, v35, 16, 8
  v_bfe_i32         v43, v35, 24, 8
  v_cvt_f32_i32_e32 v36, v36
  v_cvt_f32_i32_e32 v37, v37
  v_cvt_f32_i32_e32 v38, v38
  v_cvt_f32_i32_e32 v39, v39
  v_cvt_f32_i32_e32 v40, v40
  v_cvt_f32_i32_e32 v41, v41
  v_cvt_f32_i32_e32 v42, v42
  v_cvt_f32_i32_e32 v43, v43
  v_mul_f32_e32     v36, v33, v36
  v_mul_f32_e32     v37, v33, v37
  v_mul_f32_e32     v38, v33, v38
  v_mul_f32_e32     v39, v33, v39
  v_mul_f32_e32     v40, v33, v40
  v_mul_f32_e32     v41, v33, v41
  v_mul_f32_e32     v42, v33, v42
  v_mul_f32_e32     v43, v33, v43
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v1, v36, v12
  v_fmac_f32_e32 v1, v37, v13
  v_fmac_f32_e32 v1, v38, v14
  v_fmac_f32_e32 v1, v39, v15
  v_fmac_f32_e32 v1, v40, v16
  v_fmac_f32_e32 v1, v41, v17
  v_fmac_f32_e32 v1, v42, v18
  v_fmac_f32_e32 v1, v43, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v2, v36, v20
  v_fmac_f32_e32 v2, v37, v21
  v_fmac_f32_e32 v2, v38, v22
  v_fmac_f32_e32 v2, v39, v23
  v_fmac_f32_e32 v2, v40, v24
  v_fmac_f32_e32 v2, v41, v25
  v_fmac_f32_e32 v2, v42, v26
  v_fmac_f32_e32 v2, v43, v27
)ASM";
        // Remaining tokens t = 3..8 (pairs (3,4), (5,6), (7,8))
        for (int p = 0; p < 3; ++p) {
            int t0 = 3 + p * 2, t1 = t0 + 1;
            int sa0 = xp[t0 - 2], sa1 = xp[t1 - 2];
            char buf[1536];
            std::snprintf(buf, sizeof(buf),
                "  s_cmp_lt_u32 s23, %d\n"
                "  s_cbranch_scc1 .Lhcdiq_nextm\n"
                "  global_load_b128 v[12:15], v11, s[%d:%d]\n"
                "  global_load_b128 v[16:19], v11, s[%d:%d] offset:16\n"
                "  s_cmp_lt_u32 s23, %d\n"
                "  s_cbranch_scc1 .Lhcdiq_p%d_one\n"
                "  global_load_b128 v[20:23], v11, s[%d:%d]\n"
                "  global_load_b128 v[24:27], v11, s[%d:%d] offset:16\n"
                "  s_waitcnt vmcnt(2)\n"
                "  v_fmac_f32_e32 v%d, v36, v12\n"
                "  v_fmac_f32_e32 v%d, v37, v13\n"
                "  v_fmac_f32_e32 v%d, v38, v14\n"
                "  v_fmac_f32_e32 v%d, v39, v15\n"
                "  v_fmac_f32_e32 v%d, v40, v16\n"
                "  v_fmac_f32_e32 v%d, v41, v17\n"
                "  v_fmac_f32_e32 v%d, v42, v18\n"
                "  v_fmac_f32_e32 v%d, v43, v19\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32 v%d, v36, v20\n"
                "  v_fmac_f32_e32 v%d, v37, v21\n"
                "  v_fmac_f32_e32 v%d, v38, v22\n"
                "  v_fmac_f32_e32 v%d, v39, v23\n"
                "  v_fmac_f32_e32 v%d, v40, v24\n"
                "  v_fmac_f32_e32 v%d, v41, v25\n"
                "  v_fmac_f32_e32 v%d, v42, v26\n"
                "  v_fmac_f32_e32 v%d, v43, v27\n"
                "  s_branch .Lhcdiq_p%d_done\n"
                ".Lhcdiq_p%d_one:\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32 v%d, v36, v12\n"
                "  v_fmac_f32_e32 v%d, v37, v13\n"
                "  v_fmac_f32_e32 v%d, v38, v14\n"
                "  v_fmac_f32_e32 v%d, v39, v15\n"
                "  v_fmac_f32_e32 v%d, v40, v16\n"
                "  v_fmac_f32_e32 v%d, v41, v17\n"
                "  v_fmac_f32_e32 v%d, v42, v18\n"
                "  v_fmac_f32_e32 v%d, v43, v19\n"
                ".Lhcdiq_p%d_done:\n",
                t0, sa0, sa0+1, sa0, sa0+1, t1, p, sa1, sa1+1, sa1, sa1+1,
                t0, t0, t0, t0, t0, t0, t0, t0,
                t1, t1, t1, t1, t1, t1, t1, t1,
                p, p,
                t0, t0, t0, t0, t0, t0, t0, t0, p);
            s += buf;
        }
        s += R"ASM(.Lhcdiq_nextm:
  s_mov_b32        exec_lo, s33
  v_add_nc_u32_e32 v9,  544,  v9
  v_add_nc_u32_e32 v10, 544,  v10
  v_add_nc_u32_e32 v11, 2048, v11
  v_add_nc_u32_e32 v28, 16,   v28
  s_add_u32        s32, s32,  16
  s_branch .Lhcdiq_loopm

.Lhcdiq_red:
)ASM";
        static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v12, v1 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v13, v2 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v14, v3 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v15, v4 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v12\n";
            s += "  v_add_f32_e32 v2, v2, v13\n";
            s += "  v_add_f32_e32 v3, v3, v14\n";
            s += "  v_add_f32_e32 v4, v4, v15\n";
        }
        s += "  s_cmp_lt_u32 s23, 5\n  s_cbranch_scc1 .Lhcdiq_lds\n";
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v12, v5 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v13, v6 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v14, v7 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v15, v8 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v5, v5, v12\n";
            s += "  v_add_f32_e32 v6, v6, v13\n";
            s += "  v_add_f32_e32 v7, v7, v14\n";
            s += "  v_add_f32_e32 v8, v8, v15\n";
        }
        s += R"ASM(.Lhcdiq_lds:
  v_cmp_eq_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdiq_wskip
  v_mov_b32_e32 v12, 0
  ds_store_b128 v12, v[1:4]
  ds_store_b128 v12, v[5:8] offset:16
.Lhcdiq_wskip:
  s_mov_b32 exec_lo, s33
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lhcdiq_exit
  v_mov_b32_e32 v12, 0
  ds_load_b128  v[16:19], v12
  ds_load_b128  v[20:23], v12 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v5, v5, v20
  v_add_f32_e32 v6, v6, v21
  v_add_f32_e32 v7, v7, v22
  v_add_f32_e32 v8, v8, v23
  v_mul_f32_e32 v1, s29, v1
  v_mul_f32_e32 v2, s29, v2
  v_mul_f32_e32 v3, s29, v3
  v_mul_f32_e32 v4, s29, v4
  v_mul_f32_e32 v5, s29, v5
  v_mul_f32_e32 v6, s29, v6
  v_mul_f32_e32 v7, s29, v7
  v_mul_f32_e32 v8, s29, v8
  s_or_b32 s34, s16, s17
)ASM";
        for (int t = 1; t <= 8; ++t) {
            char buf[640];
            std::snprintf(buf, sizeof(buf),
                "%s"
                "  global_store_b32 v12, v%d, s[12:13]\n"
                "  s_cmp_lt_u32 s2, s22\n"
                "  s_cbranch_scc0 .Lhcdiq_st%d\n"
                "  v_mul_f32_e32 v16, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v16, v16\n"
                "  v_add_f32_e32 v16, 1.0, v16\n"
                "  v_rcp_f32_e32 v16, v16\n"
                "  v_mul_f32_e32 v16, v%d, v16\n"
                "  global_store_b32 v12, v16, s[14:15]\n"
                "  s_cmp_eq_u32 s34, 0\n"
                "  s_cbranch_scc1 .Lhcdiq_st%d\n"
                "  global_store_b32 v12, v16, s[16:17]\n"
                ".Lhcdiq_st%d:\n"
                "  s_add_u32  s12, s12, s26\n"
                "  s_addc_u32 s13, s13, 0\n"
                "  s_add_u32  s14, s14, s27\n"
                "  s_addc_u32 s15, s15, 0\n"
                "  s_add_u32  s16, s16, s28\n"
                "  s_addc_u32 s17, s17, 0\n",
                (t == 1) ? "" : ("  s_cmp_lt_u32 s23, " + std::to_string(t) + "\n  s_cbranch_scc1 .Lhcdiq_exit\n").c_str(),
                t, t, t, t, t, t);
            s += buf;
        }
        s += ".Lhcdiq_exit:\n  s_endpgm\n.end_kernel\n";
    }

    // 17a2. hc_down_inject_silu_q8_0_m1: M=1 4-row/WG, WG=128 (4-wave Split-K, 32 Q8_0 blks/iter!)
    //       Matches mul_mat_vec4_q8_0 (4x fewer x reads, vmcnt(6,4,2,0) pipelining, 215+ GB/s)!
    //       grid = { ceil(N/4), 1, 1 }, wg = { 128, 1, 1 }, lds = 64.
    {
        s += R"ASM(
.kernel hc_down_inject_silu_q8_0_m1
  .workgroup_id x
  .vgprs 40
  .sgprs 52
  .lds 64
  .kernarg_size 88
  .max_workgroup_size 128
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va[8:9], x_va[10:11]
  s_load_b128 s[36:39], s[0:1], 0x10      ; sc_dst_va[36:37], silu_dst_va[38:39]
  s_load_b64  s[40:41], s[0:1], 0x20      ; alt_dst_va[40:41]
  s_load_b128 s[20:23], s[0:1], 0x28      ; K_blk(20), N(21), n_lo(22), M(23)
  s_load_b128 s[24:27], s[0:1], 0x38      ; w_nb1(24), x_nb1(25), sc_nb1(26), silu_nb1(27)
  s_load_b64  s[28:29], s[0:1], 0x48      ; alt_nb1(28), scale(29)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s30, s2, 2                 ; row0 = wg_x * 4
  s_cmp_ge_u32 s30, s21
  s_cbranch_scc1 .Lhcdiq1_exit

  s_mov_b32    s34, s10                   ; x_va_lo
  s_mov_b32    s35, s11                   ; x_va_hi
  s_sub_u32    s31, s21, 1                ; N - 1

  ; 4 clamped weight row pointers: s[8:9], s[10:11], s[12:13], s[14:15]
  s_add_u32    s32, s30, 1
  s_min_u32    s32, s32, s31
  s_mul_i32    s42, s32, s24
  s_mul_hi_u32 s43, s32, s24
  s_add_u32    s10, s8,  s42
  s_addc_u32   s11, s9,  s43

  s_add_u32    s32, s30, 2
  s_min_u32    s32, s32, s31
  s_mul_i32    s42, s32, s24
  s_mul_hi_u32 s43, s32, s24
  s_add_u32    s12, s8,  s42
  s_addc_u32   s13, s9,  s43

  s_add_u32    s32, s30, 3
  s_min_u32    s32, s32, s31
  s_mul_i32    s42, s32, s24
  s_mul_hi_u32 s43, s32, s24
  s_add_u32    s14, s8,  s42
  s_addc_u32   s15, s9,  s43

  s_mul_i32    s42, s30, s24
  s_mul_hi_u32 s43, s30, s24
  s_add_u32    s8,  s8,  s42
  s_addc_u32   s9,  s9,  s43

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_and_b32_e32     v36, 3, v0            ; sub = tid & 3 (0..3)
  v_lshrrev_b32_e32 v37, 2, v0            ; blk = tid >> 2 (0..31)
  v_mul_lo_u32      v6,  v37, 34          ; d_off = blk * 34
  v_lshlrev_b32_e32 v7,  3, v36           ; sub * 8
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; qs_off = blk*34 + 2 + sub*8
  v_lshlrev_b32_e32 v5,  5, v0            ; x_off = tid * 32 (8 floats)
  s_mov_b32         s19, 0                ; base_blk = 0
  s_mov_b32         s45, -127

.Lhcdiq1_loop:
  s_cmp_lt_u32 s19, s20
  s_cbranch_scc0 .Lhcdiq1_red
  v_cmp_gt_u32_e32 vcc_lo, s20, v37
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq1_next
  global_load_b128 v[8:11],  v5, s[34:35]
  global_load_b128 v[12:15], v5, s[34:35] offset:16
  global_load_u16  v16,      v6, s[8:9] slc
  global_load_b64  v[20:21], v7, s[8:9] slc
  global_load_u16  v17,      v6, s[10:11] slc
  global_load_b64  v[22:23], v7, s[10:11] slc
  global_load_u16  v18,      v6, s[12:13] slc
  global_load_b64  v[24:25], v7, s[12:13] slc
  global_load_u16  v19,      v6, s[14:15] slc
  global_load_b64  v[26:27], v7, s[14:15] slc
  ; Quantize x[8 floats/lane] -> Q8_0 (2x int8x4 + d_x) across 4-lane quad while weights load!
  s_waitcnt vmcnt(8)
  v_and_b32_e32 v28, 0x7fffffff, v8
  v_and_b32_e32 v29, 0x7fffffff, v9
  v_max_f32_e32 v28, v28, v29
  v_and_b32_e32 v29, 0x7fffffff, v10
  v_max_f32_e32 v28, v28, v29
  v_and_b32_e32 v29, 0x7fffffff, v11
  v_max_f32_e32 v28, v28, v29
  v_and_b32_e32 v29, 0x7fffffff, v12
  v_max_f32_e32 v28, v28, v29
  v_and_b32_e32 v29, 0x7fffffff, v13
  v_max_f32_e32 v28, v28, v29
  v_and_b32_e32 v29, 0x7fffffff, v14
  v_max_f32_e32 v28, v28, v29
  v_and_b32_e32 v29, 0x7fffffff, v15
  v_max_f32_e32 v28, v28, v29
  v_max_f32_dpp v28, v28, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v28, v28, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_rcp_f32_e32     v29, v28
  v_mul_f32_e32     v29, 0x42fe0000, v29
  v_cmp_lt_f32_e32  vcc_lo, 0, v28
  v_cndmask_b32_e32 v29, 0, v29, vcc_lo
  v_mul_f32_e32     v28, 0x3c010204, v28
  v_mul_f32_e32 v30, v8,  v29
  v_rndne_f32_e32 v30, v30
  v_cvt_i32_f32_e32 v30, v30
  v_max_i32_e32 v30, s45, v30
  v_min_i32_e32 v30, 127, v30
  v_and_b32_e32 v30, 0xff, v30
  v_mul_f32_e32 v32, v9,  v29
  v_rndne_f32_e32 v32, v32
  v_cvt_i32_f32_e32 v32, v32
  v_max_i32_e32 v32, s45, v32
  v_min_i32_e32 v32, 127, v32
  v_and_b32_e32 v32, 0xff, v32
  v_lshl_or_b32 v30, v32, 8, v30
  v_mul_f32_e32 v32, v10, v29
  v_rndne_f32_e32 v32, v32
  v_cvt_i32_f32_e32 v32, v32
  v_max_i32_e32 v32, s45, v32
  v_min_i32_e32 v32, 127, v32
  v_and_b32_e32 v32, 0xff, v32
  v_lshl_or_b32 v30, v32, 16, v30
  v_mul_f32_e32 v32, v11, v29
  v_rndne_f32_e32 v32, v32
  v_cvt_i32_f32_e32 v32, v32
  v_max_i32_e32 v32, s45, v32
  v_min_i32_e32 v32, 127, v32
  v_and_b32_e32 v32, 0xff, v32
  v_lshl_or_b32 v30, v32, 24, v30
  v_mul_f32_e32 v31, v12, v29
  v_rndne_f32_e32 v31, v31
  v_cvt_i32_f32_e32 v31, v31
  v_max_i32_e32 v31, s45, v31
  v_min_i32_e32 v31, 127, v31
  v_and_b32_e32 v31, 0xff, v31
  v_mul_f32_e32 v32, v13, v29
  v_rndne_f32_e32 v32, v32
  v_cvt_i32_f32_e32 v32, v32
  v_max_i32_e32 v32, s45, v32
  v_min_i32_e32 v32, 127, v32
  v_and_b32_e32 v32, 0xff, v32
  v_lshl_or_b32 v31, v32, 8, v31
  v_mul_f32_e32 v32, v14, v29
  v_rndne_f32_e32 v32, v32
  v_cvt_i32_f32_e32 v32, v32
  v_max_i32_e32 v32, s45, v32
  v_min_i32_e32 v32, 127, v32
  v_and_b32_e32 v32, 0xff, v32
  v_lshl_or_b32 v31, v32, 16, v31
  v_mul_f32_e32 v32, v15, v29
  v_rndne_f32_e32 v32, v32
  v_cvt_i32_f32_e32 v32, v32
  v_max_i32_e32 v32, s45, v32
  v_min_i32_e32 v32, 127, v32
  v_and_b32_e32 v32, 0xff, v32
  v_lshl_or_b32 v31, v32, 24, v31
)ASM";
        const int wwait[4] = { 6, 4, 2, 0 };
        for (int r = 0; r < 4; ++r) {
            int vd = 16 + r;
            int vq0 = 20 + r * 2;
            int vq1 = vq0 + 1;
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cvt_f32_f16_e32 v32, v%d\n"
                "  v_dot4_i32_iu8    v33, v%d, v30, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v33, v%d, v31, v33 neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v33, v33\n"
                "  v_mul_f32_e32     v32, v32, v28\n"
                "  v_fmac_f32_e32    v%d, v32, v33\n",
                wwait[r], vd, vq0, vq1, r + 1);
            s += buf;
        }
        s += R"ASM(.Lhcdiq1_next:
  s_mov_b32         exec_lo, s44
  v_add_nc_u32_e32  v6,  1088, v6
  v_add_nc_u32_e32  v7,  1088, v7
  v_add_nc_u32_e32  v5,  4096, v5
  v_add_nc_u32_e32  v37, 32,   v37
  s_add_u32         s19, s19,  32
  s_branch .Lhcdiq1_loop

.Lhcdiq1_red:
)ASM";
        static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        s += R"ASM(  v_and_b32_e32     v32, 31, v0
  v_lshrrev_b32_e32 v33, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v32
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq1_wskip
  v_lshlrev_b32_e32 v33, 4, v33
  ds_store_b128 v33, v[1:4]
.Lhcdiq1_wskip:
  s_mov_b32 exec_lo, s44
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq1_exit
  v_mov_b32_e32 v33, 0
  ds_load_b128  v[5:8],   v33 offset:16
  ds_load_b128  v[9:12],  v33 offset:32
  ds_load_b128  v[13:16], v33 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v9, v9, v13
  v_add_f32_e32 v10, v10, v14
  v_add_f32_e32 v11, v11, v15
  v_add_f32_e32 v12, v12, v16
  v_add_f32_e32 v1, v1, v9
  v_add_f32_e32 v2, v2, v10
  v_add_f32_e32 v3, v3, v11
  v_add_f32_e32 v4, v4, v12
  v_mul_f32_e32 v1, s29, v1
  v_mul_f32_e32 v2, s29, v2
  v_mul_f32_e32 v3, s29, v3
  v_mul_f32_e32 v4, s29, v4

  s_or_b32   s45, s40, s41                ; has_alt
  s_lshl_b32 s42, s30, 2                  ; row0 * 4
  s_add_u32  s36, s36, s42
  s_addc_u32 s37, s37, 0
  s_add_u32  s38, s38, s42
  s_addc_u32 s39, s39, 0
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lhcdiq1_st
  s_add_u32  s40, s40, s42
  s_addc_u32 s41, s41, 0
.Lhcdiq1_st:
)ASM";
        for (int r = 0; r < 4; ++r) {
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                "  s_add_u32    s46, s30, %d\n"
                "  s_cmp_lt_u32 s46, s21\n"
                "  s_cbranch_scc0 .Lhcdiq1_exit\n"
                "  global_store_b32 v33, v%d, s[36:37] offset:%d\n"
                "  s_cmp_lt_u32 s46, s22\n"
                "  s_cbranch_scc0 .Lhcdiq1_r%d_done\n"
                "  v_mul_f32_e32 v17, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v17, v17\n"
                "  v_add_f32_e32 v17, 1.0, v17\n"
                "  v_rcp_f32_e32 v17, v17\n"
                "  v_mul_f32_e32 v17, v%d, v17\n"
                "  global_store_b32 v33, v17, s[38:39] offset:%d\n"
                "  s_cmp_eq_u32 s45, 0\n"
                "  s_cbranch_scc1 .Lhcdiq1_r%d_done\n"
                "  global_store_b32 v33, v17, s[40:41] offset:%d\n"
                ".Lhcdiq1_r%d_done:\n",
                r, r + 1, r * 4, r, r + 1, r + 1, r * 4, r, r * 4, r);
            s += buf;
        }
        s += ".Lhcdiq1_exit:\n  s_endpgm\n.end_kernel\n";
    }

    // 17b. shexp_gate_mul_add_f32: Fused [MUL_MAT(F32 [K, 1], cur), SIGMOID, MUL(ffn_shexp), ADD(moe_out)]
    //      WG=256 (8 waves), lds=32, grid={ M, 1, 1 } (40x/tok on Qwen4!)
    {
        s += R"ASM(
.kernel shexp_gate_mul_add_f32
  .workgroup_id x
  .vgprs 20
  .sgprs 32
  .lds 32
  .kernarg_size 72
  .max_workgroup_size 256
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x0       ; wg_va[4:5], cur_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; sh_va[8:9], moe_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va[12:13], K(14), cur_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; sh_nb1(16), moe_nb1(17), dst_nb1(18), pad0(19)
  s_waitcnt lgkmcnt(0)

  ; Advance cur, sh, moe, dst by tok (s2)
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

  ; Phase 1: dot(wg, cur) across WG=256 (1024 floats/iter)
  v_mov_b32_e32     v1, 0
  v_lshlrev_b32_e32 v2, 2, v0             ; elem = tid * 4
  v_lshlrev_b32_e32 v3, 4, v0             ; byte_off = tid * 16
  s_mov_b32         s22, 0
.Lsgma_dot:
  s_cmp_lt_u32 s22, s14
  s_cbranch_scc0 .Lsgma_red
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgma_dnext
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v8
  v_fmac_f32_e32 v1, v5, v9
  v_fmac_f32_e32 v1, v6, v10
  v_fmac_f32_e32 v1, v7, v11
.Lsgma_dnext:
  s_mov_b32        exec_lo, s23
  v_add_nc_u32_e32 v2, 1024, v2
  v_add_nc_u32_e32 v3, 4096, v3
  s_add_u32        s22, s22, 1024
  s_branch .Lsgma_dot

.Lsgma_red:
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
  s_cbranch_execz .Lsgma_wskip
  v_lshlrev_b32_e32 v5, 2, v5
  ds_store_b32 v5, v1
.Lsgma_wskip:
  s_mov_b32 exec_lo, s23
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgma_sskip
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
  v_add_f32_e32 v4, v4, v8                ; dot
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v4, v4                    ; sig = sigmoid(dot)
  v_mov_b32_e32 v5, 0
  ds_store_b32  v5, v4
.Lsgma_sskip:
  s_mov_b32 exec_lo, s23
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v5, 0
  ds_load_b32   v15, v5                   ; sig
  s_waitcnt lgkmcnt(0)

  ; Phase 2: dst = moe_out + sig * ffn_shexp
  v_lshlrev_b32_e32 v2, 2, v0
  v_lshlrev_b32_e32 v3, 4, v0
  s_mov_b32         s22, 0
.Lsgma_fma:
  s_cmp_lt_u32 s22, s14
  s_cbranch_scc0 .Lsgma_done
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz .Lsgma_fnext
  global_load_b128 v[4:7],  v3, s[8:9]    ; ffn_shexp
  global_load_b128 v[8:11], v3, s[10:11]  ; moe_out
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8,  v15, v4
  v_fmac_f32_e32 v9,  v15, v5
  v_fmac_f32_e32 v10, v15, v6
  v_fmac_f32_e32 v11, v15, v7
  global_store_b128 v3, v[8:11], s[12:13]
.Lsgma_fnext:
  s_mov_b32        exec_lo, s23
  v_add_nc_u32_e32 v2, 1024, v2
  v_add_nc_u32_e32 v3, 4096, v3
  s_add_u32        s22, s22, 1024
  s_branch .Lsgma_fma
.Lsgma_done:
  s_endpgm
.end_kernel
)ASM";
    }

    // 17b2. shexp_gate_mul_add_hc_combine_f32: Fused [MUL_MAT(F32 [K,1], cur), SIGMOID, MUL(sh), ADD(moe), HC_COMBINE(4 streams)]
    //       Eliminates 40x hc_combine_vec4_f32 launches + 40 barriers + 40x y DRAM roundtrip on Qwen4!
    //       WG=256 (8 waves), lds=32, grid={ M, 1, 1 }. Uses ka_shexp_gate_mul_add_hc_t (96 B).
    {
        s += R"ASM(
.kernel shexp_gate_mul_add_hc_combine_f32
  .workgroup_id x
  .vgprs 32
  .sgprs 44
  .lds 32
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x0       ; wg_va[4:5], cur_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; sh_va[8:9], moe_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; r_va[12:13], inj_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; dst_va[16:17], K(18), cur_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; sh_nb1(20), moe_nb1(21), s1(22), s2(23)
  s_waitcnt lgkmcnt(0)

  ; Advance cur, sh, moe, r, inj, dst by tok (s2)
  s_mul_i32    s24, s2, s19
  s_mul_hi_u32 s25, s2, s19
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25
  s_mul_i32    s24, s2, s20
  s_mul_hi_u32 s25, s2, s20
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s2, s21
  s_mul_hi_u32 s25, s2, s21
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25
  s_lshl_b32   s26, s18, 2                ; stream_bytes = K * 4
  s_lshl_b32   s27, s18, 4                ; hc_bytes = 4 * K * 4
  s_mul_i32    s24, s2, s27
  s_mul_hi_u32 s25, s2, s27
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_add_u32    s16, s16, s24
  s_addc_u32   s17, s17, s25
  s_lshl_b32   s24, s2, 4                 ; tok * 16 (4 floats of inj)
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, 0

  ; Prefetch inj[0..3] (16 B) while computing dot(wg, cur)!
  v_mov_b32_e32     v20, 0
  global_load_b128  v[16:19], v20, s[14:15]

  ; Phase 1: dot(wg, cur) across WG=256 (1024 floats/iter)
  v_mov_b32_e32     v1, 0
  v_lshlrev_b32_e32 v2, 2, v0             ; elem = tid * 4
  v_lshlrev_b32_e32 v3, 4, v0             ; byte_off = tid * 16
  s_mov_b32         s28, 0
.Lsgmahc_dot:
  s_cmp_lt_u32 s28, s18
  s_cbranch_scc0 .Lsgmahc_red
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .Lsgmahc_dnext
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v8
  v_fmac_f32_e32 v1, v5, v9
  v_fmac_f32_e32 v1, v6, v10
  v_fmac_f32_e32 v1, v7, v11
.Lsgmahc_dnext:
  s_mov_b32        exec_lo, s29
  v_add_nc_u32_e32 v2, 1024, v2
  v_add_nc_u32_e32 v3, 4096, v3
  s_add_u32        s28, s28, 1024
  s_branch .Lsgmahc_dot

.Lsgmahc_red:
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
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .Lsgmahc_wskip
  v_lshlrev_b32_e32 v5, 2, v5
  ds_store_b32 v5, v1
.Lsgmahc_wskip:
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .Lsgmahc_sskip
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
  v_add_f32_e32 v4, v4, v8                ; dot
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v4, v4                    ; sig = sigmoid(dot)
  v_mov_b32_e32 v5, 0
  ds_store_b32  v5, v4
.Lsgmahc_sskip:
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v5, 0
  ds_load_b32   v15, v5                   ; sig
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_readfirstlane_b32 s30, v15            ; sig in SGPR s30!

  ; Compute 4 HC scatter weights w[0..3] = s2 * sigmoid(s1 * inj[0..3]) in v[16:19]
  v_mul_f32_e32 v16, s22, v16
  v_mul_f32_e32 v17, s22, v17
  v_mul_f32_e32 v18, s22, v18
  v_mul_f32_e32 v19, s22, v19
  v_mul_f32_e32 v16, 0xbfb8aa3b, v16
  v_mul_f32_e32 v17, 0xbfb8aa3b, v17
  v_mul_f32_e32 v18, 0xbfb8aa3b, v18
  v_mul_f32_e32 v19, 0xbfb8aa3b, v19
  v_exp_f32_e32 v16, v16
  v_exp_f32_e32 v17, v17
  v_exp_f32_e32 v18, v18
  v_exp_f32_e32 v19, v19
  v_add_f32_e32 v16, 1.0, v16
  v_add_f32_e32 v17, 1.0, v17
  v_add_f32_e32 v18, 1.0, v18
  v_add_f32_e32 v19, 1.0, v19
  v_rcp_f32_e32 v16, v16
  v_rcp_f32_e32 v17, v17
  v_rcp_f32_e32 v18, v18
  v_rcp_f32_e32 v19, v19
  v_mul_f32_e32 v16, s23, v16
  v_mul_f32_e32 v17, s23, v17
  v_mul_f32_e32 v18, s23, v18
  v_mul_f32_e32 v19, s23, v19

  ; Phase 2: y = moe + sig * sh; dst_hc[h] = r_hc[h] + w[h] * y for h=0..3
  v_lshlrev_b32_e32 v2,  2, v0
  v_lshlrev_b32_e32 v3,  4, v0            ; off0
  v_add_nc_u32_e32  v21, s26, v3          ; off1 = off0 + stream_bytes
  v_add_nc_u32_e32  v22, s26, v21         ; off2
  v_add_nc_u32_e32  v23, s26, v22         ; off3
  s_cmp_eq_u32 s18, 2048
  s_cbranch_scc0 .Lsgmahc_gen
  ; Fast alias-safe K==2048 path: load ALL sh+moe BEFORE s_barrier -> safe even if dst overlaps sh/moe/cur/inj!
  v_add_nc_u32_e32 v28, 4096, v3
  v_add_nc_u32_e32 v29, 4096, v21
  v_add_nc_u32_e32 v30, 4096, v22
  v_add_nc_u32_e32 v31, 4096, v23
  global_load_b128 v[4:7],   v3,  s[8:9]
  global_load_b128 v[8:11],  v28, s[8:9]
  global_load_b128 v[12:15], v3,  s[10:11]
  global_load_b128 v[24:27], v28, s[10:11]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v12, s30, v4
  v_fmac_f32_e32 v13, s30, v5
  v_fmac_f32_e32 v14, s30, v6
  v_fmac_f32_e32 v15, s30, v7
  v_fmac_f32_e32 v24, s30, v8
  v_fmac_f32_e32 v25, s30, v9
  v_fmac_f32_e32 v26, s30, v10
  v_fmac_f32_e32 v27, s30, v11
  s_barrier
  ; Chunk 0 (off) & Chunk 1 (off + 4096) across 4 HC streams
  global_load_b128 v[4:7],   v3,  s[12:13]
  global_load_b128 v[8:11],  v28, s[12:13]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4,  v16, v12
  v_fmac_f32_e32 v5,  v16, v13
  v_fmac_f32_e32 v6,  v16, v14
  v_fmac_f32_e32 v7,  v16, v15
  v_fmac_f32_e32 v8,  v16, v24
  v_fmac_f32_e32 v9,  v16, v25
  v_fmac_f32_e32 v10, v16, v26
  v_fmac_f32_e32 v11, v16, v27
  global_store_b128 v3,  v[4:7],  s[16:17]
  global_store_b128 v28, v[8:11], s[16:17]
  global_load_b128 v[4:7],   v21, s[12:13]
  global_load_b128 v[8:11],  v29, s[12:13]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4,  v17, v12
  v_fmac_f32_e32 v5,  v17, v13
  v_fmac_f32_e32 v6,  v17, v14
  v_fmac_f32_e32 v7,  v17, v15
  v_fmac_f32_e32 v8,  v17, v24
  v_fmac_f32_e32 v9,  v17, v25
  v_fmac_f32_e32 v10, v17, v26
  v_fmac_f32_e32 v11, v17, v27
  global_store_b128 v21, v[4:7],  s[16:17]
  global_store_b128 v29, v[8:11], s[16:17]
  global_load_b128 v[4:7],   v22, s[12:13]
  global_load_b128 v[8:11],  v30, s[12:13]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4,  v18, v12
  v_fmac_f32_e32 v5,  v18, v13
  v_fmac_f32_e32 v6,  v18, v14
  v_fmac_f32_e32 v7,  v18, v15
  v_fmac_f32_e32 v8,  v18, v24
  v_fmac_f32_e32 v9,  v18, v25
  v_fmac_f32_e32 v10, v18, v26
  v_fmac_f32_e32 v11, v18, v27
  global_store_b128 v22, v[4:7],  s[16:17]
  global_store_b128 v30, v[8:11], s[16:17]
  global_load_b128 v[4:7],   v23, s[12:13]
  global_load_b128 v[8:11],  v31, s[12:13]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4,  v19, v12
  v_fmac_f32_e32 v5,  v19, v13
  v_fmac_f32_e32 v6,  v19, v14
  v_fmac_f32_e32 v7,  v19, v15
  v_fmac_f32_e32 v8,  v19, v24
  v_fmac_f32_e32 v9,  v19, v25
  v_fmac_f32_e32 v10, v19, v26
  v_fmac_f32_e32 v11, v19, v27
  global_store_b128 v23, v[4:7],  s[16:17]
  global_store_b128 v31, v[8:11], s[16:17]
  s_branch .Lsgmahc_done

.Lsgmahc_gen:
  s_mov_b32         s28, 0
.Lsgmahc_fma:
  s_cmp_lt_u32 s28, s18
  s_cbranch_scc0 .Lsgmahc_done
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .Lsgmahc_fnext
  global_load_b128 v[4:7],   v3,  s[8:9]    ; sh
  global_load_b128 v[8:11],  v3,  s[10:11]  ; moe
  global_load_b128 v[12:15], v3,  s[12:13]  ; r0
  global_load_b128 v[24:27], v21, s[12:13]  ; r1
  global_load_b128 v[28:31], v22, s[12:13]  ; r2
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v8,  s30, v4
  v_fmac_f32_e32 v9,  s30, v5
  v_fmac_f32_e32 v10, s30, v6
  v_fmac_f32_e32 v11, s30, v7               ; y in v[8:11]
  global_load_b128 v[4:7],   v23, s[12:13]  ; r3 (overlaps s0..s2 stores!)
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v12, v16, v8
  v_fmac_f32_e32 v13, v16, v9
  v_fmac_f32_e32 v14, v16, v10
  v_fmac_f32_e32 v15, v16, v11
  global_store_b128 v3,  v[12:15], s[16:17]
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v24, v17, v8
  v_fmac_f32_e32 v25, v17, v9
  v_fmac_f32_e32 v26, v17, v10
  v_fmac_f32_e32 v27, v17, v11
  global_store_b128 v21, v[24:27], s[16:17]
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v28, v18, v8
  v_fmac_f32_e32 v29, v18, v9
  v_fmac_f32_e32 v30, v18, v10
  v_fmac_f32_e32 v31, v18, v11
  global_store_b128 v22, v[28:31], s[16:17]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4,  v19, v8
  v_fmac_f32_e32 v5,  v19, v9
  v_fmac_f32_e32 v6,  v19, v10
  v_fmac_f32_e32 v7,  v19, v11
  global_store_b128 v23, v[4:7],   s[16:17]
.Lsgmahc_fnext:
  s_mov_b32        exec_lo, s29
  v_add_nc_u32_e32 v2,  1024, v2
  v_add_nc_u32_e32 v3,  4096, v3
  v_add_nc_u32_e32 v21, 4096, v21
  v_add_nc_u32_e32 v22, 4096, v22
  v_add_nc_u32_e32 v23, 4096, v23
  s_add_u32        s28, s28, 1024
  s_branch .Lsgmahc_fma
.Lsgmahc_done:
  s_endpgm
.end_kernel
)ASM";
    }

    // 17c. rms_norm_fused_2048_f32: Single-pass 256-thread (8-wave) RMS_NORM + MUL(w) for ne0 == 2048!
    //      Uses ka_rms_norm_fused_t (88 B). Reads x ONCE into v[4:11] (2x b128/lane), overlaps w loads, 32 B LDS!
    {
        s += R"ASM(
.kernel rms_norm_fused_2048_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 32
  .lds 32
  .kernarg_size 88
  .max_workgroup_size 256
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, res_va (unused)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va (unused), w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0 (2048), nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b64  s[24:25], s[0:1], 0x50      ; nb_w1, nb_w2
  s_waitcnt lgkmcnt(0)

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

  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2

  v_and_b32_e32     v2, 31, v0
  v_lshrrev_b32_e32 v3, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lrn2k_wskip
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1
.Lrn2k_wskip:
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

  ; Optional inline F16 activation cache write (add_dst_va s[8:9] != 0)
  s_or_b32     s26, s8, s9
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lrn2k_done
  s_load_b64   s[26:27], s[0:1], 0x48     ; nb_ad1(26), nb_ad2(27)
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s28, s3, s27
  s_mul_hi_u32 s29, s3, s27
  s_add_u32    s8,  s8, s28
  s_addc_u32   s9,  s9, s29
  s_mul_i32    s28, s2, s26
  s_mul_hi_u32 s29, s2, s26
  s_add_u32    s8,  s8, s28
  s_addc_u32   s9,  s9, s29
  v_cvt_pkrtz_f16_f32_e32 v4, v4, v5
  v_cvt_pkrtz_f16_f32_e32 v5, v6, v7
  v_cvt_pkrtz_f16_f32_e32 v6, v8, v9
  v_cvt_pkrtz_f16_f32_e32 v7, v10, v11
  v_lshlrev_b32_e32 v20, 3, v0
  v_add_nc_u32_e32  v21, 2048, v20
  global_store_b64 v20, v[4:5], s[8:9]
  global_store_b64 v21, v[6:7], s[8:9]
.Lrn2k_done:
  s_endpgm
.end_kernel
)ASM";
    }

    // 17d. hc_combine_vec4_f32: 4-wide b128 vectorized hc_combine, WG=32, 1 stream/WG (64 WGs on 40 CUs!).
    //      Uses ka_hc_combine_t (48 B). grid = { ceil(n_embd/128), hc, nt }, wg = { 32, 1, 1 }.
    {
        s += R"ASM(
.kernel hc_combine_vec4_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 28
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 32
  .arg by_value 0 56

  s_mov_b32   s18, s3                     ; h = wg_y
  s_mov_b32   s20, s4                     ; t = wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; r_va, y_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; inj_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_embd(12), hc(13), s1(14), s2(15)
  s_load_b32  s17,      s[0:1], 0x30      ; inj_nb1(17)
  v_lshl_add_u32 v1, s2, 5, v0            ; vec_idx = wg_x*32 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; i = vec_idx * 4
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lhcc4_done

  s_lshl_b32   s16, s12, 2                ; stream_bytes = n_embd * 4
  ; y_va += t * stream_bytes
  s_mul_i32    s22, s20, s16
  s_mul_hi_u32 s23, s20, s16
  s_add_u32    s6,  s6,  s22
  s_addc_u32   s7,  s7,  s23
  ; stream_idx = t * hc + h
  s_mul_i32    s24, s20, s13
  s_add_u32    s24, s24, s18
  s_mul_i32    s22, s24, s16
  s_mul_hi_u32 s23, s24, s16
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc0 .Lhcc4_inb_ok
  s_lshl_b32   s17, s13, 2
.Lhcc4_inb_ok:
  s_mul_i32    s22, s20, s17
  s_mul_hi_u32 s23, s20, s17
  s_add_u32    s8,  s8,  s22
  s_addc_u32   s9,  s9,  s23
  s_lshl_b32   s22, s18, 2
  s_add_u32    s8,  s8,  s22
  s_addc_u32   s9,  s9,  0

  v_lshlrev_b32_e32 v2,  2, v1            ; byte_off = i * 4
  v_mov_b32_e32     v12, 0
  global_load_b32  v12,    v12, s[8:9]    ; inj[h, t]
  global_load_b128 v[4:7],  v2, s[6:7]    ; y[i..i+3]
  global_load_b128 v[8:11], v2, s[4:5]    ; r[i..i+3, h, t]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v12, s14, v12
  v_mul_f32_e32 v12, 0xbfb8aa3b, v12
  v_exp_f32_e32 v12, v12
  v_add_f32_e32 v12, 0x3f800000, v12
  v_rcp_f32_e32 v12, v12
  v_mul_f32_e32 v12, s15, v12             ; w = s2 * sigmoid(s1 * inj)
  v_fmac_f32_e32 v8,  v4, v12
  v_fmac_f32_e32 v9,  v5, v12
  v_fmac_f32_e32 v10, v6, v12
  v_fmac_f32_e32 v11, v7, v12
  global_store_b128 v2, v[8:11], s[10:11]
.Lhcc4_done:
  s_endpgm
.end_kernel
)ASM";
    }

    // =========================================================================
    // 18. Batch T4: All-4-bit Q4_K Qwen4 overdrive kernels
    //     (hc_down_inject_silu_q4_K_dp4a, hc_up_pre_q4_K_dp4a,
    //      rms_norm_gated_sig_q8_16_w32_f32)
    // =========================================================================

    // 18a. hc_down_inject_silu_q4_K_dp4a: M=1 2-row/WG, WG=128 (4-wave Split-K, 16-lane global_load_b128 + 2x ping-pong!)
    //      Uses ka_hc_down_inject_silu_f32_t (88 B) with K = K_sb (K / 256), x_va = Q8_16(xn).
    //      grid = { ceil(N/2), 1, 1 }, wg = { 128, 1, 1 }, lds = 32, VGPRs = 48, SGPRs = 52.
    {
        s += R"ASM(
.kernel hc_down_inject_silu_q4_K_dp4a
  .workgroup_id x
  .vgprs 48
  .sgprs 52
  .lds 32
  .kernarg_size 88
  .max_workgroup_size 128
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va[8:9], x_q8_va[10:11]
  s_load_b128 s[36:39], s[0:1], 0x10      ; sc_dst_va[36:37], silu_dst_va[38:39]
  s_load_b64  s[40:41], s[0:1], 0x20      ; alt_dst_va[40:41]
  s_load_b128 s[20:23], s[0:1], 0x28      ; K_sb(20), N(21), n_lo(22), M(23)
  s_load_b128 s[24:27], s[0:1], 0x38      ; w_nb1(24), x_nb1(25), sc_nb1(26), silu_nb1(27)
  s_load_b64  s[28:29], s[0:1], 0x48      ; alt_nb1(28), scale(29)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s30, s2, 1                 ; row0 = wg_x * 2
  s_cmp_ge_u32 s30, s21
  s_cbranch_scc1 .Lhcdiq4_exit

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_sub_u32    s31, s21, 1

  v_lshrrev_b32_e32 v47, 5, v0
  v_readfirstlane_b32 s48, v47
  v_and_b32_e32     v0,  31, v0

  ; 2 clamped weight row pointers: s[8:9], s[10:11]
  s_add_u32    s32, s30, 1
  s_min_u32    s32, s32, s31
  s_mul_i32    s42, s32, s24
  s_mul_hi_u32 s43, s32, s24
  s_add_u32    s10, s8,  s42
  s_addc_u32   s11, s9,  s43

  s_mul_i32    s42, s30, s24
  s_mul_hi_u32 s43, s30, s24
  s_add_u32    s8,  s8,  s42
  s_addc_u32   s9,  s9,  s43

  ; Split-K wave offsets: w += wave * 288, x += wave * 768
  s_mul_i32    s42, s48, 288
  s_add_u32    s8,  s8,  s42
  s_addc_u32   s9,  s9,  0
  s_add_u32    s10, s10, s42
  s_addc_u32   s11, s11, 0
  s_mul_i32    s42, s48, 768
  s_add_u32    s34, s34, s42
  s_addc_u32   s35, s35, 0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0

  v_lshrrev_b32_e32 v18, 4,  v0
  v_and_b32_e32     v19, 15, v0
  v_lshrrev_b32_e32 v28, 1,  v19
  v_and_b32_e32     v29, 1,  v19
  v_lshrrev_b32_e32 v30, 1,  v28
  v_and_b32_e32     v31, 1,  v28
  v_lshlrev_b32_e32 v31, 2,  v31
  v_and_b32_e32     v9,  3,  v28
  v_lshlrev_b32_e32 v9,  3,  v9
  v_lshrrev_b32_e32 v20, 2,  v28
  v_lshl_add_u32    v10, v20, 1, v9
  v_lshl_add_u32    v11, v20, 2, v9
  v_mul_lo_u32      v21, v18, 384
  v_mul_lo_u32      v22, v19, 24
  v_add_nc_u32_e32  v5,  v21, v22
  v_add_nc_u32_e32  v6,  16,  v5
  v_mul_lo_u32      v7,  v18, 144
  v_lshlrev_b32_e32 v30, 5,  v30
  v_lshlrev_b32_e32 v29, 4,  v29
  v_add_nc_u32_e32  v8,  16, v30
  v_add_nc_u32_e32  v8,  v8, v29
  v_add_nc_u32_e32  v8,  v7, v8
  s_mov_b32         vcc_lo, 0x00ff00ff
  s_lshl_b32        s19, s48, 1
  s_add_u32         s46, s19, 1
  s_add_u32         s47, s46, 8
)ASM";
        auto emit_hcd_row = [&](int r, int h, int q, int xq0, int xd, int xs, int wait_vm, bool scale_xs) {
            char rb[2048];
            int pos = 0;
            pos += std::snprintf(rb + pos, sizeof(rb) - (size_t)pos,
                "  s_waitcnt vmcnt(%d)\n", wait_vm);
            if (scale_xs) {
                pos += std::snprintf(rb + pos, sizeof(rb) - (size_t)pos,
                    "  v_mul_f32_e32     v%d, 0xc0800000, v%d\n", xs, xs);
            }
            pos += std::snprintf(rb + pos, sizeof(rb) - (size_t)pos,
                "  v_cndmask_b32_e32 v18, v%d, v%d, vcc_lo\n"
                "  v_cndmask_b32_e32 v19, v%d, v%d, vcc_lo\n"
                "  v_lshrrev_b32_e32 v18, v9,  v18\n"
                "  v_lshrrev_b32_e32 v19, v11, v19\n"
                "  v_and_b32_e32     v18, 15,  v18\n"
                "  v_and_b32_e32     v19, 15,  v19\n"
                "  v_lshrrev_b32_e32 v28, v10, v%d\n"
                "  v_lshrrev_b32_e32 v29, v10, v%d\n"
                "  v_and_b32_e32     v28, 48,  v28\n"
                "  v_and_b32_e32     v29, 48,  v29\n"
                "  v_or_b32_e32      v18, v18, v28\n"
                "  v_or_b32_e32      v19, v19, v29\n"
                "  v_cvt_f32_u32_e32 v18, v18\n"
                "  v_cvt_f32_u32_e32 v19, v19\n"
                "  v_lshrrev_b32_e32 v28, 16,  v%d\n"
                "  v_and_b32_e32     v29, 0xffff, v%d\n"
                "  v_cvt_f32_f16_e32 v29, v29\n"
                "  v_cvt_f32_f16_e32 v28, v28\n"
                "  v_mul_f32_e32     v18, v29, v18\n"
                "  v_mul_f32_e32     v19, v28, v19\n"
                "  v_mul_f32_e32     v18, v18, v%d\n"
                "  v_fmac_f32_e32    v%d, v19, v%d\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, v30 neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, v30 neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v%d, v30 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v30, v30\n"
                "  v_fmac_f32_e32    v%d, v18, v30\n",
                h + 3, h + 1, h + 3, h + 2,
                h + 1, h + 2, h, h, xd, r + 1, xs,
                q, xq0, q + 1, xq0 + 1, q + 2, xq0 + 2, q + 3, xq0 + 3, r + 1);
            s += rb;
        };
        s += R"ASM(.Lhcdiq4_loop4:
  s_cmp_lt_u32 s47, s20
  s_cbranch_scc0 .Lhcdiq4_loop2
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b64  v[16:17], v6, s[34:35]
  global_load_b128 v[20:23], v7, s[8:9]
  global_load_b128 v[24:27], v8, s[8:9]
  global_load_b128 v[32:35], v7, s[10:11]
  global_load_b128 v[36:39], v8, s[10:11]
)ASM";
        emit_hcd_row(0, 20, 24, 12, 16, 17, 2, true);
        s += "  global_load_b128 v[40:43], v5, s[34:35] offset:3072\n"
             "  global_load_b64  v[44:45], v6, s[34:35] offset:3072\n"
             "  global_load_b128 v[20:23], v7, s[8:9]   offset:1152\n"
             "  global_load_b128 v[24:27], v8, s[8:9]   offset:1152\n";
        emit_hcd_row(1, 32, 36, 12, 16, 17, 4, false);
        s += "  global_load_b128 v[32:35], v7, s[10:11] offset:1152\n"
             "  global_load_b128 v[36:39], v8, s[10:11] offset:1152\n";
        emit_hcd_row(0, 20, 24, 40, 44, 45, 2, true);
        emit_hcd_row(1, 32, 36, 40, 44, 45, 0, false);
        s += R"ASM(  v_add_nc_u32_e32 v5,  6144, v5
  v_add_nc_u32_e32 v6,  6144, v6
  v_add_nc_u32_e32 v7,  2304, v7
  v_add_nc_u32_e32 v8,  2304, v8
  s_add_u32        s19, s19,  16
  s_add_u32        s46, s46,  16
  s_add_u32        s47, s47,  16
  s_branch .Lhcdiq4_loop4

.Lhcdiq4_loop2:
  s_cmp_lt_u32 s46, s20
  s_cbranch_scc0 .Lhcdiq4_tail1
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b64  v[16:17], v6, s[34:35]
  global_load_b128 v[20:23], v7, s[8:9]
  global_load_b128 v[24:27], v8, s[8:9]
  global_load_b128 v[32:35], v7, s[10:11]
  global_load_b128 v[36:39], v8, s[10:11]
)ASM";
        emit_hcd_row(0, 20, 24, 12, 16, 17, 2, true);
        emit_hcd_row(1, 32, 36, 12, 16, 17, 0, false);
        s += R"ASM(  v_add_nc_u32_e32 v5,  3072, v5
  v_add_nc_u32_e32 v6,  3072, v6
  v_add_nc_u32_e32 v7,  1152, v7
  v_add_nc_u32_e32 v8,  1152, v8
  s_add_u32        s19, s19,  8
  s_add_u32        s46, s46,  8
  s_branch .Lhcdiq4_loop2

.Lhcdiq4_tail1:
  s_cmp_lt_u32 s19, s20
  s_cbranch_scc0 .Lhcdiq4_red
  s_mov_b32 exec_lo, 0x0000ffff
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b64  v[16:17], v6, s[34:35]
  global_load_b128 v[20:23], v7, s[8:9]
  global_load_b128 v[24:27], v8, s[8:9]
  global_load_b128 v[32:35], v7, s[10:11]
  global_load_b128 v[36:39], v8, s[10:11]
)ASM";
        emit_hcd_row(0, 20, 24, 12, 16, 17, 2, true);
        emit_hcd_row(1, 32, 36, 12, 16, 17, 0, false);
        s += "  s_mov_b32 exec_lo, 0xffffffff\n\n.Lhcdiq4_red:\n";
        static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
        }
        s += R"ASM(  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq4_wskip
  s_lshl_b32    s42, s48, 3
  v_mov_b32_e32 v33, s42
  ds_store_b64  v33, v[1:2]
.Lhcdiq4_wskip:
  s_mov_b32 exec_lo, s44
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s48, 0
  s_cbranch_scc0 .Lhcdiq4_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq4_exit
  v_mov_b32_e32 v33, 0
  ds_load_b64   v[5:6],   v33 offset:8
  ds_load_b64   v[7:8],   v33 offset:16
  ds_load_b64   v[9:10],  v33 offset:24
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v7, v7, v9
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v1, v1, v7
  v_add_f32_e32 v2, v2, v8
  v_mul_f32_e32 v1, s29, v1
  v_mul_f32_e32 v2, s29, v2

  s_or_b32   s45, s40, s41
  s_lshl_b32 s42, s30, 2
  s_add_u32  s36, s36, s42
  s_addc_u32 s37, s37, 0
  s_add_u32  s38, s38, s42
  s_addc_u32 s39, s39, 0
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lhcdiq4_st
  s_add_u32  s40, s40, s42
  s_addc_u32 s41, s41, 0
.Lhcdiq4_st:
)ASM";
        for (int r = 0; r < 2; ++r) {
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                "  s_add_u32    s46, s30, %d\n"
                "  s_cmp_lt_u32 s46, s21\n"
                "  s_cbranch_scc0 .Lhcdiq4_exit\n"
                "  global_store_b32 v33, v%d, s[36:37] offset:%d\n"
                "  s_cmp_lt_u32 s46, s22\n"
                "  s_cbranch_scc0 .Lhcdiq4_r%d_done\n"
                "  v_mul_f32_e32 v17, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v17, v17\n"
                "  v_add_f32_e32 v17, 1.0, v17\n"
                "  v_rcp_f32_e32 v17, v17\n"
                "  v_mul_f32_e32 v17, v%d, v17\n"
                "  global_store_b32 v33, v17, s[38:39] offset:%d\n"
                "  s_cmp_eq_u32 s45, 0\n"
                "  s_cbranch_scc1 .Lhcdiq4_r%d_done\n"
                "  global_store_b32 v33, v17, s[40:41] offset:%d\n"
                ".Lhcdiq4_r%d_done:\n",
                r, r + 1, r * 4, r, r + 1, r + 1, r * 4, r, r * 4, r);
            s += buf;
        }
        s += ".Lhcdiq4_exit:\n  s_endpgm\n.end_kernel\n";
    }

    // 18a2. hc_down_inject_silu_q4_K_m4_dp4a: M=2..8 1-row/WG, WG=64 (2-wave Split-K, 16-lane b64), up to 4 tokens!
    //       grid = { N, ceil(M/4), 1 }, wg = { 64, 1, 1 }, lds = 16. Reads w_down ONCE across 4 tokens!
    {
        s += R"ASM(
.kernel hc_down_inject_silu_q4_K_m4_dp4a
  .workgroup_id x y
  .vgprs 56
  .sgprs 60
  .lds 16
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va[8:9], x_q8_va[10:11]
  s_load_b128 s[36:39], s[0:1], 0x10      ; sc_dst_va[36:37], silu_dst_va[38:39]
  s_load_b64  s[40:41], s[0:1], 0x20      ; alt_dst_va[40:41]
  s_load_b128 s[20:23], s[0:1], 0x28      ; K_sb(20), N(21), n_lo(22), M(23)
  s_load_b128 s[24:27], s[0:1], 0x38      ; w_nb1(24), x_nb1(25), sc_nb1(26), silu_nb1(27)
  s_load_b64  s[28:29], s[0:1], 0x48      ; alt_nb1(28), scale(29)
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s21
  s_cbranch_scc1 .Lhcdiq4m_exit
  s_lshl_b32   s50, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s50, s23
  s_cbranch_scc1 .Lhcdiq4m_exit
  s_sub_u32    s49, s23, s50              ; m_rem = M - m0

  v_lshrrev_b32_e32 v47, 5, v0
  v_readfirstlane_b32 s48, v47            ; wave (0 or 1)
  v_and_b32_e32     v0,  31, v0

  ; w_ptr = w_va + row * w_nb1 + wave * 288 -> s[8:9]
  s_mul_i32    s42, s2, s24
  s_mul_hi_u32 s43, s2, s24
  s_add_u32    s8,  s8, s42
  s_addc_u32   s9,  s9, s43
  s_mul_i32    s42, s48, 288
  s_add_u32    s8,  s8, s42
  s_addc_u32   s9,  s9, 0

  ; 4 token x_q8 pointers (+ wave * 768): s[10:11], s[12:13], s[14:15], s[34:35]
  s_mul_i32    s52, s48, 768
  s_add_u32    s10, s10, s52
  s_addc_u32   s11, s11, 0
  s_sub_u32    s30, s23, 1                ; M - 1
  s_add_u32    s31, s50, 1
  s_min_u32    s31, s31, s30
  s_add_u32    s32, s50, 2
  s_min_u32    s32, s32, s30
  s_add_u32    s33, s50, 3
  s_min_u32    s33, s33, s30
  s_mul_i32    s42, s31, s25
  s_mul_hi_u32 s43, s31, s25
  s_add_u32    s12, s10, s42
  s_addc_u32   s13, s11, s43
  s_mul_i32    s42, s32, s25
  s_mul_hi_u32 s43, s32, s25
  s_add_u32    s14, s10, s42
  s_addc_u32   s15, s11, s43
  s_mul_i32    s42, s33, s25
  s_mul_hi_u32 s43, s33, s25
  s_add_u32    s34, s10, s42
  s_addc_u32   s35, s11, s43
  s_mul_i32    s42, s50, s25
  s_mul_hi_u32 s43, s50, s25
  s_add_u32    s10, s10, s42
  s_addc_u32   s11, s11, s43

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v47, 4,  v0
  v_and_b32_e32     v42, 15, v0
  v_lshrrev_b32_e32 v7,  2,  v42
  v_and_b32_e32     v6,  1,  v7
  v_lshlrev_b32_e32 v6,  4,  v6
  v_and_b32_e32     v43, 3,  v42
  v_lshrrev_b32_e32 v44, 1,  v43
  v_lshlrev_b32_e32 v45, 2,  v7
  v_add_nc_u32_e32  v44, v45, v44
  v_mul_lo_u32      v44, v44, 24
  v_mul_lo_u32      v45, v47, 384
  v_add_nc_u32_e32  v44, v45, v44
  v_and_b32_e32     v45, 1,  v43
  v_lshlrev_b32_e32 v45, 3,  v45
  v_add_nc_u32_e32  v5,  v44, v45
  v_add_nc_u32_e32  v40, 16,  v44
  v_mul_lo_u32      v45, v47, 144
  v_lshlrev_b32_e32 v41, 2,  v43
  v_add_nc_u32_e32  v41, v45, v41
  v_lshlrev_b32_e32 v8,  3,  v42
  v_add_nc_u32_e32  v8,  16, v8
  v_add_nc_u32_e32  v8,  v45, v8
  v_lshlrev_b32_e32 v42, 6,  v47
  v_add_nc_u32_e32  v43, 4,  v42
  v_add_nc_u32_e32  v44, 8,  v42
  v_add_nc_u32_e32  v45, 12, v42
  s_lshl_b32        s19, s48, 1
  v_add_nc_u32_e32  v46, s19, v47

.Lhcdiq4m_loop:
  s_cmp_lt_u32 s19, s20
  s_cbranch_scc0 .Lhcdiq4m_red
  v_cmp_gt_u32_e32 vcc_lo, s20, v46
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq4m_next
  global_load_b32  v9,       v41, s[8:9]
  global_load_b64  v[20:21], v8,  s[8:9]
  global_load_b64  v[12:13], v5,  s[10:11]
  global_load_b64  v[14:15], v5,  s[10:11] offset:48
  global_load_b64  v[16:17], v40, s[10:11]
  global_load_b64  v[18:19], v40, s[10:11] offset:48
  s_waitcnt vmcnt(4)
  ds_bpermute_b32   v32, v42, v9
  ds_bpermute_b32   v28, v43, v9
  ds_bpermute_b32   v29, v44, v9
  ds_bpermute_b32   v30, v45, v9
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v33, 16, v32
  v_and_b32_e32     v32, 0xffff, v32
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v33, v33
  v_lshrrev_b32_e32 v28, v6, v28
  v_lshrrev_b32_e32 v29, v6, v29
  v_lshrrev_b32_e32 v30, v6, v30
  v_cmp_gt_u32_e32  vcc_lo, 2, v7
  v_and_b32_e32     v34, 63, v28
  v_and_b32_e32     v35, 63, v29
  v_bfe_u32         v36, v28, 8, 6
  v_bfe_u32         v37, v29, 8, 6
  v_and_b32_e32     v38, 15, v30
  v_bfe_u32         v39, v28, 6, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v34, v38, v34, vcc_lo
  v_bfe_u32         v38, v30, 4, 4
  v_bfe_u32         v39, v29, 6, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v35, v38, v35, vcc_lo
  v_bfe_u32         v38, v30, 8, 4
  v_bfe_u32         v39, v28, 14, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v36, v38, v36, vcc_lo
  v_bfe_u32         v38, v30, 12, 4
  v_bfe_u32         v39, v29, 14, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v37, v38, v37, vcc_lo
  v_cvt_f32_u32_e32 v34, v34
  v_cvt_f32_u32_e32 v35, v35
  v_cvt_f32_u32_e32 v36, v36
  v_cvt_f32_u32_e32 v37, v37
  v_mul_f32_e32     v34, v32, v34
  v_mul_f32_e32     v35, v33, v35
  v_mul_f32_e32     v36, v32, v36
  v_mul_f32_e32     v37, v33, v37
  v_and_b32_e32     v22, 0x0f0f0f0f, v20
  v_and_b32_e32     v23, 0x0f0f0f0f, v21
  v_lshrrev_b32_e32 v24, 4, v20
  v_and_b32_e32     v24, 0x0f0f0f0f, v24
  v_lshrrev_b32_e32 v25, 4, v21
  v_and_b32_e32     v25, 0x0f0f0f0f, v25
)ASM";
        const char * xreg[4] = { "s[10:11]", "s[12:13]", "s[14:15]", "s[34:35]" };
        auto emit_dn_dot = [&](int cur, int t) {
            char dbuf[768];
            std::snprintf(dbuf, sizeof(dbuf),
                "  v_dot4_i32_iu8    v28, v22, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_dot4_i32_iu8    v28, v23, v%d, v28 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v28, v28\n"
                "  v_mul_f32_e32     v38, v34, v%d\n"
                "  v_fmac_f32_e32    v%d, v38, v28\n"
                "  v_dot4_i32_iu8    v29, v24, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_dot4_i32_iu8    v29, v25, v%d, v29 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v29, v29\n"
                "  v_mul_f32_e32     v38, v36, v%d\n"
                "  v_fmac_f32_e32    v%d, v38, v29\n"
                "  v_mul_f32_e32     v38, v35, v%d\n"
                "  v_fmac_f32_e32    v38, v37, v%d\n"
                "  v_add_f32_e32     v38, v38, v38\n"
                "  v_sub_f32_e32     v%d, v%d, v38\n",
                cur, cur + 1, cur + 4, t + 1,
                cur + 2, cur + 3, cur + 6, t + 1,
                cur + 5, cur + 7, t + 1, t + 1);
            s += dbuf;
        };
        for (int t = 0; t < 4; ++t) {
            const int cur = (t & 1) ? 48 : 12;
            const int nxt = (t & 1) ? 12 : 48;
            if (t < 3) {
                char pbuf[512];
                std::snprintf(pbuf, sizeof(pbuf),
                    "  s_cmp_le_u32 s49, %d\n"
                    "  s_cbranch_scc1 .Lhcdiq4m_t%d_last\n"
                    "  global_load_b64  v[%d:%d], v5,  %s\n"
                    "  global_load_b64  v[%d:%d], v5,  %s offset:48\n"
                    "  global_load_b64  v[%d:%d], v40, %s\n"
                    "  global_load_b64  v[%d:%d], v40, %s offset:48\n"
                    "  s_waitcnt vmcnt(4)\n",
                    t + 1, t,
                    nxt, nxt + 1, xreg[t + 1], nxt + 2, nxt + 3, xreg[t + 1],
                    nxt + 4, nxt + 5, xreg[t + 1], nxt + 6, nxt + 7, xreg[t + 1]);
                s += pbuf;
                emit_dn_dot(cur, t);
                s += "  s_branch .Lhcdiq4m_t" + std::to_string(t) + "_next\n"
                     ".Lhcdiq4m_t" + std::to_string(t) + "_last:\n"
                     "  s_waitcnt vmcnt(0)\n";
                emit_dn_dot(cur, t);
                s += "  s_branch .Lhcdiq4m_next\n"
                     ".Lhcdiq4m_t" + std::to_string(t) + "_next:\n";
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_dn_dot(cur, t);
            }
        }
        s += R"ASM(.Lhcdiq4m_next:
  s_mov_b32         exec_lo, s44
  v_add_nc_u32_e32  v41, 576,  v41
  v_add_nc_u32_e32  v8,  576,  v8
  v_add_nc_u32_e32  v5,  1536, v5
  v_add_nc_u32_e32  v40, 1536, v40
  v_add_nc_u32_e32  v46, 4,    v46
  s_add_u32         s19, s19,  4
  s_branch .Lhcdiq4m_loop

.Lhcdiq4m_red:
)ASM";
        static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 5; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        s += R"ASM(  s_cmp_eq_u32 s48, 1
  s_cbranch_scc0 .Lhcdiq4m_wskip
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq4m_wskip2
  v_mov_b32_e32 v33, 0
  ds_store_b128 v33, v[1:4]
.Lhcdiq4m_wskip2:
  s_mov_b32 exec_lo, s44
.Lhcdiq4m_wskip:
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s48, 0
  s_cbranch_scc0 .Lhcdiq4m_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lhcdiq4m_exit
  v_mov_b32_e32 v33, 0
  ds_load_b128  v[5:8], v33
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v2, v2, v6
  v_add_f32_e32 v3, v3, v7
  v_add_f32_e32 v4, v4, v8
  v_mul_f32_e32 v1, s29, v1
  v_mul_f32_e32 v2, s29, v2
  v_mul_f32_e32 v3, s29, v3
  v_mul_f32_e32 v4, s29, v4

  s_or_b32   s45, s40, s41
  s_lshl_b32   s52, s2, 2
  s_mul_i32    s42, s50, s26
  s_mul_hi_u32 s43, s50, s26
  s_add_u32    s36, s36, s42
  s_addc_u32   s37, s37, s43
  s_add_u32    s36, s36, s52
  s_addc_u32   s37, s37, 0
  s_mul_i32    s42, s50, s27
  s_mul_hi_u32 s43, s50, s27
  s_add_u32    s38, s38, s42
  s_addc_u32   s39, s39, s43
  s_add_u32    s38, s38, s52
  s_addc_u32   s39, s39, 0
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lhcdiq4m_st
  s_mul_i32    s42, s50, s28
  s_mul_hi_u32 s43, s50, s28
  s_add_u32    s40, s40, s42
  s_addc_u32   s41, s41, s43
  s_add_u32    s40, s40, s52
  s_addc_u32   s41, s41, 0
.Lhcdiq4m_st:
)ASM";
        for (int t = 1; t <= 4; ++t) {
            char buf[640];
            std::snprintf(buf, sizeof(buf),
                "%s"
                "  global_store_b32 v33, v%d, s[36:37]\n"
                "  s_cmp_lt_u32 s2, s22\n"
                "  s_cbranch_scc0 .Lhcdiq4m_st%d\n"
                "  v_mul_f32_e32 v17, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v17, v17\n"
                "  v_add_f32_e32 v17, 1.0, v17\n"
                "  v_rcp_f32_e32 v17, v17\n"
                "  v_mul_f32_e32 v17, v%d, v17\n"
                "  global_store_b32 v33, v17, s[38:39]\n"
                "  s_cmp_eq_u32 s45, 0\n"
                "  s_cbranch_scc1 .Lhcdiq4m_st%d\n"
                "  global_store_b32 v33, v17, s[40:41]\n"
                ".Lhcdiq4m_st%d:\n"
                "  s_add_u32  s36, s36, s26\n"
                "  s_addc_u32 s37, s37, 0\n"
                "  s_add_u32  s38, s38, s27\n"
                "  s_addc_u32 s39, s39, 0\n"
                "  s_add_u32  s40, s40, s28\n"
                "  s_addc_u32 s41, s41, 0\n",
                (t == 1) ? "" : ("  s_cmp_lt_u32 s49, " + std::to_string(t) + "\n  s_cbranch_scc1 .Lhcdiq4m_exit\n").c_str(),
                t, t, t, t, t, t);
            s += buf;
        }
        s += ".Lhcdiq4m_exit:\n  s_endpgm\n.end_kernel\n";
    }

    // 18b. hc_up_pre_q4_K_dp4a: 16-lane b64, 4 columns/wave (2 pairs x 2 cols) reading pre-quantized Q8_16 lo!
    //      When K_sb == 1 (K=256, all Qwen4 layers), loads lo_q8 ONCE into v[12:19] and reuses across all 4 columns!
    //      Grid = { ceil(n_embd/4), nt, 1 } (512 WGs on n_embd=2048!), WG = { 32, 1, 1 }, LDS = 0.
    {
        s += R"ASM(
.kernel hc_up_pre_q4_K_dp4a
  .workgroup_id x y
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_q8_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_sb, n_embd, w_nb1, lo_q8_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s27, s2, 2                 ; c0 = wg_x * 4
  s_cmp_ge_u32 s27, s17
  s_cbranch_scc1 .Lhcupq4_exit

  ; lo_q8_row = lo_q8_va + t * lo_q8_nb1 -> s[34:35]
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s34, s10, s24
  s_addc_u32   s35, s11, s25

  ; xn_col0 = xn_va + t * xn_nb2 + c0 * 4 -> s[28:29]
  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s28, s28, s24
  s_addc_u32   s29, s29, s25

  ; dst_ptr0 = dst_va + t * dst_nb1 + c0 * 4 -> s[30:31]
  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  ; 4 stream weight row pointers for c0: s[8:9], s[10:11], s[12:13], s[14:15]
  s_mul_i32    s24, s27, s18
  s_mul_hi_u32 s25, s27, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s17, s18
  s_mul_hi_u32 s25, s17, s18
  s_add_u32    s10, s8,  s24
  s_addc_u32   s11, s9,  s25
  s_add_u32    s12, s10, s24
  s_addc_u32   s13, s11, s25
  s_add_u32    s14, s12, s24
  s_addc_u32   s15, s13, s25

  ; 16-lane b64 lane mapping: hw=0 -> col c, hw=1 -> col c+1 (same Q8_16 x!)
  v_lshrrev_b32_e32 v46, 4,  v0           ; hw (0 or 1)
  v_and_b32_e32     v42, 15, v0           ; l16 (0..15)
  v_lshrrev_b32_e32 v7,  2,  v42          ; g (0..3)
  v_and_b32_e32     v6,  1,  v7
  v_lshlrev_b32_e32 v6,  4,  v6           ; sh
  v_and_b32_e32     v43, 3,  v42          ; sub (0..3)
  v_lshrrev_b32_e32 v44, 1,  v43
  v_lshlrev_b32_e32 v45, 2,  v7
  v_add_nc_u32_e32  v44, v45, v44
  v_mul_lo_u32      v44, v44, 24
  v_and_b32_e32     v45, 1,  v43
  v_lshlrev_b32_e32 v45, 3,  v45
  v_add_nc_u32_e32  v5,  v44, v45         ; base x_lo_qs_off
  v_add_nc_u32_e32  v40, 16,  v44         ; base x_lo_ds_off
  v_lshlrev_b32_e32 v41, 2,  v43          ; base hdr_off (no hw yet)
  v_lshlrev_b32_e32 v8,  3,  v42
  v_add_nc_u32_e32  v8,  16, v8           ; base qs_off (no hw yet)
  v_lshlrev_b32_e32 v42, 6,  v46          ; bpermute addrs
  v_add_nc_u32_e32  v43, 4,  v42
  v_add_nc_u32_e32  v44, 8,  v42
  v_add_nc_u32_e32  v45, 12, v42

  ; Preload lo_q8 ONCE if K_sb == 1 (keeps v[12:19] live across both pairs!)
  s_cmp_eq_u32 s16, 1
  s_cbranch_scc0 .Lhcupq4_pstart
  global_load_b64  v[12:13], v5,  s[34:35]
  global_load_b64  v[14:15], v5,  s[34:35] offset:48
  global_load_b64  v[16:17], v40, s[34:35]
  global_load_b64  v[18:19], v40, s[34:35] offset:48

.Lhcupq4_pstart:
  s_mov_b32 s37, 0                        ; pair = 0, 1
  s_lshl_b32 s38, s18, 1                  ; 2 * w_nb1
.Lhcupq4_ploop:
  s_cmp_lt_u32 s37, 2
  s_cbranch_scc0 .Lhcupq4_exit
  s_cmp_ge_u32 s27, s17
  s_cbranch_scc1 .Lhcupq4_exit

  ; delta_w = (c + 1 < n_embd) ? w_nb1 : 0 -> s36
  s_add_u32    s24, s27, 1
  s_cmp_lt_u32 s24, s17
  s_cselect_b32 s36, s18, 0
  v_mul_lo_u32     v47, v46, s36
  v_add_nc_u32_e32 v38, v41, v47          ; cur_hdr_off (saved in v47=delta -> recompute? No, use s[8..15]+v38!)
  ; Note: v38 is scratch inside dot4, so use s_add for K_sb>1; keep cur_hdr/qs in s? Easier: reload from v41/v8 with v47!
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_mov_b32     s26, 0

  ; Save stream pointers in case K_sb > 1? No, for K_sb==1 they don't move; for K_sb>1 advance by 144 and rewind by K_sb*144!
  s_mov_b32 s40, 0                        ; k_w_off = 0
  s_mov_b32 s41, 0                        ; k_x_off = 0

.Lhcupq4_loop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lhcupq4_red
  s_cmp_eq_u32 s16, 1
  s_cbranch_scc1 .Lhcupq4_skipx
  v_add_nc_u32_e32 v28, s41, v5
  v_add_nc_u32_e32 v29, s41, v40
  global_load_b64  v[12:13], v28, s[34:35]
  global_load_b64  v[14:15], v28, s[34:35] offset:48
  global_load_b64  v[16:17], v29, s[34:35]
  global_load_b64  v[18:19], v29, s[34:35] offset:48
.Lhcupq4_skipx:
  v_add_nc_u32_e32 v28, v41, v47
  v_add_nc_u32_e32 v28, s40, v28
  v_add_nc_u32_e32 v29, v8,  v47
  v_add_nc_u32_e32 v29, s40, v29
  global_load_b32  v9,       v28, s[8:9]
  global_load_b32  v10,      v28, s[10:11]
  global_load_b32  v11,      v28, s[12:13]
  global_load_b32  v31,      v28, s[14:15]
  global_load_b64  v[20:21], v29, s[8:9]
  global_load_b64  v[22:23], v29, s[10:11]
  global_load_b64  v[24:25], v29, s[12:13]
  global_load_b64  v[26:27], v29, s[14:15]
)ASM";
        const int hvgpr[4] = { 9, 10, 11, 31 };
        const int wwait[4] = { 3, 2, 1, 0 };
        for (int st = 0; st < 4; ++st) {
            int hv = hvgpr[st];
            int q0 = 20 + st * 2;
            int q1 = q0 + 1;
            char buf[3072];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  ds_bpermute_b32   v32, v42, v%d\n"
                "  ds_bpermute_b32   v28, v43, v%d\n"
                "  ds_bpermute_b32   v29, v44, v%d\n"
                "  ds_bpermute_b32   v30, v45, v%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v33, 16, v32\n"
                "  v_and_b32_e32     v32, 0xffff, v32\n"
                "  v_cvt_f32_f16_e32 v32, v32\n"
                "  v_cvt_f32_f16_e32 v33, v33\n"
                "  v_lshrrev_b32_e32 v28, v6, v28\n"
                "  v_lshrrev_b32_e32 v29, v6, v29\n"
                "  v_lshrrev_b32_e32 v30, v6, v30\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v7\n"
                "  v_and_b32_e32     v34, 63, v28\n"
                "  v_and_b32_e32     v35, 63, v29\n"
                "  v_bfe_u32         v36, v28, 8, 6\n"
                "  v_bfe_u32         v37, v29, 8, 6\n"
                "  v_and_b32_e32     v38, 15, v30\n"
                "  v_bfe_u32         v39, v28, 6, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
                "  v_bfe_u32         v38, v30, 4, 4\n"
                "  v_bfe_u32         v39, v29, 6, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
                "  v_bfe_u32         v38, v30, 8, 4\n"
                "  v_bfe_u32         v39, v28, 14, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
                "  v_bfe_u32         v38, v30, 12, 4\n"
                "  v_bfe_u32         v39, v29, 14, 2\n"
                "  v_lshl_or_b32     v38, v39, 4, v38\n"
                "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v34, v34\n"
                "  v_cvt_f32_u32_e32 v35, v35\n"
                "  v_cvt_f32_u32_e32 v36, v36\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_mul_f32_e32     v34, v32, v34\n"
                "  v_mul_f32_e32     v35, v33, v35\n"
                "  v_mul_f32_e32     v36, v32, v36\n"
                "  v_mul_f32_e32     v37, v33, v37\n"
                "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n"
                "  v_dot4_i32_iu8    v28, v38, v12, 0   neg_lo:[0,1,0]\n"
                "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n"
                "  v_dot4_i32_iu8    v28, v38, v13, v28 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v28, v28\n"
                "  v_mul_f32_e32     v34, v34, v16\n"
                "  v_fmac_f32_e32    v%d, v34, v28\n"
                "  v_lshrrev_b32_e32 v38, 4, v%d\n"
                "  v_and_b32_e32     v38, 0x0f0f0f0f, v38\n"
                "  v_dot4_i32_iu8    v29, v38, v14, 0   neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v38, 4, v%d\n"
                "  v_and_b32_e32     v38, 0x0f0f0f0f, v38\n"
                "  v_dot4_i32_iu8    v29, v38, v15, v29 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v29, v29\n"
                "  v_mul_f32_e32     v36, v36, v18\n"
                "  v_fmac_f32_e32    v%d, v36, v29\n"
                "  v_mul_f32_e32     v35, v35, v17\n"
                "  v_fmac_f32_e32    v35, v37, v19\n"
                "  v_add_f32_e32     v35, v35, v35\n"
                "  v_sub_f32_e32     v%d, v%d, v35\n",
                wwait[st], hv, hv, hv, hv,
                q0, q1, st + 1, q0, q1, st + 1, st + 1, st + 1);
            s += buf;
        }
        s += R"ASM(  s_add_u32 s40, s40, 144
  s_add_u32 s41, s41, 384
  s_add_u32 s26, s26, 1
  s_branch .Lhcupq4_loop

.Lhcupq4_red:
)ASM";
        static const char * kSwiz4[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        s += R"ASM(  v_and_b32_e32    v32, 15, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v32
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq4_pnext
  v_add_nc_u32_e32 v36, s27, v46
  v_cmp_gt_u32_e32 vcc_lo, s17, v36
  s_and_b32        exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Lhcupq4_pnext
  v_lshlrev_b32_e32 v32, 2, v46
  v_add_nc_u32_e32  v33, s20, v32
  v_add_nc_u32_e32  v34, s20, v33
  v_add_nc_u32_e32  v35, s20, v34
  global_load_b32 v20, v32, s[28:29]
  global_load_b32 v21, v33, s[28:29]
  global_load_b32 v22, v34, s[28:29]
  global_load_b32 v23, v35, s[28:29]
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v1, v1, v20
  v_fmac_f32_e32 v1, v2, v21
  v_fmac_f32_e32 v1, v3, v22
  v_fmac_f32_e32 v1, v4, v23
  v_mul_f32_e32  v1, s23, v1
  global_store_b32 v32, v1, s[30:31]
.Lhcupq4_pnext:
  s_mov_b32  exec_lo, s24
  s_add_u32  s27, s27, 2
  s_add_u32  s8,  s8,  s38
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s38
  s_addc_u32 s11, s11, 0
  s_add_u32  s12, s12, s38
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s38
  s_addc_u32 s15, s15, 0
  s_add_u32  s28, s28, 8
  s_addc_u32 s29, s29, 0
  s_add_u32  s30, s30, 8
  s_addc_u32 s31, s31, 0
  s_add_u32  s37, s37, 1
  s_branch .Lhcupq4_ploop
.Lhcupq4_exit:
  s_endpgm
.end_kernel
)ASM";
    }

    // 18b1. hc_up_pre_q4_K_q8_dp4a: Batch T9D WG=256 mega-kernel (M=1, K=256, n_embd % 16 == 0)!
    //       WG=256 (8 waves x 2 cols = 16 consecutive cols/WG, ZERO ploop!), LDS=448 B (384 B lo_q8 + 64 B mixed).
    //       1) All 256 threads (16 half-waves of 16) quantize 1 float each of lo[256] -> lds[0..383] in 1 shot!
    //       2) All 8 waves compute 2 cols each (1,024 waves = 25.6 waves/CU on n_embd=2048!) via 16-lane b128 Q4_K!
    //       3) Wave 0 emits inline Q8_16 block of mixed[c0..c0+15] (when q8_va != 0).
    {
        s += R"ASM(
.kernel hc_up_pre_q4_K_q8_dp4a
  .workgroup_id x
  .vgprs 60
  .sgprs 48
  .lds 448
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va[8:9], lo_va[10:11] (F32!)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_va[16:17], n_embd(18), w_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1(20), scale(21), pad0(22), pad1(23)
  s_waitcnt lgkmcnt(0)

  ; Phase 1: All 256 threads (16 half-waves of 16) quantize lo[0..255] -> lds[0..383] in 1 shot!
  v_lshlrev_b32_e32 v3, 2, v0             ; tid * 4 (0..1020 B)
  global_load_b32   v4, v3, s[10:11]      ; lo[tid]

  s_mov_b64    s[42:43], s[16:17]         ; q8_va
  s_mov_b32    s17, s18                   ; n_embd
  s_mov_b32    s18, s19                   ; w_nb1 (144)
  s_mov_b32    s23, s21                   ; scale (0.25f)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..7)
  v_readfirstlane_b32 s39, v1             ; wave_id in SGPR s39
  v_lshrrev_b32_e32 v1, 4, v0             ; blk = tid >> 4 (0..15)
  v_and_b32_e32     v2, 15, v0            ; elem = tid & 15 (0..15)
  v_mul_lo_u32      v14, v1, 24           ; lds_blk = blk * 24 (0..360)

  s_waitcnt vmcnt(0)
  v_and_b32_e32 v5, 0x7fffffff, v4        ; amax
  v_mov_b32_e32 v6, v4                    ; sum
)ASM";
        static const char * kSwizQ[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += R"ASM(  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6
  v_mul_f32_e32     v8,  v4, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8

  ds_swizzle_b32 v9,  v8 offset:0x041f
  ds_swizzle_b32 v10, v8 offset:0x081f
  ds_swizzle_b32 v11, v8 offset:0x0c1f
  s_waitcnt lgkmcnt(0)

  v_and_b32_e32     v15, 3, v2
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s24, vcc_lo
  v_lshl_or_b32     v8, v9,  8,  v8
  v_lshl_or_b32     v8, v10, 16, v8
  v_lshl_or_b32     v8, v11, 24, v8
  v_add_nc_u32_e32  v15, v14, v2
  ds_store_b32      v15, v8
  s_mov_b32         exec_lo, s24

  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s24, vcc_lo
  ds_store_b64      v14, v[12:13] offset:16
  s_mov_b32         exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Phase 2: Each of 8 waves computes 2 columns (c0 = wg_x*16 + wave_id*2), ZERO loop!
  v_and_b32_e32     v0,  31, v0           ; lane (0..31)
  s_lshl_b32        s27, s2,  4           ; wg_x * 16
  s_lshl_b32        s24, s39, 1           ; wave_id * 2
  s_add_u32         s27, s27, s24         ; c0 = wg_x*16 + wave_id*2

  ; xn_col0 = xn_va + c0 * 4 -> s[28:29]
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25

  ; dst_ptr0 = dst_va + c0 * 4 -> s[30:31]
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25

  ; 4 stream weight row pointers for c0: s[8:9], s[10:11], s[12:13], s[14:15]
  s_mul_i32    s24, s27, s18
  s_mul_hi_u32 s25, s27, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s17, s18
  s_mul_hi_u32 s25, s17, s18
  s_add_u32    s10, s8,  s24
  s_addc_u32   s11, s9,  s25
  s_add_u32    s12, s10, s24
  s_addc_u32   s13, s11, s25
  s_add_u32    s14, s12, s24
  s_addc_u32   s15, s13, s25

  ; 16-lane global_load_b128 lane mapping: hw=0 -> col c0, hw=1 -> col c0+1
  v_lshrrev_b32_e32 v56, 4,  v0           ; hw  = lane >> 4 (0 or 1)
  v_and_b32_e32     v19, 15, v0           ; l16 = lane & 15 (0..15)
  v_lshrrev_b32_e32 v28, 1,  v19          ; sub = l16 >> 1  (0..7)
  v_and_b32_e32     v29, 1,  v19          ; half = l16 & 1  (0 or 1)
  v_lshrrev_b32_e32 v30, 1,  v28          ; g   = sub >> 1  (0..3)
  v_and_b32_e32     v31, 1,  v28
  v_lshlrev_b32_e32 v31, 2,  v31          ; nibble_sh
  v_and_b32_e32     v9,  3,  v28
  v_lshlrev_b32_e32 v9,  3,  v9           ; sh8
  v_lshrrev_b32_e32 v20, 2,  v28
  v_lshl_add_u32    v10, v20, 1, v9       ; sh8h
  v_lshl_add_u32    v11, v20, 2, v9       ; sh8m
  v_mul_lo_u32      v5,  v19, 24          ; LDS x_qs_off = l16 * 24
  v_add_nc_u32_e32  v6,  16,  v5          ; LDS x_ds_off = l16 * 24 + 16
  v_mul_lo_u32      v7,  v56, s18         ; hdr_off = hw * w_nb1
  v_lshlrev_b32_e32 v30, 5,  v30
  v_lshlrev_b32_e32 v29, 4,  v29
  v_add_nc_u32_e32  v8,  16, v30
  v_add_nc_u32_e32  v8,  v8, v29
  v_add_nc_u32_e32  v8,  v7, v8           ; qs_off

  ; Issue all 8 global_load_b128 weights IN PARALLEL with LDS lo_q8 loads!
  global_load_b128 v[20:23], v7, s[8:9]
  global_load_b128 v[24:27], v8, s[8:9]
  global_load_b128 v[32:35], v7, s[10:11]
  global_load_b128 v[36:39], v8, s[10:11]
  global_load_b128 v[40:43], v7, s[12:13]
  global_load_b128 v[44:47], v8, s[12:13]
  global_load_b128 v[48:51], v7, s[14:15]
  global_load_b128 v[52:55], v8, s[14:15]
  ds_load_b64  v[12:13], v5
  ds_load_b64  v[14:15], v5 offset:8
  ds_load_b64  v[16:17], v6
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v17, 0xc0800000, v17

  s_mov_b32     vcc_lo, 0x00ff00ff
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
)ASM";
        const int hbase[4] = { 20, 32, 40, 48 };
        const int qbase[4] = { 24, 36, 44, 52 };
        const int wwait[4] = { 6,  4,  2,  0 };
        for (int st = 0; st < 4; ++st) {
            int h = hbase[st], q = qbase[st];
            char buf[2048];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cndmask_b32_e32 v18, v%d, v%d, vcc_lo\n"
                "  v_cndmask_b32_e32 v19, v%d, v%d, vcc_lo\n"
                "  v_lshrrev_b32_e32 v18, v9,  v18\n"
                "  v_lshrrev_b32_e32 v19, v11, v19\n"
                "  v_and_b32_e32     v18, 15,  v18\n"
                "  v_and_b32_e32     v19, 15,  v19\n"
                "  v_lshrrev_b32_e32 v28, v10, v%d\n"
                "  v_lshrrev_b32_e32 v29, v10, v%d\n"
                "  v_and_b32_e32     v28, 48,  v28\n"
                "  v_and_b32_e32     v29, 48,  v29\n"
                "  v_or_b32_e32      v18, v18, v28\n"
                "  v_or_b32_e32      v19, v19, v29\n"
                "  v_cvt_f32_u32_e32 v18, v18\n"
                "  v_cvt_f32_u32_e32 v19, v19\n"
                "  v_lshrrev_b32_e32 v28, 16,  v%d\n"
                "  v_and_b32_e32     v29, 0xffff, v%d\n"
                "  v_cvt_f32_f16_e32 v29, v29\n"
                "  v_cvt_f32_f16_e32 v28, v28\n"
                "  v_mul_f32_e32     v18, v29, v18\n"
                "  v_mul_f32_e32     v19, v28, v19\n"
                "  v_mul_f32_e32     v18, v18, v16\n"
                "  v_fmac_f32_e32    v%d, v19, v17\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v12, 0   neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v13, v30 neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v14, v30 neg_lo:[0,1,0]\n"
                "  v_lshrrev_b32_e32 v28, v31, v%d\n"
                "  v_and_b32_e32     v28, 0x0f0f0f0f, v28\n"
                "  v_dot4_i32_iu8    v30, v28, v15, v30 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v30, v30\n"
                "  v_fmac_f32_e32    v%d, v18, v30\n",
                wwait[st], h + 3, h + 1, h + 3, h + 2,
                h + 1, h + 2, h, h, st + 1,
                q, q + 1, q + 2, q + 3, st + 1);
            s += buf;
        }
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        s += R"ASM(  v_and_b32_e32    v32, 15, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v32
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq4q8_st_done
  v_lshlrev_b32_e32 v32, 2, v56
  v_add_nc_u32_e32  v33, s20, v32
  v_add_nc_u32_e32  v34, s20, v33
  v_add_nc_u32_e32  v35, s20, v34
  global_load_b32 v20, v32, s[28:29]
  global_load_b32 v21, v33, s[28:29]
  global_load_b32 v22, v34, s[28:29]
  global_load_b32 v23, v35, s[28:29]
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v1, v1, v20
  v_fmac_f32_e32 v1, v2, v21
  v_fmac_f32_e32 v1, v3, v22
  v_fmac_f32_e32 v1, v4, v23
  v_mul_f32_e32  v1, s23, v1
  global_store_b32 v32, v1, s[30:31]
  ; Stash in LDS[384 + (wave_id*2 + hw)*4] for inline Q8_16 emission
  s_lshl_b32        s25, s39, 1
  v_add_nc_u32_e32  v36, s25, v56
  v_lshlrev_b32_e32 v36, 2,   v36
  ds_store_b32      v36, v1   offset:384
.Lhcupq4q8_st_done:
  s_mov_b32  exec_lo, s24

.Lhcupq4q8_q8out:
  ; Phase 3: If q8_va != 0, wave 0 lanes 0..15 emit 24-byte Q8_16 block for mixed[wg_x*16..wg_x*16+15]!
  s_or_b32     s24, s42, s43
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lhcupq4q8_exit
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc0 .Lhcupq4q8_exit
  s_mov_b32    exec_lo, 0x0000ffff        ; lanes 0..15 only!
  v_lshlrev_b32_e32 v3, 2, v0
  ds_load_b32  v4, v3 offset:384
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v5, 0x7fffffff, v4
  v_mov_b32_e32 v6, v4
)ASM";
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwizQ[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += R"ASM(  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6
  v_mul_f32_e32     v8,  v4, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8
  ds_swizzle_b32    v9,  v8 offset:0x041f
  ds_swizzle_b32    v10, v8 offset:0x081f
  ds_swizzle_b32    v11, v8 offset:0x0c1f
  s_waitcnt lgkmcnt(0)
  s_mul_i32         s24, s2, 24           ; wg_x * 24
  v_mov_b32_e32     v14, s24
  v_and_b32_e32     v15, 3, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s25, vcc_lo
  v_lshl_or_b32     v8,  v9,  8,  v8
  v_lshl_or_b32     v8,  v10, 16, v8
  v_lshl_or_b32     v8,  v11, 24, v8
  v_add_nc_u32_e32  v15, v14, v0
  global_store_b32  v15, v8, s[42:43]
  s_mov_b32         exec_lo, s25
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  global_store_b64  v14, v[12:13], s[42:43] offset:16
  s_mov_b32         exec_lo, s25
.Lhcupq4q8_exit:
  s_endpgm
.end_kernel
)ASM";
    }

    // 18b2. hc_up_pre_q4_K_m4_dp4a: M=2..8 16-lane b64, 2 columns/wave, up to 4 tokens sharing w_up!
    //       Uses ka_hc_up_pre_q8_0_m4_t (72 B) with lo_va = Q8_16(lo), K_blk = K / 256.
    //       Grid = { ceil(n_embd/2), ceil(nt/4), 1 }, WG = { 32, 1, 1 }, LDS = 0.
    {
        s += R"ASM(
.kernel hc_up_pre_q4_K_m4_dp4a
  .workgroup_id x y
  .vgprs 64
  .sgprs 52
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 32
  .arg by_value 0 72

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_q8_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_sb, n_embd, w_nb1, lo_q8_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_load_b32  s48,      s[0:1], 0x40      ; nt
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s27, s2, 1                 ; c0 = wg_x * 2
  s_cmp_ge_u32 s27, s17
  s_cbranch_scc1 .Lhcupq4m_exit
  s_lshl_b32   s49, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s49, s48
  s_cbranch_scc1 .Lhcupq4m_exit
  s_sub_u32    s45, s48, s49              ; m_rem = nt - m0

  ; 4 token lo_q8 pointers: s[34:35], s[36:37], s[38:39], s[40:41]
  s_sub_u32    s50, s48, 1
  s_add_u32    s24, s49, 1
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s36, s10, s25
  s_addc_u32   s37, s11, s26
  s_add_u32    s24, s49, 2
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s38, s10, s25
  s_addc_u32   s39, s11, s26
  s_add_u32    s24, s49, 3
  s_min_u32    s24, s24, s50
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s40, s10, s25
  s_addc_u32   s41, s11, s26
  s_mul_i32    s25, s49, s19
  s_mul_hi_u32 s26, s49, s19
  s_add_u32    s34, s10, s25
  s_addc_u32   s35, s11, s26

  ; xn_col0 = xn_va + m0 * xn_nb2 + c0 * 4 -> s[28:29]
  s_mul_i32    s24, s49, s21
  s_mul_hi_u32 s25, s49, s21
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s28, s28, s24
  s_addc_u32   s29, s29, s25

  ; dst_ptr0 = dst_va + m0 * dst_nb1 + c0 * 4 -> s[30:31]
  s_mul_i32    s24, s49, s22
  s_mul_hi_u32 s25, s49, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  ; w_row(c0) -> s[8:9], stream stride = n_embd * w_nb1 -> s[42:43]
  s_mul_i32    s24, s27, s18
  s_mul_hi_u32 s25, s27, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s42, s17, s18
  s_mul_hi_u32 s43, s17, s18

  ; delta_w = (c0 + 1 < n_embd) ? w_nb1 : 0 -> s46
  s_add_u32    s24, s27, 1
  s_cmp_lt_u32 s24, s17
  s_cselect_b32 s46, s18, 0

  ; 16-lane b64 base offsets (saved in v[56:59] to reset each stream!)
  v_lshrrev_b32_e32 v46, 4,  v0           ; hw
  v_and_b32_e32     v42, 15, v0           ; l16
  v_lshrrev_b32_e32 v7,  2,  v42          ; g
  v_and_b32_e32     v6,  1,  v7
  v_lshlrev_b32_e32 v6,  4,  v6           ; sh
  v_and_b32_e32     v43, 3,  v42          ; sub
  v_lshrrev_b32_e32 v44, 1,  v43
  v_lshlrev_b32_e32 v45, 2,  v7
  v_add_nc_u32_e32  v44, v45, v44
  v_mul_lo_u32      v44, v44, 24
  v_and_b32_e32     v45, 1,  v43
  v_lshlrev_b32_e32 v45, 3,  v45
  v_add_nc_u32_e32  v56, v44, v45         ; base x_lo_qs_off
  v_add_nc_u32_e32  v57, 16,  v44         ; base x_lo_ds_off
  v_mul_lo_u32      v45, v46, s46
  v_lshlrev_b32_e32 v58, 2,  v43
  v_add_nc_u32_e32  v58, v45, v58         ; base hdr_off
  v_lshlrev_b32_e32 v59, 3,  v42
  v_add_nc_u32_e32  v59, 16, v59
  v_add_nc_u32_e32  v59, v45, v59         ; base qs_off
  v_lshlrev_b32_e32 v42, 6,  v46
  v_add_nc_u32_e32  v43, 4,  v42
  v_add_nc_u32_e32  v44, 8,  v42
  v_add_nc_u32_e32  v45, 12, v42

  ; Per-token stream sums in v[60:63]
  v_mov_b32_e32 v60, 0
  v_mov_b32_e32 v61, 0
  v_mov_b32_e32 v62, 0
  v_mov_b32_e32 v63, 0

  s_mov_b32 s44, 0
.Lhcupq4m_st:
  s_cmp_lt_u32 s44, 4
  s_cbranch_scc0 .Lhcupq4m_store
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  v_mov_b32_e32 v3,  0
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  v56
  v_mov_b32_e32 v40, v57
  v_mov_b32_e32 v41, v58
  v_mov_b32_e32 v8,  v59
  s_mov_b32     s26, 0

.Lhcupq4m_kloop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lhcupq4m_red
  global_load_b32  v9,       v41, s[8:9]
  global_load_b64  v[20:21], v8,  s[8:9]
  global_load_b64  v[12:13], v5,  s[34:35]
  global_load_b64  v[14:15], v5,  s[34:35] offset:48
  global_load_b64  v[16:17], v40, s[34:35]
  global_load_b64  v[18:19], v40, s[34:35] offset:48
  s_waitcnt vmcnt(4)
  ds_bpermute_b32   v32, v42, v9
  ds_bpermute_b32   v28, v43, v9
  ds_bpermute_b32   v29, v44, v9
  ds_bpermute_b32   v30, v45, v9
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v33, 16, v32
  v_and_b32_e32     v32, 0xffff, v32
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v33, v33
  v_lshrrev_b32_e32 v28, v6, v28
  v_lshrrev_b32_e32 v29, v6, v29
  v_lshrrev_b32_e32 v30, v6, v30
  v_cmp_gt_u32_e32  vcc_lo, 2, v7
  v_and_b32_e32     v34, 63, v28
  v_and_b32_e32     v35, 63, v29
  v_bfe_u32         v36, v28, 8, 6
  v_bfe_u32         v37, v29, 8, 6
  v_and_b32_e32     v38, 15, v30
  v_bfe_u32         v39, v28, 6, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v34, v38, v34, vcc_lo
  v_bfe_u32         v38, v30, 4, 4
  v_bfe_u32         v39, v29, 6, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v35, v38, v35, vcc_lo
  v_bfe_u32         v38, v30, 8, 4
  v_bfe_u32         v39, v28, 14, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v36, v38, v36, vcc_lo
  v_bfe_u32         v38, v30, 12, 4
  v_bfe_u32         v39, v29, 14, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v37, v38, v37, vcc_lo
  v_cvt_f32_u32_e32 v34, v34
  v_cvt_f32_u32_e32 v35, v35
  v_cvt_f32_u32_e32 v36, v36
  v_cvt_f32_u32_e32 v37, v37
  v_mul_f32_e32     v34, v32, v34
  v_mul_f32_e32     v35, v33, v35
  v_mul_f32_e32     v36, v32, v36
  v_mul_f32_e32     v37, v33, v37
  v_and_b32_e32     v22, 0x0f0f0f0f, v20
  v_and_b32_e32     v23, 0x0f0f0f0f, v21
  v_lshrrev_b32_e32 v24, 4, v20
  v_and_b32_e32     v24, 0x0f0f0f0f, v24
  v_lshrrev_b32_e32 v25, 4, v21
  v_and_b32_e32     v25, 0x0f0f0f0f, v25
)ASM";
        const char * loreg[4] = { "s[34:35]", "s[36:37]", "s[38:39]", "s[40:41]" };
        auto emit_up_dot = [&](int cur, int t) {
            char dbuf[768];
            std::snprintf(dbuf, sizeof(dbuf),
                "  v_dot4_i32_iu8    v28, v22, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_dot4_i32_iu8    v28, v23, v%d, v28 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v28, v28\n"
                "  v_mul_f32_e32     v38, v34, v%d\n"
                "  v_fmac_f32_e32    v%d, v38, v28\n"
                "  v_dot4_i32_iu8    v29, v24, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_dot4_i32_iu8    v29, v25, v%d, v29 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v29, v29\n"
                "  v_mul_f32_e32     v38, v36, v%d\n"
                "  v_fmac_f32_e32    v%d, v38, v29\n"
                "  v_mul_f32_e32     v38, v35, v%d\n"
                "  v_fmac_f32_e32    v38, v37, v%d\n"
                "  v_add_f32_e32     v38, v38, v38\n"
                "  v_sub_f32_e32     v%d, v%d, v38\n",
                cur, cur + 1, cur + 4, t + 1,
                cur + 2, cur + 3, cur + 6, t + 1,
                cur + 5, cur + 7, t + 1, t + 1);
            s += dbuf;
        };
        for (int t = 0; t < 4; ++t) {
            const int cur = (t & 1) ? 48 : 12;
            const int nxt = (t & 1) ? 12 : 48;
            if (t < 3) {
                char pbuf[512];
                std::snprintf(pbuf, sizeof(pbuf),
                    "  s_cmp_le_u32 s45, %d\n"
                    "  s_cbranch_scc1 .Lhcupq4m_t%d_last\n"
                    "  global_load_b64  v[%d:%d], v5,  %s\n"
                    "  global_load_b64  v[%d:%d], v5,  %s offset:48\n"
                    "  global_load_b64  v[%d:%d], v40, %s\n"
                    "  global_load_b64  v[%d:%d], v40, %s offset:48\n"
                    "  s_waitcnt vmcnt(4)\n",
                    t + 1, t,
                    nxt, nxt + 1, loreg[t + 1], nxt + 2, nxt + 3, loreg[t + 1],
                    nxt + 4, nxt + 5, loreg[t + 1], nxt + 6, nxt + 7, loreg[t + 1]);
                s += pbuf;
                emit_up_dot(cur, t);
                s += "  s_branch .Lhcupq4m_t" + std::to_string(t) + "_next\n"
                     ".Lhcupq4m_t" + std::to_string(t) + "_last:\n"
                     "  s_waitcnt vmcnt(0)\n";
                emit_up_dot(cur, t);
                s += "  s_branch .Lhcupq4m_kadv\n"
                     ".Lhcupq4m_t" + std::to_string(t) + "_next:\n";
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_up_dot(cur, t);
            }
        }
        s += R"ASM(.Lhcupq4m_kadv:
  v_add_nc_u32_e32 v5,  384, v5
  v_add_nc_u32_e32 v40, 384, v40
  v_add_nc_u32_e32 v41, 144, v41
  v_add_nc_u32_e32 v8,  144, v8
  s_add_u32        s26, s26, 1
  s_branch .Lhcupq4m_kloop

.Lhcupq4m_red:
)ASM";
        static const char * kSwiz4[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwiz4[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
            s += "  v_add_f32_e32 v2, v2, v33\n";
            s += "  v_add_f32_e32 v3, v3, v34\n";
            s += "  v_add_f32_e32 v4, v4, v35\n";
        }
        s += R"ASM(  v_and_b32_e32    v32, 15, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v32
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq4m_stnext
  v_add_nc_u32_e32 v36, s27, v46
  v_cmp_gt_u32_e32 vcc_lo, s17, v36
  s_and_b32        exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Lhcupq4m_stnext
  v_lshlrev_b32_e32 v32, 2, v46
)ASM";
        for (int t = 0; t < 4; ++t) {
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                "%s"
                "  global_load_b32 v12, v32, s[28:29]\n"
                "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v%d, v%d\n"
                "  v_add_f32_e32 v%d, 1.0, v%d\n"
                "  v_rcp_f32_e32 v%d, v%d\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32 v%d, v%d, v12\n"
                "  v_add_nc_u32_e32 v32, s21, v32\n",
                (t == 0) ? "" : ("  s_cmp_lt_u32 s45, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lhcupq4m_stnext\n").c_str(),
                1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 60 + t, 1 + t);
            s += buf;
        }
        s += R"ASM(.Lhcupq4m_stnext:
  s_mov_b32 exec_lo, s24
  s_add_u32  s8,  s8,  s42
  s_addc_u32 s9,  s9,  s43
  s_add_u32  s28, s28, s20
  s_addc_u32 s29, s29, 0
  s_add_u32  s44, s44, 1
  s_branch .Lhcupq4m_st

.Lhcupq4m_store:
  v_and_b32_e32    v32, 15, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v32
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq4m_exit
  v_add_nc_u32_e32 v36, s27, v46
  v_cmp_gt_u32_e32 vcc_lo, s17, v36
  s_and_b32        exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Lhcupq4m_exit
  v_lshlrev_b32_e32 v32, 2, v46
)ASM";
        for (int t = 0; t < 4; ++t) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "%s"
                "  v_mul_f32_e32 v%d, s23, v%d\n"
                "  global_store_b32 v32, v%d, s[30:31]\n"
                "  s_add_u32  s30, s30, s22\n"
                "  s_addc_u32 s31, s31, 0\n",
                (t == 0) ? "" : ("  s_cmp_lt_u32 s45, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lhcupq4m_exit\n").c_str(),
                60 + t, 60 + t, 60 + t);
            s += buf;
        }
        s += ".Lhcupq4m_exit:\n  s_endpgm\n.end_kernel\n";
    }

    // 18b3. hc_up_pre_q4_K_m8_dp4a: M=5..8 16-lane b64, 2 columns/wave, up to 8 tokens sharing w_up!
    //       Uses ka_hc_up_pre_q8_0_m4_t (72 B) with lo_va = Q8_16(lo), K_blk = K / 256.
    //       Grid = { ceil(n_embd/2), ceil(nt/8), 1 }, WG = { 32, 1, 1 }, LDS = 0.
    {
        s += R"ASM(
.kernel hc_up_pre_q4_K_m8_dp4a
  .workgroup_id x y
  .vgprs 76
  .sgprs 68
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 32
  .arg by_value 0 72

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va, lo_q8_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_sb, n_embd, w_nb1, lo_q8_nb1
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1, xn_nb2, dst_nb1, scale
  s_load_b32  s48,      s[0:1], 0x40      ; nt
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s27, s2, 1                 ; c0 = wg_x * 2
  s_cmp_ge_u32 s27, s17
  s_cbranch_scc1 .Lhcupq4m8_exit
  s_lshl_b32   s49, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s49, s48
  s_cbranch_scc1 .Lhcupq4m8_exit
  s_sub_u32    s45, s48, s49              ; m_rem = nt - m0

  ; 8 token lo_q8 pointers
  s_sub_u32    s50, s48, 1
)ASM";
        const int lod[7] = { 36, 38, 40, 52, 54, 56, 58 };
        for (int t = 1; t <= 7; ++t) {
            char lb[384];
            std::snprintf(lb, sizeof(lb),
                "  s_add_u32    s24, s49, %d\n"
                "  s_min_u32    s24, s24, s50\n"
                "  s_mul_i32    s25, s24, s19\n"
                "  s_mul_hi_u32 s26, s24, s19\n"
                "  s_add_u32    s%d, s10, s25\n"
                "  s_addc_u32   s%d, s11, s26\n",
                t, lod[t - 1], lod[t - 1] + 1);
            s += lb;
        }
        s += R"ASM(  s_mul_i32    s25, s49, s19
  s_mul_hi_u32 s26, s49, s19
  s_add_u32    s34, s10, s25
  s_addc_u32   s35, s11, s26

  ; xn_col0 = xn_va + m0 * xn_nb2 + c0 * 4 -> s[28:29]
  s_mul_i32    s24, s49, s21
  s_mul_hi_u32 s25, s49, s21
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s28, s28, s24
  s_addc_u32   s29, s29, s25

  ; dst_ptr0 = dst_va + m0 * dst_nb1 + c0 * 4 -> s[30:31]
  s_mul_i32    s24, s49, s22
  s_mul_hi_u32 s25, s49, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  ; w_row(c0) -> s[8:9], stream stride = n_embd * w_nb1 -> s[42:43]
  s_mul_i32    s24, s27, s18
  s_mul_hi_u32 s25, s27, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s42, s17, s18
  s_mul_hi_u32 s43, s17, s18

  ; delta_w = (c0 + 1 < n_embd) ? w_nb1 : 0 -> s46
  s_add_u32    s24, s27, 1
  s_cmp_lt_u32 s24, s17
  s_cselect_b32 s46, s18, 0

  v_lshrrev_b32_e32 v46, 4,  v0           ; hw
  v_and_b32_e32     v42, 15, v0           ; l16
  v_lshrrev_b32_e32 v70, 2,  v42          ; g
  v_and_b32_e32     v69, 1,  v70
  v_lshlrev_b32_e32 v69, 4,  v69          ; sh
  v_and_b32_e32     v43, 3,  v42          ; sub
  v_lshrrev_b32_e32 v44, 1,  v43
  v_lshlrev_b32_e32 v45, 2,  v70
  v_add_nc_u32_e32  v44, v45, v44
  v_mul_lo_u32      v44, v44, 24
  v_and_b32_e32     v45, 1,  v43
  v_lshlrev_b32_e32 v45, 3,  v45
  v_add_nc_u32_e32  v56, v44, v45         ; base x_lo_qs_off
  v_add_nc_u32_e32  v57, 16,  v44         ; base x_lo_ds_off
  v_mul_lo_u32      v45, v46, s46
  v_lshlrev_b32_e32 v58, 2,  v43
  v_add_nc_u32_e32  v58, v45, v58         ; base hdr_off
  v_lshlrev_b32_e32 v59, 3,  v42
  v_add_nc_u32_e32  v59, 16, v59
  v_add_nc_u32_e32  v59, v45, v59         ; base qs_off
  v_lshlrev_b32_e32 v42, 6,  v46
  v_add_nc_u32_e32  v43, 4,  v42
  v_add_nc_u32_e32  v44, 8,  v42
  v_add_nc_u32_e32  v45, 12, v42

  ; Per-token stream sums in v[60:67]
  v_mov_b32_e32 v60, 0
  v_mov_b32_e32 v61, 0
  v_mov_b32_e32 v62, 0
  v_mov_b32_e32 v63, 0
  v_mov_b32_e32 v64, 0
  v_mov_b32_e32 v65, 0
  v_mov_b32_e32 v66, 0
  v_mov_b32_e32 v67, 0

  s_mov_b32 s44, 0
.Lhcupq4m8_st:
  s_cmp_lt_u32 s44, 4
  s_cbranch_scc0 .Lhcupq4m8_store
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  v_mov_b32_e32 v3,  0
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v68, v56
  v_mov_b32_e32 v40, v57
  v_mov_b32_e32 v41, v58
  v_mov_b32_e32 v71, v59
  s_mov_b32     s26, 0

.Lhcupq4m8_kloop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 .Lhcupq4m8_red
  global_load_b32  v72,      v41, s[8:9]
  global_load_b64  v[20:21], v71, s[8:9]
  global_load_b64  v[12:13], v68, s[34:35]
  global_load_b64  v[14:15], v68, s[34:35] offset:48
  global_load_b64  v[16:17], v40, s[34:35]
  global_load_b64  v[18:19], v40, s[34:35] offset:48
  s_waitcnt vmcnt(4)
  ds_bpermute_b32   v32, v42, v72
  ds_bpermute_b32   v28, v43, v72
  ds_bpermute_b32   v29, v44, v72
  ds_bpermute_b32   v30, v45, v72
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v33, 16, v32
  v_and_b32_e32     v32, 0xffff, v32
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v33, v33
  v_lshrrev_b32_e32 v28, v69, v28
  v_lshrrev_b32_e32 v29, v69, v29
  v_lshrrev_b32_e32 v30, v69, v30
  v_cmp_gt_u32_e32  vcc_lo, 2, v70
  v_and_b32_e32     v34, 63, v28
  v_and_b32_e32     v35, 63, v29
  v_bfe_u32         v36, v28, 8, 6
  v_bfe_u32         v37, v29, 8, 6
  v_and_b32_e32     v38, 15, v30
  v_bfe_u32         v39, v28, 6, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v34, v38, v34, vcc_lo
  v_bfe_u32         v38, v30, 4, 4
  v_bfe_u32         v39, v29, 6, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v35, v38, v35, vcc_lo
  v_bfe_u32         v38, v30, 8, 4
  v_bfe_u32         v39, v28, 14, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v36, v38, v36, vcc_lo
  v_bfe_u32         v38, v30, 12, 4
  v_bfe_u32         v39, v29, 14, 2
  v_lshl_or_b32     v38, v39, 4, v38
  v_cndmask_b32_e32 v37, v38, v37, vcc_lo
  v_cvt_f32_u32_e32 v34, v34
  v_cvt_f32_u32_e32 v35, v35
  v_cvt_f32_u32_e32 v36, v36
  v_cvt_f32_u32_e32 v37, v37
  v_mul_f32_e32     v34, v32, v34
  v_mul_f32_e32     v35, v33, v35
  v_mul_f32_e32     v36, v32, v36
  v_mul_f32_e32     v37, v33, v37
  v_and_b32_e32     v22, 0x0f0f0f0f, v20
  v_and_b32_e32     v23, 0x0f0f0f0f, v21
  v_lshrrev_b32_e32 v24, 4, v20
  v_and_b32_e32     v24, 0x0f0f0f0f, v24
  v_lshrrev_b32_e32 v25, 4, v21
  v_and_b32_e32     v25, 0x0f0f0f0f, v25
)ASM";
        const char * loreg8[8] = { "s[34:35]", "s[36:37]", "s[38:39]", "s[40:41]",
                                   "s[52:53]", "s[54:55]", "s[56:57]", "s[58:59]" };
        auto emit_up_dot8 = [&](int cur, int t) {
            char dbuf[768];
            std::snprintf(dbuf, sizeof(dbuf),
                "  v_dot4_i32_iu8    v28, v22, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_dot4_i32_iu8    v28, v23, v%d, v28 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v28, v28\n"
                "  v_mul_f32_e32     v38, v34, v%d\n"
                "  v_fmac_f32_e32    v%d, v38, v28\n"
                "  v_dot4_i32_iu8    v29, v24, v%d, 0   neg_lo:[0,1,0]\n"
                "  v_dot4_i32_iu8    v29, v25, v%d, v29 neg_lo:[0,1,0]\n"
                "  v_cvt_f32_i32_e32 v29, v29\n"
                "  v_mul_f32_e32     v38, v36, v%d\n"
                "  v_fmac_f32_e32    v%d, v38, v29\n"
                "  v_mul_f32_e32     v38, v35, v%d\n"
                "  v_fmac_f32_e32    v38, v37, v%d\n"
                "  v_add_f32_e32     v38, v38, v38\n"
                "  v_sub_f32_e32     v%d, v%d, v38\n",
                cur, cur + 1, cur + 4, t + 1,
                cur + 2, cur + 3, cur + 6, t + 1,
                cur + 5, cur + 7, t + 1, t + 1);
            s += dbuf;
        };
        for (int t = 0; t < 8; ++t) {
            const int cur = (t & 1) ? 48 : 12;
            const int nxt = (t & 1) ? 12 : 48;
            if (t < 7) {
                char pbuf[512];
                std::snprintf(pbuf, sizeof(pbuf),
                    "  s_cmp_le_u32 s45, %d\n"
                    "  s_cbranch_scc1 .Lhcupq4m8_t%d_last\n"
                    "  global_load_b64  v[%d:%d], v68, %s\n"
                    "  global_load_b64  v[%d:%d], v68, %s offset:48\n"
                    "  global_load_b64  v[%d:%d], v40, %s\n"
                    "  global_load_b64  v[%d:%d], v40, %s offset:48\n"
                    "  s_waitcnt vmcnt(4)\n",
                    t + 1, t,
                    nxt, nxt + 1, loreg8[t + 1], nxt + 2, nxt + 3, loreg8[t + 1],
                    nxt + 4, nxt + 5, loreg8[t + 1], nxt + 6, nxt + 7, loreg8[t + 1]);
                s += pbuf;
                emit_up_dot8(cur, t);
                s += "  s_branch .Lhcupq4m8_t" + std::to_string(t) + "_next\n"
                     ".Lhcupq4m8_t" + std::to_string(t) + "_last:\n"
                     "  s_waitcnt vmcnt(0)\n";
                emit_up_dot8(cur, t);
                s += "  s_branch .Lhcupq4m8_kadv\n"
                     ".Lhcupq4m8_t" + std::to_string(t) + "_next:\n";
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_up_dot8(cur, t);
            }
        }
        s += R"ASM(.Lhcupq4m8_kadv:
  v_add_nc_u32_e32 v68, 384, v68
  v_add_nc_u32_e32 v40, 384, v40
  v_add_nc_u32_e32 v41, 144, v41
  v_add_nc_u32_e32 v71, 144, v71
  s_add_u32        s26, s26, 1
  s_branch .Lhcupq4m8_kloop

.Lhcupq4m8_red:
)ASM";
        static const char * kSwiz4[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int blk = 0; blk < 2; ++blk) {
            if (blk == 1) s += "  s_cmp_lt_u32 s45, 5\n  s_cbranch_scc1 .Lhcupq4m8_rfin\n";
            const int b = 1 + blk * 4;
            for (int st = 0; st < 4; ++st) {
                char sb[512];
                std::snprintf(sb, sizeof(sb),
                    "  ds_swizzle_b32 v32, v%d offset:%s\n"
                    "  ds_swizzle_b32 v33, v%d offset:%s\n"
                    "  ds_swizzle_b32 v34, v%d offset:%s\n"
                    "  ds_swizzle_b32 v35, v%d offset:%s\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_add_f32_e32 v%d, v%d, v32\n"
                    "  v_add_f32_e32 v%d, v%d, v33\n"
                    "  v_add_f32_e32 v%d, v%d, v34\n"
                    "  v_add_f32_e32 v%d, v%d, v35\n",
                    b, kSwiz4[st], b+1, kSwiz4[st], b+2, kSwiz4[st], b+3, kSwiz4[st],
                    b, b, b+1, b+1, b+2, b+2, b+3, b+3);
                s += sb;
            }
        }
        s += R"ASM(.Lhcupq4m8_rfin:
  v_and_b32_e32    v32, 15, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v32
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq4m8_stnext
  v_add_nc_u32_e32 v36, s27, v46
  v_cmp_gt_u32_e32 vcc_lo, s17, v36
  s_and_b32        exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Lhcupq4m8_stnext
  v_lshlrev_b32_e32 v32, 2, v46
)ASM";
        for (int t = 0; t < 8; ++t) {
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                "%s"
                "  global_load_b32 v12, v32, s[28:29]\n"
                "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v%d, v%d\n"
                "  v_add_f32_e32 v%d, 1.0, v%d\n"
                "  v_rcp_f32_e32 v%d, v%d\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32 v%d, v%d, v12\n"
                "  v_add_nc_u32_e32 v32, s21, v32\n",
                (t == 0) ? "" : ("  s_cmp_lt_u32 s45, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lhcupq4m8_stnext\n").c_str(),
                1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 1 + t, 60 + t, 1 + t);
            s += buf;
        }
        s += R"ASM(.Lhcupq4m8_stnext:
  s_mov_b32 exec_lo, s24
  s_add_u32  s8,  s8,  s42
  s_addc_u32 s9,  s9,  s43
  s_add_u32  s28, s28, s20
  s_addc_u32 s29, s29, 0
  s_add_u32  s44, s44, 1
  s_branch .Lhcupq4m8_st

.Lhcupq4m8_store:
  v_and_b32_e32    v32, 15, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v32
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq4m8_exit
  v_add_nc_u32_e32 v36, s27, v46
  v_cmp_gt_u32_e32 vcc_lo, s17, v36
  s_and_b32        exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Lhcupq4m8_exit
  v_lshlrev_b32_e32 v32, 2, v46
)ASM";
        for (int t = 0; t < 8; ++t) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "%s"
                "  v_mul_f32_e32 v%d, s23, v%d\n"
                "  global_store_b32 v32, v%d, s[30:31]\n"
                "  s_add_u32  s30, s30, s22\n"
                "  s_addc_u32 s31, s31, 0\n",
                (t == 0) ? "" : ("  s_cmp_lt_u32 s45, " + std::to_string(t + 1) + "\n  s_cbranch_scc1 .Lhcupq4m8_exit\n").c_str(),
                60 + t, 60 + t, 60 + t);
            s += buf;
        }
        s += ".Lhcupq4m8_exit:\n  s_endpgm\n.end_kernel\n";
    }

    // 18c. rms_norm_gated_sig_q8_16_w32_f32: Zero-LDS wave32 RMS_NORM(128) * w * sigmoid(gate) + inline Q8_16!
    //      Uses ka_rms_norm_fused_q8_16_t (104 B). Eliminates 30 quantize_q8_16_f32 launches + 30 barriers!
    {
        s += R"ASM(
.kernel rms_norm_gated_sig_q8_16_w32_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 36
  .lds 0
  .kernarg_size 104
  .max_workgroup_size 32
  .arg by_value 0 104

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, gate_va (res_va)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va (unused), w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0 (128), nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b64  s[20:21], s[0:1], 0x40      ; gate_nb1, gate_nb2
  s_load_b64  s[24:25], s[0:1], 0x50      ; nb_w1, nb_w2
  s_load_b128 s[28:31], s[0:1], 0x58      ; q8_va[28:29], q8_nb1(30), q8_nb2(31)
  s_waitcnt lgkmcnt(0)

  ; src += s3*nb02 + s2*nb01
  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27
  s_mul_i32    s26, s2, s15
  s_mul_hi_u32 s27, s2, s15
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  ; gate += s3*gate_nb2 + s2*gate_nb1
  s_mul_i32    s26, s3, s21
  s_mul_hi_u32 s27, s3, s21
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27
  s_mul_i32    s26, s2, s20
  s_mul_hi_u32 s27, s2, s20
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27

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

  ; q8 += s3*q8_nb2 + s2*q8_nb1
  s_mul_i32    s26, s3, s31
  s_mul_hi_u32 s27, s3, s31
  s_add_u32    s28, s28, s26
  s_addc_u32   s29, s29, s27
  s_mul_i32    s26, s2, s30
  s_mul_hi_u32 s27, s2, s30
  s_add_u32    s28, s28, s26
  s_addc_u32   s29, s29, s27

  v_lshlrev_b32_e32 v3, 4, v0
  global_load_b128 v[4:7],   v3, s[4:5]
  global_load_b128 v[16:19], v3, s[10:11]
  global_load_b128 v[12:15], v3, s[6:7]
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  ds_swizzle_b32 v2, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v2
  v_mul_f32_e32 v1, 0x3c000000, v1        ; * (1/128)
  v_add_f32_e32 v1, s17, v1
  v_rsq_f32_e32 v1, v1                    ; rrms
  s_waitcnt vmcnt(0)
  ; sigmoid(v[12:15])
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
  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v4,  v4,  v16
  v_mul_f32_e32 v5,  v5,  v17
  v_mul_f32_e32 v6,  v6,  v18
  v_mul_f32_e32 v7,  v7,  v19
  v_mul_f32_e32 v4,  v4,  v12
  v_mul_f32_e32 v5,  v5,  v13
  v_mul_f32_e32 v6,  v6,  v14
  v_mul_f32_e32 v7,  v7,  v15
  global_store_b128 v3, v[4:7], s[12:13]

  ; Inline Q8_16 quantization: 4 lanes = 16 floats = 1 block (blk = lane >> 2, sub = lane & 3)
  v_and_b32_e32 v20, 0x7fffffff, v4
  v_and_b32_e32 v21, 0x7fffffff, v5
  v_max_f32_e32 v20, v20, v21
  v_and_b32_e32 v21, 0x7fffffff, v6
  v_max_f32_e32 v20, v20, v21
  v_and_b32_e32 v21, 0x7fffffff, v7
  v_max_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v4,  v5
  v_add_f32_e32 v23, v6,  v7
  v_add_f32_e32 v22, v22, v23
  ds_swizzle_b32 v21, v20 offset:0x041f
  ds_swizzle_b32 v23, v22 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v22, v23
  ds_swizzle_b32 v21, v20 offset:0x081f
  ds_swizzle_b32 v23, v22 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v20, v20, v21             ; amax_16
  v_add_f32_e32 v22, v22, v23             ; sum_16
  v_rcp_f32_e32 v24, v20
  v_mul_f32_e32 v24, 0x42fe0000, v24      ; 127.0 / amax
  v_cmp_lt_f32_e32 vcc_lo, 0, v20
  v_cndmask_b32_e32 v24, 0, v24, vcc_lo
  v_mul_f32_e32 v26, 0x3c010204, v20      ; d = amax / 127.0
  v_mul_f32_e32 v27, 0x3e800000, v22      ; s_div4 = sum_16 * 0.25

  v_mul_f32_e32     v8,  v4, v24
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8
  v_mul_f32_e32     v9,  v5, v24
  v_rndne_f32_e32   v9,  v9
  v_cvt_i32_f32_e32 v9,  v9
  v_and_b32_e32     v9,  0xff, v9
  v_lshl_or_b32     v8,  v9, 8, v8
  v_mul_f32_e32     v9,  v6, v24
  v_rndne_f32_e32   v9,  v9
  v_cvt_i32_f32_e32 v9,  v9
  v_and_b32_e32     v9,  0xff, v9
  v_lshl_or_b32     v8,  v9, 16, v8
  v_mul_f32_e32     v9,  v7, v24
  v_rndne_f32_e32   v9,  v9
  v_cvt_i32_f32_e32 v9,  v9
  v_and_b32_e32     v9,  0xff, v9
  v_lshl_or_b32     v8,  v9, 24, v8

  v_lshrrev_b32_e32 v28, 2, v0            ; blk (0..7)
  v_and_b32_e32     v29, 3, v0            ; sub (0..3)
  v_mul_lo_u32      v28, v28, 24          ; blk * 24
  v_lshlrev_b32_e32 v30, 2, v29           ; sub * 4
  v_add_nc_u32_e32  v30, v28, v30         ; qs_off = blk*24 + sub*4
  global_store_b32  v30, v8, s[28:29]
  v_cmp_eq_u32_e32  vcc_lo, 0, v29
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lrgsq8_done
  global_store_b64  v28, v[26:27], s[28:29] offset:16
.Lrgsq8_done:
  s_endpgm
.end_kernel
)ASM";
    }

    // 15d. mul_mat_w32_r4_bf16_m8: 1-wave (WG=32) 4 rows x up to 8 tokens BF16!
    //   Cuts L2 X-read traffic by 4x on large-N BF16 lm_head at M=5..8 (11.5 ms DRAM floor!).
    //   grid = { ceil(N/4), ceil(M/8), ne2 }, wg = { 32, 1, 1 }, ZERO LDS, ZERO barriers!
    {
        s += R"ASM(
.kernel mul_mat_w32_r4_bf16_m8
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  v_mov_b32_e32 v56, v0                   ; save tid (0..31)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K, N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12                   ; dst_lo
  s_mov_b32    s31, s13                   ; dst_hi
  s_mov_b32    s24, s16                   ; nb01
  s_mov_b32    s25, s17                   ; nb11
  s_mov_b32    s26, s18                   ; nb1
  s_mov_b32    s27, s19                   ; M
  s_mov_b32    s16, s14                   ; K
  s_mov_b32    s17, s15                   ; N

  s_lshl_b32   s54, s2, 2                 ; n0 = wg_x * 4
  s_cmp_ge_u32 s54, s17
  s_cbranch_scc1 .Lr4bm8_exit
  s_lshl_b32   s29, s3, 3                 ; m0 = wg_y * 8
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 .Lr4bm8_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lr4bm8_no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 .Lr4bm8_i2ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 .Lr4bm8_i2ok
  s_sub_u32    s32, s32, 1
.Lr4bm8_i2ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
.Lr4bm8_no2:

  ; 4 clamped row pointers: s[8:9] (r0), s[48:49] (r1), s[50:51] (r2), s[52:53] (r3)
  s_sub_u32    s55, s17, 1
)ASM";
        const int r_dst[3] = { 48, 50, 52 };
        for (int r = 1; r <= 3; ++r) {
            char rb[256];
            std::snprintf(rb, sizeof(rb),
                "  s_add_u32    s32, s54, %d\n"
                "  s_min_u32    s32, s32, s55\n"
                "  s_mul_i32    s36, s32, s24\n"
                "  s_mul_hi_u32 s37, s32, s24\n"
                "  s_add_u32    s%d, s8,  s36\n"
                "  s_addc_u32   s%d, s9,  s37\n",
                r, r_dst[r - 1], r_dst[r - 1] + 1);
            s += rb;
        }
        s += R"ASM(  s_mul_i32    s36, s54, s24
  s_mul_hi_u32 s37, s54, s24
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37

  ; dst_base = dst + m0 * nb1 + n0 * 4 -> s[30:31]
  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s54, 2
  s_lshr_b32   s33, s54, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 8 clamped x_t pointers: s[10:11], s[12:13], s[14:15], s[34:35], s[38:39], s[40:41], s[42:43], s[44:45]
  s_sub_u32    s28, s27, 1
)ASM";
        const int bx_dst[8] = { 10, 12, 14, 34, 38, 40, 42, 44 };
        for (int t = 1; t < 8; ++t) {
            char xb[256];
            std::snprintf(xb, sizeof(xb),
                "  s_add_u32    s32, s29, %d\n"
                "  s_min_u32    s32, s32, s28\n"
                "  s_mul_i32    s36, s32, s25\n"
                "  s_mul_hi_u32 s37, s32, s25\n"
                "  s_add_u32    s%d, s10, s36\n"
                "  s_addc_u32   s%d, s11, s37\n",
                t, bx_dst[t], bx_dst[t] + 1);
            s += xb;
        }
        s += R"ASM(  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_sub_u32    s28, s27, s29              ; m_rem = M - m0
)ASM";
        for (int i = 0; i < 32; ++i) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
            s += zb;
        }
        s += R"ASM(  v_lshlrev_b32_e32 v57, 2, v56           ; elem = tid * 4 (0..124)
  v_lshlrev_b32_e32 v58, 4, v56           ; x_off = tid * 16 (0..496)
  v_lshlrev_b32_e32 v59, 3, v56           ; w_off = tid * 8  (0..248)
  s_mov_b32         s32, 0
.Lr4bm8_loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lr4bm8_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v57
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lr4bm8_next
  ; Load 4 rows of BF16 (4 x b64) + X0 + X1 together!
  global_load_b64  v[32:33], v59, s[8:9]
  global_load_b64  v[34:35], v59, s[48:49]
  global_load_b64  v[36:37], v59, s[50:51]
  global_load_b64  v[38:39], v59, s[52:53]
  global_load_b128 v[40:43], v58, s[10:11]
  global_load_b128 v[44:47], v58, s[12:13]
  s_waitcnt vmcnt(1)                      ; W0..3 + X0 ready while X1 arrives!
)ASM";
        for (int t = 0; t < 8; ++t) {
            const int xb = (t & 1) ? 44 : 40;
            const int nx = (t & 1) ? 40 : 44;
            if (t > 0) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_lt_u32 s28, %d\n"
                    "  s_cbranch_scc1 .Lr4bm8_next\n",
                    t + 1);
                s += tb;
                if (t + 1 < 8) {
                    std::snprintf(tb, sizeof(tb),
                        "  s_cmp_lt_u32 s28, %d\n"
                        "  s_cbranch_scc1 .Lr4bm8_w0_%d\n"
                        "  global_load_b128 v[%d:%d], v58, s[%d:%d]\n"
                        "  s_waitcnt vmcnt(1)\n"
                        "  s_branch .Lr4bm8_d_%d\n"
                        ".Lr4bm8_w0_%d:\n"
                        "  s_waitcnt vmcnt(0)\n"
                        ".Lr4bm8_d_%d:\n",
                        t + 2, t, nx, nx + 3, bx_dst[t + 1], bx_dst[t + 1] + 1, t, t, t);
                    s += tb;
                } else {
                    s += "  s_waitcnt vmcnt(0)\n";
                }
            }
            for (int r = 0; r < 4; ++r) {
                const int wlo = 32 + r * 2;
                const int whi = 33 + r * 2;
                const int acc = r * 8 + t;
                char fb[512];
                std::snprintf(fb, sizeof(fb),
                    "  v_lshlrev_b32_e32 v48, 16, v%d\n"
                    "  v_and_b32_e32     v49, 0xffff0000, v%d\n"
                    "  v_lshlrev_b32_e32 v50, 16, v%d\n"
                    "  v_and_b32_e32     v51, 0xffff0000, v%d\n"
                    "  v_fmac_f32_e32    v%d, v48, v%d\n"
                    "  v_fmac_f32_e32    v%d, v49, v%d\n"
                    "  v_fmac_f32_e32    v%d, v50, v%d\n"
                    "  v_fmac_f32_e32    v%d, v51, v%d\n",
                    wlo, wlo, whi, whi, acc, xb+0, acc, xb+1, acc, xb+2, acc, xb+3);
                s += fb;
            }
        }
        s += R"ASM(.Lr4bm8_next:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v57, 128, v57
  v_add_nc_u32_e32 v58, 512, v58
  v_add_nc_u32_e32 v59, 256, v59
  s_add_u32        s32, s32, 128
  s_branch .Lr4bm8_loop

.Lr4bm8_red:
  s_waitcnt vmcnt(0)
  ; Wave32 butterfly reduction on 4 rows x 8 tokens (v[0:31])
)ASM";
        static const char * kB4Sw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int r = 0; r < 4; ++r) {
            for (int st = 0; st < 5; ++st) {
                for (int t = 0; t < 8; ++t) {
                    char sb[96];
                    std::snprintf(sb, sizeof(sb), "  ds_swizzle_b32 v%d, v%d offset:%s\n", 40 + t, r * 8 + t, kB4Sw[st]);
                    s += sb;
                }
                s += "  s_waitcnt lgkmcnt(0)\n";
                for (int t = 0; t < 8; ++t) {
                    char ab[64];
                    std::snprintf(ab, sizeof(ab), "  v_add_f32_e32 v%d, v%d, v%d\n", r * 8 + t, r * 8 + t, 40 + t);
                    s += ab;
                }
            }
        }
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v56
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lr4bm8_exit
  v_mov_b32_e32 v40, 0
  s_sub_u32 s55, s17, s54                 ; n_rem = N - n0
)ASM";
        for (int t = 0; t < 8; ++t) {
            char stb[512];
            std::snprintf(stb, sizeof(stb),
                "  s_cmp_lt_u32 s28, %d\n"
                "  s_cbranch_scc1 .Lr4bm8_exit\n"
                "  global_store_b32 v40, v%d, s[30:31]\n"
                "  s_cmp_gt_u32 s55, 1\n"
                "  s_cbranch_scc0 .Lr4bm8_stnx_%d\n"
                "  global_store_b32 v40, v%d, s[30:31] offset:4\n"
                "  s_cmp_gt_u32 s55, 2\n"
                "  s_cbranch_scc0 .Lr4bm8_stnx_%d\n"
                "  global_store_b32 v40, v%d, s[30:31] offset:8\n"
                "  s_cmp_gt_u32 s55, 3\n"
                "  s_cbranch_scc0 .Lr4bm8_stnx_%d\n"
                "  global_store_b32 v40, v%d, s[30:31] offset:12\n"
                ".Lr4bm8_stnx_%d:\n"
                "  s_add_u32  s30, s30, s26\n"
                "  s_addc_u32 s31, s31, 0\n",
                t + 1, 0 * 8 + t, t, 1 * 8 + t, t, 2 * 8 + t, t, 3 * 8 + t, t);
            s += stb;
        }
        s += R"ASM(.Lr4bm8_exit:
  s_endpgm
.end_kernel
)ASM";
    }

    // 15e. mul_mat_w32_r4_pq4_1_m4: 1-wave (WG=32) 4 rows x up to 4 tokens PQ4_1 (rotated x_rot)!
    //   Exact fast path for NemoChonk AllPQ4_1 MTP1/2/3 verify (M=2..4)!
    //   grid = { ceil(N/4), ceil(M/4), ne2 }, wg = { 32, 1, 1 }, ZERO LDS, ZERO barriers!
    {
        s += R"ASM(
.kernel mul_mat_w32_r4_pq4_1_m4
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  v_mov_b32_e32 v56, v0                   ; save tid (0..31)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0 (PQ4_1), src1 (x_rot F32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K_blks (K/128), N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s30, s12
  s_mov_b32    s31, s13
  s_mov_b32    s24, s16
  s_mov_b32    s25, s17
  s_mov_b32    s26, s18
  s_mov_b32    s27, s19
  s_mov_b32    s16, s14                   ; K_blks
  s_mov_b32    s17, s15                   ; N

  s_lshl_b32   s54, s2, 2                 ; n0 = wg_x * 4
  s_cmp_ge_u32 s54, s17
  s_cbranch_scc1 .Lr4pqm4_exit
  s_lshl_b32   s29, s3, 2                 ; m0 = wg_y * 4
  s_cmp_ge_u32 s29, s27
  s_cbranch_scc1 .Lr4pqm4_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lr4pqm4_no2
  s_mov_b32    s32, s4
  s_cmp_le_u32 s23, 1
  s_cbranch_scc1 .Lr4pqm4_i2ok
  v_cvt_f32_u32_e32 v1, s4
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32    s33, s32, s23
  s_cmp_gt_u32 s33, s4
  s_cbranch_scc0 .Lr4pqm4_i2ok
  s_sub_u32    s32, s32, 1
.Lr4pqm4_i2ok:
  s_mul_i32    s36, s32, s20
  s_mul_hi_u32 s37, s32, s20
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s4, s22
  s_mul_hi_u32 s37, s4, s22
  s_add_u32    s30, s30, s36
  s_addc_u32   s31, s31, s37
.Lr4pqm4_no2:

  ; 4 clamped row pointers: s[8:9], s[48:49], s[50:51], s[52:53]
  s_sub_u32    s55, s17, 1
)ASM";
        const int rp_dst[3] = { 48, 50, 52 };
        for (int r = 1; r <= 3; ++r) {
            char rb[256];
            std::snprintf(rb, sizeof(rb),
                "  s_add_u32    s32, s54, %d\n"
                "  s_min_u32    s32, s32, s55\n"
                "  s_mul_i32    s36, s32, s24\n"
                "  s_mul_hi_u32 s37, s32, s24\n"
                "  s_add_u32    s%d, s8,  s36\n"
                "  s_addc_u32   s%d, s9,  s37\n",
                r, rp_dst[r - 1], rp_dst[r - 1] + 1);
            s += rb;
        }
        s += R"ASM(  s_mul_i32    s36, s54, s24
  s_mul_hi_u32 s37, s54, s24
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  s37

  s_mul_i32    s32, s29, s26
  s_mul_hi_u32 s33, s29, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s54, 2
  s_lshr_b32   s33, s54, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; 4 clamped x_t pointers: s[10:11], s[12:13], s[14:15], s[34:35]
  s_sub_u32    s28, s27, 1
)ASM";
        const int px_dst[4] = { 10, 12, 14, 34 };
        for (int t = 1; t < 4; ++t) {
            char xb[256];
            std::snprintf(xb, sizeof(xb),
                "  s_add_u32    s32, s29, %d\n"
                "  s_min_u32    s32, s32, s28\n"
                "  s_mul_i32    s36, s32, s25\n"
                "  s_mul_hi_u32 s37, s32, s25\n"
                "  s_add_u32    s%d, s10, s36\n"
                "  s_addc_u32   s%d, s11, s37\n",
                t, px_dst[t], px_dst[t] + 1);
            s += xb;
        }
        s += R"ASM(  s_mul_i32    s36, s29, s25
  s_mul_hi_u32 s37, s29, s25
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_sub_u32    s28, s27, s29              ; m_rem = M - m0

  s_mov_b32    s38, 0xe408e408
  s_mov_b32    s39, 0x000f000f
  s_mov_b32    s40, 0x64006400
)ASM";
        for (int i = 0; i < 16; ++i) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
            s += zb;
        }
        s += R"ASM(  v_lshrrev_b32_e32 v57, 3, v56           ; blk (0..3)
  v_and_b32_e32     v58, 7, v56           ; sub (0..7)
  v_mul_lo_u32      v59, v57, 66          ; blk_off
  v_lshlrev_b32_e32 v60, 3, v58
  v_add_nc_u32_e32  v60, 2, v60
  v_add_nc_u32_e32  v60, v59, v60         ; q_off
  v_lshlrev_b32_e32 v61, 9, v57           ; blk * 512
  v_lshlrev_b32_e32 v58, 5, v58           ; sub * 32
  v_add_nc_u32_e32  v61, v61, v58         ; x_lo_off (+256 = hi)
  s_mov_b32         s32, 0
.Lr4pqm4_loop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lr4pqm4_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v57
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lr4pqm4_next
  ; Load 4 rows of (dr, qs8)
  global_load_u16  v32,      v59, s[8:9]
  global_load_b64  v[36:37], v60, s[8:9]
  global_load_u16  v33,      v59, s[48:49]
  global_load_b64  v[38:39], v60, s[48:49]
  global_load_u16  v34,      v59, s[50:51]
  global_load_b64  v[40:41], v60, s[50:51]
  global_load_u16  v35,      v59, s[52:53]
  global_load_b64  v[42:43], v60, s[52:53]
  ; Load X0
  global_load_b128 v[16:19], v61, s[10:11]
  global_load_b128 v[20:23], v61, s[10:11] offset:16
  global_load_b128 v[24:27], v61, s[10:11] offset:256
  global_load_b128 v[28:31], v61, s[10:11] offset:272
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v34, v34
  v_cvt_f32_f16_e32 v35, v35
)ASM";
        for (int t = 0; t < 4; ++t) {
            if (t > 0) {
                char ld[512];
                std::snprintf(ld, sizeof(ld),
                    "  s_cmp_lt_u32 s28, %d\n"
                    "  s_cbranch_scc1 .Lr4pqm4_next\n"
                    "  global_load_b128 v[16:19], v61, s[%d:%d]\n"
                    "  global_load_b128 v[20:23], v61, s[%d:%d] offset:16\n"
                    "  global_load_b128 v[24:27], v61, s[%d:%d] offset:256\n"
                    "  global_load_b128 v[28:31], v61, s[%d:%d] offset:272\n"
                    "  s_waitcnt vmcnt(0)\n",
                    t + 1, px_dst[t], px_dst[t]+1, px_dst[t], px_dst[t]+1,
                    px_dst[t], px_dst[t]+1, px_dst[t], px_dst[t]+1);
                s += ld;
            }
            s += "  v_cvt_pkrtz_f16_f32_e32 v16, v16, v18\n"
                 "  v_cvt_pkrtz_f16_f32_e32 v17, v17, v19\n"
                 "  v_cvt_pkrtz_f16_f32_e32 v18, v20, v22\n"
                 "  v_cvt_pkrtz_f16_f32_e32 v19, v21, v23\n"
                 "  v_cvt_pkrtz_f16_f32_e32 v20, v24, v26\n"
                 "  v_cvt_pkrtz_f16_f32_e32 v21, v25, v27\n"
                 "  v_cvt_pkrtz_f16_f32_e32 v22, v28, v30\n"
                 "  v_cvt_pkrtz_f16_f32_e32 v23, v29, v31\n";
            for (int r = 0; r < 4; ++r) {
                const int q0 = 36 + r * 2;
                const int q1 = q0 + 1;
                const int acc = r * 4 + t;
                char fb[1536];
                std::snprintf(fb, sizeof(fb),
                    "  v_mov_b32_e32     v44, 0\n"
                    "  v_and_or_b32      v45, v%d, s39, s40\n"
                    "  v_pk_add_f16      v45, v45, s38\n"
                    "  v_dot2_f32_f16    v44, v45, v16, v44\n"
                    "  v_lshrrev_b32_e32 v46, 8, v%d\n"
                    "  v_and_or_b32      v46, v46, s39, s40\n"
                    "  v_pk_add_f16      v46, v46, s38\n"
                    "  v_dot2_f32_f16    v44, v46, v17, v44\n"
                    "  v_lshrrev_b32_e32 v47, 4, v%d\n"
                    "  v_and_or_b32      v47, v47, s39, s40\n"
                    "  v_pk_add_f16      v47, v47, s38\n"
                    "  v_dot2_f32_f16    v44, v47, v20, v44\n"
                    "  v_lshrrev_b32_e32 v48, 12, v%d\n"
                    "  v_and_or_b32      v48, v48, s39, s40\n"
                    "  v_pk_add_f16      v48, v48, s38\n"
                    "  v_dot2_f32_f16    v44, v48, v21, v44\n"
                    "  v_and_or_b32      v45, v%d, s39, s40\n"
                    "  v_pk_add_f16      v45, v45, s38\n"
                    "  v_dot2_f32_f16    v44, v45, v18, v44\n"
                    "  v_lshrrev_b32_e32 v46, 8, v%d\n"
                    "  v_and_or_b32      v46, v46, s39, s40\n"
                    "  v_pk_add_f16      v46, v46, s38\n"
                    "  v_dot2_f32_f16    v44, v46, v19, v44\n"
                    "  v_lshrrev_b32_e32 v47, 4, v%d\n"
                    "  v_and_or_b32      v47, v47, s39, s40\n"
                    "  v_pk_add_f16      v47, v47, s38\n"
                    "  v_dot2_f32_f16    v44, v47, v22, v44\n"
                    "  v_lshrrev_b32_e32 v48, 12, v%d\n"
                    "  v_and_or_b32      v48, v48, s39, s40\n"
                    "  v_pk_add_f16      v48, v48, s38\n"
                    "  v_dot2_f32_f16    v44, v48, v23, v44\n"
                    "  v_fmac_f32_e32    v%d, v%d, v44\n",
                    q0, q0, q0, q0, q1, q1, q1, q1, acc, 32 + r);
                s += fb;
            }
        }
        s += R"ASM(.Lr4pqm4_next:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v59, 264,  v59
  v_add_nc_u32_e32 v60, 264,  v60
  v_add_nc_u32_e32 v61, 2048, v61
  v_add_nc_u32_e32 v57, 4,    v57
  s_add_u32        s32, s32,  4
  s_branch .Lr4pqm4_loop

.Lr4pqm4_red:
)ASM";
        static const char * kPqSw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int r = 0; r < 4; ++r) {
            for (int st = 0; st < 5; ++st) {
                for (int t = 0; t < 4; ++t) {
                    char sb[96];
                    std::snprintf(sb, sizeof(sb), "  ds_swizzle_b32 v%d, v%d offset:%s\n", 44 + t, r * 4 + t, kPqSw[st]);
                    s += sb;
                }
                s += "  s_waitcnt lgkmcnt(0)\n";
                for (int t = 0; t < 4; ++t) {
                    char ab[64];
                    std::snprintf(ab, sizeof(ab), "  v_add_f32_e32 v%d, v%d, v%d\n", r * 4 + t, r * 4 + t, 44 + t);
                    s += ab;
                }
            }
        }
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v56
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lr4pqm4_exit
  v_mov_b32_e32 v44, 0
  s_sub_u32 s55, s17, s54
)ASM";
        for (int t = 0; t < 4; ++t) {
            char stb[512];
            std::snprintf(stb, sizeof(stb),
                "  s_cmp_lt_u32 s28, %d\n"
                "  s_cbranch_scc1 .Lr4pqm4_exit\n"
                "  global_store_b32 v44, v%d, s[30:31]\n"
                "  s_cmp_gt_u32 s55, 1\n"
                "  s_cbranch_scc0 .Lr4pqm4_stnx_%d\n"
                "  global_store_b32 v44, v%d, s[30:31] offset:4\n"
                "  s_cmp_gt_u32 s55, 2\n"
                "  s_cbranch_scc0 .Lr4pqm4_stnx_%d\n"
                "  global_store_b32 v44, v%d, s[30:31] offset:8\n"
                "  s_cmp_gt_u32 s55, 3\n"
                "  s_cbranch_scc0 .Lr4pqm4_stnx_%d\n"
                "  global_store_b32 v44, v%d, s[30:31] offset:12\n"
                ".Lr4pqm4_stnx_%d:\n"
                "  s_add_u32  s30, s30, s26\n"
                "  s_addc_u32 s31, s31, 0\n",
                t + 1, 0 * 4 + t, t, 1 * 4 + t, t, 2 * 4 + t, t, 3 * 4 + t, t);
            s += stb;
        }
        s += R"ASM(.Lr4pqm4_exit:
  s_endpgm
.end_kernel
)ASM";
    }

    // 15f. mul_mat_wmma_64x16_bf16: Lightweight GFX11 WMMA 64x16x64 BF16 GEMM (M=9..16)!
    //   Exact fit for DFlash2 dmax=15 (M=16) lm_head: ZERO wasted M-tiles, ZERO F16 cast,
    //   11,520 B LDS (5 WGs/CU), 52 VGPRs, reads BF16 W ONCE at full DRAM bandwidth!
    //   Uses ka_mul_mat_tile64_t (80 B). Grid = { ceil(M/16), ceil(N/64), ne2 }, WG = { 128, 1, 1 }.
    if (!is_gfx12) {
        s += R"ASM(
.kernel mul_mat_wmma_64x16_bf16
  .workgroup_id x y z
  .vgprs 52
  .sgprs 48
  .lds 11520
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v48, v0                   ; save tid (0..127)
  s_mov_b32     s28, s4                   ; save wg_z before s_load_b128 s[4:7]!
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0(BF16), src1(F32)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst(F32), K, N
  s_load_b128 s[12:15], s[0:1], 0x20      ; M, nb01, nb11, nb1
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb02, nb12, nb2, ne2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s29, s2, 4                 ; m_base = wg_x * 16
  s_cmp_ge_u32 s29, s12
  s_cbranch_scc1 .Lw64x16b_exit
  s_lshl_b32   s30, s3, 6                 ; n_base = wg_y * 64
  s_cmp_ge_u32 s30, s11
  s_cbranch_scc1 .Lw64x16b_exit

  ; Batch offset (ne2)
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lw64x16b_nob
  s_mul_i32    s20, s28, s16
  s_mul_hi_u32 s21, s28, s16
  s_add_u32    s4,  s4,  s20
  s_addc_u32   s5,  s5,  s21
  s_mul_i32    s20, s28, s17
  s_mul_hi_u32 s21, s28, s17
  s_add_u32    s6,  s6,  s20
  s_addc_u32   s7,  s7,  s21
  s_mul_i32    s20, s28, s18
  s_mul_hi_u32 s21, s28, s18
  s_add_u32    s8,  s8,  s20
  s_addc_u32   s9,  s9,  s21
.Lw64x16b_nob:

  ; 16-row stride for W: s[32:33] = 16 * nb01
  s_lshl_b32 s32, s13, 4
  s_lshr_b32 s33, s13, 28
  s_mov_b32  s39, 0x07060302              ; v_perm_b32 F32->BF16 pack selector

  ; Zero 8 accumulators v[0:7]
  v_mov_b32_e32 v0, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0

  ; 128 threads = 16 rows x 8 lanes/row (8 elems/lane -> 64 elems/row!)
  v_lshrrev_b32_e32 v8,  3, v48           ; lr0 (0..15)
  v_and_b32_e32     v9,  7, v48           ; lk  (0..7)
  v_mul_lo_u32      v40, v8, 144
  v_lshlrev_b32_e32 v10, 4,  v9           ; lk * 16 B (8 BF16s)
  v_add_nc_u32_e32  v40, v40, v10         ; lds_w_wr
  v_add_nc_u32_e32  v41, 9216, v40        ; lds_x_wr

  ; W row 0 ptr + lk*16 -> v[42:43]
  v_add_nc_u32_e32  v11, s30, v8          ; n_global0
  v_mul_lo_u32      v12, v11, s13
  v_mul_hi_u32      v13, v11, s13
  v_add_co_u32      v42, vcc_lo, s4, v12
  v_add_co_ci_u32_e32 v43, vcc_lo, s5, v13, vcc_lo
  v_add_co_u32      v42, vcc_lo, v42, v10
  v_add_co_ci_u32_e32 v43, vcc_lo, 0, v43, vcc_lo

  ; X row ptr + lk*32 -> v[44:45]
  v_add_nc_u32_e32  v12, s29, v8          ; m_global0
  v_cmp_gt_u32_e32  vcc_lo, s12, v12
  s_mov_b32         s37, vcc_lo           ; x_valid
  v_mul_lo_u32      v13, v12, s14
  v_mul_hi_u32      v14, v12, s14
  v_add_co_u32      v44, vcc_lo, s6, v13
  v_add_co_ci_u32_e32 v45, vcc_lo, s7, v14, vcc_lo
  v_lshlrev_b32_e32 v15, 5, v9            ; lk * 32 B (8 F32s)
  v_add_co_u32      v44, vcc_lo, v44, v15
  v_add_co_ci_u32_e32 v45, vcc_lo, 0, v45, vcc_lo

  ; W valid masks for 4 passes -> s24..s27
  v_cmp_gt_u32_e32  vcc_lo, s11, v11
  s_mov_b32         s24, vcc_lo
  v_add_nc_u32_e32  v11, 16, v11
  v_cmp_gt_u32_e32  vcc_lo, s11, v11
  s_mov_b32         s25, vcc_lo
  v_add_nc_u32_e32  v11, 16, v11
  v_cmp_gt_u32_e32  vcc_lo, s11, v11
  s_mov_b32         s26, vcc_lo
  v_add_nc_u32_e32  v11, 16, v11
  v_cmp_gt_u32_e32  vcc_lo, s11, v11
  s_mov_b32         s27, vcc_lo

  ; WMMA read offsets: w_rd = (wave*16 + col)*144 -> v46, x_rd = 9216 + col*144 -> v47
  v_and_b32_e32     v10, 15, v48
  v_lshrrev_b32_e32 v11, 5,  v48
  v_lshlrev_b32_e32 v11, 4,  v11
  v_add_nc_u32_e32  v11, v11, v10
  v_mul_lo_u32      v46, v11, 144
  v_mul_lo_u32      v47, v10, 144
  v_add_nc_u32_e32  v47, 9216, v47

  s_mov_b32 s34, 0                        ; k0 = 0
.Lw64x16b_kloop:
  s_cmp_lt_u32 s34, s10
  s_cbranch_scc0 .Lw64x16b_store

  ; Issue 4x W (BF16) + 2x X (F32) loads all in parallel!
  s_lshl_b32 s35, s34, 1                  ; k0 * 2 B
  v_add_co_u32      v49, vcc_lo, s35, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v43, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            const int vr = 16 + p * 4;
            char ab[512];
            std::snprintf(ab, sizeof(ab),
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  s_and_saveexec_b32 s36, s%d\n"
                "  s_cbranch_execz .Lw64x16b_wp%d\n"
                "  global_load_b128 v[%d:%d], v[49:50], off\n"
                ".Lw64x16b_wp%d:\n"
                "  s_mov_b32 exec_lo, s36\n",
                vr, vr + 1, vr + 2, vr + 3, 24 + p, p, vr, vr + 3, p);
            s += ab;
            if (p < 3) {
                s += "  v_add_co_u32 v49, vcc_lo, s32, v49\n"
                     "  v_add_co_ci_u32_e32 v50, vcc_lo, s33, v50, vcc_lo\n";
            }
        }
        s += R"ASM(
  s_lshl_b32 s35, s34, 2                  ; k0 * 4 B
  s_and_saveexec_b32 s36, s37
  s_cbranch_execz .Lw64x16b_xsk
  v_add_co_u32      v49, vcc_lo, s35, v44
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v45, vcc_lo
  global_load_b128  v[32:35], v[49:50], off
  global_load_b128  v[36:39], v[49:50], off offset:16
.Lw64x16b_xsk:
  s_mov_b32 exec_lo, s36

  s_cmp_eq_u32 s37, 0
  s_cbranch_scc1 .Lw64x16b_wt0
  s_waitcnt vmcnt(2)
  s_branch .Lw64x16b_wst
.Lw64x16b_wt0:
  s_waitcnt vmcnt(0)
.Lw64x16b_wst:
  ds_store_b128 v40, v[16:19] offset:0
  ds_store_b128 v40, v[20:23] offset:2304
  ds_store_b128 v40, v[24:27] offset:4608
  ds_store_b128 v40, v[28:31] offset:6912

  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  s_and_saveexec_b32 s36, s37
  v_perm_b32 v16, v33, v32, s39
  v_perm_b32 v17, v35, v34, s39
  v_perm_b32 v18, v37, v36, s39
  v_perm_b32 v19, v39, v38, s39
  s_mov_b32 exec_lo, s36
  ds_store_b128 v41, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
        for (int kk = 0; kk < 4; ++kk) {
            const int o0 = kk * 32;
            const int o1 = o0 + 16;
            char wb[320];
            std::snprintf(wb, sizeof(wb),
                "  ds_load_b128 v[16:19], v46 offset:%d\n"
                "  ds_load_b128 v[20:23], v46 offset:%d\n"
                "  ds_load_b128 v[24:27], v47 offset:%d\n"
                "  ds_load_b128 v[28:31], v47 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_bf16 v[0:7], v[24:31], v[16:23], v[0:7]\n",
                o0, o1, o0, o1);
            s += wb;
        }
        s += R"ASM(  s_barrier
  s_add_u32 s34, s34, 64
  s_branch .Lw64x16b_kloop

.Lw64x16b_store:
  v_and_b32_e32     v10, 15, v48
  v_lshrrev_b32_e32 v11, 5,  v48
  v_lshlrev_b32_e32 v11, 4,  v11
  v_add_nc_u32_e32  v10, v10, v11
  v_add_nc_u32_e32  v10, s30, v10         ; n_out
  v_bfe_u32         v11, v48, 4, 1        ; half (0 or 1)
  v_cmp_gt_u32_e32  vcc_lo, s11, v10
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lw64x16b_exit
  v_lshlrev_b32_e32 v12, 2, v10           ; n_out * 4
)ASM";
        for (int r = 0; r < 8; ++r) {
            char sb[1024];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v13, %d, v11\n"
                "  v_add_nc_u32_e32 v13, s29, v13\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s12, v13\n"
                "  s_and_saveexec_b32 s37, vcc_lo\n"
                "  s_cbranch_execz .Lw64x16b_sk%d\n"
                "  v_mul_lo_u32 v14, v13, s15\n"
                "  v_mul_hi_u32 v15, v13, s15\n"
                "  v_add_co_u32 v49, vcc_lo, s8, v14\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s9, v15, vcc_lo\n"
                "  v_add_co_u32 v49, vcc_lo, v49, v12\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_store_b32 v[49:50], v%d, off\n"
                ".Lw64x16b_sk%d:\n"
                "  s_mov_b32 exec_lo, s37\n",
                r * 2, r, r, r);
            s += sb;
        }
        s += R"ASM(.Lw64x16b_exit:
  s_endpgm
.end_kernel
)ASM";
    }

    // =========================================================================
    // 19. Wave 1C-4: hc_up_pre_q8_0_q8_dp4a (WG=256, 16 cols/WG, K=256, slc + inline Q8_16!)
    //     Uses ka_hc_up_pre_q4k_q8_t (64 B). Eliminates FP32 dequant AND 80x quantize_q8_16!
    // =========================================================================
    {
        s += R"ASM(
.kernel hc_up_pre_q8_0_q8_dp4a
  .workgroup_id x
  .vgprs 44
  .sgprs 52
  .lds 448
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_va[8:9], lo_va[10:11] (F32!)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_va[16:17], n_embd(18), w_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; xn_nb1(20), scale(21), pad0(22), pad1(23)
  s_waitcnt lgkmcnt(0)

  ; Phase 1: All 256 threads quantize lo[0..255] -> 16 Q8_16 blocks in LDS[0..383]
  v_lshlrev_b32_e32 v3, 2, v0
  global_load_b32   v4, v3, s[10:11]

  s_mov_b64    s[42:43], s[16:17]         ; q8_va
  s_mov_b32    s17, s18                   ; n_embd
  s_mov_b32    s18, s19                   ; w_nb1 (272)
  s_mov_b32    s23, s21                   ; scale (0.25f)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..7)
  v_readfirstlane_b32 s39, v1
  v_lshrrev_b32_e32 v1, 4, v0             ; blk16 (0..15)
  v_and_b32_e32     v2, 15, v0            ; elem (0..15)
  v_mul_lo_u32      v14, v1, 24

  s_waitcnt vmcnt(0)
  v_and_b32_e32 v5, 0x7fffffff, v4
  v_mov_b32_e32 v6, v4
)ASM";
        static const char * kSwizQ8[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwizQ8[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwizQ8[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += R"ASM(  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6
  v_mul_f32_e32     v8,  v4, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8
  ds_swizzle_b32 v9,  v8 offset:0x041f
  ds_swizzle_b32 v10, v8 offset:0x081f
  ds_swizzle_b32 v11, v8 offset:0x0c1f
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32     v15, 3, v2
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s24, vcc_lo
  v_lshl_or_b32     v8, v9,  8,  v8
  v_lshl_or_b32     v8, v10, 16, v8
  v_lshl_or_b32     v8, v11, 24, v8
  v_add_nc_u32_e32  v15, v14, v2
  ds_store_b32      v15, v8
  s_mov_b32         exec_lo, s24
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s24, vcc_lo
  ds_store_b64      v14, v[12:13] offset:16
  s_mov_b32         exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Phase 2: Each of 8 waves computes 2 cols (c0 = wg_x*16 + wave_id*2, c1 = c0+1) across 4 streams!
  v_and_b32_e32     v0,  31, v0           ; lane (0..31)
  s_lshl_b32        s27, s2,  4           ; wg_x * 16
  s_lshl_b32        s24, s39, 1           ; wave_id * 2
  s_add_u32         s27, s27, s24         ; c0

  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s28, s12, s24
  s_addc_u32   s29, s13, s25              ; xn_col0
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25              ; dst_ptr0

  ; 4 stream weight row pointers for c0: s[8:9], s[10:11], s[12:13], s[14:15]
  s_mul_i32    s24, s27, s18
  s_mul_hi_u32 s25, s27, s18
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s17, s18
  s_mul_hi_u32 s25, s17, s18
  s_add_u32    s10, s8,  s24
  s_addc_u32   s11, s9,  s25
  s_add_u32    s12, s10, s24
  s_addc_u32   s13, s11, s25
  s_add_u32    s14, s12, s24
  s_addc_u32   s15, s13, s25

  ; Load lo_q8 ONCE per wave from LDS -> v[12:13](q0,q1), v14(d_lo)
  v_lshrrev_b32_e32 v5, 1, v0             ; ib16 = lane >> 1 (0..15)
  v_mul_lo_u32      v5, v5, 24
  v_and_b32_e32     v6, 1, v0
  v_lshlrev_b32_e32 v6, 3, v6
  v_add_nc_u32_e32  v6, v5, v6            ; lds_q_off
  ds_load_b64       v[12:13], v6
  ds_load_b32       v14,      v5 offset:16

  ; Q8_0 weight offsets for c0 (v7, v8) and c1 (v28, v29)
  v_lshrrev_b32_e32 v5, 2, v0             ; blk (0..7)
  v_and_b32_e32     v6, 3, v0             ; sub (0..3)
  v_mul_lo_u32      v7, v5, 34            ; d_off_c0
  v_lshlrev_b32_e32 v8, 3, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8            ; qs_off_c0
  v_add_nc_u32_e32  v28, s18, v7          ; d_off_c1
  v_add_nc_u32_e32  v29, s18, v8          ; qs_off_c1

  ; Issue c0 loads (4 streams, slc!)
  global_load_u16  v16,      v7, s[8:9]   slc
  global_load_b64  v[20:21], v8, s[8:9]   slc
  global_load_u16  v17,      v7, s[10:11] slc
  global_load_b64  v[22:23], v8, s[10:11] slc
  global_load_u16  v18,      v7, s[12:13] slc
  global_load_b64  v[24:25], v8, s[12:13] slc
  global_load_u16  v19,      v7, s[14:15] slc
  global_load_b64  v[26:27], v8, s[14:15] slc
  s_waitcnt lgkmcnt(0)
)ASM";
        for (int st = 0; st < 4; ++st) {
            char b[512];
            std::snprintf(b, sizeof(b),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cvt_f32_f16_e32 v30, v%d\n"
                "  v_dot4_i32_iu8    v%d, v%d, v12, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v%d, v%d, v13, v%d neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v30, v30, v14\n"
                "  v_mul_f32_e32     v%d, v%d, v30\n",
                6 - 2 * st, 16 + st,
                1 + st, 20 + 2 * st, 1 + st, 21 + 2 * st, 1 + st,
                1 + st, 1 + st, 1 + st, 1 + st);
            s += b;
        }
        s += R"ASM(
  ; Prefetch c1 loads IN FLIGHT while reducing & storing c0!
  global_load_u16  v16,      v28, s[8:9]   slc
  global_load_b64  v[20:21], v29, s[8:9]   slc
  global_load_u16  v17,      v28, s[10:11] slc
  global_load_b64  v[22:23], v29, s[10:11] slc
  global_load_u16  v18,      v28, s[12:13] slc
  global_load_b64  v[24:25], v29, s[12:13] slc
  global_load_u16  v19,      v28, s[14:15] slc
  global_load_b64  v[26:27], v29, s[14:15] slc

  ; Wave32 reduce c0 (v1..v4) via 4 DPP + 1 swizzle
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  ds_swizzle_b32 v34, v3 offset:0x401f
  ds_swizzle_b32 v35, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v33
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v35

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq8q_c0_dn
  ; Load BOTH c0 and c1 xn values (b64!) across 4 streams in 1 shot -> v[36:43]
  v_mov_b32_e32    v32, 0
  v_mov_b32_e32    v33, s20
  v_add_nc_u32_e32 v34, s20, v33
  v_add_nc_u32_e32 v35, s20, v34
  global_load_b64  v[36:37], v32, s[28:29]
  global_load_b64  v[38:39], v33, s[28:29]
  global_load_b64  v[40:41], v34, s[28:29]
  global_load_b64  v[42:43], v35, s[28:29]
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v1, v1, v36
  v_fmac_f32_e32 v1, v2, v38
  v_fmac_f32_e32 v1, v3, v40
  v_fmac_f32_e32 v1, v4, v42
  v_mul_f32_e32  v1, s23, v1
  global_store_b32 v32, v1, s[30:31]
  s_lshl_b32       s25, s39, 3            ; (wave_id * 2) * 4
  v_mov_b32_e32    v34, s25
  ds_store_b32     v34, v1 offset:384
.Lhcupq8q_c0_dn:
  s_mov_b32 exec_lo, s24
  s_waitcnt vmcnt(0)
)ASM";
        for (int st = 0; st < 4; ++st) {
            char b[512];
            std::snprintf(b, sizeof(b),
                "  v_cvt_f32_f16_e32 v30, v%d\n"
                "  v_dot4_i32_iu8    v%d, v%d, v12, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v%d, v%d, v13, v%d neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v30, v30, v14\n"
                "  v_mul_f32_e32     v%d, v%d, v30\n",
                16 + st,
                1 + st, 20 + 2 * st, 1 + st, 21 + 2 * st, 1 + st,
                1 + st, 1 + st, 1 + st, 1 + st);
            s += b;
        }
        s += R"ASM(
  ; Wave32 reduce c1 (v1..v4)
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  ds_swizzle_b32 v34, v3 offset:0x401f
  ds_swizzle_b32 v35, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v33
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v35

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcupq8q_c1_dn
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  v_mul_f32_e32  v1, v1, v37
  v_fmac_f32_e32 v1, v2, v39
  v_fmac_f32_e32 v1, v3, v41
  v_fmac_f32_e32 v1, v4, v43
  v_mul_f32_e32  v1, s23, v1
  v_mov_b32_e32  v32, 4
  global_store_b32 v32, v1, s[30:31]
  s_lshl_b32     s25, s39, 3
  v_mov_b32_e32  v34, s25
  ds_store_b32   v34, v1 offset:388
.Lhcupq8q_c1_dn:
  s_mov_b32 exec_lo, s24

  ; Phase 3: Wave 0 lanes 0..15 emit 24-byte Q8_16 block for mixed[wg_x*16..wg_x*16+15]!
  s_or_b32     s24, s42, s43
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lhcupq8q_exit
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc0 .Lhcupq8q_exit
  s_mov_b32    exec_lo, 0x0000ffff
  v_lshlrev_b32_e32 v3, 2, v0
  ds_load_b32  v4, v3 offset:384
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v5, 0x7fffffff, v4
  v_mov_b32_e32 v6, v4
)ASM";
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwizQ8[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwizQ8[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += R"ASM(  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6
  v_mul_f32_e32     v8,  v4, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8
  ds_swizzle_b32    v9,  v8 offset:0x041f
  ds_swizzle_b32    v10, v8 offset:0x081f
  ds_swizzle_b32    v11, v8 offset:0x0c1f
  s_waitcnt lgkmcnt(0)
  s_mul_i32         s24, s2, 24
  v_mov_b32_e32     v14, s24
  v_and_b32_e32     v15, 3, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s25, vcc_lo
  v_lshl_or_b32     v8,  v9,  8,  v8
  v_lshl_or_b32     v8,  v10, 16, v8
  v_lshl_or_b32     v8,  v11, 24, v8
  v_add_nc_u32_e32  v15, v14, v0
  global_store_b32  v15, v8, s[42:43]
  s_mov_b32         exec_lo, s25
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  global_store_b64  v14, v[12:13], s[42:43] offset:16
  s_mov_b32         exec_lo, s25
.Lhcupq8q_exit:
  s_endpgm
.end_kernel
)ASM";
    }

    // =========================================================================
    // Wave 1C-5B: hc_mix_fused_q8_0: One-Launch Zero-Work-Stealing Decode Mixer!
    //   Fuses hc_down_inject + scale + SiLU + hc_up + sigmoid + hc_pre + inline Q8_16
    //   into ONE kernel launch (grid_x = 65 WGs on 40 CUs, WG = 128, LDS = 512 B, VGPRs = 56).
    //   Phase 1: static strided 4 rows/tile (65 tiles -> ALL 65 run in 1 wave, 0 tail, 0 idle CUs!)
    //   Phase 2: static strided 16 cols/unit (4 cols/wave, 0 Phase-2 atomics, 0 claim barriers!)
    //   Only 2 atomics total in the entire kernel (done0 barrier + self-zeroing exit)!
    // =========================================================================
    {
        s += R"ASM(
.kernel hc_mix_fused_q8_0
  .workgroup_id x
  .vgprs 56
  .sgprs 80
  .lds 512
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[44:47], s[0:1], 0x00      ; w_dn_va[44:45], x_q8_va[46:47]
  s_load_b128 s[48:51], s[0:1], 0x10      ; w_up_va[48:49], xn_f32_va[50:51]
  s_load_b128 s[52:55], s[0:1], 0x20      ; sc_dst_va[52:53], pre_dst_va[54:55]
  s_load_b128 s[56:59], s[0:1], 0x30      ; q8_out_va[56:57], ws_va[58:59]
  s_load_b128 s[60:63], s[0:1], 0x40      ; K_blk(60), N_dn(61), n_lo(62), n_embd(63)
  s_load_b128 s[64:67], s[0:1], 0x50      ; w_dn_nb1(64), w_up_nb1(65), xn_nb1(66), scale_dn(67)
  s_load_b128 s[68:71], s[0:1], 0x60      ; scale_up(68), grid_x(69), n_dn_tiles(70), n_up_units(71)
  s_load_b64  s[40:41], s[0:1], 0x70      ; silu_dst_va[40:41]
  v_mov_b32_e32     v55, v0               ; orig_tid (0..127)
  v_lshrrev_b32_e32 v1,  5, v0            ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s39, v1
  s_waitcnt lgkmcnt(0)

  ; Precompute Phase 1 Q8_0 / Q8_16 offsets (v5..v8, v39)
  v_lshrrev_b32_e32 v39, 2, v0            ; blk (0..7)
  v_and_b32_e32     v7,  3, v0            ; sub (0..3)
  v_mul_lo_u32      v6,  v39, 34          ; d_off
  v_lshlrev_b32_e32 v7,  3, v7
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; qs_off
  v_lshrrev_b32_e32 v9,  1, v0            ; ib16 (0..15)
  v_mul_lo_u32      v9,  v9, 24
  v_and_b32_e32     v10, 1, v0
  v_lshlrev_b32_e32 v10, 3, v10
  v_add_nc_u32_e32  v5,  v9, v10          ; x_qs_off
  v_add_nc_u32_e32  v8,  16, v9           ; x_d_off
  v_mov_b32_e32     v53, 1

  ; ================= PHASE 1: Static strided hc_down_inject (4 rows/tile, 0 claim atomics!) =================
  s_mov_b32    s32, s2                    ; tile = wg_id
.Lhcmf_p1_lp:
  s_cmp_ge_u32 s32, s70
  s_cbranch_scc1 .Lhcmf_p1_finish

  s_lshl_b32   s33, s32, 2
  s_add_u32    s33, s33, s39              ; row = tile*4 + wave_id
  s_cmp_ge_u32 s33, s61
  s_cbranch_scc1 .Lhcmf_p1_next

  s_mul_i32    s24, s33, s64
  s_mul_hi_u32 s25, s33, s64
  s_add_u32    s8,  s44, s24
  s_addc_u32   s9,  s45, s25              ; w_row_va
  s_mov_b64    s[34:35], s[46:47]         ; x_q8_va
  v_mov_b32_e32 v1, 0
  s_mov_b32    s26, 0

  ; Double-buffered 8-block DP4A loop over K_blk (multiple of 8: 256 for K=8192!)
  global_load_b64  v[12:13], v5, s[34:35]
  global_load_b32  v14,      v8, s[34:35]
  global_load_u16  v16,      v6, s[8:9] slc
  global_load_b64  v[20:21], v7, s[8:9] slc
  s_add_u32  s34, s34, 384
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  272
  s_addc_u32 s9,  s9,  0
  s_add_u32  s26, s26, 8
.Lhcmf_p1_k:
  s_cmp_lt_u32 s26, s60
  s_cbranch_scc0 .Lhcmf_p1_last0
  global_load_b64  v[36:37], v5, s[34:35]
  global_load_b32  v38,      v8, s[34:35]
  global_load_u16  v40,      v6, s[8:9] slc
  global_load_b64  v[44:45], v7, s[8:9] slc
  s_add_u32  s34, s34, 384
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  272
  s_addc_u32 s9,  s9,  0
  s_add_u32  s26, s26, 8
  s_waitcnt  vmcnt(4)
  v_cvt_f32_f16_e32 v9,  v16
  v_dot4_i32_iu8    v10, v20, v12, 0   neg_lo:[1,1,0]
  v_dot4_i32_iu8    v10, v21, v13, v10 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v10, v10
  v_mul_f32_e32     v9,  v9,  v14
  v_fmac_f32_e32    v1,  v9,  v10
  s_cmp_lt_u32 s26, s60
  s_cbranch_scc0 .Lhcmf_p1_last1
  global_load_b64  v[12:13], v5, s[34:35]
  global_load_b32  v14,      v8, s[34:35]
  global_load_u16  v16,      v6, s[8:9] slc
  global_load_b64  v[20:21], v7, s[8:9] slc
  s_add_u32  s34, s34, 384
  s_addc_u32 s35, s35, 0
  s_add_u32  s8,  s8,  272
  s_addc_u32 s9,  s9,  0
  s_add_u32  s26, s26, 8
  s_waitcnt  vmcnt(4)
  v_cvt_f32_f16_e32 v9,  v40
  v_dot4_i32_iu8    v10, v44, v36, 0   neg_lo:[1,1,0]
  v_dot4_i32_iu8    v10, v45, v37, v10 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v10, v10
  v_mul_f32_e32     v9,  v9,  v38
  v_fmac_f32_e32    v1,  v9,  v10
  s_branch .Lhcmf_p1_k
.Lhcmf_p1_last0:
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v9,  v16
  v_dot4_i32_iu8    v10, v20, v12, 0   neg_lo:[1,1,0]
  v_dot4_i32_iu8    v10, v21, v13, v10 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v10, v10
  v_mul_f32_e32     v9,  v9,  v14
  v_fmac_f32_e32    v1,  v9,  v10
  s_branch .Lhcmf_p1_red
.Lhcmf_p1_last1:
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v9,  v40
  v_dot4_i32_iu8    v10, v44, v36, 0   neg_lo:[1,1,0]
  v_dot4_i32_iu8    v10, v45, v37, v10 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v10, v10
  v_mul_f32_e32     v9,  v9,  v38
  v_fmac_f32_e32    v1,  v9,  v10
.Lhcmf_p1_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v9, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v9

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lhcmf_p1_st_sk
  v_mul_f32_e32 v1, s67, v1               ; scaled = scale_dn * dot
  s_lshl_b32    s24, s33, 2
  v_mov_b32_e32 v9, s24
  s_cmp_lt_u32  s33, s62                  ; row < n_lo (256)?
  s_cbranch_scc0 .Lhcmf_p1_inj
  v_mul_f32_e32 v10, 0xbfb8aa3b, v1
  v_exp_f32_e32 v10, v10
  v_add_f32_e32 v10, 1.0, v10
  v_rcp_f32_e32 v10, v10
  v_mul_f32_e32 v1,  v1,  v10             ; silu(scaled)
  global_store_b32 v9, v1, s[58:59] glc dlc
  s_or_b32     s25, s40, s41
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Lhcmf_p1_st_sk
  global_store_b32 v9, v1, s[40:41]
  s_branch .Lhcmf_p1_st_sk
.Lhcmf_p1_inj:
  global_store_b32 v9, v1, s[52:53] glc dlc
.Lhcmf_p1_st_sk:
  s_mov_b32 exec_lo, s36
.Lhcmf_p1_next:
  s_add_u32 s32, s32, s69
  s_branch .Lhcmf_p1_lp

  ; ================= PHASE 1 -> PHASE 2 BARRIER (1 atomic/WG!) =================
.Lhcmf_p1_finish:
  s_waitcnt_vscnt null, 0
  s_barrier
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc0 .Lhcmf_p1_sync
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lhcmf_p1_wsk
  v_mov_b32_e32 v54, 1028
  global_atomic_add_u32 v52, v54, v53, s[58:59] glc
  s_waitcnt vmcnt(0)
.Lhcmf_p1_spin:
  global_load_b32 v52, v54, s[58:59] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s32, v52
  s_cmp_lt_u32 s32, s69                   ; wait until all grid_x WGs finished Phase 1!
  s_cbranch_scc0 .Lhcmf_p1_wsk
  s_nop 15
  s_branch .Lhcmf_p1_spin
.Lhcmf_p1_wsk:
  s_mov_b32 exec_lo, s36
.Lhcmf_p1_sync:
  s_barrier

  ; ================= QUANTIZE lo[0..255] -> LDS[0..383] (2 passes of 128 threads!) =================
  v_lshlrev_b32_e32 v3, 2, v55
  global_load_b32   v4,  v3, s[58:59] glc
  global_load_b32   v48, v3, s[58:59] offset:512 glc
  v_lshrrev_b32_e32 v1, 4, v55            ; blk16 (0..7)
  v_and_b32_e32     v2, 15, v55           ; elem (0..15)
  v_mul_lo_u32      v14, v1, 24
  s_waitcnt vmcnt(1)
  ; Pass 0: lo[0..127] -> LDS[0..191]
  v_and_b32_e32 v5, 0x7fffffff, v4
  v_mov_b32_e32 v6, v4
)ASM";
        static const char * kSwHcmf[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwHcmf[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwHcmf[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += R"ASM(  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6
  v_mul_f32_e32     v8,  v4, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8
  ds_swizzle_b32    v9,  v8 offset:0x041f
  ds_swizzle_b32    v10, v8 offset:0x081f
  ds_swizzle_b32    v11, v8 offset:0x0c1f
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32     v15, 3, v2
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s24, vcc_lo
  v_lshl_or_b32     v8,  v9,  8,  v8
  v_lshl_or_b32     v8,  v10, 16, v8
  v_lshl_or_b32     v8,  v11, 24, v8
  v_add_nc_u32_e32  v15, v14, v2
  ds_store_b32      v15, v8
  s_mov_b32         exec_lo, s24
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s24, vcc_lo
  ds_store_b64      v14, v[12:13] offset:16
  s_mov_b32         exec_lo, s24

  ; Pass 1: lo[128..255] -> LDS[192..383]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v5, 0x7fffffff, v48
  v_mov_b32_e32 v6, v48
)ASM";
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v7, v5 offset:"; s += kSwHcmf[st]; s += "\n";
            s += "  ds_swizzle_b32 v8, v6 offset:"; s += kSwHcmf[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v7\n";
            s += "  v_add_f32_e32 v6, v6, v8\n";
        }
        s += R"ASM(  v_rcp_f32_e32     v7,  v5
  v_mul_f32_e32     v7,  0x42fe0000, v7
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7,  0, v7, vcc_lo
  v_mul_f32_e32     v12, 0x3c010204, v5
  v_mul_f32_e32     v13, 0x3e800000, v6
  v_mul_f32_e32     v8,  v48, v7
  v_rndne_f32_e32   v8,  v8
  v_cvt_i32_f32_e32 v8,  v8
  v_and_b32_e32     v8,  0xff, v8
  ds_swizzle_b32    v9,  v8 offset:0x041f
  ds_swizzle_b32    v10, v8 offset:0x081f
  ds_swizzle_b32    v11, v8 offset:0x0c1f
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32     v15, 3, v2
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s24, vcc_lo
  v_lshl_or_b32     v8,  v9,  8,  v8
  v_lshl_or_b32     v8,  v10, 16, v8
  v_lshl_or_b32     v8,  v11, 24, v8
  v_add_nc_u32_e32  v15, v14, v2
  ds_store_b32      v15, v8 offset:192
  s_mov_b32         exec_lo, s24
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s24, vcc_lo
  ds_store_b64      v14, v[12:13] offset:208
  s_mov_b32         exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Preload lo_q8 ONCE per wave into v[12:13](q0,q1) & v14(d_lo)!
  v_lshrrev_b32_e32 v5, 1, v0
  v_mul_lo_u32      v5, v5, 24
  v_and_b32_e32     v6, 1, v0
  v_lshlrev_b32_e32 v6, 3, v6
  v_add_nc_u32_e32  v6, v5, v6
  ds_load_b64       v[12:13], v6
  ds_load_b32       v14,      v5 offset:16
  v_lshrrev_b32_e32 v5, 2, v0
  v_and_b32_e32     v6, 3, v0
  v_mul_lo_u32      v7, v5, 34
  v_lshlrev_b32_e32 v8, 3, v6
  v_add_nc_u32_e32  v8, 2, v8
  v_add_nc_u32_e32  v8, v7, v8
  v_add_nc_u32_e32  v28, s65, v7
  v_add_nc_u32_e32  v29, s65, v8
  s_mul_i32         s42, s63, s65         ; stream_w_stride_lo = n_embd * w_up_nb1
  s_mul_hi_u32      s43, s63, s65         ; stream_w_stride_hi
  s_lshl_b32        s38, s65, 1           ; 2 * w_up_nb1
  s_waitcnt lgkmcnt(0)

  ; ================= PHASE 2: Static strided hc_up_pre + inline Q8_16 (4 cols/wave, 0 atomics!) =================
  s_mov_b32    s32, s2                    ; unit = wg_id
.Lhcmf_p2_lp:
  s_cmp_ge_u32 s32, s71
  s_cbranch_scc1 .Lhcmf_p2_done

  s_lshl_b32   s27, s32, 4                ; unit * 16
  s_lshl_b32   s24, s39, 2                ; wave_id * 4
  s_add_u32    s27, s27, s24              ; c0 = unit*16 + wave_id*4
  s_lshl_b32   s24, s27, 2
  s_lshr_b32   s25, s27, 30
  s_add_u32    s28, s50, s24
  s_addc_u32   s29, s51, s25              ; xn_col0
  s_add_u32    s30, s54, s24
  s_addc_u32   s31, s55, s25              ; pre_dst0

  s_mul_i32    s24, s27, s65
  s_mul_hi_u32 s25, s27, s65
  s_add_u32    s8,  s48, s24
  s_addc_u32   s9,  s49, s25
  s_add_u32    s10, s8,  s42
  s_addc_u32   s11, s9,  s43
  s_add_u32    s12, s10, s42
  s_addc_u32   s13, s11, s43
  s_add_u32    s14, s12, s42
  s_addc_u32   s15, s13, s43

  s_mov_b32    s37, 0                     ; pair = 0 (c0,c1), then 1 (c2,c3)
.Lhcmf_p2_pair:
  global_load_u16  v16,      v7, s[8:9]   slc
  global_load_b64  v[20:21], v8, s[8:9]   slc
  global_load_u16  v17,      v7, s[10:11] slc
  global_load_b64  v[22:23], v8, s[10:11] slc
  global_load_u16  v18,      v7, s[12:13] slc
  global_load_b64  v[24:25], v8, s[12:13] slc
  global_load_u16  v19,      v7, s[14:15] slc
  global_load_b64  v[26:27], v8, s[14:15] slc
)ASM";
        for (int st = 0; st < 4; ++st) {
            char b[512];
            std::snprintf(b, sizeof(b),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cvt_f32_f16_e32 v30, v%d\n"
                "  v_dot4_i32_iu8    v%d, v%d, v12, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v%d, v%d, v13, v%d neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v30, v30, v14\n"
                "  v_mul_f32_e32     v%d, v%d, v30\n",
                6 - 2 * st, 16 + st,
                1 + st, 20 + 2 * st, 1 + st, 21 + 2 * st, 1 + st,
                1 + st, 1 + st, 1 + st, 1 + st);
            s += b;
        }
        s += R"ASM(
  global_load_u16  v16,      v28, s[8:9]   slc
  global_load_b64  v[20:21], v29, s[8:9]   slc
  global_load_u16  v17,      v28, s[10:11] slc
  global_load_b64  v[22:23], v29, s[10:11] slc
  global_load_u16  v18,      v28, s[12:13] slc
  global_load_b64  v[24:25], v29, s[12:13] slc
  global_load_u16  v19,      v28, s[14:15] slc
  global_load_b64  v[26:27], v29, s[14:15] slc

  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  ds_swizzle_b32 v34, v3 offset:0x401f
  ds_swizzle_b32 v35, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v33
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v35

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcmf_c0_dn
  v_mov_b32_e32    v32, 0
  v_mov_b32_e32    v33, s66
  v_add_nc_u32_e32 v34, s66, v33
  v_add_nc_u32_e32 v35, s66, v34
  global_load_b64  v[36:37], v32, s[28:29]
  global_load_b64  v[38:39], v33, s[28:29]
  global_load_b64  v[40:41], v34, s[28:29]
  global_load_b64  v[42:43], v35, s[28:29]
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v1, v1, v36
  v_fmac_f32_e32 v1, v2, v38
  v_fmac_f32_e32 v1, v3, v40
  v_fmac_f32_e32 v1, v4, v42
  v_mul_f32_e32  v1, s68, v1
  global_store_b32 v32, v1, s[30:31]
  s_lshl_b32       s25, s39, 4
  s_lshl_b32       s26, s37, 3
  s_add_u32        s25, s25, s26          ; wave_id*16 + pair*8
  v_mov_b32_e32    v34, s25
  ds_store_b32     v34, v1 offset:384
.Lhcmf_c0_dn:
  s_mov_b32 exec_lo, s24
  s_waitcnt vmcnt(0)
)ASM";
        for (int st = 0; st < 4; ++st) {
            char b[512];
            std::snprintf(b, sizeof(b),
                "  v_cvt_f32_f16_e32 v30, v%d\n"
                "  v_dot4_i32_iu8    v%d, v%d, v12, 0   neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v%d, v%d, v13, v%d neg_lo:[1,1,0]\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v30, v30, v14\n"
                "  v_mul_f32_e32     v%d, v%d, v30\n",
                16 + st,
                1 + st, 20 + 2 * st, 1 + st, 21 + 2 * st, 1 + st,
                1 + st, 1 + st, 1 + st, 1 + st);
            s += b;
        }
        s += R"ASM(
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  ds_swizzle_b32 v34, v3 offset:0x401f
  ds_swizzle_b32 v35, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v33
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v35

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhcmf_c1_dn
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 1.0, v1
  v_add_f32_e32 v2, 1.0, v2
  v_add_f32_e32 v3, 1.0, v3
  v_add_f32_e32 v4, 1.0, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  v_mul_f32_e32  v1, v1, v37
  v_fmac_f32_e32 v1, v2, v39
  v_fmac_f32_e32 v1, v3, v41
  v_fmac_f32_e32 v1, v4, v43
  v_mul_f32_e32  v1, s68, v1
  v_mov_b32_e32  v32, 4
  global_store_b32 v32, v1, s[30:31]
  s_lshl_b32     s25, s39, 4
  s_lshl_b32     s26, s37, 3
  s_add_u32      s25, s25, s26
  v_mov_b32_e32  v34, s25
  ds_store_b32   v34, v1 offset:388
.Lhcmf_c1_dn:
  s_mov_b32 exec_lo, s24

  s_cmp_eq_u32 s37, 0
  s_cbranch_scc0 .Lhcmf_p2_q8
  s_mov_b32    s37, 1
  s_add_u32    s8,  s8,  s38
  s_addc_u32   s9,  s9,  0
  s_add_u32    s10, s10, s38
  s_addc_u32   s11, s11, 0
  s_add_u32    s12, s12, s38
  s_addc_u32   s13, s13, 0
  s_add_u32    s14, s14, s38
  s_addc_u32   s15, s15, 0
  s_add_u32    s28, s28, 8
  s_addc_u32   s29, s29, 0
  s_add_u32    s30, s30, 8
  s_addc_u32   s31, s31, 0
  s_branch .Lhcmf_p2_pair

.Lhcmf_p2_q8:
  s_or_b32     s24, s56, s57
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lhcmf_p2_next
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc0 .Lhcmf_p2_next
  s_mov_b32    s36, exec_lo
  s_mov_b32    exec_lo, 0x0000ffff
  v_lshlrev_b32_e32 v3, 2, v0
  ds_load_b32  v4, v3 offset:384
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v5, 0x7fffffff, v4
  v_mov_b32_e32 v6, v4
)ASM";
        for (int st = 0; st < 4; ++st) {
            s += "  ds_swizzle_b32 v32, v5 offset:"; s += kSwHcmf[st]; s += "\n";
            s += "  ds_swizzle_b32 v33, v6 offset:"; s += kSwHcmf[st]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_max_f32_e32 v5, v5, v32\n";
            s += "  v_add_f32_e32 v6, v6, v33\n";
        }
        s += R"ASM(  v_rcp_f32_e32     v32, v5
  v_mul_f32_e32     v32, 0x42fe0000, v32
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v32, 0, v32, vcc_lo
  v_mul_f32_e32     v36, 0x3c010204, v5
  v_mul_f32_e32     v37, 0x3e800000, v6
  v_mul_f32_e32     v33, v4, v32
  v_rndne_f32_e32   v33, v33
  v_cvt_i32_f32_e32 v33, v33
  v_and_b32_e32     v33, 0xff, v33
  ds_swizzle_b32    v34, v33 offset:0x041f
  ds_swizzle_b32    v35, v33 offset:0x081f
  ds_swizzle_b32    v38, v33 offset:0x0c1f
  s_waitcnt lgkmcnt(0)
  s_mul_i32         s24, s32, 24
  v_mov_b32_e32     v39, s24
  v_and_b32_e32     v40, 3, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v40
  s_and_saveexec_b32 s25, vcc_lo
  v_lshl_or_b32     v33, v34, 8,  v33
  v_lshl_or_b32     v33, v35, 16, v33
  v_lshl_or_b32     v33, v38, 24, v33
  v_add_nc_u32_e32  v40, v39, v0
  global_store_b32  v40, v33, s[56:57]
  s_mov_b32         exec_lo, s25
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  global_store_b64  v39, v[36:37], s[56:57] offset:16
  s_mov_b32         exec_lo, s25
  s_mov_b32         exec_lo, s36
.Lhcmf_p2_next:
  s_add_u32 s32, s32, s69
  s_cmp_lt_u32 s32, s71
  s_cbranch_scc0 .Lhcmf_p2_done
  s_or_b32 s24, s56, s57
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lhcmf_p2_lp
  s_barrier
  s_branch .Lhcmf_p2_lp

  ; ================= SELF-ZEROING EXIT =================
.Lhcmf_p2_done:
  s_waitcnt_vscnt null, 0
  s_barrier
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc0 .Lhcmf_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lhcmf_exit
  v_mov_b32_e32 v54, 1036
  global_atomic_add_u32 v52, v54, v53, s[58:59] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s32, v52
  s_sub_u32    s33, s69, 1
  s_cmp_eq_u32 s32, s33
  s_cbranch_scc0 .Lhcmf_exit
  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
  v_mov_b32_e32 v54, 1024
  global_store_b128 v54, v[48:51], s[58:59] glc dlc
.Lhcmf_exit:
  s_endpgm
.end_kernel
)ASM";
    }
}

} // namespace ggml_kiln
