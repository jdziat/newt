#pragma once

// High-performance GFX11 AMDGCN BITCOS ternary (~1.48 bpw) MatMul kernels:
// - bitcos_mul_mat_f32:   32 rows/WG (8 wave32s x 4 rows), 4,224 B bank-conflict-free LDS sh_x,
//                         1-cycle v_bcnt_u32_b32 + v_alignbit_b32 + v_ctz_i32_b32_e32,
//                         4-way unrolled zero-skipping, dense + MoE _ID, fused bias + SpQR CSR!
// - bitcos_mul_mat_id_t8: 8-token expert-batched MoE prefill using moe_plan_t8 tasks!
//                         16 rows/WG (16 8-lane sub-warps), 8,448 B LDS (8 tokens x 256 floats),
//                         8x bitmap/sign/prefix-sum/ctz reuse + fused bias + SpQR CSR!

#include <cstdint>
#include <cstdio>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_bitcos_t {
    uint64_t bm_va;        // 0:   bitmap I8 [bm_row_bytes, d_out(, n_expert)]
    uint64_t sg_va;        // 8:   compacted nonzero signs I8
    uint64_t off_va;       // 16:  row_nz_off I32 [n_expert * d_out + 1]
    uint64_t sc_va;        // 24:  scales F16 or F32
    uint64_t x_va;         // 32:  activations F32
    uint64_t ids_va;       // 40:  expert ids I32 (or moe_plan_t8 tasks_va for _id_t8)
    uint64_t b_va;         // 48:  optional bias F16 or F32
    uint64_t dst_va;       // 56:  output F32
    uint64_t rp_va;        // 64:  optional SpQR CSR row_ptr I32
    uint64_t ci_va;        // 72:  optional SpQR CSR col_idx I32
    uint64_t cv_va;        // 80:  optional SpQR CSR val F16 or F32
    uint32_t d_out;        // 88
    uint32_t d_in;         // 92:  multiple of 32
    uint32_t bm_row_bytes; // 96:  d_in >> 3
    uint32_t sg_bytes;     // 100: byte length of signs buffer
    uint32_t flags;        // 104: bit0=is_id, bit1=per_row_scale, bit2=scale_f16, bit3=has_bias, bit4=bias_f16, bit5=has_csr, bit6=csr_f16
    uint32_t n_used;       // 108
    uint32_t n_x;          // 112
    uint32_t n_expert;     // 116
    uint32_t bm_nb1;       // 120
    uint32_t bm_nb2;       // 124
    uint32_t sc_nb1;       // 128
    uint32_t b_nb1;        // 132
    uint32_t x_nb1;        // 136
    uint32_t x_nb2;        // 140
    uint32_t ids_nb0;      // 144
    uint32_t ids_nb1;      // 148
    uint32_t dst_nb1;      // 152
    uint32_t dst_nb2;      // 156
};
static_assert(sizeof(ka_bitcos_t) == 160, "ka_bitcos_t size");

struct alignas(8) ka_l2_clip_t {
    uint64_t src_va;       // 0
    uint64_t dst_va;       // 8
    uint32_t ne0;          // 16: elements per row
    uint32_t nb01;         // 20: row stride bytes
    float    scale;        // 24
    float    bias;         // 28
    float    cmin;         // 32
    float    cmax;         // 36
};
static_assert(sizeof(ka_l2_clip_t) == 40, "ka_l2_clip_t size");

struct alignas(8) ka_concat_2d_t {
    uint64_t src0_va;      // 0
    uint64_t src1_va;      // 8
    uint64_t dst_va;       // 16
    uint32_t ne0_d;        // 24
    uint32_t split_n;      // 28: src0->ne[dim]
    uint32_t dim;          // 32: 0, 1, or 2
    uint32_t nb00;         // 36
    uint32_t nb01;         // 40
    uint32_t nb02;         // 44
    uint32_t nb10;         // 48
    uint32_t nb11;         // 52
    uint32_t nb12;         // 56
    uint32_t nb0;          // 60
    uint32_t nb1;          // 64
    uint32_t nb2;          // 68
    uint32_t ne2_d;        // 72: if != 0, wg_z = i3 * ne2_d + i2 (arbitrary-stride 4D)
    uint32_t nb03;         // 76
    uint32_t nb13;         // 80
    uint32_t nb3;          // 84
};
static_assert(sizeof(ka_concat_2d_t) == 88, "ka_concat_2d_t size");

struct alignas(8) ka_msg_gate_t {
    uint64_t h_va;         // 0
    uint64_t fg_va;        // 8
    uint64_t mg_va;        // 16
    uint64_t msg_va;       // 24
    uint64_t dst_va;       // 32
    uint32_t n;            // 40
    uint32_t pad0;         // 44
};
static_assert(sizeof(ka_msg_gate_t) == 48, "ka_msg_gate_t size");

struct alignas(8) ka_add_scale_t {
    uint64_t a_va;         // 0
    uint64_t b_va;         // 8
    uint64_t dst_va;       // 16
    uint32_t n;            // 24
    float    scale;        // 28
    float    bias;         // 32
    uint32_t pad0;         // 36
};
static_assert(sizeof(ka_add_scale_t) == 40, "ka_add_scale_t size");

struct alignas(8) ka_inkling_sconv_bs1_t {
    uint64_t x_va;         // 0:  F32 [C]
    uint64_t prev_va;      // 8:  F32 [d_conv, C] (contiguous)
    uint64_t w_va;         // 16: F32 [d_conv + 1, C] (stride w_nb1)
    uint64_t dst_state_va; // 24: F32 [d_conv, C] (contiguous)
    uint64_t dst_out_va;   // 32: F32 [C]
    uint32_t C;            // 40
    uint32_t d_conv;       // 44 (>= 1)
    uint32_t w_nb1;        // 48
    float    scale;        // 52
};
static_assert(sizeof(ka_inkling_sconv_bs1_t) == 56, "ka_inkling_sconv_bs1_t size");

struct alignas(8) ka_inkling_l2_clip_scale_t {
    uint64_t src_va;       // 0:  F32 [ne0, ne1, ne2]
    uint64_t scale_va;     // 8:  optional F32 [ne0, ne1, 1] (0 = none)
    uint64_t dst_va;       // 16: F32 [ne0, ne1, ne2]
    uint32_t ne0;          // 24: 1..128
    uint32_t nb01;         // 28
    uint32_t nb02;         // 32
    uint32_t nbd1;         // 36
    uint32_t nbd2;         // 40
    uint32_t nbs1;         // 44: scale row stride (0 if broadcast ne1==1)
    float    eps;          // 48: l2_norm eps (threshold)
    float    out_scale;    // 52: trailing scale factor
};
static_assert(sizeof(ka_inkling_l2_clip_scale_t) == 56, "ka_inkling_l2_clip_scale_t size");

struct alignas(8) ka_inkling_sconv_mN_t {
    uint64_t x_va;         // 0:  F32 [C, M]
    uint64_t prev_va;      // 8:  F32 [3, C] (contiguous)
    uint64_t w_va;         // 16: F32 [4, C] (stride w_nb1)
    uint64_t dst_state_va; // 24: F32 [3, C] (or [3, K, C] when kw > 0)
    uint64_t dst_out_va;   // 32: F32 [C, M]
    uint64_t res_va;       // 40: optional F32 [C, M] residual add (0 = none)
    uint32_t C;            // 48
    uint32_t M;            // 52 (>= 1)
    uint32_t w_nb1;        // 56
    float    scale;        // 60
    uint32_t x_nb1;        // 64
    uint32_t out_nb1;      // 68
    uint32_t res_nb1;      // 72
    uint32_t kw;           // 76: 0 = single-slot CPY, >0 = Kw rollback slots (SET_ROWS)
    uint64_t slot_stride;  // 80: bytes between rollback slots (slots->nb[1]) when kw > 0
};
static_assert(sizeof(ka_inkling_sconv_mN_t) == 88, "ka_inkling_sconv_mN_t size");

struct alignas(8) ka_inkling_dsconv_mN_t {
    uint64_t x_va;         // 0:  F32 [C, M]
    uint64_t prev_va;      // 8:  F32 [3, C] (contiguous)
    uint64_t w_va;         // 16: F32 [4, C] (stride w_nb1)
    uint64_t dyn_va;       // 24: F32 [4, n_heads, M] (contiguous)
    uint64_t dst_state_va; // 32: F32 [3, C] (contiguous)
    uint64_t dst_out_va;   // 40: F32 [C, M]
    uint32_t C;            // 48
    uint32_t M;            // 52 (>= 1)
    uint32_t w_nb1;        // 56
    float    scale;        // 60
    uint32_t x_nb1;        // 64
    uint32_t out_nb1;      // 68
    uint32_t dyn_nb2;      // 72: 4 * n_heads * 4 (token stride in dyn)
    uint32_t hd_shift;     // 76: log2(head_dim)
};
static_assert(sizeof(ka_inkling_dsconv_mN_t) == 80, "ka_inkling_dsconv_mN_t size");

struct alignas(8) ka_inkling_sconv_tree_t {
    uint64_t x_va;         // 0:  F32 [C, M]
    uint64_t prev_va;      // 8:  F32 [3, C] (contiguous)
    uint64_t w_va;         // 16: F32 [4, C] (stride w_nb1)
    uint64_t dst_state_va; // 24: F32 [3, K, C] (slot stride = slot_stride)
    uint64_t dst_out_va;   // 32: F32 [C, M]
    uint64_t res_va;       // 40: optional F32 [C, M] residual add (0 = none)
    uint64_t taps_va;      // 48: uint32_t[M] packed 4x uint8 tap indices in [0, 3+M-1]
    uint64_t slot_stride;  // 56: bytes between rollback slots (slots->nb[1])
    uint32_t C;            // 64
    uint32_t M;            // 68 (tree nodes, 1..64)
    uint32_t w_nb1;        // 72
    float    scale;        // 76
    uint32_t x_nb1;        // 80
    uint32_t out_nb1;      // 84
    uint32_t res_nb1;      // 88
    uint32_t _pad;         // 92
};
static_assert(sizeof(ka_inkling_sconv_tree_t) == 96, "ka_inkling_sconv_tree_t size");

struct alignas(8) ka_inkling_dsconv_tree_t {
    uint64_t x_va;         // 0:  F32 [C, M]
    uint64_t prev_va;      // 8:  F32 [3, C] (contiguous)
    uint64_t w_va;         // 16: F32 [4, C] (stride w_nb1)
    uint64_t dyn_va;       // 24: F32 [4, n_heads, M] (contiguous)
    uint64_t dst_state_va; // 32: F32 [3, K, C] (slot stride = slot_stride)
    uint64_t dst_out_va;   // 40: F32 [C, M]
    uint64_t taps_va;      // 48: uint32_t[M] packed 4x uint8 tap indices in [0, 3+M-1]
    uint64_t slot_stride;  // 56: bytes between rollback slots (slots->nb[1])
    uint32_t C;            // 64
    uint32_t M;            // 68 (tree nodes, 1..64)
    uint32_t w_nb1;        // 72
    float    scale;        // 76
    uint32_t x_nb1;        // 80
    uint32_t out_nb1;      // 84
    uint32_t dyn_nb2;      // 88: 4 * n_heads * 4 (token stride in dyn)
    uint32_t hd_shift;     // 92: log2(head_dim)
};
static_assert(sizeof(ka_inkling_dsconv_tree_t) == 96, "ka_inkling_dsconv_tree_t size");

struct alignas(8) ka_inkling_attn_res_mix_t {
    uint64_t states_va;    // 0:  F32 [2304, S_prev, T] (or [2304, S, T] if cur_va==0)
    uint64_t query_va;     // 8:  F32 [2304, Q, 1]
    uint64_t dst_va;       // 16: F32 [Q, 2304, T] (contiguous)
    uint32_t S_prev;       // 24: 0..15 if cur_va!=0, else 1..16
    uint32_t Q;            // 28: >= 1
    uint32_t st_nb1;       // 32: states->nb[1]
    uint32_t st_nb2;       // 36: states->nb[2]
    uint32_t q_nb1;        // 40: query->nb[1] (0 if Q==1)
    float    scale;        // 44: 1 / sqrt(2304)
    uint64_t cur_va;       // 48: optional F32 [2304, T] to RMS-norm & append as slice S_prev (0 = none)
    uint32_t cur_nb1;      // 56: cur token stride bytes
    float    cur_eps;      // 60: rms_norm eps for cur
};
static_assert(sizeof(ka_inkling_attn_res_mix_t) == 64, "ka_inkling_attn_res_mix_t size");

struct alignas(8) ka_inkling_ctrl_norm_t {
    uint64_t a_va;         // 0:  F32 [2304, T]
    uint64_t b_va;         // 8:  F32 [2304, T]
    uint64_t dst_va;       // 16: F32 [2304, 2, T]
    uint32_t a_nb2;        // 24: token stride of a
    uint32_t b_nb2;        // 28: token stride of b
    uint32_t d_nb1;        // 32: dst slice stride (2304*4)
    uint32_t d_nb2;        // 36: dst token stride (4608*4)
    float    eps;          // 40: rms_norm eps
    uint32_t pad0;         // 44
};
static_assert(sizeof(ka_inkling_ctrl_norm_t) == 48, "ka_inkling_ctrl_norm_t size");

struct alignas(8) ka_inkling_rel_bias_wmma_t {
    uint64_t a_va;         // 0:  F32 [16, N_unpad] (K=16 floats = 64 B/row)
    uint64_t b_va;         // 8:  F32 [16, M_total] (contiguous, 64 B/row)
    uint64_t sinks_va;     // 16: F32 [M_total] (contiguous)
    uint64_t dst_va;       // 24: F32 [N_pad, M_total] (contiguous)
    uint32_t N_unpad;      // 32
    uint32_t N_pad;        // 36: N_unpad + 1
    uint32_t M_total;      // 40: H * T
    uint32_t a_nb1;        // 44: row stride in bytes (64 when contiguous)
};
static_assert(sizeof(ka_inkling_rel_bias_wmma_t) == 48, "ka_inkling_rel_bias_wmma_t size");


struct alignas(8) ka_situ_t {
    uint64_t gate_va;      // 0:  F32 [ne0, ne1, ne2]
    uint64_t up_va;        // 8:  F32 [ne0, ne1, ne2]
    uint64_t dst_va;       // 16: F32 [ne0, ne1, ne2]
    uint32_t ne0;          // 24
    uint32_t nb_g1;        // 28
    uint32_t nb_g2;        // 32
    uint32_t nb_u1;        // 36
    uint32_t nb_u2;        // 40
    uint32_t nb_d1;        // 44
    uint32_t nb_d2;        // 48
    uint32_t pad0;         // 52
    float    s0;           // 56: gate pre-tanh scale
    float    b0;           // 60: gate pre-tanh bias
    float    s1;           // 64: gate post-tanh scale
    float    b1;           // 68: gate post-tanh bias
    float    s2;           // 72: up pre-tanh scale
    float    b2;           // 76: up pre-tanh bias
    float    s3;           // 80: up post-tanh scale
    float    b3;           // 84: up post-tanh bias
};
static_assert(sizeof(ka_situ_t) == 88, "ka_situ_t size");


inline void append_bitcos_kernels(std::string & s) {
    // =========================================================================
    // 1. bitcos_mul_mat_f32: 32 rows/WG (256 threads = 8 wave32s x 4 rows)
    //    grid = { ceil(d_out/32), n_used, n_tok }, wg = { 256, 1, 1 }, lds = 4224
    // =========================================================================
    s += R"ASM(
.kernel bitcos_mul_mat_f32
  .workgroup_id x y z
  .vgprs 56
  .sgprs 64
  .lds 4224
  .kernarg_size 160
  .max_workgroup_size 256
  .arg by_value 0 160

  s_load_b128 s[8:11],  s[0:1], 0x0       ; bm_va, sg_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; off_va, sc_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, ids_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; b_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x58      ; d_out, d_in, bm_row_bytes, sg_bytes
  s_load_b128 s[28:31], s[0:1], 0x68      ; flags, n_used, n_x, n_expert
  s_load_b128 s[32:35], s[0:1], 0x78      ; bm_nb1, bm_nb2, sc_nb1, b_nb1
  s_load_b128 s[36:39], s[0:1], 0x88      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b64  s[40:41], s[0:1], 0x98      ; dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; dst_col = dst_va + slot*dst_nb1 + tok*dst_nb2 -> s[22:23]
  s_mul_i32    s48, s3, s40
  s_mul_hi_u32 s49, s3, s40
  s_add_u32    s22, s22, s48
  s_addc_u32   s23, s23, s49
  s_mul_i32    s48, s4, s41
  s_mul_hi_u32 s49, s4, s41
  s_add_u32    s22, s22, s48
  s_addc_u32   s23, s23, s49

  ; r_blk = wg_x * 32 -> s42; lane = tid & 31 -> v9; warp_id = tid >> 5 -> s43 (uniform per wave32!)
  s_lshl_b32        s42, s2, 5
  v_and_b32_e32     v9,  31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v10, 5,  v0           ; warp_id (0..7)
  v_readfirstlane_b32 s43, v10
  s_lshl_b32        s43, s43, 2
  s_add_u32         s43, s42, s43         ; r_base = r_blk + warp_id * 4 (scalar per wave32!)

  ; Expert lookup if is_id (flags & 1) -> e in s44
  s_mov_b32    s44, 0
  s_and_b32    s48, s28, 1
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lbc_dense_x

  s_mul_i32    s48, s3, s38
  s_mul_i32    s49, s4, s39
  s_add_u32    s48, s48, s49
  s_load_b32   s44, s[18:19], s48
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s44, s31
  s_cbranch_scc1 .Lbc_zero

  ; x_ptr = x_va + tok*x_nb2 + (n_x > 1 ? slot*x_nb1 : 0)
  s_cmp_gt_u32 s30, 1
  s_cbranch_scc0 .Lbc_noxs
  s_mul_i32    s48, s3, s36
  s_mul_hi_u32 s49, s3, s36
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
.Lbc_noxs:
  s_mul_i32    s48, s4, s37
  s_mul_hi_u32 s49, s4, s37
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49

  ; Advance bm_va by e * bm_nb2
  s_mul_i32    s48, s44, s33
  s_mul_hi_u32 s49, s44, s33
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_branch .Lbc_ready

.Lbc_dense_x:
  s_mul_i32    s48, s4, s36
  s_mul_hi_u32 s49, s4, s36
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49

.Lbc_ready:
  ; Uniform per-wave32 metadata for 4 rows rk = r_base + 0..3:
  ;   s[45:48] = nz_base[0..3]
  ;   s49      = active bitmask (bit k = 1 iff rk < d_out && s0 < s1)
  ;   s[50:53] = bm_row_off[0..3] (clamped)
  ;   s54      = e * d_out
  ;   s55      = sg_bytes & ~3 (safe 4-byte load bound)
  ;   s56      = n_words = d_in >> 5
  s_mul_i32    s54, s44, s24
  s_and_b32    s55, s27, -4
  s_lshr_b32   s56, s25, 5
  s_mov_b32    s49, 0
)ASM";
    for (int k = 0; k < 4; ++k) {
        std::string klbl = ".Lbc_init" + std::to_string(k);
        char ibuf[512];
        std::snprintf(ibuf, sizeof(ibuf),
            "  s_mov_b32    s%d, 0\n"
            "  s_mov_b32    s%d, 0\n"
            "  s_add_u32    s57, s43, %d\n"
            "  s_cmp_lt_u32 s57, s24\n"
            "  s_cbranch_scc0 %s_sk\n"
            "  s_add_u32    s58, s54, s57\n"
            "  s_lshl_b32   s58, s58, 2\n"
            "  s_load_b64   s[60:61], s[12:13], s58\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_mov_b32    s%d, s60\n"
            "  s_mul_i32    s%d, s57, s32\n"
            "  s_cmp_lt_u32 s60, s61\n"
            "  s_cbranch_scc0 %s_sk\n"
            "  s_or_b32     s49, s49, %d\n"
            "%s_sk:\n",
            45 + k, 50 + k, k, klbl.c_str(), 45 + k, 50 + k, klbl.c_str(), 1 << k, klbl.c_str());
        s += ibuf;
    }
    s += R"ASM(
  v_mov_b32_e32 v1, 0                     ; acc[0]
  v_mov_b32_e32 v2, 0                     ; acc[1]
  v_mov_b32_e32 v3, 0                     ; acc[2]
  v_mov_b32_e32 v4, 0                     ; acc[3]

  ; Precompute cooperative LDS store offset for 256 threads x 4 floats = 1024 floats:
  ;   ld_w = tid >> 3 (0..31), ld_sub = (tid & 7) << 2 (0..28) -> sh_ld_byte = (ld_w*33 + ld_sub) * 4 -> v11
  v_lshrrev_b32_e32 v11, 3, v0
  v_mul_lo_u32      v11, v11, 33
  v_and_b32_e32     v12, 7, v0
  v_lshlrev_b32_e32 v12, 2, v12
  v_add_nc_u32_e32  v11, v11, v12
  v_lshlrev_b32_e32 v11, 2, v11           ; sh_ld_byte
  v_lshlrev_b32_e32 v12, 2, v0            ; tid * 4 (col offset within 1024-float chunk)
  v_mul_lo_u32      v13, v9, 132          ; sh_w_byte = lane * 33 * 4

  ; Precompute 5 bpermute address registers for 32-lane inclusive prefix sum: v[14:18]
)ASM";
    for (int st = 0; st < 5; ++st) {
        int delta = 1 << st;
        char pbuf[256];
        std::snprintf(pbuf, sizeof(pbuf),
            "  v_subrev_nc_u32_e32 v%d, %d, v9\n"
            "  v_and_b32_e32       v%d, 31, v%d\n"
            "  v_lshlrev_b32_e32   v%d, 2,  v%d\n",
            14 + st, delta, 14 + st, 14 + st, 14 + st, 14 + st);
        s += pbuf;
    }
    s += R"ASM(
  s_mov_b32 s57, 0                        ; w0 = 0
.Lbc_chunk_lp:
  s_cmp_lt_u32 s57, s56
  s_cbranch_scc0 .Lbc_epilogue

  ; Cooperative 1024-float x chunk load into bank-conflict-free sh_x[32*33] (256 threads x b128!)
  s_lshl_b32        s58, s57, 5           ; w0 * 32
  v_add_nc_u32_e32  v19, s58, v12         ; col_ld = w0*32 + tid*4
  v_mov_b32_e32     v20, 0
  v_mov_b32_e32     v21, 0
  v_mov_b32_e32     v22, 0
  v_mov_b32_e32     v23, 0
  v_cmp_gt_u32_e32  vcc_lo, s25, v19      ; col_ld < d_in (d_in is mult of 32 -> +4 also < d_in!)
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lbc_xld_dn
  v_lshlrev_b32_e32 v24, 2, v19
  global_load_b128  v[20:23], v24, s[16:17]
  s_waitcnt vmcnt(0)
.Lbc_xld_dn:
  s_mov_b32 exec_lo, s59
  ds_store_b128     v11, v[20:23]
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Skip entire wave computation if no rows active in this wave!
  s_cmp_eq_u32 s49, 0
  s_cbranch_scc1 .Lbc_chunk_nx

  v_add_nc_u32_e32  v19, s57, v9          ; w = w0 + lane
  v_cmp_gt_u32_e32  vcc_lo, s56, v19      ; w_ok = w < n_words
  s_mov_b32         s58, vcc_lo           ; save w_ok mask
  v_lshlrev_b32_e32 v20, 2, v19           ; w * 4

  ; Prefetch all 4 rows' bitmap words into v[5:8]
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  s_and_saveexec_b32 s59, s58
  s_cbranch_execz .Lbc_bm_dn
)ASM";
    for (int k = 0; k < 4; ++k) {
        std::string blbl = ".Lbc_bm" + std::to_string(k);
        char bbuf[256];
        std::snprintf(bbuf, sizeof(bbuf),
            "  s_and_b32    s60, s49, %d\n"
            "  s_cmp_eq_u32 s60, 0\n"
            "  s_cbranch_scc1 %s_sk\n"
            "  v_add_nc_u32_e32 v24, s%d, v20\n"
            "  global_load_b32  v%d, v24, s[8:9]\n"
            "%s_sk:\n",
            1 << k, blbl.c_str(), 50 + k, 5 + k, blbl.c_str());
        s += bbuf;
    }
    s += R"ASM(.Lbc_bm_dn:
  s_mov_b32 exec_lo, s59
  s_waitcnt vmcnt(0)
)ASM";
    // Compute popcount for all 4 rows -> v[24:27], copy into v[32:35] for batched 4-row prefix sum (5 waits instead of 20!)
    s += R"ASM(  v_bcnt_u32_b32 v24, v5, 0
  v_bcnt_u32_b32 v25, v6, 0
  v_bcnt_u32_b32 v26, v7, 0
  v_bcnt_u32_b32 v27, v8, 0
  v_mov_b32_e32  v32, v24
  v_mov_b32_e32  v33, v25
  v_mov_b32_e32  v34, v26
  v_mov_b32_e32  v35, v27
)ASM";
    for (int st = 0; st < 5; ++st) {
        int delta = 1 << st;
        char sb[512];
        std::snprintf(sb, sizeof(sb),
            "  ds_bpermute_b32   v36, v%d, v32\n"
            "  ds_bpermute_b32   v37, v%d, v33\n"
            "  ds_bpermute_b32   v38, v%d, v34\n"
            "  ds_bpermute_b32   v39, v%d, v35\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_le_u32_e32  vcc_lo, %d, v9\n"
            "  v_cndmask_b32_e32 v36, 0, v36, vcc_lo\n"
            "  v_cndmask_b32_e32 v37, 0, v37, vcc_lo\n"
            "  v_cndmask_b32_e32 v38, 0, v38, vcc_lo\n"
            "  v_cndmask_b32_e32 v39, 0, v39, vcc_lo\n"
            "  v_add_nc_u32_e32  v32, v32, v36\n"
            "  v_add_nc_u32_e32  v33, v33, v37\n"
            "  v_add_nc_u32_e32  v34, v34, v38\n"
            "  v_add_nc_u32_e32  v35, v35, v39\n",
            14 + st, 14 + st, 14 + st, 14 + st, delta);
        s += sb;
    }
    // Compute nz_pos[0..3] into v[48:51], advance nz_base[0..3] in s[45:48], track max nz_after in s58
    s += "  s_mov_b32 s58, 0\n";
    for (int k = 0; k < 4; ++k) {
        std::string plbl = ".Lbc_np" + std::to_string(k);
        char nbuf[512];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_mov_b32_e32 v%d, 0\n"
            "  s_and_b32    s60, s49, %d\n"
            "  s_cmp_eq_u32 s60, 0\n"
            "  s_cbranch_scc1 %s_dn\n"
            "  v_readlane_b32    s61, v%d, 31\n"
            "  v_sub_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_add_nc_u32_e32  v%d, s%d, v%d\n"
            "  s_add_u32         s%d, s%d, s61\n"
            "  s_max_u32         s58, s58, s%d\n"
            "%s_dn:\n",
            28 + k, 1 << k, plbl.c_str(),
            32 + k, 48 + k, 32 + k, 24 + k, 48 + k, 45 + k, 48 + k,
            45 + k, 45 + k, 45 + k, plbl.c_str());
        s += nbuf;
    }
    // Fast parallel 4-row global_load_b64 burst when all 4 rows are strictly inside sg_words_full!
    s += R"ASM(  s_lshr_b32   s59, s58, 5
  s_lshl_b32   s59, s59, 2
  s_add_u32    s59, s59, 8
  s_cmp_le_u32 s59, s55
  s_cbranch_scc0 .Lbc_sg_slow
)ASM";
    for (int k = 0; k < 4; ++k) {
        std::string flbl = ".Lbc_sgf" + std::to_string(k);
        char fbuf[384];
        std::snprintf(fbuf, sizeof(fbuf),
            "  s_and_b32    s60, s49, %d\n"
            "  s_cmp_eq_u32 s60, 0\n"
            "  s_cbranch_scc1 %s_sk\n"
            "  v_lshrrev_b32_e32 v%d, 5, v%d\n"
            "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
            "  global_load_b64   v[%d:%d], v%d, s[10:11]\n"
            "%s_sk:\n",
            1 << k, flbl.c_str(), 44 + k, 48 + k, 44 + k, 44 + k,
            36 + 2 * k, 37 + 2 * k, 44 + k, flbl.c_str());
        s += fbuf;
    }
    s += "  s_waitcnt vmcnt(0)\n";
    for (int k = 0; k < 4; ++k) {
        std::string albl = ".Lbc_sga" + std::to_string(k);
        char abuf[256];
        std::snprintf(abuf, sizeof(abuf),
            "  s_and_b32    s60, s49, %d\n"
            "  s_cmp_eq_u32 s60, 0\n"
            "  s_cbranch_scc1 %s_sk\n"
            "  v_and_b32_e32  v%d, 31, v%d\n"
            "  v_alignbit_b32 v%d, v%d, v%d, v%d\n"
            "%s_sk:\n",
            1 << k, albl.c_str(), 44 + k, 48 + k,
            28 + k, 37 + 2 * k, 36 + 2 * k, 44 + k, albl.c_str());
        s += abuf;
    }
    s += "  s_branch .Lbc_sg_all_dn\n.Lbc_sg_slow:\n";
    // Safe tail fallback for last ~1 row of signs buffer (uses precomputed nz_pos in v[48:51])
    for (int k = 0; k < 4; ++k) {
        std::string plbl = ".Lbc_pf" + std::to_string(k);
        char sbuf[4096];
        std::snprintf(sbuf, sizeof(sbuf),
            "  s_and_b32    s60, s49, %d\n"
            "  s_cmp_eq_u32 s60, 0\n"
            "  s_cbranch_scc1 %s_dn\n"
            "  v_cmp_ne_u32_e32  vcc_lo, 0, v%d\n"
            "  s_and_saveexec_b32 s62, vcc_lo\n"
            "  s_cbranch_execz   %s_sgdn\n"
            "  v_lshrrev_b32_e32 v41, 5, v%d\n"
            "  v_lshlrev_b32_e32 v41, 2, v41\n"
            "  v_and_b32_e32     v42, 31, v%d\n"
            "  v_mov_b32_e32     v36, 0\n"
            "  v_mov_b32_e32     v37, 0\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s55, v41\n"
            "  s_and_saveexec_b32 s63, vcc_lo\n"
            "  global_load_b32   v36, v41, s[10:11]\n"
            "  s_xor_b32         exec_lo, s63, exec_lo\n"
            "  s_cbranch_execz   %s_lo_ok\n"
            "  v_mov_b32_e32     v38, 0\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s27, v41\n"
            "  s_and_saveexec_b32 s60, vcc_lo\n"
            "  global_load_u8    v36, v41, s[10:11]\n"
            "  s_mov_b32         exec_lo, s60\n"
            "  v_add_nc_u32_e32  v39, 1, v41\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s27, v39\n"
            "  s_and_saveexec_b32 s60, vcc_lo\n"
            "  global_load_u8    v38, v39, s[10:11]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshlrev_b32_e32 v38, 8, v38\n"
            "  v_or_b32_e32      v36, v36, v38\n"
            "  s_mov_b32         exec_lo, s60\n"
            "  v_add_nc_u32_e32  v39, 2, v41\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s27, v39\n"
            "  s_and_saveexec_b32 s60, vcc_lo\n"
            "  global_load_u8    v38, v39, s[10:11]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshlrev_b32_e32 v38, 16, v38\n"
            "  v_or_b32_e32      v36, v36, v38\n"
            "  s_mov_b32         exec_lo, s60\n"
            "%s_lo_ok:\n"
            "  s_mov_b32         exec_lo, s63\n"
            "  v_add_nc_u32_e32  v41, 4, v41\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s55, v41\n"
            "  s_and_saveexec_b32 s63, vcc_lo\n"
            "  global_load_b32   v37, v41, s[10:11]\n"
            "  s_xor_b32         exec_lo, s63, exec_lo\n"
            "  s_cbranch_execz   %s_hi_ok\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s27, v41\n"
            "  s_and_saveexec_b32 s60, vcc_lo\n"
            "  global_load_u8    v37, v41, s[10:11]\n"
            "  s_mov_b32         exec_lo, s60\n"
            "  v_add_nc_u32_e32  v39, 1, v41\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s27, v39\n"
            "  s_and_saveexec_b32 s60, vcc_lo\n"
            "  global_load_u8    v38, v39, s[10:11]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshlrev_b32_e32 v38, 8, v38\n"
            "  v_or_b32_e32      v37, v37, v38\n"
            "  s_mov_b32         exec_lo, s60\n"
            "  v_add_nc_u32_e32  v39, 2, v41\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s27, v39\n"
            "  s_and_saveexec_b32 s60, vcc_lo\n"
            "  global_load_u8    v38, v39, s[10:11]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshlrev_b32_e32 v38, 16, v38\n"
            "  v_or_b32_e32      v37, v37, v38\n"
            "  s_mov_b32         exec_lo, s60\n"
            "%s_hi_ok:\n"
            "  s_mov_b32         exec_lo, s63\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_alignbit_b32    v%d, v37, v36, v42\n"
            "%s_sgdn:\n"
            "  s_mov_b32 exec_lo, s62\n"
            "%s_dn:\n",
            1 << k, plbl.c_str(), 24 + k,
            plbl.c_str(), 48 + k, 48 + k,
            plbl.c_str(), plbl.c_str(), plbl.c_str(), plbl.c_str(),
            28 + k, plbl.c_str(), plbl.c_str());
        s += sbuf;
    }
    s += ".Lbc_sg_all_dn:\n";

    // 4-way unrolled zero-skipping accumulation over bank-conflict-free LDS with sign-bit XOR!
    for (int k = 0; k < 4; ++k) {
        std::string albl = ".Lbc_acc" + std::to_string(k);
        char abuf[4096];
        std::snprintf(abuf, sizeof(abuf),
            "  s_and_b32    s60, s49, %d\n"
            "  s_cmp_eq_u32 s60, 0\n"
            "  s_cbranch_scc1 %s_dn\n"
            "  v_mov_b32_e32 v32, v%d\n"               // mask
            "  v_not_b32_e32 v33, v%d\n"               // ns = ~signs_w
            "  v_mov_b32_e32 v34, v%d\n"               // rem = pop
            "%s_u4:\n"
            "  v_cmp_le_u32_e32  vcc_lo, 4, v34\n"     // rem >= 4
            "  s_and_saveexec_b32 s62, vcc_lo\n"
            "  s_cbranch_execz   %s_u1_s\n"
            "  v_ctz_i32_b32_e32 v36, v32\n"
            "  v_subrev_nc_u32_e32 v35, 1, v32\n"
            "  v_and_b32_e32     v32, v32, v35\n"
            "  v_ctz_i32_b32_e32 v37, v32\n"
            "  v_subrev_nc_u32_e32 v35, 1, v32\n"
            "  v_and_b32_e32     v32, v32, v35\n"
            "  v_ctz_i32_b32_e32 v38, v32\n"
            "  v_subrev_nc_u32_e32 v35, 1, v32\n"
            "  v_and_b32_e32     v32, v32, v35\n"
            "  v_ctz_i32_b32_e32 v39, v32\n"
            "  v_subrev_nc_u32_e32 v35, 1, v32\n"
            "  v_and_b32_e32     v32, v32, v35\n"
            "  v_lshl_add_u32    v36, v36, 2, v13\n"
            "  v_lshl_add_u32    v37, v37, 2, v13\n"
            "  v_lshl_add_u32    v38, v38, 2, v13\n"
            "  v_lshl_add_u32    v39, v39, 2, v13\n"
            "  ds_load_b32       v40, v36\n"
            "  ds_load_b32       v41, v37\n"
            "  ds_load_b32       v42, v38\n"
            "  ds_load_b32       v43, v39\n"
            "  v_lshlrev_b32_e32 v44, 31, v33\n"
            "  v_lshlrev_b32_e32 v45, 30, v33\n"
            "  v_and_b32_e32     v45, 0x80000000, v45\n"
            "  v_lshlrev_b32_e32 v46, 29, v33\n"
            "  v_and_b32_e32     v46, 0x80000000, v46\n"
            "  v_lshlrev_b32_e32 v47, 28, v33\n"
            "  v_and_b32_e32     v47, 0x80000000, v47\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_xor_b32_e32     v40, v40, v44\n"
            "  v_xor_b32_e32     v41, v41, v45\n"
            "  v_xor_b32_e32     v42, v42, v46\n"
            "  v_xor_b32_e32     v43, v43, v47\n"
            "  v_add_f32_e32     v40, v40, v41\n"
            "  v_add_f32_e32     v42, v42, v43\n"
            "  v_add_f32_e32     v40, v40, v42\n"
            "  v_add_f32_e32     v%d, v%d, v40\n"
            "  v_lshrrev_b32_e32 v33, 4, v33\n"
            "  v_subrev_nc_u32_e32 v34, 4, v34\n"
            "  s_mov_b32 exec_lo, s62\n"
            "  s_branch %s_u4\n"
            "%s_u1_s:\n"
            "  s_mov_b32 exec_lo, s62\n"
            "%s_u1:\n"
            "  v_cmp_ne_u32_e32  vcc_lo, 0, v32\n"
            "  s_and_saveexec_b32 s62, vcc_lo\n"
            "  s_cbranch_execz   %s_u1_e\n"
            "  v_ctz_i32_b32_e32 v36, v32\n"
            "  v_subrev_nc_u32_e32 v35, 1, v32\n"
            "  v_and_b32_e32     v32, v32, v35\n"
            "  v_lshl_add_u32    v36, v36, 2, v13\n"
            "  ds_load_b32       v40, v36\n"
            "  v_lshlrev_b32_e32 v44, 31, v33\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_xor_b32_e32     v40, v40, v44\n"
            "  v_add_f32_e32     v%d, v%d, v40\n"
            "  v_lshrrev_b32_e32 v33, 1, v33\n"
            "  s_mov_b32 exec_lo, s62\n"
            "  s_branch %s_u1\n"
            "%s_u1_e:\n"
            "  s_mov_b32 exec_lo, s62\n"
            "%s_dn:\n",
            1 << k, albl.c_str(), 5 + k, 28 + k, 24 + k,
            albl.c_str(), albl.c_str(), 1 + k, 1 + k, albl.c_str(),
            albl.c_str(), albl.c_str(), albl.c_str(), 1 + k, 1 + k,
            albl.c_str(), albl.c_str(), albl.c_str());
        s += abuf;
    }

    s += R"ASM(.Lbc_chunk_nx:
  s_add_u32 s57, s57, 32
  s_cmp_lt_u32 s57, s56
  s_cbranch_scc0 .Lbc_epilogue
  s_barrier
  s_branch .Lbc_chunk_lp

.Lbc_epilogue:
  ; Pipelined 4-row wave32 butterfly reduction on acc[0..3]
)ASM";
    static const char * kSwizBc[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v40, v1 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  ds_swizzle_b32 v41, v2 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  ds_swizzle_b32 v42, v3 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  ds_swizzle_b32 v43, v4 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v40\n";
        s += "  v_add_f32_e32 v2, v2, v41\n";
        s += "  v_add_f32_e32 v3, v3, v42\n";
        s += "  v_add_f32_e32 v4, v4, v43\n";
    }
    // Optional fused SpQR CSR (32-lane parallel, added AFTER scale+bias!)
    // Store csr_acc[0..3] in v[5:8], reduce with butterfly, then lane 0 applies sc * acc + bias + csr!
    s += R"ASM(  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  s_and_b32    s58, s28, 32               ; has_csr (bit 5)
  s_cmp_eq_u32 s58, 0
  s_cbranch_scc1 .Lbc_store
  s_load_b128  s[8:11],  s[0:1], 0x40     ; rp_va, ci_va
  s_load_b64   s[12:13], s[0:1], 0x50     ; cv_va
  s_and_b32    s59, s28, 64               ; csr_f16 (bit 6)
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int k = 0; k < 4; ++k) {
        std::string clbl = ".Lbc_c" + std::to_string(k);
        char cbuf[4096];
        std::snprintf(cbuf, sizeof(cbuf),
            "  s_add_u32    s60, s43, %d\n"
            "  s_cmp_lt_u32 s60, s24\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  s_add_u32    s60, s54, s60\n"
            "  s_lshl_b32   s60, s60, 2\n"
            "  s_load_b64   s[46:47], s[8:9], s60\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_cmp_lt_u32 s46, s47\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  v_add_nc_u32_e32 v32, s46, v9\n"
            "%s_lp:\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s47, v32\n"
            "  s_and_saveexec_b32 s62, vcc_lo\n"
            "  s_cbranch_execz %s_br\n"
            "  v_lshlrev_b32_e32 v33, 2, v32\n"
            "  global_load_b32   v34, v33, s[10:11]\n"
            "  s_cmp_eq_u32 s59, 0\n"
            "  s_cbranch_scc1 %s_f32\n"
            "  v_lshlrev_b32_e32 v35, 1, v32\n"
            "  global_load_u16   v36, v35, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v36, v36\n"
            "  s_branch %s_x\n"
            "%s_f32:\n"
            "  global_load_b32   v36, v33, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s_x:\n"
            "  v_lshlrev_b32_e32 v34, 2, v34\n"
            "  global_load_b32   v37, v34, s[16:17]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32    v%d, v36, v37\n"
            "  s_mov_b32 exec_lo, s62\n"
            "  v_add_nc_u32_e32  v32, 32, v32\n"
            "  s_branch %s_lp\n"
            "%s_br:\n"
            "  s_mov_b32 exec_lo, s62\n"
            "%s_dn:\n",
            k, clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
            clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
            5 + k, clbl.c_str(), clbl.c_str(), clbl.c_str());
        s += cbuf;
    }
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v40, v5 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  ds_swizzle_b32 v41, v6 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  ds_swizzle_b32 v42, v7 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  ds_swizzle_b32 v43, v8 offset:"; s += kSwizBc[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v5, v5, v40\n";
        s += "  v_add_f32_e32 v6, v6, v41\n";
        s += "  v_add_f32_e32 v7, v7, v42\n";
        s += "  v_add_f32_e32 v8, v8, v43\n";
    }

    // Lane 0 of each wave32 scales, adds bias & CSR, and stores rk = r_base + 0..3
    s += R"ASM(.Lbc_store:
  v_cmp_eq_u32_e32 vcc_lo, 0, v9
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lbc_exit

  ; Advance sc_va (s[14:15]) by e * sc_nb1, b_va (s[20:21]) by e * b_nb1
  s_mul_i32    s48, s44, s34
  s_mul_hi_u32 s49, s44, s34
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_mul_i32    s48, s44, s35
  s_mul_hi_u32 s49, s44, s35
  s_add_u32    s20, s20, s48
  s_addc_u32   s21, s21, s49

  s_and_b32 s50, s28, 2                   ; per_row_scale
  s_and_b32 s51, s28, 4                   ; scale_f16
  s_and_b32 s52, s28, 8                   ; has_bias
  s_and_b32 s53, s28, 16                  ; bias_f16
)ASM";
    for (int k = 0; k < 4; ++k) {
        std::string slbl = ".Lbc_st" + std::to_string(k);
        char stbuf[4096];
        std::snprintf(stbuf, sizeof(stbuf),
            "  s_add_u32    s60, s43, %d\n"
            "  s_cmp_lt_u32 s60, s24\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  s_mov_b32    s61, 0\n"
            "  s_cmp_eq_u32 s50, 0\n"
            "  s_cbranch_scc1 %s_sci\n"
            "  s_mov_b32    s61, s60\n"
            "%s_sci:\n"
            "  s_cmp_eq_u32 s51, 0\n"
            "  s_cbranch_scc1 %s_scf32\n"
            "  s_lshl_b32   s61, s61, 1\n"
            "  v_mov_b32_e32 v32, s61\n"
            "  global_load_u16 v33, v32, s[14:15]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v33, v33\n"
            "  s_branch %s_scok\n"
            "%s_scf32:\n"
            "  s_lshl_b32   s61, s61, 2\n"
            "  v_mov_b32_e32 v32, s61\n"
            "  global_load_b32 v33, v32, s[14:15]\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s_scok:\n"
            "  v_mov_b32_e32 v34, 0\n"
            "  s_cmp_eq_u32 s52, 0\n"
            "  s_cbranch_scc1 %s_bok\n"
            "  s_cmp_eq_u32 s53, 0\n"
            "  s_cbranch_scc1 %s_bf32\n"
            "  s_lshl_b32   s61, s60, 1\n"
            "  v_mov_b32_e32 v32, s61\n"
            "  global_load_u16 v34, v32, s[20:21]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v34, v34\n"
            "  s_branch %s_bok\n"
            "%s_bf32:\n"
            "  s_lshl_b32   s61, s60, 2\n"
            "  v_mov_b32_e32 v32, s61\n"
            "  global_load_b32 v34, v32, s[20:21]\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s_bok:\n"
            "  v_fmac_f32_e32 v34, v33, v%d\n"
            "  v_add_f32_e32  v34, v34, v%d\n"
            "  s_lshl_b32   s61, s60, 2\n"
            "  v_mov_b32_e32 v32, s61\n"
            "  global_store_b32 v32, v34, s[22:23]\n"
            "%s_dn:\n",
            k, slbl.c_str(), slbl.c_str(), slbl.c_str(), slbl.c_str(),
            slbl.c_str(), slbl.c_str(), slbl.c_str(), slbl.c_str(),
            slbl.c_str(), slbl.c_str(), slbl.c_str(), slbl.c_str(),
            1 + k, 5 + k, slbl.c_str());
        s += stbuf;
    }
    s += R"ASM(  s_branch .Lbc_exit

.Lbc_zero:
  v_cmp_gt_u32_e32  vcc_lo, 32, v0
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lbc_exit
  v_add_nc_u32_e32  v1, s42, v0
  v_cmp_gt_u32_e32  vcc_lo, s24, v1
  s_and_saveexec_b32 s63, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32     v3, 0
  global_store_b32  v2, v3, s[22:23]
.Lbc_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 2. bitcos_mul_mat_id_t8: 8-token expert-batched MoE BITCOS prefill!
;    16 rows/WG (128 threads = 16 sub-warps of 8 lanes), 8,448 B bank-conflict-free LDS
;    (8 tokens x 256 floats with stride 33). Loads bitmap+signs+prefix-sum+ctz ONCE per 8 tokens!
;    grid = { ceil(d_out/16), 1, max_tasks }, wg = { 128, 1, 1 }
; =========================================================================
.kernel bitcos_mul_mat_id_t8
  .workgroup_id x y z
  .vgprs 56
  .sgprs 64
  .lds 8448
  .kernarg_size 160
  .max_workgroup_size 128
  .arg by_value 0 160

  s_load_b128 s[8:11],  s[0:1], 0x0       ; bm_va, sg_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; off_va, sc_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, tasks_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; b_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x58      ; d_out, d_in, bm_row_bytes, sg_bytes
  s_load_b128 s[28:31], s[0:1], 0x68      ; flags, n_used, n_x, n_expert
  s_load_b128 s[32:35], s[0:1], 0x78      ; bm_nb1, bm_nb2, sc_nb1, b_nb1
  s_load_b128 s[36:39], s[0:1], 0x88      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b64  s[40:41], s[0:1], 0x98      ; dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Advance tasks_va (s[18:19]) by wg_z * 40 and read { expert (s44), count (s45) }
  s_mul_i32    s48, s4, 40
  s_mul_hi_u32 s49, s4, 40
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49
  s_load_b64   s[44:45], s[18:19], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lbct8_exit

  ; r_blk = wg_x * 16 -> s42; row_local = tid >> 3 (0..15) -> v10; lane8 = tid & 7 (0..7) -> v9
  ; r = r_blk + row_local -> v11; sub_base = (tid & 24) -> v12
  s_lshl_b32        s42, s2, 4
  v_and_b32_e32     v9,  7,  v0           ; lane8 (0..7)
  v_lshrrev_b32_e32 v10, 3,  v0           ; row_local (0..15)
  v_add_nc_u32_e32  v11, s42, v10         ; r (row owned by this 8-lane sub-warp)
  v_and_b32_e32     v12, 24, v0           ; sub_base in wave32 (0, 8, 16, 24)

  s_cmp_ge_u32 s44, s31
  s_cbranch_scc1 .Lbct8_zero

  ; Advance bm_va by e * bm_nb2
  s_mul_i32    s48, s44, s33
  s_mul_hi_u32 s49, s44, s33
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49

  ; Zero x_nb1 (s36) when n_x <= 1
  s_cmp_gt_u32 s30, 1
  s_cbranch_scc1 .Lbct8_xok
  s_mov_b32    s36, 0
.Lbct8_xok:

  ; Per-row nz_base (v13), r_active (v14: 1 or 0), bm_row_off (v15)
  s_mul_i32    s46, s44, s24              ; e * d_out
  s_and_b32    s47, s27, -4               ; sg_words_full
  s_lshr_b32   s56, s25, 5                ; n_words = d_in >> 5

  v_mov_b32_e32 v13, 0                    ; nz_base
  v_mov_b32_e32 v14, 0                    ; r_active
  v_mov_b32_e32 v15, 0                    ; bm_row_off
  v_cmp_gt_u32_e32 vcc_lo, s24, v11
  s_and_saveexec_b32 s58, vcc_lo
  s_cbranch_execz .Lbct8_minit_dn
  v_add_nc_u32_e32  v20, s46, v11
  v_lshlrev_b32_e32 v20, 2, v20
  global_load_b64   v[21:22], v20, s[12:13] ; s0, s1
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v13, v21
  v_mul_lo_u32      v15, v11, s32
  v_cmp_lt_u32_e32  vcc_lo, v21, v22
  v_mov_b32_e32     v20, 1
  v_cndmask_b32_e32 v14, 0, v20, vcc_lo
.Lbct8_minit_dn:
  s_mov_b32 exec_lo, s58
)ASM";
    for (int t = 0; t < 8; ++t) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", 1 + t);
        s += zb;
    }
    // Precompute 3 bpermute addresses for 8-lane sub-warp prefix sum (v[16:18]) + broadcast lane8==7 (v19)
    // Plus cooperative LDS load address for 128 threads x 2 floats = 256 floats/token:
    //   ld_w = tid >> 4 (0..7), ld_sub = (tid & 15) << 1 (0, 2, ..., 30) -> v20 = (ld_w*33 + ld_sub) * 4
    //   col_ld_off = tid * 2 -> v21
    //   sh_w_byte = lane8 * 132 -> v22 (token t adds t * 1056!)
    for (int st = 0; st < 3; ++st) {
        int delta = 1 << st;
        char pbuf[256];
        std::snprintf(pbuf, sizeof(pbuf),
            "  v_subrev_nc_u32_e32 v%d, %d, v9\n"
            "  v_and_b32_e32       v%d, 7,  v%d\n"
            "  v_or_b32_e32        v%d, v12, v%d\n"
            "  v_lshlrev_b32_e32   v%d, 2,  v%d\n",
            16 + st, delta, 16 + st, 16 + st, 16 + st, 16 + st, 16 + st, 16 + st);
        s += pbuf;
    }
    s += R"ASM(  v_or_b32_e32      v19, 7, v12
  v_lshlrev_b32_e32 v19, 2, v19           ; bperm addr for sub-warp lane 7
  v_lshrrev_b32_e32 v20, 4, v0            ; ld_w (0..7)
  v_mul_lo_u32      v20, v20, 33
  v_and_b32_e32     v21, 15, v0
  v_lshlrev_b32_e32 v21, 1, v21           ; ld_sub (0..30 step 2)
  v_add_nc_u32_e32  v20, v20, v21
  v_lshlrev_b32_e32 v20, 2, v20           ; sh_ld_byte for token 0
  v_lshlrev_b32_e32 v21, 1, v0            ; tid * 2 (col offset within 256-float chunk)
  v_mul_lo_u32      v22, v9, 132          ; sh_w_byte = lane8 * 33 * 4

  s_mov_b32 s57, 0                        ; w0 = 0 (step 8 bitmap words = 256 floats)
.Lbct8_chunk_lp:
  s_cmp_lt_u32 s57, s56
  s_cbranch_scc0 .Lbct8_epilogue

  ; Cooperative load 256 floats x task.count tokens into sh_x[t][8*33] (1056 B/token)
  s_lshl_b32        s58, s57, 5           ; w0 * 32
  v_add_nc_u32_e32  v23, s58, v21         ; col_ld = w0*32 + tid*2
  v_lshlrev_b32_e32 v24, 2, v23           ; col_ld * 4
  v_cmp_gt_u32_e32  vcc_lo, s25, v23
  s_mov_b32         s59, vcc_lo
)ASM";
    for (int t = 0; t < 8; ++t) {
        char tb[2048];
        std::snprintf(tb, sizeof(tb),
            "%s"
            "  s_load_b32 s50, s[18:19], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32    s48, s51, s37\n"
            "  s_mul_hi_u32 s49, s51, s37\n"
            "  s_add_u32    s48, s16, s48\n"
            "  s_addc_u32   s49, s17, s49\n"
            "  s_mul_i32    s52, s50, s36\n"
            "  s_mul_hi_u32 s53, s50, s36\n"
            "  s_add_u32    s48, s48, s52\n"
            "  s_addc_u32   s49, s49, s53\n"
            "  v_mov_b32_e32 v25, 0\n"
            "  v_mov_b32_e32 v26, 0\n"
            "  s_and_saveexec_b32 s58, s59\n"
            "  global_load_b64 v[25:26], v24, s[48:49]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  s_mov_b32 exec_lo, s58\n"
            "  ds_store_b64 v20, v[25:26] offset:%d\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lbct8_xld_dn\n").c_str() : "",
            8 + t * 4, t * 1056);
        s += tb;
    }
    s += R"ASM(.Lbct8_xld_dn:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Load bitmap word ONCE for this row's lane8
  v_add_nc_u32_e32  v23, s57, v9          ; w = w0 + lane8
  v_mov_b32_e32     v24, 0                ; mask = 0
  v_cmp_gt_u32_e32  vcc_lo, s56, v23      ; w < n_words
  v_cmp_ne_u32_e64  s58, 0, v14           ; r_active != 0
  s_and_b32         s58, s58, vcc_lo
  s_and_saveexec_b32 s59, s58
  s_cbranch_execz .Lbct8_bm_dn
  v_lshl_add_u32    v25, v23, 2, v15      ; bm_row_off + w*4
  global_load_b32   v24, v25, s[8:9]
  s_waitcnt vmcnt(0)
.Lbct8_bm_dn:
  s_mov_b32 exec_lo, s59

  ; 8-lane sub-warp popcount + inclusive prefix sum (only 3 steps!)
  v_bcnt_u32_b32    v25, v24, 0           ; pop
  v_mov_b32_e32     v26, v25              ; incl
)ASM";
    for (int st = 0; st < 3; ++st) {
        int delta = 1 << st;
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  ds_bpermute_b32   v27, v%d, v26\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_le_u32_e32  vcc_lo, %d, v9\n"
            "  v_cndmask_b32_e32 v27, 0, v27, vcc_lo\n"
            "  v_add_nc_u32_e32  v26, v26, v27\n",
            16 + st, delta);
        s += sb;
    }
    s += R"ASM(  ds_bpermute_b32   v27, v19, v26         ; sub_warp_nz = lane8[7].incl
  s_waitcnt lgkmcnt(0)
  v_sub_nc_u32_e32  v28, v26, v25         ; excl = incl - pop
  v_add_nc_u32_e32  v28, v13, v28         ; nz_pos = nz_base + excl
  v_add_nc_u32_e32  v13, v13, v27         ; nz_base += sub_warp_nz

  ; Load 32-bit sign window ONCE for all 8 tokens!
  v_mov_b32_e32     v29, 0                ; sw = 0
  v_cmp_ne_u32_e32  vcc_lo, 0, v25        ; pop != 0
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lbct8_sg_dn
  v_lshrrev_b32_e32 v30, 5, v28
  v_lshlrev_b32_e32 v30, 2, v30           ; sw_byte
  v_and_b32_e32     v31, 31, v28          ; sbit0
  v_mov_b32_e32     v32, 0                ; lo
  v_mov_b32_e32     v33, 0                ; hi
  v_cmp_gt_u32_e32  vcc_lo, s47, v30
  s_and_saveexec_b32 s60, vcc_lo
  global_load_b32   v32, v30, s[10:11]
  s_xor_b32         exec_lo, s60, exec_lo
  s_cbranch_execz .Lbct8_lo_ok
  v_cmp_gt_u32_e32  vcc_lo, s27, v30
  s_and_saveexec_b32 s61, vcc_lo
  global_load_u8    v32, v30, s[10:11]
  s_mov_b32 exec_lo, s61
  v_add_nc_u32_e32  v34, 1, v30
  v_cmp_gt_u32_e32  vcc_lo, s27, v34
  s_and_saveexec_b32 s61, vcc_lo
  global_load_u8    v35, v34, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v35, 8, v35
  v_or_b32_e32      v32, v32, v35
  s_mov_b32 exec_lo, s61
  v_add_nc_u32_e32  v34, 2, v30
  v_cmp_gt_u32_e32  vcc_lo, s27, v34
  s_and_saveexec_b32 s61, vcc_lo
  global_load_u8    v35, v34, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v35, 16, v35
  v_or_b32_e32      v32, v32, v35
  s_mov_b32 exec_lo, s61
.Lbct8_lo_ok:
  s_mov_b32 exec_lo, s60
  v_add_nc_u32_e32  v30, 4, v30
  v_cmp_gt_u32_e32  vcc_lo, s47, v30
  s_and_saveexec_b32 s60, vcc_lo
  global_load_b32   v33, v30, s[10:11]
  s_xor_b32         exec_lo, s60, exec_lo
  s_cbranch_execz .Lbct8_hi_ok
  v_cmp_gt_u32_e32  vcc_lo, s27, v30
  s_and_saveexec_b32 s61, vcc_lo
  global_load_u8    v33, v30, s[10:11]
  s_mov_b32 exec_lo, s61
  v_add_nc_u32_e32  v34, 1, v30
  v_cmp_gt_u32_e32  vcc_lo, s27, v34
  s_and_saveexec_b32 s61, vcc_lo
  global_load_u8    v35, v34, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v35, 8, v35
  v_or_b32_e32      v33, v33, v35
  s_mov_b32 exec_lo, s61
  v_add_nc_u32_e32  v34, 2, v30
  v_cmp_gt_u32_e32  vcc_lo, s27, v34
  s_and_saveexec_b32 s61, vcc_lo
  global_load_u8    v35, v34, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v35, 16, v35
  v_or_b32_e32      v33, v33, v35
  s_mov_b32 exec_lo, s61
.Lbct8_hi_ok:
  s_mov_b32 exec_lo, s60
  s_waitcnt vmcnt(0)
  v_alignbit_b32    v29, v33, v32, v31
.Lbct8_sg_dn:
  s_mov_b32 exec_lo, s59

  ; Zero-skipping loop: decode each nonzero bit ONCE, dot against ALL 8 tokens in LDS!
  v_not_b32_e32 v29, v29                  ; ns = ~sw
.Lbct8_bit_lp:
  v_cmp_ne_u32_e32  vcc_lo, 0, v24        ; mask != 0
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lbct8_bit_dn
  v_ctz_i32_b32_e32   v30, v24            ; bi
  v_subrev_nc_u32_e32 v31, 1, v24
  v_and_b32_e32       v24, v24, v31       ; mask &= mask - 1
  v_lshl_add_u32      v30, v30, 2, v22    ; lds_off = lane8*132 + bi*4
  v_lshlrev_b32_e32   v31, 31, v29        ; sign_xor = (ns & 1) << 31
  v_lshrrev_b32_e32   v29, 1,  v29
  ; Issue all 8 token LDS loads back-to-back (t >= count reads safe zeroed LDS!)
  ds_load_b32 v32, v30 offset:0
  ds_load_b32 v33, v30 offset:1056
  ds_load_b32 v34, v30 offset:2112
  ds_load_b32 v35, v30 offset:3168
  ds_load_b32 v36, v30 offset:4224
  ds_load_b32 v37, v30 offset:5280
  ds_load_b32 v38, v30 offset:6336
  ds_load_b32 v39, v30 offset:7392
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int t = 0; t < 8; ++t) {
        char ab[128];
        std::snprintf(ab, sizeof(ab),
            "  v_xor_b32_e32 v%d, v%d, v31\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n",
            32 + t, 32 + t, 1 + t, 1 + t, 32 + t);
        s += ab;
    }
    s += R"ASM(  s_mov_b32 exec_lo, s59
  s_branch .Lbct8_bit_lp
.Lbct8_bit_dn:
  s_mov_b32 exec_lo, s59
  s_barrier
  s_add_u32 s57, s57, 8
  s_branch .Lbct8_chunk_lp

.Lbct8_epilogue:
  ; 3-step 8-lane sub-warp butterfly reduction (0x101f, 0x081f, 0x041f)!
)ASM";
    static const char * kSwiz8[3] = { "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 3; ++st) {
        for (int t = 0; t < 8; ++t) {
            char swb[64];
            std::snprintf(swb, sizeof(swb), "  ds_swizzle_b32 v%d, v%d offset:%s\n", 32 + t, 1 + t, kSwiz8[st]);
            s += swb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int t = 0; t < 8; ++t) {
            char adb[64];
            std::snprintf(adb, sizeof(adb), "  v_add_f32_e32 v%d, v%d, v%d\n", 1 + t, 1 + t, 32 + t);
            s += adb;
        }
    }

    // Load per-row scale (v40) and optional bias (v41) on lane8 == 0, apply sc*acc[t] + bias
    // PLUS optional fused SpQR CSR (8x CSR weight reuse!)
    s += R"ASM(  v_cmp_eq_u32_e32  vcc_lo, 0, v9
  v_cmp_gt_u32_e64  s58, s24, v11
  s_and_b32         s58, s58, vcc_lo
  s_and_saveexec_b32 s59, s58
  s_cbranch_execz .Lbct8_exit

  ; Advance sc_va & b_va by e
  s_mul_i32    s48, s44, s34
  s_mul_hi_u32 s49, s44, s34
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_mul_i32    s48, s44, s35
  s_mul_hi_u32 s49, s44, s35
  s_add_u32    s20, s20, s48
  s_addc_u32   s21, s21, s49

  ; Scale -> v40
  v_mov_b32_e32 v42, 0
  s_and_b32    s50, s28, 2
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc1 .Lbct8_sci
  v_mov_b32_e32 v42, v11
.Lbct8_sci:
  s_and_b32    s51, s28, 4
  s_cmp_eq_u32 s51, 0
  s_cbranch_scc1 .Lbct8_scf32
  v_lshlrev_b32_e32 v42, 1, v42
  global_load_u16   v40, v42, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v40, v40
  s_branch .Lbct8_scok
.Lbct8_scf32:
  v_lshlrev_b32_e32 v42, 2, v42
  global_load_b32   v40, v42, s[14:15]
  s_waitcnt vmcnt(0)
.Lbct8_scok:

  ; Bias -> v41
  v_mov_b32_e32 v41, 0
  s_and_b32    s52, s28, 8
  s_cmp_eq_u32 s52, 0
  s_cbranch_scc1 .Lbct8_bok
  s_and_b32    s53, s28, 16
  s_cmp_eq_u32 s53, 0
  s_cbranch_scc1 .Lbct8_bf32
  v_lshlrev_b32_e32 v42, 1, v11
  global_load_u16   v41, v42, s[20:21]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v41, v41
  s_branch .Lbct8_bok
.Lbct8_bf32:
  v_lshlrev_b32_e32 v42, 2, v11
  global_load_b32   v41, v42, s[20:21]
  s_waitcnt vmcnt(0)
.Lbct8_bok:
)ASM";
    for (int t = 0; t < 8; ++t) {
        char mb[128];
        std::snprintf(mb, sizeof(mb),
            "  v_mul_f32_e32 v%d, v%d, v40\n"
            "  v_add_f32_e32 v%d, v%d, v41\n",
            1 + t, 1 + t, 1 + t, 1 + t);
        s += mb;
    }
    // Optional fused SpQR CSR on lane8==0 (1 thread per row, 8x CSR weight reuse!)
    s += R"ASM(  s_and_b32    s50, s28, 32               ; has_csr
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc1 .Lbct8_store
  s_load_b128  s[8:11],  s[0:1], 0x40     ; rp_va, ci_va
  s_load_b64   s[12:13], s[0:1], 0x50     ; cv_va
  s_and_b32    s55, s28, 64               ; csr_f16
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v42, s46, v11
  v_lshlrev_b32_e32 v42, 2, v42
  global_load_b64   v[43:44], v42, s[8:9] ; p0, p1
  s_waitcnt vmcnt(0)
.Lbct8_csrlp:
  v_cmp_gt_u32_e32  vcc_lo, v44, v43
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Lbct8_csrdn
  v_lshlrev_b32_e32 v45, 2, v43
  global_load_b32   v46, v45, s[10:11]    ; col
  s_cmp_eq_u32 s55, 0
  s_cbranch_scc1 .Lbct8_csrf32
  v_lshlrev_b32_e32 v47, 1, v43
  global_load_u16   v48, v47, s[12:13]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v48, v48
  s_branch .Lbct8_csrx
.Lbct8_csrf32:
  global_load_b32   v48, v45, s[12:13]
  s_waitcnt vmcnt(0)
.Lbct8_csrx:
  v_lshlrev_b32_e32 v46, 2, v46
)ASM";
    for (int t = 0; t < 8; ++t) {
        char tb[2048];
        std::snprintf(tb, sizeof(tb),
            "%s"
            "  s_load_b32 s50, s[18:19], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32    s48, s51, s37\n"
            "  s_mul_hi_u32 s49, s51, s37\n"
            "  s_add_u32    s48, s16, s48\n"
            "  s_addc_u32   s49, s17, s49\n"
            "  s_mul_i32    s52, s50, s36\n"
            "  s_mul_hi_u32 s53, s50, s36\n"
            "  s_add_u32    s48, s48, s52\n"
            "  s_addc_u32   s49, s49, s53\n"
            "  global_load_b32 v49, v46, s[48:49]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32 v%d, v48, v49\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lbct8_csrnx\n").c_str() : "",
            8 + t * 4, 1 + t);
        s += tb;
    }
    s += R"ASM(.Lbct8_csrnx:
  v_add_nc_u32_e32 v43, 1, v43
  s_mov_b32 exec_lo, s60
  s_branch .Lbct8_csrlp
.Lbct8_csrdn:
  s_mov_b32 exec_lo, s60

.Lbct8_store:
  v_lshlrev_b32_e32 v42, 2, v11
)ASM";
    for (int t = 0; t < 8; ++t) {
        char sb[2048];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s50, s[18:19], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32    s48, s50, s40\n"
            "  s_mul_hi_u32 s49, s50, s40\n"
            "  s_add_u32    s48, s22, s48\n"
            "  s_addc_u32   s49, s23, s49\n"
            "  s_mul_i32    s52, s51, s41\n"
            "  s_mul_hi_u32 s53, s51, s41\n"
            "  s_add_u32    s48, s48, s52\n"
            "  s_addc_u32   s49, s49, s53\n"
            "  global_store_b32 v42, v%d, s[48:49]\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lbct8_exit\n").c_str() : "",
            8 + t * 4, 1 + t);
        s += sb;
    }
    s += R"ASM(  s_branch .Lbct8_exit

.Lbct8_zero:
  v_cmp_eq_u32_e32  vcc_lo, 0, v9
  v_cmp_gt_u32_e64  s58, s24, v11
  s_and_b32         s58, s58, vcc_lo
  s_and_saveexec_b32 s59, s58
  s_cbranch_execz .Lbct8_exit
  v_lshlrev_b32_e32 v42, 2, v11
  v_mov_b32_e32     v1, 0
)ASM";
    for (int t = 0; t < 8; ++t) {
        char sb[2048];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s50, s[18:19], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32    s48, s50, s40\n"
            "  s_mul_hi_u32 s49, s50, s40\n"
            "  s_add_u32    s48, s22, s48\n"
            "  s_addc_u32   s49, s23, s49\n"
            "  s_mul_i32    s52, s51, s41\n"
            "  s_mul_hi_u32 s53, s51, s41\n"
            "  s_add_u32    s48, s48, s52\n"
            "  s_addc_u32   s49, s49, s53\n"
            "  global_store_b32 v42, v1, s[48:49]\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lbct8_exit\n").c_str() : "",
            8 + t * 4);
        s += sb;
    }
    s += R"ASM(.Lbct8_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 3. l2_clip_f32: fused SQR + SUM_ROWS + SQRT + SCALE + CLAMP + DIV
;    denom = clamp(sqrt(sum(x^2)) * scale + bias, cmin, cmax), dst = x / denom
;    grid = { n_rows, 1, 1 }, wg = { 64, 1, 1 }, lds = 16
; =========================================================================
.kernel l2_clip_f32
  .workgroup_id x
  .vgprs 16
  .sgprs 28
  .lds 16
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; ne0, nb01, scale, bias
  s_load_b64  s[16:17], s[0:1], 0x20      ; cmin, cmax
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s18, s2, s13
  s_mul_hi_u32 s19, s2, s13
  s_add_u32    s8,  s8,  s18
  s_addc_u32   s9,  s9,  s19
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19

  v_mov_b32_e32 v1, 0                     ; sum_sq
  s_lshr_b32    s20, s12, 2               ; n4 = ne0 >> 2
  v_mov_b32_e32 v2, v0
.Ll2c_v4lp:
  v_cmp_gt_u32_e32 vcc_lo, s20, v2
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Ll2c_v4dn
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128  v[4:7], v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  s_mov_b32 exec_lo, s21
  v_add_nc_u32_e32 v2, 64, v2
  s_branch .Ll2c_v4lp
.Ll2c_v4dn:
  s_mov_b32 exec_lo, s21

  s_lshl_b32    s22, s20, 2
  v_add_nc_u32_e32 v2, s22, v0
.Ll2c_tlp:
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Ll2c_tdn
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32   v4, v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
  s_mov_b32 exec_lo, s21
  v_add_nc_u32_e32 v2, 64, v2
  s_branch .Ll2c_tlp
.Ll2c_tdn:
  s_mov_b32 exec_lo, s21

  ; Wave32 butterfly reduction + 2-wave 8 B LDS combine (1 barrier total!)
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3

  v_and_b32_e32     v3, 31, v0
  v_lshrrev_b32_e32 v4, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v3
  s_and_saveexec_b32 s21, vcc_lo
  v_lshlrev_b32_e32 v5, 2, v4
  ds_store_b32      v5, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s21
  s_barrier

  v_mov_b32_e32 v5, 0
  ds_load_b64   v[6:7], v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v6, v7                ; sum_sq
  v_sqrt_f32_e32 v1, v1                   ; norm
  v_mul_f32_e32 v1, s14, v1               ; norm * scale
  v_add_f32_e32 v1, s15, v1               ; + bias
  v_max_f32_e32 v1, s16, v1               ; max(cmin, .)
  v_min_f32_e32 v1, s17, v1               ; min(cmax, .)
  v_rcp_f32_e32 v8, v1                    ; inv_denom

  ; Write dst = src * inv_denom (b128 fast path + scalar tail)
  v_mov_b32_e32 v2, v0
.Ll2c_w4lp:
  v_cmp_gt_u32_e32 vcc_lo, s20, v2
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Ll2c_w4dn
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128  v[4:7], v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v8
  v_mul_f32_e32 v6, v6, v8
  v_mul_f32_e32 v7, v7, v8
  global_store_b128 v3, v[4:7], s[10:11]
  s_mov_b32 exec_lo, s21
  v_add_nc_u32_e32 v2, 64, v2
  s_branch .Ll2c_w4lp
.Ll2c_w4dn:
  s_mov_b32 exec_lo, s21

  v_add_nc_u32_e32 v2, s22, v0
.Ll2c_wtlp:
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Ll2c_done
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32   v4, v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32     v4, v4, v8
  global_store_b32  v3, v4, s[10:11]
  s_mov_b32 exec_lo, s21
  v_add_nc_u32_e32 v2, 64, v2
  s_branch .Ll2c_wtlp
.Ll2c_done:
  s_endpgm
.end_kernel

; =========================================================================
; 4. moe_plan_t16: 1-WG GPU planner grouping (slot, tok) pairs by expert into
;    16-pair tasks (72 bytes/task: { expert, count, pair[16] }, pair=(tok<<8)|slot).
;    Supports n_expert <= 1024, n_used <= 256. grid = {1,1,1}, wg = {64,1,1}.
; =========================================================================
.kernel moe_plan_t16
  .workgroup_id x
  .vgprs 8
  .sgprs 36
  .lds 8208
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[8:11],  s[0:1], 0x0       ; ids_va, tasks_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; n_used, n_tok, n_expert, max_tasks
  s_load_b64  s[16:17], s[0:1], 0x20      ; ids_nb0, ids_nb1
  s_waitcnt lgkmcnt(0)

  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Lm16_zlp:
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm16_zdn
  v_mul_lo_u32      v3, v1, 72
  v_add_nc_u32_e32  v3, 4,  v3
  global_store_b32  v3, v2, s[10:11]
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lm16_zlp
.Lm16_zdn:
  s_mov_b32 exec_lo, s18

  s_add_u32     s19, s14, 1
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 16
.Lm16_ilp:
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm16_idn
  v_lshlrev_b32_e32 v3, 3, v1
  ds_store_b32      v3, v2 offset:4
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lm16_ilp
.Lm16_idn:
  s_mov_b32 exec_lo, s18
  s_waitcnt vmcnt(0) lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm16_done

  s_mov_b32 s20, 0
  s_mov_b32 s21, 0
.Lm16_tlp:
  s_cmp_lt_u32 s21, s13
  s_cbranch_scc0 .Lm16_fin
  s_mul_i32 s22, s21, s17
  s_mov_b32 s23, 0
.Lm16_slp:
  s_cmp_lt_u32 s23, s12
  s_cbranch_scc0 .Lm16_tnx
  s_mul_i32  s24, s23, s16
  s_add_u32  s24, s22, s24
  s_load_b32 s25, s[8:9], s24
  s_waitcnt lgkmcnt(0)

  s_min_u32  s26, s25, s14
  s_lshl_b32 s27, s26, 3
  v_mov_b32_e32 v1, s27
  ds_load_b32   v2, v1
  ds_load_b32   v3, v1 offset:4
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s28, v2
  v_readfirstlane_b32 s29, v3

  s_cmp_eq_u32 s29, 16
  s_cbranch_scc0 .Lm16_has_t
  s_mov_b32  s28, s20
  s_add_u32  s20, s20, 1
  s_mov_b32  s29, 0
  s_mov_b32  s30, -1
  s_cmp_lt_u32 s26, s14
  s_cbranch_scc0 .Lm16_inv_e
  s_mov_b32  s30, s26
.Lm16_inv_e:
  s_mul_i32     s31, s28, 72
  v_mov_b32_e32 v4, s31
  v_mov_b32_e32 v5, s30
  global_store_b32 v4, v5, s[10:11]
.Lm16_has_t:
  s_mul_i32  s31, s28, 72
  s_lshl_b32 s30, s21, 8
  s_or_b32   s30, s30, s23
  s_lshl_b32 s32, s29, 2
  s_add_u32  s32, s32, 8
  s_add_u32  s32, s31, s32
  v_mov_b32_e32 v4, s32
  v_mov_b32_e32 v5, s30
  global_store_b32 v4, v5, s[10:11]

  s_add_u32  s29, s29, 1
  s_add_u32  s32, s31, 4
  v_mov_b32_e32 v4, s32
  v_mov_b32_e32 v5, s29
  global_store_b32 v4, v5, s[10:11]

  v_mov_b32_e32 v2, s28
  v_mov_b32_e32 v3, s29
  ds_store_b32  v1, v2
  ds_store_b32  v1, v3 offset:4
  s_waitcnt lgkmcnt(0)

  s_add_u32 s23, s23, 1
  s_branch .Lm16_slp
.Lm16_tnx:
  s_add_u32 s21, s21, 1
  s_branch .Lm16_tlp
.Lm16_fin:
  s_waitcnt vmcnt(0)
.Lm16_done:
  s_endpgm
.end_kernel

; =========================================================================
; 5. bitcos_mul_mat_id_wmma: 64x32x64 GFX11 WMMA MoE BitCos GEMM (moe_plan_t32)!
;    8x v_wmma_f32_16x16x16_f16 per K-step, branchless f16x2 unpack (4x ds_store_b128),
;    LDS sh_pairs[32] cache, fused bias + SpQR CSR!
;    grid = { ceil(d_out/64), 1, max_tasks32 }, wg = { 128, 1, 1 }
; =========================================================================
.kernel bitcos_mul_mat_id_wmma
  .workgroup_id x y z
  .vgprs 76
  .sgprs 64
  .lds 13952
  .kernarg_size 160
  .max_workgroup_size 128
  .arg by_value 0 160

  v_mov_b32_e32 v56, v0                   ; save tid before v[0:15] WMMA accumulators!
  s_load_b128 s[8:11],  s[0:1], 0x0       ; bm_va, sg_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; off_va, sc_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, tasks32_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; b_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x58      ; d_out, d_in, bm_row_bytes, sg_bytes
  s_load_b128 s[28:31], s[0:1], 0x68      ; flags, n_used, n_x, n_expert
  s_load_b128 s[32:35], s[0:1], 0x78      ; bm_nb1, bm_nb2, sc_nb1, b_nb1
  s_load_b128 s[36:39], s[0:1], 0x88      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b64  s[40:41], s[0:1], 0x98      ; dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Advance tasks32_va (s[18:19]) by wg_z * 136 and load { expert (s44), count (s45) }
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49
  s_load_b64   s[44:45], s[18:19], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lbcw_exit

  s_lshl_b32 s42, s2, 6                   ; r_blk = wg_x * 64
  s_cmp_ge_u32 s42, s24
  s_cbranch_scc1 .Lbcw_exit

  ; Cache sh_pairs[0..count-1] into LDS 13824..13951 (threads 0..31)
  v_cmp_gt_u32_e32 vcc_lo, s45, v56
  s_and_saveexec_b32 s58, vcc_lo
  s_cbranch_execz .Lbcw_pld_dn
  v_lshlrev_b32_e32 v16, 2, v56
  v_add_nc_u32_e32  v17, 8, v16
  global_load_b32   v18, v17, s[18:19]
  s_waitcnt vmcnt(0)
  ds_store_b32      v16, v18 offset:13824
.Lbcw_pld_dn:
  s_mov_b32 exec_lo, s58
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_ge_u32 s44, s31
  s_cbranch_scc1 .Lbcw_zero

  ; Advance bm_va by expert * bm_nb2
  s_mul_i32    s48, s44, s33
  s_mul_hi_u32 s49, s44, s33
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49

  ; Zero x_nb1 (s36) when n_x <= 1
  s_cmp_gt_u32 s30, 1
  s_cbranch_scc1 .Lbcw_xok
  s_mov_b32    s36, 0
.Lbcw_xok:

  s_mul_i32    s46, s44, s24              ; e * d_out
  s_and_b32    s47, s27, -4               ; sg_words_full
  s_mov_b32    s52, 0                     ; sg_fast_lim = (sg_words_full >= 4) ? sg_words_full - 4 : 0
  s_cmp_ge_u32 s47, 4
  s_cbranch_scc0 .Lbcw_slim_ok
  s_sub_u32    s52, s47, 4
.Lbcw_slim_ok:
  s_mov_b32    s53, 0x3c00                ; +1.0h low16
  s_mov_b32    s54, 0x3c000000            ; +1.0h high16
  s_lshr_b32   s56, s25, 5                ; n_words = d_in >> 5

  ; Zero 16 WMMA accumulators v[0:15]
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zbuf[32];
        std::snprintf(zbuf, sizeof(zbuf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zbuf;
    }
    s += R"ASM(
  ; Phase A setup: dec_row = tid>>1 (0..63), w_sub = tid&1 (0..1)
  v_lshrrev_b32_e32 v16, 1, v56           ; dec_row
  v_and_b32_e32     v61, 1, v56           ; w_sub
  v_add_nc_u32_e32  v48, s42, v16         ; r_dec = r_blk + dec_row
  v_mul_lo_u32      v52, v16, 144
  v_lshlrev_b32_e32 v17, 6,   v61         ; w_sub * 64 B
  v_add_nc_u32_e32  v52, v52, v17         ; w_lds_base = dec_row*144 + w_sub*64

  v_mov_b32_e32 v49, 0                    ; nz_base
  v_mov_b32_e32 v50, 0                    ; r_active
  v_mov_b32_e32 v51, 0                    ; bm_row_off
  v_cmp_gt_u32_e32 vcc_lo, s24, v48
  s_and_saveexec_b32 s58, vcc_lo
  s_cbranch_execz .Lbcw_minit
  v_add_nc_u32_e32  v17, s46, v48
  v_lshlrev_b32_e32 v17, 2, v17
  global_load_b64   v[18:19], v17, s[12:13]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v49, v18
  v_mul_lo_u32      v51, v48, s32
  v_cmp_lt_u32_e32  vcc_lo, v18, v19
  v_mov_b32_e32     v17, 1
  v_cndmask_b32_e32 v50, 0, v17, vcc_lo
.Lbcw_minit:
  s_mov_b32 exec_lo, s58

  ; Phase B setup: x_tok0 = tid>>3 (0..15), x_tok1 = x_tok0+16, x_sub = tid&7 (0..7)
  ; Precompute 64-bit x_ptr0 (v[54:55]) and x_ptr1 (v[64:65]) from sh_pairs[32] ONCE!
  v_lshrrev_b32_e32 v59, 3, v56           ; x_tok0 (0..15)
  v_add_nc_u32_e32  v62, 16, v59          ; x_tok1 (16..31)
  v_and_b32_e32     v60, 7, v56           ; x_sub (0..7)
  v_mul_lo_u32      v53, v59, 144
  v_lshlrev_b32_e32 v17, 4, v60           ; x_sub * 16 B (8 halfs)
  v_add_nc_u32_e32  v53, v53, v17
  v_add_nc_u32_e32  v53, 9216, v53        ; x_lds_wr (pass0: +0, pass1: +2304)
  v_lshlrev_b32_e32 v60, 3, v60           ; x_k8 = x_sub * 8 (0..56)

  v_mov_b32_e32 v54, 0
  v_mov_b32_e32 v55, 0
  v_cmp_gt_u32_e32 vcc_lo, s45, v59
  s_and_saveexec_b32 s58, vcc_lo
  s_cbranch_execz .Lbcw_xptr0_dn
  v_lshlrev_b32_e32 v17, 2, v59
  ds_load_b32       v18, v17 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v19, 8, v18           ; tok
  v_and_b32_e32     v18, 0xff, v18        ; slot
  v_mul_lo_u32      v20, v19, s37
  v_mul_hi_u32      v21, v19, s37
  v_add_co_u32      v54, vcc_lo, s16, v20
  v_add_co_ci_u32_e32 v55, vcc_lo, s17, v21, vcc_lo
  v_mul_lo_u32      v20, v18, s36
  v_mul_hi_u32      v21, v18, s36
  v_add_co_u32      v54, vcc_lo, v54, v20
  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v21, vcc_lo
.Lbcw_xptr0_dn:
  s_mov_b32 exec_lo, s58

  v_mov_b32_e32 v64, 0
  v_mov_b32_e32 v65, 0
  v_cmp_gt_u32_e32 vcc_lo, s45, v62
  s_and_saveexec_b32 s58, vcc_lo
  s_cbranch_execz .Lbcw_xptr1_dn
  v_lshlrev_b32_e32 v17, 2, v62
  ds_load_b32       v18, v17 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v19, 8, v18
  v_and_b32_e32     v18, 0xff, v18
  v_mul_lo_u32      v20, v19, s37
  v_mul_hi_u32      v21, v19, s37
  v_add_co_u32      v64, vcc_lo, s16, v20
  v_add_co_ci_u32_e32 v65, vcc_lo, s17, v21, vcc_lo
  v_mul_lo_u32      v20, v18, s36
  v_mul_hi_u32      v21, v18, s36
  v_add_co_u32      v64, vcc_lo, v64, v20
  v_add_co_ci_u32_e32 v65, vcc_lo, v65, v21, vcc_lo
.Lbcw_xptr1_dn:
  s_mov_b32 exec_lo, s58

  ; Phase C setup: WMMA read offsets v57 (sh_W) & v58 (sh_X)
  v_and_b32_e32     v17, 15, v56          ; col (0..15)
  v_lshrrev_b32_e32 v18, 5,  v56          ; wave_id (0..3)
  v_lshlrev_b32_e32 v18, 4,  v18          ; wave_id * 16
  v_add_nc_u32_e32  v18, v18, v17         ; wave_id*16 + col
  v_mul_lo_u32      v57, v18, 144         ; w_rd_base
  v_mul_lo_u32      v58, v17, 144
  v_add_nc_u32_e32  v58, 9216, v58        ; x_rd_base (pass0: +0, pass1: +2304)

  s_mov_b32 s57, 0                        ; w0 = 0 (step 2 bitmap words = 64 floats)
.Lbcw_kloop:
  s_cmp_lt_u32 s57, s56
  s_cbranch_scc0 .Lbcw_epilogue

  ; --- Phase A: Load bitmap word + 2-lane prefix sum + dual-word sign load ---
  v_add_nc_u32_e32  v16, s57, v61         ; w = w0 + w_sub
  v_mov_b32_e32     v17, 0                ; mask = 0
  v_cmp_gt_u32_e32  vcc_lo, s56, v16
  v_cmp_ne_u32_e64  s58, 0, v50
  s_and_b32         s58, s58, vcc_lo
  s_and_saveexec_b32 s59, s58
  s_cbranch_execz .Lbcw_bmdn
  v_lshl_add_u32    v18, v16, 2, v51      ; bm_row_off + w*4
  global_load_b32   v17, v18, s[8:9]
  s_waitcnt vmcnt(0)
.Lbcw_bmdn:
  s_mov_b32 exec_lo, s59

  ; 1-instruction 2-lane prefix sum via ds_swizzle_b32(0x041f)!
  v_bcnt_u32_b32    v18, v17, 0           ; pop
  ds_swizzle_b32    v19, v18 offset:0x041f ; partner_pop
  s_waitcnt lgkmcnt(0)
  v_cmp_ne_u32_e32  vcc_lo, 0, v61        ; w_sub == 1?
  v_cndmask_b32_e32 v20, 0, v19, vcc_lo   ; excl = w_sub ? partner_pop : 0
  v_add_nc_u32_e32  v20, v49, v20         ; nz_pos = nz_base + excl
  v_add_nc_u32_e32  v21, v18, v19         ; pair_nz = pop + partner_pop
  v_add_nc_u32_e32  v49, v49, v21         ; nz_base += pair_nz

  ; Load 32-bit sign window (fast 1-check dual b32 for sw_byte < sg_fast_lim)
  v_mov_b32_e32     v24, 0                ; ns = 0
  v_cmp_ne_u32_e32  vcc_lo, 0, v18        ; pop != 0
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lbcw_sgdn
  v_lshrrev_b32_e32 v22, 5, v20
  v_lshlrev_b32_e32 v22, 2, v22           ; sw_byte
  v_and_b32_e32     v23, 31, v20          ; sbit0
  v_mov_b32_e32     v25, 0                ; hi = 0
  v_cmp_gt_u32_e32  vcc_lo, s52, v22      ; sw_byte < sg_words_full - 4 (99.9% fast path!)
  s_and_saveexec_b32 s60, vcc_lo
  global_load_b32   v24, v22, s[10:11]
  global_load_b32   v25, v22, s[10:11] offset:4
  s_xor_b32         exec_lo, s60, exec_lo
  s_cbranch_execz .Lbcw_sgwait
  ; Rare tail near end of signs buffer
  v_cmp_gt_u32_e32  vcc_lo, s47, v22
  s_and_saveexec_b32 s61, vcc_lo
  global_load_b32   v24, v22, s[10:11]
  s_xor_b32         exec_lo, s61, exec_lo
  s_cbranch_execz .Lbcw_tlo_dn
  v_cmp_gt_u32_e32  vcc_lo, s27, v22
  s_and_saveexec_b32 s62, vcc_lo
  global_load_u8    v24, v22, s[10:11]
  s_mov_b32 exec_lo, s62
  v_add_nc_u32_e32  v26, 1, v22
  v_cmp_gt_u32_e32  vcc_lo, s27, v26
  s_and_saveexec_b32 s62, vcc_lo
  global_load_u8    v27, v26, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v27, 8, v27
  v_or_b32_e32      v24, v24, v27
  s_mov_b32 exec_lo, s62
  v_add_nc_u32_e32  v26, 2, v22
  v_cmp_gt_u32_e32  vcc_lo, s27, v26
  s_and_saveexec_b32 s62, vcc_lo
  global_load_u8    v27, v26, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v27, 16, v27
  v_or_b32_e32      v24, v24, v27
  s_mov_b32 exec_lo, s62
.Lbcw_tlo_dn:
  s_mov_b32 exec_lo, s61
  v_add_nc_u32_e32  v22, 4, v22
  v_cmp_gt_u32_e32  vcc_lo, s47, v22
  s_and_saveexec_b32 s61, vcc_lo
  global_load_b32   v25, v22, s[10:11]
  s_xor_b32         exec_lo, s61, exec_lo
  s_cbranch_execz .Lbcw_thi_dn
  v_cmp_gt_u32_e32  vcc_lo, s27, v22
  s_and_saveexec_b32 s62, vcc_lo
  global_load_u8    v25, v22, s[10:11]
  s_mov_b32 exec_lo, s62
  v_add_nc_u32_e32  v26, 1, v22
  v_cmp_gt_u32_e32  vcc_lo, s27, v26
  s_and_saveexec_b32 s62, vcc_lo
  global_load_u8    v27, v26, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v27, 8, v27
  v_or_b32_e32      v25, v25, v27
  s_mov_b32 exec_lo, s62
  v_add_nc_u32_e32  v26, 2, v22
  v_cmp_gt_u32_e32  vcc_lo, s27, v26
  s_and_saveexec_b32 s62, vcc_lo
  global_load_u8    v27, v26, s[10:11]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v27, 16, v27
  v_or_b32_e32      v25, v25, v27
  s_mov_b32 exec_lo, s62
.Lbcw_thi_dn:
  s_mov_b32 exec_lo, s61
.Lbcw_sgwait:
  s_mov_b32 exec_lo, s60
  s_waitcnt vmcnt(0)
  v_alignbit_b32    v24, v25, v24, v23    ; sw
  v_not_b32_e32     v24, v24              ; ns = ~sw
.Lbcw_sgdn:
  s_mov_b32 exec_lo, s59

  ; Branchless zero-divergence unpack of 32 ternary weights -> 4x ds_store_b128!
)ASM";
    for (int g = 0; g < 4; ++g) {
        for (int p = 0; p < 4; ++p) {
            char ub[768];
            std::snprintf(ub, sizeof(ub),
                "  v_and_b32_e32     v26, 1, v17\n"
                "  v_lshrrev_b32_e32 v17, 1, v17\n"
                "  v_and_b32_e32     v27, 1, v24\n"
                "  v_lshrrev_b32_e32 v24, v26, v24\n"
                "  v_lshl_or_b32     v27, v27, 15, s53\n"
                "  v_cmp_ne_u32_e32  vcc_lo, 0, v26\n"
                "  v_cndmask_b32_e32 v28, 0, v27, vcc_lo\n"
                "  v_and_b32_e32     v26, 1, v17\n"
                "  v_lshrrev_b32_e32 v17, 1, v17\n"
                "  v_and_b32_e32     v27, 1, v24\n"
                "  v_lshrrev_b32_e32 v24, v26, v24\n"
                "  v_lshl_or_b32     v27, v27, 31, s54\n"
                "  v_cmp_ne_u32_e32  vcc_lo, 0, v26\n"
                "  v_cndmask_b32_e32 v27, 0, v27, vcc_lo\n"
                "  v_or_b32_e32      v%d, v28, v27\n",
                32 + p);
            s += ub;
        }
        char sb[64];
        std::snprintf(sb, sizeof(sb), "  ds_store_b128 v52, v[32:35] offset:%d\n", g * 16);
        s += sb;
    }
    s += R"ASM(
  ; --- Phase B: Load 32 tokens x 64 F32 -> FP16 sh_X[32][72] (pass 0: 0..15, pass 1: 16..31) ---
  s_lshl_b32        s58, s57, 5           ; k0 = w0 * 32
  v_add_nc_u32_e32  v16, s58, v60         ; k = k0 + x_k8
  v_lshlrev_b32_e32 v17, 2, v16           ; k * 4
  v_cmp_gt_u32_e64  s60, s25, v16         ; k < d_in

  ; Pass 0 (tokens 0..15)
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_cmp_gt_u32_e32  vcc_lo, s45, v59
  s_and_b32         s58, s60, vcc_lo
  s_and_saveexec_b32 s59, s58
  s_cbranch_execz .Lbcw_xld0_dn
  v_add_co_u32      v18, vcc_lo, v54, v17
  v_add_co_ci_u32_e32 v19, vcc_lo, 0, v55, vcc_lo
  global_load_b128  v[36:39], v[18:19], off
  global_load_b128  v[40:43], v[18:19], off offset:16
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v32, v36, v37
  v_cvt_pkrtz_f16_f32_e32 v33, v38, v39
  v_cvt_pkrtz_f16_f32_e32 v34, v40, v41
  v_cvt_pkrtz_f16_f32_e32 v35, v42, v43
.Lbcw_xld0_dn:
  s_mov_b32 exec_lo, s59
  ds_store_b128 v53, v[32:35] offset:0

  ; Pass 1 (tokens 16..31, skipped when count <= 16)
  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lbcw_xld1_skip
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_cmp_gt_u32_e32  vcc_lo, s45, v62
  s_and_b32         s58, s60, vcc_lo
  s_and_saveexec_b32 s59, s58
  s_cbranch_execz .Lbcw_xld1_dn
  v_add_co_u32      v18, vcc_lo, v64, v17
  v_add_co_ci_u32_e32 v19, vcc_lo, 0, v65, vcc_lo
  global_load_b128  v[36:39], v[18:19], off
  global_load_b128  v[40:43], v[18:19], off offset:16
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v32, v36, v37
  v_cvt_pkrtz_f16_f32_e32 v33, v38, v39
  v_cvt_pkrtz_f16_f32_e32 v34, v40, v41
  v_cvt_pkrtz_f16_f32_e32 v35, v42, v43
.Lbcw_xld1_dn:
  s_mov_b32 exec_lo, s59
  ds_store_b128 v53, v[32:35] offset:2304
.Lbcw_xld1_skip:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; --- Phase C: 4x or 8x v_wmma_f32_16x16x16_f16 across kk = 0, 16, 32, 48! ---
  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lbcw_wmma4
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        int off = kk * 32;
        char wbuf[768];
        std::snprintf(wbuf, sizeof(wbuf),
            "  ds_load_b128 v[16:19], v57 offset:%d\n"
            "  ds_load_b128 v[20:23], v57 offset:%d\n"
            "  ds_load_b128 v[24:27], v58 offset:%d\n"
            "  ds_load_b128 v[28:31], v58 offset:%d\n"
            "  ds_load_b128 v[32:35], v58 offset:%d\n"
            "  ds_load_b128 v[36:39], v58 offset:%d\n"
            "  s_waitcnt lgkmcnt(2)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7],  v[24:31], v[16:23], v[0:7]\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[8:15], v[32:39], v[16:23], v[8:15]\n",
            off, off + 16, off, off + 16, 2304 + off, 2304 + off + 16);
        s += wbuf;
    }
    s += R"ASM(  s_branch .Lbcw_knext
.Lbcw_wmma4:
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        int off = kk * 32;
        char wbuf[512];
        std::snprintf(wbuf, sizeof(wbuf),
            "  ds_load_b128 v[16:19], v57 offset:%d\n"
            "  ds_load_b128 v[20:23], v57 offset:%d\n"
            "  ds_load_b128 v[24:27], v58 offset:%d\n"
            "  ds_load_b128 v[28:31], v58 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n",
            off, off + 16, off, off + 16);
        s += wbuf;
    }
    s += R"ASM(.Lbcw_knext:
  s_barrier
  s_add_u32 s57, s57, 2
  s_branch .Lbcw_kloop

.Lbcw_epilogue:
  ; WMMA D[k] lane mapping:
  ;   r_out = r_blk + wave_id*16 + (tid & 15) -> v48 (ONE fixed row per lane!)
  ;   v[0:7]:  t = half + 2*k (0..15)
  ;   v[8:15]: t = 16 + half + 2*k (16..31)
  v_and_b32_e32     v16, 15, v56
  v_lshrrev_b32_e32 v17, 5,  v56
  v_lshlrev_b32_e32 v17, 4,  v17
  v_add_nc_u32_e32  v17, v17, v16
  v_add_nc_u32_e32  v48, s42, v17         ; r_out
  v_bfe_u32         v49, v56, 4, 1        ; half (0 or 1)

  v_cmp_gt_u32_e32  vcc_lo, s24, v48
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lbcw_exit

  ; Advance sc_va & b_va by expert
  s_mul_i32    s48, s44, s34
  s_mul_hi_u32 s49, s44, s34
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_mul_i32    s48, s44, s35
  s_mul_hi_u32 s49, s44, s35
  s_add_u32    s20, s20, s48
  s_addc_u32   s21, s21, s49

  ; Load scale[r_out] ONCE -> v40
  v_mov_b32_e32 v16, 0
  s_and_b32    s50, s28, 2
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc1 .Lbcw_sci
  v_mov_b32_e32 v16, v48
.Lbcw_sci:
  s_and_b32    s51, s28, 4
  s_cmp_eq_u32 s51, 0
  s_cbranch_scc1 .Lbcw_scf32
  v_lshlrev_b32_e32 v16, 1, v16
  global_load_u16   v40, v16, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v40, v40
  s_branch .Lbcw_scok
.Lbcw_scf32:
  v_lshlrev_b32_e32 v16, 2, v16
  global_load_b32   v40, v16, s[14:15]
  s_waitcnt vmcnt(0)
.Lbcw_scok:

  ; Load bias[r_out] ONCE -> v41
  v_mov_b32_e32 v41, 0
  s_and_b32    s52, s28, 8
  s_cmp_eq_u32 s52, 0
  s_cbranch_scc1 .Lbcw_bok
  s_and_b32    s53, s28, 16
  s_cmp_eq_u32 s53, 0
  s_cbranch_scc1 .Lbcw_bf32
  v_lshlrev_b32_e32 v16, 1, v48
  global_load_u16   v41, v16, s[20:21]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v41, v41
  s_branch .Lbcw_bok
.Lbcw_bf32:
  v_lshlrev_b32_e32 v16, 2, v48
  global_load_b32   v41, v16, s[20:21]
  s_waitcnt vmcnt(0)
.Lbcw_bok:
)ASM";
    for (int k = 0; k < 16; ++k) {
        char mb[128];
        std::snprintf(mb, sizeof(mb),
            "  v_mul_f32_e32 v%d, v%d, v40\n"
            "  v_add_f32_e32 v%d, v%d, v41\n",
            k, k, k, k);
        s += mb;
    }
    // Optional fused SpQR CSR for r_out across its 16 tokens using LDS sh_pairs[32]!
    s += R"ASM(  s_and_b32    s50, s28, 32               ; has_csr
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc1 .Lbcw_store
  s_load_b128  s[8:11],  s[0:1], 0x40     ; rp_va, ci_va
  s_load_b64   s[12:13], s[0:1], 0x50     ; cv_va
  s_and_b32    s55, s28, 64               ; csr_f16
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v16, s46, v48
  v_lshlrev_b32_e32 v16, 2, v16
  global_load_b64   v[42:43], v16, s[8:9] ; p0, p1
  s_waitcnt vmcnt(0)
.Lbcw_csrlp:
  v_cmp_gt_u32_e32  vcc_lo, v43, v42
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Lbcw_csrdn
  v_lshlrev_b32_e32 v17, 2, v42
  global_load_b32   v44, v17, s[10:11]    ; col
  s_cmp_eq_u32 s55, 0
  s_cbranch_scc1 .Lbcw_csrf32
  v_lshlrev_b32_e32 v18, 1, v42
  global_load_u16   v45, v18, s[12:13]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v45, v45
  s_branch .Lbcw_csrx
.Lbcw_csrf32:
  global_load_b32   v45, v17, s[12:13]
  s_waitcnt vmcnt(0)
.Lbcw_csrx:
  v_lshlrev_b32_e32 v44, 2, v44           ; col * 4
)ASM";
    for (int k = 0; k < 16; ++k) {
        if (k == 8) {
            s += "  s_cmp_gt_u32 s45, 16\n  s_cbranch_scc0 .Lbcw_csr_nx\n";
        }
        char tb[1024];
        std::snprintf(tb, sizeof(tb),
            "  v_add_nc_u32_e32  v17, %d, v49\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s45, v17\n"
            "  s_and_saveexec_b32 s61, vcc_lo\n"
            "  s_cbranch_execz   .Lbcw_ck%d\n"
            "  v_lshlrev_b32_e32 v18, 2, v17\n"
            "  ds_load_b32       v19, v18 offset:13824\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshrrev_b32_e32 v20, 8, v19\n"
            "  v_and_b32_e32     v19, 0xff, v19\n"
            "  v_mul_lo_u32      v21, v20, s37\n"
            "  v_mul_hi_u32      v22, v20, s37\n"
            "  v_add_co_u32      v21, vcc_lo, s16, v21\n"
            "  v_add_co_ci_u32_e32 v22, vcc_lo, s17, v22, vcc_lo\n"
            "  v_mul_lo_u32      v23, v19, s36\n"
            "  v_mul_hi_u32      v24, v19, s36\n"
            "  v_add_co_u32      v21, vcc_lo, v21, v23\n"
            "  v_add_co_ci_u32_e32 v22, vcc_lo, v22, v24, vcc_lo\n"
            "  v_add_co_u32      v21, vcc_lo, v21, v44\n"
            "  v_add_co_ci_u32_e32 v22, vcc_lo, 0, v22, vcc_lo\n"
            "  global_load_b32   v25, v[21:22], off\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32    v%d, v45, v25\n"
            ".Lbcw_ck%d:\n"
            "  s_mov_b32 exec_lo, s61\n",
            k * 2, k, k, k);
        s += tb;
    }
    s += R"ASM(.Lbcw_csr_nx:
  v_add_nc_u32_e32 v42, 1, v42
  s_mov_b32 exec_lo, s60
  s_branch .Lbcw_csrlp
.Lbcw_csrdn:
  s_mov_b32 exec_lo, s60

.Lbcw_store:
  v_lshlrev_b32_e32 v44, 2, v48           ; r_out * 4
)ASM";
    for (int k = 0; k < 16; ++k) {
        if (k == 8) {
            s += "  s_cmp_gt_u32 s45, 16\n  s_cbranch_scc0 .Lbcw_exit\n";
        }
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "  v_add_nc_u32_e32  v17, %d, v49\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s45, v17\n"
            "  s_and_saveexec_b32 s61, vcc_lo\n"
            "  s_cbranch_execz   .Lbcw_sk%d\n"
            "  v_lshlrev_b32_e32 v18, 2, v17\n"
            "  ds_load_b32       v19, v18 offset:13824\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshrrev_b32_e32 v20, 8, v19\n"
            "  v_and_b32_e32     v19, 0xff, v19\n"
            "  v_mul_lo_u32      v21, v19, s40\n"
            "  v_mul_hi_u32      v22, v19, s40\n"
            "  v_add_co_u32      v21, vcc_lo, s22, v21\n"
            "  v_add_co_ci_u32_e32 v22, vcc_lo, s23, v22, vcc_lo\n"
            "  v_mul_lo_u32      v23, v20, s41\n"
            "  v_mul_hi_u32      v24, v20, s41\n"
            "  v_add_co_u32      v21, vcc_lo, v21, v23\n"
            "  v_add_co_ci_u32_e32 v22, vcc_lo, v22, v24, vcc_lo\n"
            "  v_add_co_u32      v21, vcc_lo, v21, v44\n"
            "  v_add_co_ci_u32_e32 v22, vcc_lo, 0, v22, vcc_lo\n"
            "  global_store_b32  v[21:22], v%d, off\n"
            ".Lbcw_sk%d:\n"
            "  s_mov_b32 exec_lo, s61\n",
            k * 2, k, k, k);
        s += sb;
    }
    s += R"ASM(  s_branch .Lbcw_exit

.Lbcw_zero:
  ; 64 threads zero r_blk + 0..63 across t = 0..count-1
  v_cmp_gt_u32_e32  vcc_lo, 64, v56
  s_and_saveexec_b32 s59, vcc_lo
  s_cbranch_execz .Lbcw_exit
  v_add_nc_u32_e32  v48, s42, v56
  v_cmp_gt_u32_e32  vcc_lo, s24, v48
  s_and_saveexec_b32 s60, vcc_lo
  s_cbranch_execz .Lbcw_exit
  v_lshlrev_b32_e32 v44, 2, v48
  v_mov_b32_e32     v16, 0
  s_mov_b32         s55, 0
.Lbcw_zlp:
  s_cmp_lt_u32 s55, s45
  s_cbranch_scc0 .Lbcw_exit
  s_lshl_b32   s50, s55, 2
  s_add_u32    s50, s50, 8
  s_load_b32   s50, s[18:19], s50
  s_waitcnt lgkmcnt(0)
  s_lshr_b32   s51, s50, 8
  s_and_b32    s50, s50, 0xff
  s_mul_i32    s48, s50, s40
  s_mul_hi_u32 s49, s50, s40
  s_add_u32    s48, s22, s48
  s_addc_u32   s49, s23, s49
  s_mul_i32    s52, s51, s41
  s_mul_hi_u32 s53, s51, s41
  s_add_u32    s48, s48, s52
  s_addc_u32   s49, s49, s53
  global_store_b32 v44, v16, s[48:49]
  s_add_u32    s55, s55, 1
  s_branch .Lbcw_zlp
.Lbcw_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 6. concat_2d_b32: single-launch 3D concat for 32-bit F32/I32 (dim 0, 1, 2)
;    grid = { ceil(ne0_d/64), ne1_d, ne2_d }, wg = { 64, 1, 1 }
; =========================================================================
.kernel concat_2d_b32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 40
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_mov_b32   s24, s4                     ; save wg_z (i2 or i3*ne2_d+i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0_va, src1_va
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst_va
  s_load_b64  s[10:11], s[0:1], 0x18      ; ne0_d, split_n
  s_load_b128 s[12:15], s[0:1], 0x20      ; dim, nb00, nb01, nb02
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb10, nb11, nb12, nb0
  s_load_b64  s[20:21], s[0:1], 0x40      ; nb1, nb2
  s_load_b128 s[32:35], s[0:1], 0x48      ; ne2_d(32), nb03(33), nb13(34), nb3(35)
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s36, 0                     ; i3 = 0
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Lcat_z4d_done
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lcat_z4d_done
  v_cvt_f32_u32_e32 v1, s24
  v_cvt_f32_u32_e32 v2, s32
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s36, v1
  s_mul_i32         s26, s36, s32
  s_cmp_gt_u32      s26, s24
  s_cbranch_scc0    .Lcat_z4d_lo
  s_sub_u32         s36, s36, 1
  s_sub_u32         s26, s26, s32
.Lcat_z4d_lo:
  s_sub_u32         s24, s24, s26         ; i2 = wg_z - i3*ne2_d
  s_cmp_ge_u32      s24, s32
  s_cbranch_scc0    .Lcat_z4d_done
  s_add_u32         s36, s36, 1
  s_sub_u32         s24, s24, s32
.Lcat_z4d_done:
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .Lcat_i3_done
  s_mul_i32    s26, s36, s33
  s_mul_hi_u32 s27, s36, s33
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s36, s34
  s_mul_hi_u32 s27, s36, s34
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s36, s35
  s_mul_hi_u32 s27, s36, s35
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
.Lcat_i3_done:

  v_lshl_add_u32 v1, s2, 6, v0            ; i0 = wg_x*64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s10, v1        ; i0 < ne0_d
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lcat_done

  ; dst_ptr = dst_va + i2*nb2 + i1*nb1 -> s[8:9]
  s_mul_i32    s26, s24, s21
  s_mul_hi_u32 s27, s24, s21
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
  s_mul_i32    s26, s3,  s20
  s_mul_hi_u32 s27, s3,  s20
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
  v_mul_lo_u32 v2,  v1,  s19              ; i0 * nb0

  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Lcat_dim0
  s_cmp_eq_u32 s12, 1
  s_cbranch_scc1 .Lcat_dim1

  ; dim == 2: uniform per workgroup (i2 < split_n -> src0 else src1)
  s_cmp_lt_u32 s24, s11
  s_cbranch_scc0 .Lcat_d2_s1
  s_mul_i32    s26, s24, s15
  s_mul_hi_u32 s27, s24, s15
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s3,  s14
  s_mul_hi_u32 s27, s3,  s14
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  v_mul_lo_u32 v3,  v1,  s13
  global_load_b32  v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9]
  s_endpgm
.Lcat_d2_s1:
  s_sub_u32    s28, s24, s11
  s_mul_i32    s26, s28, s18
  s_mul_hi_u32 s27, s28, s18
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s3,  s17
  s_mul_hi_u32 s27, s3,  s17
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  v_mul_lo_u32 v3,  v1,  s16
  global_load_b32  v4, v3, s[6:7]
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9]
  s_endpgm

.Lcat_dim1:
  ; dim == 1: uniform per workgroup (i1 < split_n -> src0 else src1)
  s_cmp_lt_u32 s3, s11
  s_cbranch_scc0 .Lcat_d1_s1
  s_mul_i32    s26, s24, s15
  s_mul_hi_u32 s27, s24, s15
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s3,  s14
  s_mul_hi_u32 s27, s3,  s14
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  v_mul_lo_u32 v3,  v1,  s13
  global_load_b32  v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9]
  s_endpgm
.Lcat_d1_s1:
  s_sub_u32    s28, s3,  s11
  s_mul_i32    s26, s24, s18
  s_mul_hi_u32 s27, s24, s18
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s28, s17
  s_mul_hi_u32 s27, s28, s17
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  v_mul_lo_u32 v3,  v1,  s16
  global_load_b32  v4, v3, s[6:7]
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9]
  s_endpgm

.Lcat_dim0:
  ; dim == 0: per-lane split (i0 < split_n -> src0[i0] else src1[i0 - split_n])
  s_mul_i32    s26, s24, s15
  s_mul_hi_u32 s27, s24, s15
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s3,  s14
  s_mul_hi_u32 s27, s3,  s14
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27

  s_mul_i32    s26, s24, s18
  s_mul_hi_u32 s27, s24, s18
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s3,  s17
  s_mul_hi_u32 s27, s3,  s17
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27

  v_cmp_gt_u32_e32 vcc_lo, s11, v1        ; i0 < split_n
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lcat_d0_part1
  v_mul_lo_u32 v3, v1, s13
  global_load_b32  v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9]
.Lcat_d0_part1:
  s_andn2_b32 exec_lo, s28, exec_lo
  s_cbranch_execz .Lcat_done
  v_subrev_nc_u32_e32 v5, s11, v1
  v_mul_lo_u32 v3, v5, s16
  global_load_b32  v4, v3, s[6:7]
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9]
.Lcat_done:
  s_endpgm
.end_kernel

; =========================================================================
; 7. msg_gate_f32: fused dst = h - fg*h + mg*msg (4-wide b128 vectorized)
;    Replaces MUL + SUB + MUL + ADD (4 ops -> 1) in Inkling2 build_msg_gate!
;    grid = { ceil(n/256), 1, 1 }, wg = { 64, 1, 1 }
; =========================================================================
.kernel msg_gate_f32
  .workgroup_id x
  .vgprs 24
  .sgprs 20
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; h_va, fg_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; mg_va, msg_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, n(14), pad(15)
  v_lshl_add_u32 v1, s2, 6, v0            ; idx4 = wg_x*64 + tid
  v_lshlrev_b32_e32 v2, 2, v1             ; elem0 = idx4 * 4
  s_waitcnt lgkmcnt(0)

  v_add_nc_u32_e32 v3, 4, v2
  v_cmp_ge_u32_e32 vcc_lo, s14, v3        ; elem0 + 4 <= n
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lmg_tail
  v_lshlrev_b32_e32 v4, 2, v2             ; byte_off
  global_load_b128 v[8:11],  v4, s[4:5]   ; h
  global_load_b128 v[12:15], v4, s[6:7]   ; fg
  global_load_b128 v[16:19], v4, s[8:9]   ; mg
  global_load_b128 v[20:23], v4, s[10:11] ; msg
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v12, v12, v8
  v_mul_f32_e32  v13, v13, v9
  v_mul_f32_e32  v14, v14, v10
  v_mul_f32_e32  v15, v15, v11
  v_sub_f32_e32  v8,  v8,  v12
  v_sub_f32_e32  v9,  v9,  v13
  v_sub_f32_e32  v10, v10, v14
  v_sub_f32_e32  v11, v11, v15
  v_fmac_f32_e32 v8,  v16, v20
  v_fmac_f32_e32 v9,  v17, v21
  v_fmac_f32_e32 v10, v18, v22
  v_fmac_f32_e32 v11, v19, v23
  global_store_b128 v4, v[8:11], s[12:13]
.Lmg_tail:
  s_andn2_b32 exec_lo, s16, exec_lo
  s_cbranch_execz .Lmg_done
  v_mov_b32_e32 v5, 0
.Lmg_slp:
  v_add_nc_u32_e32 v3, v2, v5
  v_cmp_gt_u32_e32 vcc_lo, s14, v3
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmg_done
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v8,  v4, s[4:5]
  global_load_b32 v12, v4, s[6:7]
  global_load_b32 v16, v4, s[8:9]
  global_load_b32 v20, v4, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v12, v12, v8
  v_sub_f32_e32  v8,  v8,  v12
  v_fmac_f32_e32 v8,  v16, v20
  global_store_b32 v4, v8, s[12:13]
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32 v5, 1, v5
  v_cmp_gt_u32_e32 vcc_lo, 4, v5
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execnz .Lmg_slp
.Lmg_done:
  s_endpgm
.end_kernel

; =========================================================================
; 8. add_scale_f32: fused dst = (a + b) * scale + bias (4-wide b128)
;    Replaces ADD + SCALE (2 ops -> 1) in ShortConv & residual scaling!
;    grid = { ceil(n/256), 1, 1 }, wg = { 64, 1, 1 }
; =========================================================================
.kernel add_scale_f32
  .workgroup_id x
  .vgprs 16
  .sgprs 18
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x0        ; a_va, b_va
  s_load_b128 s[8:11], s[0:1], 0x10       ; dst_va, n(10), scale(11)
  s_load_b32  s12,     s[0:1], 0x20       ; bias(12)
  v_lshl_add_u32 v1, s2, 6, v0
  v_lshlrev_b32_e32 v2, 2, v1             ; elem0 = idx4 * 4
  s_waitcnt lgkmcnt(0)

  v_add_nc_u32_e32 v3, 4, v2
  v_cmp_ge_u32_e32 vcc_lo, s10, v3        ; elem0 + 4 <= n
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .Las_tail
  v_lshlrev_b32_e32 v4, 2, v2
  global_load_b128 v[8:11],  v4, s[4:5]
  global_load_b128 v[12:15], v4, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v8,  v8,  v12
  v_add_f32_e32 v9,  v9,  v13
  v_add_f32_e32 v10, v10, v14
  v_add_f32_e32 v11, v11, v15
  v_mul_f32_e32 v8,  s11, v8
  v_mul_f32_e32 v9,  s11, v9
  v_mul_f32_e32 v10, s11, v10
  v_mul_f32_e32 v11, s11, v11
  v_add_f32_e32 v8,  s12, v8
  v_add_f32_e32 v9,  s12, v9
  v_add_f32_e32 v10, s12, v10
  v_add_f32_e32 v11, s12, v11
  global_store_b128 v4, v[8:11], s[8:9]
.Las_tail:
  s_andn2_b32 exec_lo, s14, exec_lo
  s_cbranch_execz .Las_done
  v_mov_b32_e32 v5, 0
.Las_slp:
  v_add_nc_u32_e32 v3, v2, v5
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Las_done
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v8,  v4, s[4:5]
  global_load_b32 v12, v4, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v8, v8,  v12
  v_mul_f32_e32 v8, s11, v8
  v_add_f32_e32 v8, s12, v8
  global_store_b32 v4, v8, s[8:9]
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v5, 1, v5
  v_cmp_gt_u32_e32 vcc_lo, 4, v5
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execnz .Las_slp
.Las_done:
  s_endpgm
.end_kernel

; =========================================================================
; 9. cpy_transpose_f32: 16x16 bank-conflict-free XOR-swizzled LDS transpose
;    with diagonal WG tile swizzle + slc streaming + interior fast path!
;    Reads contiguous src rows [ne1, ne0, ne2] (src->nb[1]==4, src->nb[0]=nb00)
;    and writes contiguous dst rows [ne0, ne1, ne2] (dst->nb[0]==4, dst->nb[1]=nb1).
;    Uses ka_cpy_2d_t (64 B): src_va, dst_va, ne0, nb00, nb01(=ne1), nb0, nb1, mode, nb02, nb2, ne2, nb03, nb3
;    grid = { ceil(ne0/16), ceil(ne1/16), ne2 }, wg = { 256, 1, 1 }, lds = 1024 (16*16*4)
; =========================================================================
.kernel cpy_transpose_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 36
  .lds 1024
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_mov_b32   s20, s4                     ; wg_z (i2 or i3*ne2+i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0(8), nb00(9), ne1(10), nb0(11)
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb1(12), pad(13)
  s_load_b64  s[18:19], s[0:1], 0x28      ; nb02(18), nb2(19)
  s_load_b128 s[28:31], s[0:1], 0x30      ; ne2(28), nb03(29), nb3(30), pad(31)
  v_and_b32_e32     v1, 15, v0            ; lx (0..15)
  v_lshrrev_b32_e32 v2, 4,  v0            ; ly (0..15)
  s_waitcnt lgkmcnt(0)

  ; Skip 4D slice math when wg_z == 0
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Ltr_z_adv_done
  s_mov_b32    s21, 0                     ; i3 = 0
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Ltr_z4d_done
  v_cvt_f32_u32_e32 v3, s20
  v_cvt_f32_u32_e32 v4, s28
  v_rcp_f32_e32     v4, v4
  v_mul_f32_e32     v3, v3, v4
  v_cvt_u32_f32_e32 v3, v3
  v_readfirstlane_b32 s21, v3
  s_mul_i32         s14, s21, s28
  s_cmp_gt_u32      s14, s20
  s_cbranch_scc0    .Ltr_z4d_lo
  s_sub_u32         s21, s21, 1
  s_sub_u32         s14, s14, s28
.Ltr_z4d_lo:
  s_sub_u32         s20, s20, s14         ; i2 = wg_z - i3*ne2
  s_cmp_ge_u32      s20, s28
  s_cbranch_scc0    .Ltr_z4d_done
  s_add_u32         s21, s21, 1
  s_sub_u32         s20, s20, s28
.Ltr_z4d_done:

  ; Advance src_va by i2*nb02 + i3*nb03, dst_va by i2*nb2 + i3*nb3
  s_mul_i32    s14, s20, s18
  s_mul_hi_u32 s15, s20, s18
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15
  s_mul_i32    s14, s21, s29
  s_mul_hi_u32 s15, s21, s29
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15
  s_mul_i32    s14, s20, s19
  s_mul_hi_u32 s15, s20, s19
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15
  s_mul_i32    s14, s21, s30
  s_mul_hi_u32 s15, s21, s30
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15
.Ltr_z_adv_done:

  ; Diagonal tile swizzle breaks 16KB/32KB power-of-2 DRAM/L2 partition camping!
  ; Bijection over 0..gx-1: full (wg_x + wg_y) & (gx-1) when gx is power-of-2,
  ; or 16-tile strip swizzle when (wg_x | 15) < gx.
  s_add_u32    s14, s8, 15
  s_lshr_b32   s14, s14, 4                ; gx = ceil(ne0/16)
  s_sub_u32    s15, s14, 1
  s_and_b32    s16, s14, s15
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .Ltr_swiz_strip
  s_add_u32    s2,  s2,  s3
  s_and_b32    s2,  s2,  s15
  s_branch     .Ltr_swiz_done
.Ltr_swiz_strip:
  s_or_b32     s16, s2,  15
  s_cmp_lt_u32 s16, s14
  s_cbranch_scc0 .Ltr_swiz_done
  s_and_b32    s16, s2,  -16
  s_add_u32    s17, s2,  s3
  s_and_b32    s17, s17, 15
  s_or_b32     s2,  s16, s17
.Ltr_swiz_done:

  s_lshl_b32   s22, s2, 4                 ; i0_base = wg_x * 16
  s_lshl_b32   s23, s3, 4                 ; i1_base = wg_y * 16

  ; Bank-conflict-free XOR-swizzled LDS offsets:
  ;   wr: tile[lx][ly ^ lx] = ((lx << 4) | (ly ^ lx)) << 2
  ;   rd: tile[ly][lx ^ ly] = ((ly << 4) | (lx ^ ly)) << 2
  v_xor_b32_e32     v11, v2, v1
  v_lshl_or_b32     v9,  v1, 4, v11
  v_lshlrev_b32_e32 v9,  2,  v9           ; lds_wr
  v_lshl_or_b32     v10, v2, 4, v11
  v_lshlrev_b32_e32 v10, 2,  v10          ; lds_rd

  ; Fast interior path: all 16x16 elements in-bounds and 16*nb00, 16*nb1 fit in u32
  s_add_u32    s14, s22, 16
  s_cmp_le_u32 s14, s8
  s_cbranch_scc0 .Ltr_slow
  s_add_u32    s14, s23, 16
  s_cmp_le_u32 s14, s10
  s_cbranch_scc0 .Ltr_slow
  s_cmp_lt_u32 s9,  0x0f000000
  s_cbranch_scc0 .Ltr_slow
  s_cmp_lt_u32 s12, 0x0f000000
  s_cbranch_scc0 .Ltr_slow

  ; Advance scalar bases to tile origin (i0_base, i1_base)
  s_mul_i32    s14, s22, s9
  s_mul_hi_u32 s15, s22, s9
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15
  s_lshl_b32   s14, s23, 2
  s_lshr_b32   s15, s23, 30
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15

  s_mul_i32    s14, s23, s12
  s_mul_hi_u32 s15, s23, s12
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15
  s_lshl_b32   s14, s22, 2
  s_lshr_b32   s15, s22, 30
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15

  v_mul_lo_u32    v5, v2, s9
  v_lshl_add_u32  v5, v1, 2, v5           ; ly * nb00 + lx * 4
  global_load_b32 v8, v5, s[4:5] slc
  ; Hide dst offset computation behind DRAM read latency
  v_mul_lo_u32    v6, v2, s12
  v_lshl_add_u32  v6, v1, 2, v6           ; ly * nb1 + lx * 4
  s_waitcnt vmcnt(0)
  ds_store_b32    v9, v8
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b32     v8, v10
  s_waitcnt lgkmcnt(0)
  global_store_b32 v6, v8, s[6:7] slc
  s_endpgm

.Ltr_slow:
  v_add_nc_u32_e32  v3, s22, v2           ; i0 = i0_base + ly
  v_add_nc_u32_e32  v4, s23, v1           ; i1 = i1_base + lx
  v_cmp_gt_u32_e32  vcc_lo, s8, v3        ; i0 < ne0
  v_cmp_gt_u32_e64  s24, s10, v4          ; i1 < ne1
  s_and_b32         s24, s24, vcc_lo
  s_and_saveexec_b32 s25, s24
  s_cbranch_execz .Ltr_rd_done
  v_mul_lo_u32      v5, v3, s9
  v_mul_hi_u32      v6, v3, s9
  v_lshlrev_b32_e32 v7, 2,  v4
  v_add_co_u32      v5, vcc_lo, v5, v7
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_add_co_u32      v5, vcc_lo, s4, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, s5, v6, vcc_lo
  global_load_b32   v8, v[5:6], off slc
  s_waitcnt vmcnt(0)
  ds_store_b32      v9, v8
.Ltr_rd_done:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_add_nc_u32_e32  v3, s22, v1           ; i0_w
  v_add_nc_u32_e32  v4, s23, v2           ; i1_w
  v_cmp_gt_u32_e32  vcc_lo, s8, v3        ; i0_w < ne0
  v_cmp_gt_u32_e64  s24, s10, v4          ; i1_w < ne1
  s_and_b32         s24, s24, vcc_lo
  s_and_saveexec_b32 s25, s24
  s_cbranch_execz .Ltr_done
  ds_load_b32       v8, v10
  v_mul_lo_u32      v5, v4, s12           ; i1_w * nb1
  v_mul_hi_u32      v6, v4, s12
  v_lshlrev_b32_e32 v7, 2,  v3            ; i0_w * 4
  v_add_co_u32      v5, vcc_lo, v5, v7
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_add_co_u32      v5, vcc_lo, s6, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, s7, v6, vcc_lo
  s_waitcnt lgkmcnt(0)
  global_store_b32  v[5:6], v8, off slc
.Ltr_done:
  s_endpgm
.end_kernel

; =========================================================================
; 9b. cpy_transpose_32x32_f32: 32x32 padded-LDS (32x33, 4224 B) full 128B-coalesced
;     4-elem/thread transpose (zero bank conflicts, 4x fewer WGs than 16x16!)
;     grid = { ceil(ne0/32), ceil(ne1/32), ne2*ne3 }, wg = { 256, 1, 1 }
; =========================================================================
.kernel cpy_transpose_32x32_f32
  .workgroup_id x y z
  .vgprs 20
  .sgprs 36
  .lds 4224
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_mov_b32   s20, s4                     ; wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0(8), nb00(9), ne1(10), nb0(11)
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb1(12), pad(13)
  s_load_b64  s[18:19], s[0:1], 0x28      ; nb02(18), nb2(19)
  s_load_b128 s[28:31], s[0:1], 0x30      ; ne2(28), nb03(29), nb3(30), pad(31)
  v_and_b32_e32     v1, 31, v0            ; lx (0..31)
  v_lshrrev_b32_e32 v2, 5,  v0            ; ly (0..7)
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Ltr32_z_done
  s_mov_b32    s21, 0
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Ltr32_z4d_done
  v_cvt_f32_u32_e32 v3, s20
  v_cvt_f32_u32_e32 v4, s28
  v_rcp_f32_e32     v4, v4
  v_mul_f32_e32     v3, v3, v4
  v_cvt_u32_f32_e32 v3, v3
  v_readfirstlane_b32 s21, v3
  s_mul_i32         s14, s21, s28
  s_cmp_gt_u32      s14, s20
  s_cbranch_scc0    .Ltr32_z4d_lo
  s_sub_u32         s21, s21, 1
  s_sub_u32         s14, s14, s28
.Ltr32_z4d_lo:
  s_sub_u32         s20, s20, s14
  s_cmp_ge_u32      s20, s28
  s_cbranch_scc0    .Ltr32_z4d_done
  s_add_u32         s21, s21, 1
  s_sub_u32         s20, s20, s28
.Ltr32_z4d_done:
  s_mul_i32    s14, s20, s18
  s_mul_hi_u32 s15, s20, s18
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15
  s_mul_i32    s14, s21, s29
  s_mul_hi_u32 s15, s21, s29
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15
  s_mul_i32    s14, s20, s19
  s_mul_hi_u32 s15, s20, s19
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15
  s_mul_i32    s14, s21, s30
  s_mul_hi_u32 s15, s21, s30
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15
.Ltr32_z_done:

  ; Diagonal tile swizzle on wg_y (s3) as a function of wg_x (s2):
  ; Hardware dispatches WGs along wg_x first. Swizzling s3 = (s3 + s2) % gy
  ; advances BOTH tile coordinates by +1 per consecutive WG, breaking power-of-2
  ; DRAM/MALL channel camping on large strided transposes (e.g. 8192x2048).
  s_add_u32    s14, s10, 31
  s_lshr_b32   s14, s14, 5                ; gy = ceil(ne1/32)
  s_sub_u32    s15, s14, 1
  s_and_b32    s16, s14, s15
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .Ltr32_swiz_strip
  s_add_u32    s3,  s3,  s2
  s_and_b32    s3,  s3,  s15
  s_branch     .Ltr32_swiz_done
.Ltr32_swiz_strip:
  s_or_b32     s16, s3,  15
  s_cmp_lt_u32 s16, s14
  s_cbranch_scc0 .Ltr32_swiz_done
  s_and_b32    s16, s3,  -16
  s_add_u32    s17, s3,  s2
  s_and_b32    s17, s17, 15
  s_or_b32     s3,  s16, s17
.Ltr32_swiz_done:

  s_lshl_b32   s22, s2, 5                 ; i0_base = wg_x * 32
  s_lshl_b32   s23, s3, 5                 ; i1_base = wg_y * 32

  ; Padded 32x33 LDS offsets (stride = 33 dwords = 132 B -> zero bank conflicts!)
  ; wr: tile[lx][ly + k*8] = (lx * 33 + ly) * 4 + k * 32
  ; rd: tile[ly + k*8][lx] = (ly * 33 + lx) * 4 + k * 1056
  v_mul_lo_u32      v9,  v1, 132
  v_lshl_add_u32    v9,  v2, 2,  v9       ; lds_wr
  v_mul_lo_u32      v10, v2, 132
  v_lshl_add_u32    v10, v1, 2,  v10      ; lds_rd

  ; Fast interior path: all 32x32 elements in-bounds and 32*nb00, 32*nb1 fit in u32
  s_add_u32    s14, s22, 32
  s_cmp_le_u32 s14, s8
  s_cbranch_scc0 .Ltr32_slow
  s_add_u32    s14, s23, 32
  s_cmp_le_u32 s14, s10
  s_cbranch_scc0 .Ltr32_slow
  s_cmp_lt_u32 s9,  0x07000000
  s_cbranch_scc0 .Ltr32_slow
  s_cmp_lt_u32 s12, 0x07000000
  s_cbranch_scc0 .Ltr32_slow

  ; Advance scalar bases to tile origin (i0_base, i1_base)
  s_mul_i32    s14, s22, s9
  s_mul_hi_u32 s15, s22, s9
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15
  s_lshl_b32   s14, s23, 2
  s_lshr_b32   s15, s23, 30
  s_add_u32    s4,  s4,  s14
  s_addc_u32   s5,  s5,  s15

  s_mul_i32    s14, s23, s12
  s_mul_hi_u32 s15, s23, s12
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15
  s_lshl_b32   s14, s22, 2
  s_lshr_b32   s15, s22, 30
  s_add_u32    s6,  s6,  s14
  s_addc_u32   s7,  s7,  s15

  s_lshl_b32      s14, s9,  3             ; 8 * nb00
  s_lshl_b32      s15, s12, 3             ; 8 * nb1
  v_mul_lo_u32    v5,  v2,  s9
  v_lshl_add_u32  v5,  v1,  2,  v5        ; ly * nb00 + lx * 4
  v_add_nc_u32_e32 v6, s14, v5            ; (ly+8)  * nb00 + lx * 4
  v_add_nc_u32_e32 v7, s14, v6            ; (ly+16) * nb00 + lx * 4
  v_add_nc_u32_e32 v8, s14, v7            ; (ly+24) * nb00 + lx * 4
  global_load_b32 v12, v5, s[4:5]
  global_load_b32 v13, v6, s[4:5]
  global_load_b32 v14, v7, s[4:5]
  global_load_b32 v15, v8, s[4:5]

  ; Hide dst offset computation behind 4 DRAM loads
  v_mul_lo_u32    v5,  v2,  s12
  v_lshl_add_u32  v5,  v1,  2,  v5        ; ly * nb1 + lx * 4
  v_add_nc_u32_e32 v6, s15, v5            ; (ly+8)  * nb1 + lx * 4
  v_add_nc_u32_e32 v7, s15, v6            ; (ly+16) * nb1 + lx * 4
  v_add_nc_u32_e32 v8, s15, v7            ; (ly+24) * nb1 + lx * 4

  s_waitcnt vmcnt(0)
  ds_store_b32    v9,  v12 offset:0
  ds_store_b32    v9,  v13 offset:32
  ds_store_b32    v9,  v14 offset:64
  ds_store_b32    v9,  v15 offset:96
  s_waitcnt lgkmcnt(0)
  s_barrier

  ds_load_b32     v12, v10 offset:0
  ds_load_b32     v13, v10 offset:1056
  ds_load_b32     v14, v10 offset:2112
  ds_load_b32     v15, v10 offset:3168
  s_waitcnt lgkmcnt(0)
  global_store_b32 v5, v12, s[6:7]
  global_store_b32 v6, v13, s[6:7]
  global_store_b32 v7, v14, s[6:7]
  global_store_b32 v8, v15, s[6:7]
  s_endpgm

.Ltr32_slow:
  ; Boundary tile: 4 passes of 8 rows for load, barrier, 4 passes of 8 rows for store
  s_mov_b32 s26, 0
.Ltr32_srd:
  s_cmp_lt_u32 s26, 32
  s_cbranch_scc0 .Ltr32_sbar
  v_add_nc_u32_e32  v3, s22, v2
  v_add_nc_u32_e32  v3, s26, v3           ; i0 = i0_base + ly + k
  v_add_nc_u32_e32  v4, s23, v1           ; i1 = i1_base + lx
  v_cmp_gt_u32_e32  vcc_lo, s8, v3
  v_cmp_gt_u32_e64  s24, s10, v4
  s_and_b32         s24, s24, vcc_lo
  s_and_saveexec_b32 s25, s24
  s_cbranch_execz .Ltr32_srd_nx
  v_mul_lo_u32      v5, v3, s9
  v_mul_hi_u32      v6, v3, s9
  v_lshlrev_b32_e32 v7, 2,  v4
  v_add_co_u32      v5, vcc_lo, v5, v7
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_add_co_u32      v5, vcc_lo, s4, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, s5, v6, vcc_lo
  global_load_b32   v12, v[5:6], off slc
  s_lshl_b32        s27, s26, 2
  v_add_nc_u32_e32  v16, s27, v9
  s_waitcnt vmcnt(0)
  ds_store_b32      v16, v12
.Ltr32_srd_nx:
  s_mov_b32 exec_lo, s25
  s_add_u32 s26, s26, 8
  s_branch  .Ltr32_srd

.Ltr32_sbar:
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mov_b32 s26, 0
.Ltr32_swr:
  s_cmp_lt_u32 s26, 32
  s_cbranch_scc0 .Ltr32_done
  v_add_nc_u32_e32  v3, s22, v1           ; i0_w = i0_base + lx
  v_add_nc_u32_e32  v4, s23, v2
  v_add_nc_u32_e32  v4, s26, v4           ; i1_w = i1_base + ly + k
  v_cmp_gt_u32_e32  vcc_lo, s8, v3
  v_cmp_gt_u32_e64  s24, s10, v4
  s_and_b32         s24, s24, vcc_lo
  s_and_saveexec_b32 s25, s24
  s_cbranch_execz .Ltr32_swr_nx
  s_mul_i32         s27, s26, 132
  v_add_nc_u32_e32  v16, s27, v10
  ds_load_b32       v12, v16
  v_mul_lo_u32      v5, v4, s12
  v_mul_hi_u32      v6, v4, s12
  v_lshlrev_b32_e32 v7, 2,  v3
  v_add_co_u32      v5, vcc_lo, v5, v7
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_add_co_u32      v5, vcc_lo, s6, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, s7, v6, vcc_lo
  s_waitcnt lgkmcnt(0)
  global_store_b32  v[5:6], v12, off slc
.Ltr32_swr_nx:
  s_mov_b32 exec_lo, s25
  s_add_u32 s26, s26, 8
  s_branch  .Ltr32_swr

.Ltr32_done:
  s_endpgm
.end_kernel

; =========================================================================
; 9c. gdn_conv_batch4_silu_vec4_f32: 4-channel b128-vectorized GDN conv+SiLU!
;     Same ka_gdn_conv_step4_silu_t (64 B), 4x fewer WGs & global ops than scalar!
;     grid = { ceil((C/4)/64), ceil(T/32), 1 }, wg = { 64, 1, 1 }, lds = 0
; =========================================================================
.kernel gdn_conv_batch4_silu_vec4_f32
  .workgroup_id x y
  .vgprs 64
  .sgprs 36
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; states_va[4:5], x_nb1(6), dst_nb1(7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; x_va[8:9], w_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_cell_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), T(17), w_nb1(18), l2_eps(19)
  v_lshl_add_u32    v1, s2, 6, v0         ; ch4 = wg_x * 64 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; ch0 = ch4 * 4
  s_waitcnt lgkmcnt(0)

  ; Optional inline d=128 Q/K L2-norm (s19 = l2_eps = eps*128.0f, uniform for ch0 < C/2 -> wg_x < C/512)
  s_mov_b32    s30, 0
  s_cmp_eq_u32 s19, 0
  s_cbranch_scc1 .Lgcb4v4_l2_chk_dn
  s_lshr_b32   s31, s16, 9                ; C / 512 = n_qk_wgs (each WG = 256 ch = 2 heads of 128)
  s_cmp_lt_u32 s2,  s31
  s_cselect_b32 s30, 1, 0
.Lgcb4v4_l2_chk_dn:

  s_lshl_b32   s20, s3, 5                 ; t0 = wg_y * 32
  s_cmp_ge_u32 s20, s17
  s_cbranch_scc1 .Lgcb4v4_exit
  s_add_u32    s21, s20, 32
  s_min_u32    s21, s21, s17              ; t_end = min(T, t0 + 32)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lgcb4v4_exit

  v_mul_lo_u32      v2,  v1, 12           ; ch0 * 12 (state: 48 B for 4 ch)
  v_lshlrev_b32_e32 v3,  2,  v1           ; ch0 * 4  (x & dst: 16 B aligned)
  v_mul_lo_u32      v32, v1, s18          ; ch0 * w_nb1
  v_add_nc_u32_e32  v33, s18, v32
  v_add_nc_u32_e32  v34, s18, v33
  v_add_nc_u32_e32  v35, s18, v34
  global_load_b128  v[4:7],   v32, s[10:11] ; w[0..3] ch0
  global_load_b128  v[8:11],  v33, s[10:11] ; w[0..3] ch1
  global_load_b128  v[12:15], v34, s[10:11] ; w[0..3] ch2
  global_load_b128  v[16:19], v35, s[10:11] ; w[0..3] ch3

  ; Load initial 3 history vectors h0=v[20:23], h1=v[24:27], h2=v[28:31]
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc0 .Lgcb4v4_hist_x
  global_load_b128 v[32:35], v2, s[4:5] offset:0  slc
  global_load_b128 v[36:39], v2, s[4:5] offset:16 slc
  global_load_b128 v[40:43], v2, s[4:5] offset:32 slc
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v20, v32
  v_mov_b32_e32 v21, v35
  v_mov_b32_e32 v22, v38
  v_mov_b32_e32 v23, v41
  v_mov_b32_e32 v24, v33
  v_mov_b32_e32 v25, v36
  v_mov_b32_e32 v26, v39
  v_mov_b32_e32 v27, v42
  v_mov_b32_e32 v28, v34
  v_mov_b32_e32 v29, v37
  v_mov_b32_e32 v30, v40
  v_mov_b32_e32 v31, v43
  s_branch .Lgcb4v4_hist_dn

.Lgcb4v4_hist_x:
  s_sub_u32    s25, s20, 3
  s_mul_i32    s26, s25, s6
  s_mul_hi_u32 s27, s25, s6
  s_add_u32    s28, s8,  s26
  s_addc_u32   s29, s9,  s27
  global_load_b128 v[20:23], v3, s[28:29] slc
  s_add_u32    s28, s28, s6
  s_addc_u32   s29, s29, 0
  global_load_b128 v[24:27], v3, s[28:29] slc
  s_add_u32    s28, s28, s6
  s_addc_u32   s29, s29, 0
  global_load_b128 v[28:31], v3, s[28:29] slc
  s_mul_i32    s26, s20, s6
  s_mul_hi_u32 s27, s20, s6
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
  s_mul_i32    s26, s20, s7
  s_mul_hi_u32 s27, s20, s7
  s_add_u32    s14, s14, s26
  s_addc_u32   s15, s15, s27
.Lgcb4v4_hist_dn:

  ; Fast double-buffered 2-token pipeline when full 32-token tile
  s_sub_u32    s22, s21, s20
  s_cmp_eq_u32 s22, 32
  s_cbranch_scc0 .Lgcb4v4_slow_wait

  ; Prefetch A (tokens 0, 1) into v[32:35], v[36:39]
  global_load_b128 v[32:35], v3, s[8:9] slc
  s_add_u32  s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b128 v[36:39], v3, s[8:9] slc
  s_add_u32  s8, s8, s6
  s_addc_u32 s9, s9, 0

  ; 7 double-buffered pairs (tokens 0..27), then final A (28..29) + epilogue B (30..31)
  s_mov_b32 s22, 7
.Lgcb4v4_pipe_lp:
  ; Phase A: prefetch B (v[40:47]), wait vmcnt(2) for A (v[32:39]), compute+store A
  global_load_b128 v[40:43], v3, s[8:9] slc
  s_add_u32  s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b128 v[44:47], v3, s[8:9] slc
  s_add_u32  s8, s8, s6
  s_addc_u32 s9, s9, 0
  s_waitcnt vmcnt(2)

  v_mul_f32_e32  v48, v20, v4
  v_mul_f32_e32  v49, v21, v8
  v_mul_f32_e32  v50, v22, v12
  v_mul_f32_e32  v51, v23, v16
  v_mul_f32_e32  v52, v24, v4
  v_mul_f32_e32  v53, v25, v8
  v_mul_f32_e32  v54, v26, v12
  v_mul_f32_e32  v55, v27, v16
  v_fmac_f32_e32 v48, v24, v5
  v_fmac_f32_e32 v49, v25, v9
  v_fmac_f32_e32 v50, v26, v13
  v_fmac_f32_e32 v51, v27, v17
  v_fmac_f32_e32 v52, v28, v5
  v_fmac_f32_e32 v53, v29, v9
  v_fmac_f32_e32 v54, v30, v13
  v_fmac_f32_e32 v55, v31, v17
  v_fmac_f32_e32 v48, v28, v6
  v_fmac_f32_e32 v49, v29, v10
  v_fmac_f32_e32 v50, v30, v14
  v_fmac_f32_e32 v51, v31, v18
  v_fmac_f32_e32 v52, v32, v6
  v_fmac_f32_e32 v53, v33, v10
  v_fmac_f32_e32 v54, v34, v14
  v_fmac_f32_e32 v55, v35, v18
  v_fmac_f32_e32 v48, v32, v7
  v_fmac_f32_e32 v49, v33, v11
  v_fmac_f32_e32 v50, v34, v15
  v_fmac_f32_e32 v51, v35, v19
  v_fmac_f32_e32 v52, v36, v7
  v_fmac_f32_e32 v53, v37, v11
  v_fmac_f32_e32 v54, v38, v15
  v_fmac_f32_e32 v55, v39, v19
  v_mul_f32_e32  v56, 0xbfb8aa3b, v48
  v_mul_f32_e32  v57, 0xbfb8aa3b, v49
  v_mul_f32_e32  v58, 0xbfb8aa3b, v50
  v_mul_f32_e32  v59, 0xbfb8aa3b, v51
  v_mul_f32_e32  v60, 0xbfb8aa3b, v52
  v_mul_f32_e32  v61, 0xbfb8aa3b, v53
  v_mul_f32_e32  v62, 0xbfb8aa3b, v54
  v_mul_f32_e32  v63, 0xbfb8aa3b, v55
  v_exp_f32_e32  v56, v56
  v_exp_f32_e32  v57, v57
  v_exp_f32_e32  v58, v58
  v_exp_f32_e32  v59, v59
  v_exp_f32_e32  v60, v60
  v_exp_f32_e32  v61, v61
  v_exp_f32_e32  v62, v62
  v_exp_f32_e32  v63, v63
  v_add_f32_e32  v56, 1.0, v56
  v_add_f32_e32  v57, 1.0, v57
  v_add_f32_e32  v58, 1.0, v58
  v_add_f32_e32  v59, 1.0, v59
  v_add_f32_e32  v60, 1.0, v60
  v_add_f32_e32  v61, 1.0, v61
  v_add_f32_e32  v62, 1.0, v62
  v_add_f32_e32  v63, 1.0, v63
  v_rcp_f32_e32  v56, v56
  v_rcp_f32_e32  v57, v57
  v_rcp_f32_e32  v58, v58
  v_rcp_f32_e32  v59, v59
  v_rcp_f32_e32  v60, v60
  v_rcp_f32_e32  v61, v61
  v_rcp_f32_e32  v62, v62
  v_rcp_f32_e32  v63, v63
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v57
  v_mul_f32_e32  v50, v50, v58
  v_mul_f32_e32  v51, v51, v59
  v_mul_f32_e32  v52, v52, v60
  v_mul_f32_e32  v53, v53, v61
  v_mul_f32_e32  v54, v54, v62
  v_mul_f32_e32  v55, v55, v63
  s_cmp_eq_u32   s30, 0
  s_cbranch_scc1 .Lgcb4v4_l2_pa_dn
  v_mul_f32_e32  v56, v48, v48
  v_fmac_f32_e32 v56, v49, v49
  v_fmac_f32_e32 v56, v50, v50
  v_fmac_f32_e32 v56, v51, v51
  v_mul_f32_e32  v57, v52, v52
  v_fmac_f32_e32 v57, v53, v53
  v_fmac_f32_e32 v57, v54, v54
  v_fmac_f32_e32 v57, v55, v55
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
  ; wave32: DPP spans 16 lanes (64 ch); swizzle xor 16 joins lanes 0..15 and 16..31 (128 ch = 1 head)
  ds_swizzle_b32 v58, v56 offset:0x401f
  ds_swizzle_b32 v59, v57 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v58
  v_add_f32_e32  v57, v57, v59
  v_add_f32_e32  v56, s19, v56
  v_add_f32_e32  v57, s19, v57
  v_rsq_f32_e32  v56, v56
  v_rsq_f32_e32  v57, v57
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v56
  v_mul_f32_e32  v50, v50, v56
  v_mul_f32_e32  v51, v51, v56
  v_mul_f32_e32  v52, v52, v57
  v_mul_f32_e32  v53, v53, v57
  v_mul_f32_e32  v54, v54, v57
  v_mul_f32_e32  v55, v55, v57
.Lgcb4v4_l2_pa_dn:
  global_store_b128 v3, v[48:51], s[14:15] slc
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b128 v3, v[52:55], s[14:15] slc
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  v_mov_b32_e32 v20, v28
  v_mov_b32_e32 v21, v29
  v_mov_b32_e32 v22, v30
  v_mov_b32_e32 v23, v31
  v_mov_b32_e32 v24, v32
  v_mov_b32_e32 v25, v33
  v_mov_b32_e32 v26, v34
  v_mov_b32_e32 v27, v35
  v_mov_b32_e32 v28, v36
  v_mov_b32_e32 v29, v37
  v_mov_b32_e32 v30, v38
  v_mov_b32_e32 v31, v39

  ; Phase B: prefetch next A (v[32:39]), wait vmcnt(2) for B (v[40:47]), compute+store B
  global_load_b128 v[32:35], v3, s[8:9] slc
  s_add_u32  s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b128 v[36:39], v3, s[8:9] slc
  s_add_u32  s8, s8, s6
  s_addc_u32 s9, s9, 0
  s_waitcnt vmcnt(2)

  v_mul_f32_e32  v48, v20, v4
  v_mul_f32_e32  v49, v21, v8
  v_mul_f32_e32  v50, v22, v12
  v_mul_f32_e32  v51, v23, v16
  v_mul_f32_e32  v52, v24, v4
  v_mul_f32_e32  v53, v25, v8
  v_mul_f32_e32  v54, v26, v12
  v_mul_f32_e32  v55, v27, v16
  v_fmac_f32_e32 v48, v24, v5
  v_fmac_f32_e32 v49, v25, v9
  v_fmac_f32_e32 v50, v26, v13
  v_fmac_f32_e32 v51, v27, v17
  v_fmac_f32_e32 v52, v28, v5
  v_fmac_f32_e32 v53, v29, v9
  v_fmac_f32_e32 v54, v30, v13
  v_fmac_f32_e32 v55, v31, v17
  v_fmac_f32_e32 v48, v28, v6
  v_fmac_f32_e32 v49, v29, v10
  v_fmac_f32_e32 v50, v30, v14
  v_fmac_f32_e32 v51, v31, v18
  v_fmac_f32_e32 v52, v40, v6
  v_fmac_f32_e32 v53, v41, v10
  v_fmac_f32_e32 v54, v42, v14
  v_fmac_f32_e32 v55, v43, v18
  v_fmac_f32_e32 v48, v40, v7
  v_fmac_f32_e32 v49, v41, v11
  v_fmac_f32_e32 v50, v42, v15
  v_fmac_f32_e32 v51, v43, v19
  v_fmac_f32_e32 v52, v44, v7
  v_fmac_f32_e32 v53, v45, v11
  v_fmac_f32_e32 v54, v46, v15
  v_fmac_f32_e32 v55, v47, v19
  v_mul_f32_e32  v56, 0xbfb8aa3b, v48
  v_mul_f32_e32  v57, 0xbfb8aa3b, v49
  v_mul_f32_e32  v58, 0xbfb8aa3b, v50
  v_mul_f32_e32  v59, 0xbfb8aa3b, v51
  v_mul_f32_e32  v60, 0xbfb8aa3b, v52
  v_mul_f32_e32  v61, 0xbfb8aa3b, v53
  v_mul_f32_e32  v62, 0xbfb8aa3b, v54
  v_mul_f32_e32  v63, 0xbfb8aa3b, v55
  v_exp_f32_e32  v56, v56
  v_exp_f32_e32  v57, v57
  v_exp_f32_e32  v58, v58
  v_exp_f32_e32  v59, v59
  v_exp_f32_e32  v60, v60
  v_exp_f32_e32  v61, v61
  v_exp_f32_e32  v62, v62
  v_exp_f32_e32  v63, v63
  v_add_f32_e32  v56, 1.0, v56
  v_add_f32_e32  v57, 1.0, v57
  v_add_f32_e32  v58, 1.0, v58
  v_add_f32_e32  v59, 1.0, v59
  v_add_f32_e32  v60, 1.0, v60
  v_add_f32_e32  v61, 1.0, v61
  v_add_f32_e32  v62, 1.0, v62
  v_add_f32_e32  v63, 1.0, v63
  v_rcp_f32_e32  v56, v56
  v_rcp_f32_e32  v57, v57
  v_rcp_f32_e32  v58, v58
  v_rcp_f32_e32  v59, v59
  v_rcp_f32_e32  v60, v60
  v_rcp_f32_e32  v61, v61
  v_rcp_f32_e32  v62, v62
  v_rcp_f32_e32  v63, v63
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v57
  v_mul_f32_e32  v50, v50, v58
  v_mul_f32_e32  v51, v51, v59
  v_mul_f32_e32  v52, v52, v60
  v_mul_f32_e32  v53, v53, v61
  v_mul_f32_e32  v54, v54, v62
  v_mul_f32_e32  v55, v55, v63
  s_cmp_eq_u32   s30, 0
  s_cbranch_scc1 .Lgcb4v4_l2_pb_dn
  v_mul_f32_e32  v56, v48, v48
  v_fmac_f32_e32 v56, v49, v49
  v_fmac_f32_e32 v56, v50, v50
  v_fmac_f32_e32 v56, v51, v51
  v_mul_f32_e32  v57, v52, v52
  v_fmac_f32_e32 v57, v53, v53
  v_fmac_f32_e32 v57, v54, v54
  v_fmac_f32_e32 v57, v55, v55
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
  ; wave32: DPP spans 16 lanes (64 ch); swizzle xor 16 joins lanes 0..15 and 16..31 (128 ch = 1 head)
  ds_swizzle_b32 v58, v56 offset:0x401f
  ds_swizzle_b32 v59, v57 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v58
  v_add_f32_e32  v57, v57, v59
  v_add_f32_e32  v56, s19, v56
  v_add_f32_e32  v57, s19, v57
  v_rsq_f32_e32  v56, v56
  v_rsq_f32_e32  v57, v57
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v56
  v_mul_f32_e32  v50, v50, v56
  v_mul_f32_e32  v51, v51, v56
  v_mul_f32_e32  v52, v52, v57
  v_mul_f32_e32  v53, v53, v57
  v_mul_f32_e32  v54, v54, v57
  v_mul_f32_e32  v55, v55, v57
.Lgcb4v4_l2_pb_dn:
  global_store_b128 v3, v[48:51], s[14:15] slc
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b128 v3, v[52:55], s[14:15] slc
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  v_mov_b32_e32 v20, v28
  v_mov_b32_e32 v21, v29
  v_mov_b32_e32 v22, v30
  v_mov_b32_e32 v23, v31
  v_mov_b32_e32 v24, v40
  v_mov_b32_e32 v25, v41
  v_mov_b32_e32 v26, v42
  v_mov_b32_e32 v27, v43
  v_mov_b32_e32 v28, v44
  v_mov_b32_e32 v29, v45
  v_mov_b32_e32 v30, v46
  v_mov_b32_e32 v31, v47

  s_sub_u32    s22, s22, 1
  s_cmp_gt_u32 s22, 0
  s_cbranch_scc1 .Lgcb4v4_pipe_lp

  ; Final A (tokens 28..29) while prefetching final B (tokens 30..31)
  global_load_b128 v[40:43], v3, s[8:9] slc
  s_add_u32  s8, s8, s6
  s_addc_u32 s9, s9, 0
  global_load_b128 v[44:47], v3, s[8:9] slc
  s_waitcnt vmcnt(2)

  v_mul_f32_e32  v48, v20, v4
  v_mul_f32_e32  v49, v21, v8
  v_mul_f32_e32  v50, v22, v12
  v_mul_f32_e32  v51, v23, v16
  v_mul_f32_e32  v52, v24, v4
  v_mul_f32_e32  v53, v25, v8
  v_mul_f32_e32  v54, v26, v12
  v_mul_f32_e32  v55, v27, v16
  v_fmac_f32_e32 v48, v24, v5
  v_fmac_f32_e32 v49, v25, v9
  v_fmac_f32_e32 v50, v26, v13
  v_fmac_f32_e32 v51, v27, v17
  v_fmac_f32_e32 v52, v28, v5
  v_fmac_f32_e32 v53, v29, v9
  v_fmac_f32_e32 v54, v30, v13
  v_fmac_f32_e32 v55, v31, v17
  v_fmac_f32_e32 v48, v28, v6
  v_fmac_f32_e32 v49, v29, v10
  v_fmac_f32_e32 v50, v30, v14
  v_fmac_f32_e32 v51, v31, v18
  v_fmac_f32_e32 v52, v32, v6
  v_fmac_f32_e32 v53, v33, v10
  v_fmac_f32_e32 v54, v34, v14
  v_fmac_f32_e32 v55, v35, v18
  v_fmac_f32_e32 v48, v32, v7
  v_fmac_f32_e32 v49, v33, v11
  v_fmac_f32_e32 v50, v34, v15
  v_fmac_f32_e32 v51, v35, v19
  v_fmac_f32_e32 v52, v36, v7
  v_fmac_f32_e32 v53, v37, v11
  v_fmac_f32_e32 v54, v38, v15
  v_fmac_f32_e32 v55, v39, v19
  v_mul_f32_e32  v56, 0xbfb8aa3b, v48
  v_mul_f32_e32  v57, 0xbfb8aa3b, v49
  v_mul_f32_e32  v58, 0xbfb8aa3b, v50
  v_mul_f32_e32  v59, 0xbfb8aa3b, v51
  v_mul_f32_e32  v60, 0xbfb8aa3b, v52
  v_mul_f32_e32  v61, 0xbfb8aa3b, v53
  v_mul_f32_e32  v62, 0xbfb8aa3b, v54
  v_mul_f32_e32  v63, 0xbfb8aa3b, v55
  v_exp_f32_e32  v56, v56
  v_exp_f32_e32  v57, v57
  v_exp_f32_e32  v58, v58
  v_exp_f32_e32  v59, v59
  v_exp_f32_e32  v60, v60
  v_exp_f32_e32  v61, v61
  v_exp_f32_e32  v62, v62
  v_exp_f32_e32  v63, v63
  v_add_f32_e32  v56, 1.0, v56
  v_add_f32_e32  v57, 1.0, v57
  v_add_f32_e32  v58, 1.0, v58
  v_add_f32_e32  v59, 1.0, v59
  v_add_f32_e32  v60, 1.0, v60
  v_add_f32_e32  v61, 1.0, v61
  v_add_f32_e32  v62, 1.0, v62
  v_add_f32_e32  v63, 1.0, v63
  v_rcp_f32_e32  v56, v56
  v_rcp_f32_e32  v57, v57
  v_rcp_f32_e32  v58, v58
  v_rcp_f32_e32  v59, v59
  v_rcp_f32_e32  v60, v60
  v_rcp_f32_e32  v61, v61
  v_rcp_f32_e32  v62, v62
  v_rcp_f32_e32  v63, v63
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v57
  v_mul_f32_e32  v50, v50, v58
  v_mul_f32_e32  v51, v51, v59
  v_mul_f32_e32  v52, v52, v60
  v_mul_f32_e32  v53, v53, v61
  v_mul_f32_e32  v54, v54, v62
  v_mul_f32_e32  v55, v55, v63
  s_cmp_eq_u32   s30, 0
  s_cbranch_scc1 .Lgcb4v4_l2_fa_dn
  v_mul_f32_e32  v56, v48, v48
  v_fmac_f32_e32 v56, v49, v49
  v_fmac_f32_e32 v56, v50, v50
  v_fmac_f32_e32 v56, v51, v51
  v_mul_f32_e32  v57, v52, v52
  v_fmac_f32_e32 v57, v53, v53
  v_fmac_f32_e32 v57, v54, v54
  v_fmac_f32_e32 v57, v55, v55
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
  ; wave32: DPP spans 16 lanes (64 ch); swizzle xor 16 joins lanes 0..15 and 16..31 (128 ch = 1 head)
  ds_swizzle_b32 v58, v56 offset:0x401f
  ds_swizzle_b32 v59, v57 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v58
  v_add_f32_e32  v57, v57, v59
  v_add_f32_e32  v56, s19, v56
  v_add_f32_e32  v57, s19, v57
  v_rsq_f32_e32  v56, v56
  v_rsq_f32_e32  v57, v57
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v56
  v_mul_f32_e32  v50, v50, v56
  v_mul_f32_e32  v51, v51, v56
  v_mul_f32_e32  v52, v52, v57
  v_mul_f32_e32  v53, v53, v57
  v_mul_f32_e32  v54, v54, v57
  v_mul_f32_e32  v55, v55, v57
.Lgcb4v4_l2_fa_dn:
  global_store_b128 v3, v[48:51], s[14:15] slc
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b128 v3, v[52:55], s[14:15] slc
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  v_mov_b32_e32 v20, v28
  v_mov_b32_e32 v21, v29
  v_mov_b32_e32 v22, v30
  v_mov_b32_e32 v23, v31
  v_mov_b32_e32 v24, v32
  v_mov_b32_e32 v25, v33
  v_mov_b32_e32 v26, v34
  v_mov_b32_e32 v27, v35
  v_mov_b32_e32 v28, v36
  v_mov_b32_e32 v29, v37
  v_mov_b32_e32 v30, v38
  v_mov_b32_e32 v31, v39

  ; Epilogue B (tokens 30..31)
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v48, v20, v4
  v_mul_f32_e32  v49, v21, v8
  v_mul_f32_e32  v50, v22, v12
  v_mul_f32_e32  v51, v23, v16
  v_mul_f32_e32  v52, v24, v4
  v_mul_f32_e32  v53, v25, v8
  v_mul_f32_e32  v54, v26, v12
  v_mul_f32_e32  v55, v27, v16
  v_fmac_f32_e32 v48, v24, v5
  v_fmac_f32_e32 v49, v25, v9
  v_fmac_f32_e32 v50, v26, v13
  v_fmac_f32_e32 v51, v27, v17
  v_fmac_f32_e32 v52, v28, v5
  v_fmac_f32_e32 v53, v29, v9
  v_fmac_f32_e32 v54, v30, v13
  v_fmac_f32_e32 v55, v31, v17
  v_fmac_f32_e32 v48, v28, v6
  v_fmac_f32_e32 v49, v29, v10
  v_fmac_f32_e32 v50, v30, v14
  v_fmac_f32_e32 v51, v31, v18
  v_fmac_f32_e32 v52, v40, v6
  v_fmac_f32_e32 v53, v41, v10
  v_fmac_f32_e32 v54, v42, v14
  v_fmac_f32_e32 v55, v43, v18
  v_fmac_f32_e32 v48, v40, v7
  v_fmac_f32_e32 v49, v41, v11
  v_fmac_f32_e32 v50, v42, v15
  v_fmac_f32_e32 v51, v43, v19
  v_fmac_f32_e32 v52, v44, v7
  v_fmac_f32_e32 v53, v45, v11
  v_fmac_f32_e32 v54, v46, v15
  v_fmac_f32_e32 v55, v47, v19
  v_mul_f32_e32  v56, 0xbfb8aa3b, v48
  v_mul_f32_e32  v57, 0xbfb8aa3b, v49
  v_mul_f32_e32  v58, 0xbfb8aa3b, v50
  v_mul_f32_e32  v59, 0xbfb8aa3b, v51
  v_mul_f32_e32  v60, 0xbfb8aa3b, v52
  v_mul_f32_e32  v61, 0xbfb8aa3b, v53
  v_mul_f32_e32  v62, 0xbfb8aa3b, v54
  v_mul_f32_e32  v63, 0xbfb8aa3b, v55
  v_exp_f32_e32  v56, v56
  v_exp_f32_e32  v57, v57
  v_exp_f32_e32  v58, v58
  v_exp_f32_e32  v59, v59
  v_exp_f32_e32  v60, v60
  v_exp_f32_e32  v61, v61
  v_exp_f32_e32  v62, v62
  v_exp_f32_e32  v63, v63
  v_add_f32_e32  v56, 1.0, v56
  v_add_f32_e32  v57, 1.0, v57
  v_add_f32_e32  v58, 1.0, v58
  v_add_f32_e32  v59, 1.0, v59
  v_add_f32_e32  v60, 1.0, v60
  v_add_f32_e32  v61, 1.0, v61
  v_add_f32_e32  v62, 1.0, v62
  v_add_f32_e32  v63, 1.0, v63
  v_rcp_f32_e32  v56, v56
  v_rcp_f32_e32  v57, v57
  v_rcp_f32_e32  v58, v58
  v_rcp_f32_e32  v59, v59
  v_rcp_f32_e32  v60, v60
  v_rcp_f32_e32  v61, v61
  v_rcp_f32_e32  v62, v62
  v_rcp_f32_e32  v63, v63
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v57
  v_mul_f32_e32  v50, v50, v58
  v_mul_f32_e32  v51, v51, v59
  v_mul_f32_e32  v52, v52, v60
  v_mul_f32_e32  v53, v53, v61
  v_mul_f32_e32  v54, v54, v62
  v_mul_f32_e32  v55, v55, v63
  s_cmp_eq_u32   s30, 0
  s_cbranch_scc1 .Lgcb4v4_l2_eb_dn
  v_mul_f32_e32  v56, v48, v48
  v_fmac_f32_e32 v56, v49, v49
  v_fmac_f32_e32 v56, v50, v50
  v_fmac_f32_e32 v56, v51, v51
  v_mul_f32_e32  v57, v52, v52
  v_fmac_f32_e32 v57, v53, v53
  v_fmac_f32_e32 v57, v54, v54
  v_fmac_f32_e32 v57, v55, v55
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
  ; wave32: DPP spans 16 lanes (64 ch); swizzle xor 16 joins lanes 0..15 and 16..31 (128 ch = 1 head)
  ds_swizzle_b32 v58, v56 offset:0x401f
  ds_swizzle_b32 v59, v57 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v58
  v_add_f32_e32  v57, v57, v59
  v_add_f32_e32  v56, s19, v56
  v_add_f32_e32  v57, s19, v57
  v_rsq_f32_e32  v56, v56
  v_rsq_f32_e32  v57, v57
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v56
  v_mul_f32_e32  v50, v50, v56
  v_mul_f32_e32  v51, v51, v56
  v_mul_f32_e32  v52, v52, v57
  v_mul_f32_e32  v53, v53, v57
  v_mul_f32_e32  v54, v54, v57
  v_mul_f32_e32  v55, v55, v57
.Lgcb4v4_l2_eb_dn:
  global_store_b128 v3, v[48:51], s[14:15] slc
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  global_store_b128 v3, v[52:55], s[14:15] slc
  v_mov_b32_e32 v20, v28
  v_mov_b32_e32 v21, v29
  v_mov_b32_e32 v22, v30
  v_mov_b32_e32 v23, v31
  v_mov_b32_e32 v24, v40
  v_mov_b32_e32 v25, v41
  v_mov_b32_e32 v26, v42
  v_mov_b32_e32 v27, v43
  v_mov_b32_e32 v28, v44
  v_mov_b32_e32 v29, v45
  v_mov_b32_e32 v30, v46
  v_mov_b32_e32 v31, v47
  s_branch .Lgcb4v4_done_loop

.Lgcb4v4_slow_wait:
  s_waitcnt vmcnt(0)
  s_mov_b32 s22, s20
.Lgcb4v4_loop:
  s_cmp_lt_u32 s22, s21
  s_cbranch_scc0 .Lgcb4v4_done_loop
  global_load_b128 v[32:35], v3, s[8:9] slc
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v48, v20, v4
  v_mul_f32_e32  v49, v21, v8
  v_mul_f32_e32  v50, v22, v12
  v_mul_f32_e32  v51, v23, v16
  v_fmac_f32_e32 v48, v24, v5
  v_fmac_f32_e32 v49, v25, v9
  v_fmac_f32_e32 v50, v26, v13
  v_fmac_f32_e32 v51, v27, v17
  v_fmac_f32_e32 v48, v28, v6
  v_fmac_f32_e32 v49, v29, v10
  v_fmac_f32_e32 v50, v30, v14
  v_fmac_f32_e32 v51, v31, v18
  v_fmac_f32_e32 v48, v32, v7
  v_fmac_f32_e32 v49, v33, v11
  v_fmac_f32_e32 v50, v34, v15
  v_fmac_f32_e32 v51, v35, v19
  v_mul_f32_e32  v56, 0xbfb8aa3b, v48
  v_mul_f32_e32  v57, 0xbfb8aa3b, v49
  v_mul_f32_e32  v58, 0xbfb8aa3b, v50
  v_mul_f32_e32  v59, 0xbfb8aa3b, v51
  v_exp_f32_e32  v56, v56
  v_exp_f32_e32  v57, v57
  v_exp_f32_e32  v58, v58
  v_exp_f32_e32  v59, v59
  v_add_f32_e32  v56, 1.0, v56
  v_add_f32_e32  v57, 1.0, v57
  v_add_f32_e32  v58, 1.0, v58
  v_add_f32_e32  v59, 1.0, v59
  v_rcp_f32_e32  v56, v56
  v_rcp_f32_e32  v57, v57
  v_rcp_f32_e32  v58, v58
  v_rcp_f32_e32  v59, v59
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v57
  v_mul_f32_e32  v50, v50, v58
  v_mul_f32_e32  v51, v51, v59
  s_cmp_eq_u32   s30, 0
  s_cbranch_scc1 .Lgcb4v4_l2_sl_dn
  v_mul_f32_e32  v56, v48, v48
  v_fmac_f32_e32 v56, v49, v49
  v_fmac_f32_e32 v56, v50, v50
  v_fmac_f32_e32 v56, v51, v51
  v_add_f32_dpp  v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v58, v56 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v56, v56, v58
  v_add_f32_e32  v56, s19, v56
  v_rsq_f32_e32  v56, v56
  v_mul_f32_e32  v48, v48, v56
  v_mul_f32_e32  v49, v49, v56
  v_mul_f32_e32  v50, v50, v56
  v_mul_f32_e32  v51, v51, v56
.Lgcb4v4_l2_sl_dn:
  global_store_b128 v3, v[48:51], s[14:15] slc
  v_mov_b32_e32 v20, v24
  v_mov_b32_e32 v21, v25
  v_mov_b32_e32 v22, v26
  v_mov_b32_e32 v23, v27
  v_mov_b32_e32 v24, v28
  v_mov_b32_e32 v25, v29
  v_mov_b32_e32 v26, v30
  v_mov_b32_e32 v27, v31
  v_mov_b32_e32 v28, v32
  v_mov_b32_e32 v29, v33
  v_mov_b32_e32 v30, v34
  v_mov_b32_e32 v31, v35
  s_add_u32  s8,  s8,  s6
  s_addc_u32 s9,  s9,  0
  s_add_u32  s14, s14, s7
  s_addc_u32 s15, s15, 0
  s_add_u32  s22, s22, 1
  s_branch .Lgcb4v4_loop

.Lgcb4v4_done_loop:
  s_cmp_eq_u32 s21, s17
  s_cbranch_scc0 .Lgcb4v4_exit
  v_mov_b32_e32 v48, v20
  v_mov_b32_e32 v49, v24
  v_mov_b32_e32 v50, v28
  v_mov_b32_e32 v51, v21
  v_mov_b32_e32 v52, v25
  v_mov_b32_e32 v53, v29
  v_mov_b32_e32 v54, v22
  v_mov_b32_e32 v55, v26
  v_mov_b32_e32 v56, v30
  v_mov_b32_e32 v57, v23
  v_mov_b32_e32 v58, v27
  v_mov_b32_e32 v59, v31
  global_store_b128 v2, v[48:51], s[12:13] offset:0  slc
  global_store_b128 v2, v[52:55], s[12:13] offset:16 slc
  global_store_b128 v2, v[56:59], s[12:13] offset:32 slc
.Lgcb4v4_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 10. moe_plan_t32: 256-thread hardware-LDS-atomic GPU MoE planner grouping
;     (slot, tok) pairs by expert into 32-pair tasks (136 B/task:
;     { expert, count, pair[32] }, pair=(tok<<8)|slot).
;     Supports ANY n_expert <= 1024, n_used <= 256, contiguous or strided ids.
;     Pass 1: 256 threads in parallel via ds_add_u32 into sh_cnt[0..n_expert].
;     Step 2: 256-thread prefix sum of ceil(cnt/32) -> sh_base[0..n_expert].
;     Pass 2: 256 threads in parallel via ds_add_rtn_u32 into sh_pos -> scatter!
;     grid = {1,1,1}, wg = {256,1,1}, lds = 12352.
; =========================================================================
.kernel moe_plan_t32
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

  s_lshr_b32    s35, s14, 31              ; skip_invalid flag (0 or 1)
  s_and_b32     s14, s14, 0x7fffffff      ; real n_expert
  s_sub_u32     s19, 1, s35               ; 1 if !skip_invalid else 0
  s_add_u32     s19, s14, s19             ; n_buckets (<= 1025)

  ; Phase 0a (256 threads): zero tasks[0..max_tasks-1].count
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Lm32_zlp:
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm32_zdn
  v_mul_lo_u32      v3, v1, 136
  v_add_nc_u32_e32  v3, 4,  v3
  global_store_b32  v3, v2, s[10:11]
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Lm32_zlp
.Lm32_zdn:
  s_mov_b32 exec_lo, s18

  ; Phase 0b (256 threads): zero sh_cnt[0..n_buckets-1] (@0) and sh_pos[0..n_buckets-1] (@8208)
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Lm32_zlds:
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm32_zlds_dn
  v_lshlrev_b32_e32 v3, 2, v1
  ds_store_b32      v3, v2 offset:0
  ds_store_b32      v3, v2 offset:8208
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Lm32_zlds
.Lm32_zlds_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier

  ; Pass 1 (256 threads in parallel): histogram sh_cnt[e] via ds_add_u32!
  v_mov_b32_e32 v6,  1                    ; const 1
  v_mov_b32_e32 v17, s14                  ; n_expert (VGPR for v_cndmask)
  v_mov_b32_e32 v18, -1                   ; 0xffffffff
  v_mov_b32_e32 v5,  v0                   ; tok = tid
.Lm32_p1_tlp:
  v_cmp_gt_u32_e32 vcc_lo, s13, v5        ; tok < n_tok
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm32_p1_dn
  v_mul_lo_u32  v7, v5, s17               ; tok * ids_nb1
  s_mov_b32     s20, 0                    ; slot = 0
.Lm32_p1_slp:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lm32_p1_tnx
  s_mul_i32         s21, s20, s16         ; slot * ids_nb0
  v_add_nc_u32_e32  v8,  s21, v7
  global_load_b32   v9,  v8,  s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32  s35, 0
  s_cbranch_scc0 .Lm32_p1_skipinv
  v_cmp_le_u32_e32  vcc_lo, s14, v9       ; v9 >= n_expert
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo   ; invalid -> n_expert
  v_lshlrev_b32_e32 v10, 2, v9
  ds_add_u32        v10, v6 offset:0
  s_branch .Lm32_p1_snx
.Lm32_p1_skipinv:
  v_cmp_gt_u32_e32  vcc_lo, s14, v9       ; v9 < n_expert
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lm32_p1_skdn
  v_lshlrev_b32_e32 v10, 2, v9
  ds_add_u32        v10, v6 offset:0
.Lm32_p1_skdn:
  s_mov_b32 exec_lo, s22
.Lm32_p1_snx:
  s_add_u32 s20, s20, 1
  s_branch .Lm32_p1_slp
.Lm32_p1_tnx:
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32 v5, 256, v5
  s_branch .Lm32_p1_tlp
.Lm32_p1_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Step 2: 256-thread chunked exclusive prefix sum of ceil(sh_cnt[e]/32) -> sh_base[e] (@4104)
  v_and_b32_e32     v19, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v20, 5,  v0           ; wave_id (0..7)
  v_readfirstlane_b32 s26, v20            ; scalar wave_id (0..7)
  s_mov_b32 s20, 0                        ; eb = 0
  s_mov_b32 s21, 0                        ; carry = 0
.Lm32_ps_lp:
  s_cmp_lt_u32 s20, s19
  s_cbranch_scc0 .Lm32_ps_dn
  v_add_nc_u32_e32  v1, s20, v0           ; e = eb + tid
  v_mov_b32_e32     v7, 0                 ; n_tasks_e = 0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm32_ps_lddn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2 offset:0
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v7, 31, v3
  v_lshrrev_b32_e32 v7, 5,  v7
.Lm32_ps_lddn:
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
    s += R"ASM(  v_sub_nc_u32_e32  v9, v8, v7            ; excl_in_wave
  v_cmp_eq_u32_e32  vcc_lo, 31, v19
  s_and_saveexec_b32 s18, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v20
  ds_store_b32      v2, v8 offset:12320
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mov_b32 s22, 0                        ; chunk_total = 0
  s_mov_b32 s27, 0                        ; w = 0..7
.Lm32_ws_lp:
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc0 .Lm32_ws_dn
  s_lshl_b32    s28, s27, 2
  v_mov_b32_e32 v2,  s28
  ds_load_b32   v3,  v2 offset:12320
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s29, v3
  s_add_u32 s22, s22, s29
  s_cmp_lt_u32 s27, s26                   ; w < wave_id
  s_cbranch_scc0 .Lm32_ws_nx
  v_add_nc_u32_e32 v9, v9, v3
.Lm32_ws_nx:
  s_add_u32 s27, s27, 1
  s_branch .Lm32_ws_lp
.Lm32_ws_dn:
  v_add_nc_u32_e32 v9, s21, v9            ; task_base = carry + excl
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm32_ps_stdn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_store_b32      v2, v9 offset:4104
.Lm32_ps_stdn:
  s_mov_b32 exec_lo, s18
  s_add_u32 s21, s21, s22                 ; carry += chunk_total
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_add_u32 s20, s20, 256
  s_branch .Lm32_ps_lp
.Lm32_ps_dn:
  s_waitcnt vmcnt(0)                      ; ensure Phase 0 count zeroing is complete

  ; Pass 2 (256 threads in parallel): scatter pairs via ds_add_rtn_u32 on sh_pos!
  v_mov_b32_e32 v5, v0                    ; tok = tid
.Lm32_p2_tlp:
  v_cmp_gt_u32_e32 vcc_lo, s13, v5        ; tok < n_tok
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm32_exit
  v_mul_lo_u32  v7, v5, s17               ; tok * ids_nb1
  s_mov_b32     s20, 0                    ; slot = 0
.Lm32_p2_slp:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lm32_p2_tnx
  s_mul_i32         s21, s20, s16         ; slot * ids_nb0
  v_add_nc_u32_e32  v8,  s21, v7
  global_load_b32   v9,  v8,  s[8:9]
  s_waitcnt vmcnt(0)
  s_mov_b32         s22, exec_lo          ; save current exec
  s_cmp_eq_u32      s35, 0
  s_cbranch_scc0    .Lm32_p2_skipinv
  v_cmp_le_u32_e32  vcc_lo, s14, v9       ; v9 >= n_expert
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo   ; invalid -> n_expert
  s_branch .Lm32_p2_do
.Lm32_p2_skipinv:
  v_cmp_gt_u32_e32  vcc_lo, s14, v9       ; v9 < n_expert
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz   .Lm32_p2_snx
.Lm32_p2_do:
  v_lshlrev_b32_e32 v10, 2, v9            ; e * 4
  ds_add_rtn_u32    v11, v10, v6 offset:8208 ; pos = atomicAdd(&sh_pos[e], 1)
  ds_load_b32       v12, v10 offset:4104  ; task_base = sh_base[e]
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v13, 5, v11           ; pos >> 5
  v_add_nc_u32_e32  v13, v12, v13         ; task_id = task_base + (pos >> 5)
  v_cmp_gt_u32_e32  vcc_lo, s15, v13      ; task_id < max_tasks
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz   .Lm32_p2_ov
  v_mul_lo_u32      v14, v13, 136         ; task_byte_off
  v_and_b32_e32     v15, 31,  v11         ; sub = pos & 31
  v_lshlrev_b32_e32 v16, 2,   v15
  v_add_nc_u32_e32  v16, 8,   v16
  v_add_nc_u32_e32  v16, v14, v16         ; pair byte off
  v_lshlrev_b32_e32 v21, 8,   v5          ; tok << 8
  v_or_b32_e32      v21, s20, v21         ; (tok << 8) | slot
  global_store_b32  v16, v21, s[10:11]
  v_cmp_eq_u32_e32  vcc_lo, 0, v15        ; sub == 0?
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz   .Lm32_p2_nh
  ds_load_b32       v23, v10 offset:0     ; cnt = sh_cnt[e]
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e32  vcc_lo, s14, v9       ; e < n_expert
  v_cndmask_b32_e32 v22, v18, v9, vcc_lo  ; out_e = (e < n_expert) ? e : -1
  v_sub_nc_u32_e32  v23, v23, v11         ; rem = cnt - pos
  v_min_u32_e32     v23, 32,  v23         ; out_cnt = min(32, rem)
  global_store_b64  v14, v[22:23], s[10:11]
.Lm32_p2_nh:
  s_mov_b32 exec_lo, s24
.Lm32_p2_ov:
  s_mov_b32 exec_lo, s23
.Lm32_p2_snx:
  s_mov_b32 exec_lo, s22
  s_add_u32 s20, s20, 1
  s_branch .Lm32_p2_slp
.Lm32_p2_tnx:
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32 v5, 256, v5
  s_branch .Lm32_p2_tlp
.Lm32_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 10b. moe_plan_t64: 256-thread hardware-LDS-atomic GPU MoE planner grouping
;      (slot, tok) pairs by expert into 64-pair tasks (264 B/task:
;      { expert, count, pair[64] }, pair=(tok<<8)|slot).
;      Supports ANY n_expert <= 1024, n_used <= 256, contiguous or strided ids.
;      grid = {1,1,1}, wg = {256,1,1}, lds = 12352.
; =========================================================================
.kernel moe_plan_t64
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

  s_lshr_b32    s35, s14, 31              ; skip_invalid flag (0 or 1)
  s_and_b32     s14, s14, 0x7fffffff      ; real n_expert
  s_sub_u32     s19, 1, s35               ; 1 if !skip_invalid else 0
  s_add_u32     s19, s14, s19             ; n_buckets (<= 1025)

  ; Phase 0a (256 threads): zero tasks[0..max_tasks-1].count
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Lm64_zlp:
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm64_zdn
  v_mul_lo_u32      v3, v1, 264
  v_add_nc_u32_e32  v3, 4,  v3
  global_store_b32  v3, v2, s[10:11]
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Lm64_zlp
.Lm64_zdn:
  s_mov_b32 exec_lo, s18

  ; Phase 0b (256 threads): zero sh_cnt[0..n_buckets-1] (@0) and sh_pos[0..n_buckets-1] (@8208)
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Lm64_zlds:
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm64_zlds_dn
  v_lshlrev_b32_e32 v3, 2, v1
  ds_store_b32      v3, v2 offset:0
  ds_store_b32      v3, v2 offset:8208
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 256, v1
  s_branch .Lm64_zlds
.Lm64_zlds_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier

  ; Pass 1 (256 threads in parallel): histogram sh_cnt[e] via ds_add_u32!
  v_mov_b32_e32 v6,  1                    ; const 1
  v_mov_b32_e32 v17, s14                  ; n_expert (VGPR for v_cndmask)
  v_mov_b32_e32 v18, -1                   ; 0xffffffff
  v_mov_b32_e32 v5,  v0                   ; tok = tid
.Lm64_p1_tlp:
  v_cmp_gt_u32_e32 vcc_lo, s13, v5        ; tok < n_tok
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm64_p1_dn
  v_mul_lo_u32  v7, v5, s17               ; tok * ids_nb1
  s_mov_b32     s20, 0                    ; slot = 0
.Lm64_p1_slp:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lm64_p1_tnx
  s_mul_i32         s21, s20, s16         ; slot * ids_nb0
  v_add_nc_u32_e32  v8,  s21, v7
  global_load_b32   v9,  v8,  s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32  s35, 0
  s_cbranch_scc0 .Lm64_p1_skipinv
  v_cmp_le_u32_e32  vcc_lo, s14, v9       ; v9 >= n_expert
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo   ; invalid -> n_expert
  v_lshlrev_b32_e32 v10, 2, v9
  ds_add_u32        v10, v6 offset:0
  s_branch .Lm64_p1_snx
.Lm64_p1_skipinv:
  v_cmp_gt_u32_e32  vcc_lo, s14, v9       ; v9 < n_expert
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lm64_p1_skdn
  v_lshlrev_b32_e32 v10, 2, v9
  ds_add_u32        v10, v6 offset:0
.Lm64_p1_skdn:
  s_mov_b32 exec_lo, s22
.Lm64_p1_snx:
  s_add_u32 s20, s20, 1
  s_branch .Lm64_p1_slp
.Lm64_p1_tnx:
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32 v5, 256, v5
  s_branch .Lm64_p1_tlp
.Lm64_p1_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Step 2: 256-thread chunked exclusive prefix sum of ceil(sh_cnt[e]/64) -> sh_base[e] (@4104)
  v_and_b32_e32     v19, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v20, 5,  v0           ; wave_id (0..7)
  v_readfirstlane_b32 s26, v20            ; scalar wave_id (0..7)
  s_mov_b32 s20, 0                        ; eb = 0
  s_mov_b32 s21, 0                        ; carry = 0
.Lm64_ps_lp:
  s_cmp_lt_u32 s20, s19
  s_cbranch_scc0 .Lm64_ps_dn
  v_add_nc_u32_e32  v1, s20, v0           ; e = eb + tid
  v_mov_b32_e32     v7, 0                 ; n_tasks_e = 0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm64_ps_lddn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2 offset:0
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v7, 63, v3
  v_lshrrev_b32_e32 v7, 6,  v7
.Lm64_ps_lddn:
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
    s += R"ASM(  v_sub_nc_u32_e32  v9, v8, v7            ; excl_in_wave
  v_cmp_eq_u32_e32  vcc_lo, 31, v19
  s_and_saveexec_b32 s18, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v20
  ds_store_b32      v2, v8 offset:12320
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mov_b32 s22, 0                        ; chunk_total = 0
  s_mov_b32 s27, 0                        ; w = 0..7
.Lm64_ws_lp:
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc0 .Lm64_ws_dn
  s_lshl_b32    s28, s27, 2
  v_mov_b32_e32 v2,  s28
  ds_load_b32   v3,  v2 offset:12320
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s29, v3
  s_add_u32 s22, s22, s29
  s_cmp_lt_u32 s27, s26                   ; w < wave_id
  s_cbranch_scc0 .Lm64_ws_nx
  v_add_nc_u32_e32 v9, v9, v3
.Lm64_ws_nx:
  s_add_u32 s27, s27, 1
  s_branch .Lm64_ws_lp
.Lm64_ws_dn:
  v_add_nc_u32_e32 v9, s21, v9            ; task_base = carry + excl
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm64_ps_stdn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_store_b32      v2, v9 offset:4104
.Lm64_ps_stdn:
  s_mov_b32 exec_lo, s18
  s_add_u32 s21, s21, s22                 ; carry += chunk_total
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_add_u32 s20, s20, 256
  s_branch .Lm64_ps_lp
.Lm64_ps_dn:
  s_waitcnt vmcnt(0)                      ; ensure Phase 0 count zeroing is complete

  ; Pass 2 (256 threads in parallel): scatter pairs via ds_add_rtn_u32 on sh_pos!
  v_mov_b32_e32 v5, v0                    ; tok = tid
.Lm64_p2_tlp:
  v_cmp_gt_u32_e32 vcc_lo, s13, v5        ; tok < n_tok
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lm64_exit
  v_mul_lo_u32  v7, v5, s17               ; tok * ids_nb1
  s_mov_b32     s20, 0                    ; slot = 0
.Lm64_p2_slp:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lm64_p2_tnx
  s_mul_i32         s21, s20, s16         ; slot * ids_nb0
  v_add_nc_u32_e32  v8,  s21, v7
  global_load_b32   v9,  v8,  s[8:9]
  s_waitcnt vmcnt(0)
  s_mov_b32         s22, exec_lo          ; save current exec
  s_cmp_eq_u32      s35, 0
  s_cbranch_scc0    .Lm64_p2_skipinv
  v_cmp_le_u32_e32  vcc_lo, s14, v9       ; v9 >= n_expert
  v_cndmask_b32_e32 v9, v9, v17, vcc_lo   ; invalid -> n_expert
  s_branch .Lm64_p2_do
.Lm64_p2_skipinv:
  v_cmp_gt_u32_e32  vcc_lo, s14, v9       ; v9 < n_expert
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz   .Lm64_p2_snx
.Lm64_p2_do:
  v_lshlrev_b32_e32 v10, 2, v9            ; e * 4
  ds_add_rtn_u32    v11, v10, v6 offset:8208 ; pos = atomicAdd(&sh_pos[e], 1)
  ds_load_b32       v12, v10 offset:4104  ; task_base = sh_base[e]
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v13, 6, v11           ; pos >> 6
  v_add_nc_u32_e32  v13, v12, v13         ; task_id = task_base + (pos >> 6)
  v_cmp_gt_u32_e32  vcc_lo, s15, v13      ; task_id < max_tasks
  s_and_saveexec_b32 s23, vcc_lo
  s_cbranch_execz   .Lm64_p2_ov
  v_mul_lo_u32      v14, v13, 264         ; task_byte_off
  v_and_b32_e32     v15, 63,  v11         ; sub = pos & 63
  v_lshlrev_b32_e32 v16, 2,   v15
  v_add_nc_u32_e32  v16, 8,   v16
  v_add_nc_u32_e32  v16, v14, v16         ; pair byte off
  v_lshlrev_b32_e32 v21, 8,   v5          ; tok << 8
  v_or_b32_e32      v21, s20, v21         ; (tok << 8) | slot
  global_store_b32  v16, v21, s[10:11]
  v_cmp_eq_u32_e32  vcc_lo, 0, v15        ; sub == 0?
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz   .Lm64_p2_nh
  ds_load_b32       v23, v10 offset:0     ; cnt = sh_cnt[e]
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e32  vcc_lo, s14, v9       ; e < n_expert
  v_cndmask_b32_e32 v22, v18, v9, vcc_lo  ; out_e = (e < n_expert) ? e : -1
  v_sub_nc_u32_e32  v23, v23, v11         ; rem = cnt - pos
  v_min_u32_e32     v23, 64,  v23         ; out_cnt = min(64, rem)
  global_store_b64  v14, v[22:23], s[10:11]
.Lm64_p2_nh:
  s_mov_b32 exec_lo, s24
.Lm64_p2_ov:
  s_mov_b32 exec_lo, s23
.Lm64_p2_snx:
  s_mov_b32 exec_lo, s22
  s_add_u32 s20, s20, 1
  s_branch .Lm64_p2_slp
.Lm64_p2_tnx:
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32 v5, 256, v5
  s_branch .Lm64_p2_tlp
.Lm64_exit:
  s_endpgm
.end_kernel

.kernel inkling_sconv_bs1_f32
  .workgroup_id x
  .vgprs 16
  .sgprs 28
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va, prev_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va, dst_state_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_out_va, C, d_conv
  s_load_b64  s[16:17], s[0:1], 0x30      ; w_nb1, scale
  s_waitcnt lgkmcnt(0)

  s_lshl_b32        s18, s2, 6            ; wg_x * 64
  v_add_nc_u32_e32  v1,  s18, v0          ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32  vcc_lo, s14, v1       ; c < C
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz   .Linksc_exit

  ; prev_off = c * d_conv * 4 -> v2; w_off = c * w_nb1 -> v3; x_off = c * 4 -> v4
  v_mul_lo_u32      v2, v1, s15
  v_lshlrev_b32_e32 v2, 2,  v2
  v_mul_lo_u32      v3, v1, s16
  v_lshlrev_b32_e32 v4, 2,  v1
  v_mov_b32_e32     v5, 0                 ; acc = 0

  ; Loop j = 0 .. d_conv - 1: accumulate prev[j]*w[j] and shift state j>0 -> dst_state[j-1]
  s_mov_b32 s20, 0
.Linksc_lp:
  s_cmp_lt_u32 s20, s15
  s_cbranch_scc0 .Linksc_last
  s_lshl_b32        s21, s20, 2           ; j * 4
  v_add_nc_u32_e32  v6,  s21, v2
  v_add_nc_u32_e32  v7,  s21, v3
  global_load_b32   v8,  v6, s[6:7]       ; prev[j]
  global_load_b32   v9,  v7, s[8:9]       ; w[j]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32    v5, v8, v9
  s_cmp_gt_u32      s20, 0
  s_cbranch_scc0    .Linksc_nx
  s_sub_u32         s22, s21, 4           ; (j - 1) * 4
  v_add_nc_u32_e32  v10, s22, v2
  global_store_b32  v10, v8, s[10:11]     ; dst_state[j - 1] = prev[j]
.Linksc_nx:
  s_add_u32 s20, s20, 1
  s_branch .Linksc_lp

.Linksc_last:
  s_lshl_b32        s21, s15, 2           ; d_conv * 4
  v_add_nc_u32_e32  v7,  s21, v3
  global_load_b32   v8,  v4, s[4:5]       ; x[c]
  global_load_b32   v9,  v7, s[8:9]       ; w[d_conv]
  s_waitcnt vmcnt(0)
  s_sub_u32         s22, s21, 4           ; (d_conv - 1) * 4
  v_add_nc_u32_e32  v10, s22, v2
  global_store_b32  v10, v8, s[10:11]     ; dst_state[d_conv - 1] = x[c]
  v_fmac_f32_e32    v5, v8, v9            ; conv_out
  s_cmp_eq_u32      s17, 0                ; scale == 0.0f -> GDN silu(conv_out) mode
  s_cbranch_scc1    .Linksc_silu
  v_add_f32_e32     v5, v5, v8            ; + x[c]
  v_mul_f32_e32     v5, s17, v5           ; * scale
  s_branch          .Linksc_st
.Linksc_silu:
  v_mul_f32_e32     v6, 0xbfb8aa3b, v5    ; -y * log2(e)
  v_exp_f32_e32     v6, v6
  v_add_f32_e32     v6, 0x3f800000, v6
  v_rcp_f32_e32     v6, v6
  v_mul_f32_e32     v5, v5, v6            ; silu(conv_out)
.Linksc_st:
  global_store_b32  v4, v5, s[12:13]      ; dst_out[c]
.Linksc_exit:
  s_endpgm
.end_kernel
)ASM";
    s += R"ASM(
.kernel concat_2d_vec4_b32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 40
  .kernarg_size 88
  .max_workgroup_size 256
  .arg by_value 0 88

  s_mov_b32   s24, s4
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0_va, src1_va
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst_va
  s_load_b64  s[10:11], s[0:1], 0x18      ; ne0_d, split_n
  s_load_b128 s[12:15], s[0:1], 0x20      ; dim, nb00, nb01, nb02
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb10, nb11, nb12, nb0
  s_load_b64  s[20:21], s[0:1], 0x40      ; nb1, nb2
  s_load_b128 s[32:35], s[0:1], 0x48      ; ne2_d, nb03, nb13, nb3
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s36, 0
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Lcat4_z4d_done
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lcat4_z4d_done
  v_cvt_f32_u32_e32 v1, s24
  v_cvt_f32_u32_e32 v2, s32
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s36, v1
  s_mul_i32         s26, s36, s32
  s_cmp_gt_u32      s26, s24
  s_cbranch_scc0    .Lcat4_z4d_lo
  s_sub_u32         s36, s36, 1
  s_sub_u32         s26, s26, s32
.Lcat4_z4d_lo:
  s_sub_u32         s24, s24, s26
  s_cmp_ge_u32      s24, s32
  s_cbranch_scc0    .Lcat4_z4d_done
  s_add_u32         s36, s36, 1
  s_sub_u32         s24, s24, s32
.Lcat4_z4d_done:
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .Lcat4_i3_done
  s_mul_i32    s26, s36, s33
  s_mul_hi_u32 s27, s36, s33
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s36, s34
  s_mul_hi_u32 s27, s36, s34
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s36, s35
  s_mul_hi_u32 s27, s36, s35
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
.Lcat4_i3_done:

  v_lshl_add_u32    v1, s2, 8, v0         ; tid_g = wg_x*256 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; i0 = tid_g * 4
  v_cmp_gt_u32_e32  vcc_lo, s10, v1       ; i0 < ne0_d
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lcat4_done

  s_mul_i32    s26, s24, s21
  s_mul_hi_u32 s27, s24, s21
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
  s_mul_i32    s26, s3,  s20
  s_mul_hi_u32 s27, s3,  s20
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
  ; Dispatch requires contiguous 4-byte element stride (nb00 == nb10 == nb0 == 4).
  v_lshlrev_b32_e32 v2, 2, v1             ; dst_off = i0 * 4

  s_cmp_eq_u32 s12, 0
  s_cbranch_scc1 .Lcat4_dim0
  s_cmp_eq_u32 s12, 1
  s_cbranch_scc1 .Lcat4_dim1

  ; dim == 2
  s_cmp_lt_u32 s24, s11
  s_cbranch_scc0 .Lcat4_d2_s1
  s_mul_i32    s26, s24, s15
  s_mul_hi_u32 s27, s24, s15
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s3,  s14
  s_mul_hi_u32 s27, s3,  s14
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_branch .Lcat4_copy_s4
.Lcat4_d2_s1:
  s_sub_u32    s28, s24, s11
  s_mul_i32    s26, s28, s18
  s_mul_hi_u32 s27, s28, s18
  s_add_u32    s4,  s6,  s26
  s_addc_u32   s5,  s7,  s27
  s_mul_i32    s26, s3,  s17
  s_mul_hi_u32 s27, s3,  s17
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_branch .Lcat4_copy_s4

.Lcat4_dim1:
  s_cmp_lt_u32 s3, s11
  s_cbranch_scc0 .Lcat4_d1_s1
  s_mul_i32    s26, s24, s15
  s_mul_hi_u32 s27, s24, s15
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s3,  s14
  s_mul_hi_u32 s27, s3,  s14
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_branch .Lcat4_copy_s4
.Lcat4_d1_s1:
  s_sub_u32    s28, s3,  s11
  s_mul_i32    s26, s24, s18
  s_mul_hi_u32 s27, s24, s18
  s_add_u32    s4,  s6,  s26
  s_addc_u32   s5,  s7,  s27
  s_mul_i32    s26, s28, s17
  s_mul_hi_u32 s27, s28, s17
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27

.Lcat4_copy_s4:
  v_add_nc_u32_e32 v3, 4, v1
  v_cmp_ge_u32_e32 vcc_lo, s10, v3        ; i0 + 4 <= ne0_d
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lcat4_s4_tail
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[8:9]
.Lcat4_s4_tail:
  s_andn2_b32 exec_lo, s28, exec_lo
  s_cbranch_execz .Lcat4_done
  global_load_b32  v4, v2, s[4:5] offset:0
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9] offset:0
  v_add_nc_u32_e32 v3, 1, v1
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .Lcat4_done
  global_load_b32  v4, v2, s[4:5] offset:4
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9] offset:4
  v_add_nc_u32_e32 v3, 2, v1
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .Lcat4_done
  global_load_b32  v4, v2, s[4:5] offset:8
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v4, s[8:9] offset:8
  s_endpgm

.Lcat4_dim0:
  s_mul_i32    s26, s24, s15
  s_mul_hi_u32 s27, s24, s15
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s3,  s14
  s_mul_hi_u32 s27, s3,  s14
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s24, s18
  s_mul_hi_u32 s27, s24, s18
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s3,  s17
  s_mul_hi_u32 s27, s3,  s17
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27

  ; Fast b128 case A: i0 + 4 <= split_n -> all 4 from src0
  v_add_nc_u32_e32 v3, 4, v1
  v_cmp_ge_u32_e32 vcc_lo, s11, v3        ; split_n >= i0 + 4
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lcat4_d0_try1
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[8:9]
.Lcat4_d0_try1:
  s_andn2_b32 exec_lo, s28, exec_lo
  s_cbranch_execz .Lcat4_done
  ; Fast b128 case B: i0 >= split_n && i0 + 4 <= ne0_d -> all 4 from src1
  v_cmp_le_u32_e32 vcc_lo, s11, v1        ; split_n <= i0
  s_mov_b32 s29, vcc_lo
  v_cmp_ge_u32_e32 vcc_lo, s10, v3        ; ne0_d >= i0 + 4
  s_and_b32 s29, s29, vcc_lo
  s_and_saveexec_b32 s28, s29
  s_cbranch_execz .Lcat4_d0_slow
  v_subrev_nc_u32_e32 v8, s11, v1
  v_lshlrev_b32_e32   v8, 2, v8
  global_load_b128  v[4:7], v8, s[6:7]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[8:9]
.Lcat4_d0_slow:
  s_andn2_b32 exec_lo, s28, exec_lo
  s_cbranch_execz .Lcat4_done
  ; Slow path: only the single boundary/tail thread (<= 4 scalar elements)
  s_mov_b32 s30, 0
.Lcat4_d0_sloop:
  s_cmp_lt_u32 s30, 4
  s_cbranch_scc0 .Lcat4_done
  v_add_nc_u32_e32 v9, s30, v1            ; idx = i0 + k
  v_cmp_gt_u32_e32 vcc_lo, s10, v9        ; idx < ne0_d
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lcat4_d0_snext
  v_lshlrev_b32_e32 v10, 2, v9            ; idx * 4
  v_cmp_gt_u32_e32 vcc_lo, s11, v9        ; idx < split_n
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz .Lcat4_d0_s1
  global_load_b32  v4, v10, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v10, v4, s[8:9]
.Lcat4_d0_s1:
  s_andn2_b32 exec_lo, s29, exec_lo
  s_cbranch_execz .Lcat4_d0_snext
  v_subrev_nc_u32_e32 v11, s11, v9
  v_lshlrev_b32_e32   v11, 2, v11
  global_load_b32  v4, v11, s[6:7]
  s_waitcnt vmcnt(0)
  global_store_b32 v10, v4, s[8:9]
.Lcat4_d0_snext:
  s_mov_b32 exec_lo, s31
  s_add_u32 s30, s30, 1
  s_branch .Lcat4_d0_sloop

.Lcat4_done:
  s_endpgm
.end_kernel

.kernel concat_2d_t_src1_b32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 44
  .lds 4224
  .kernarg_size 88
  .max_workgroup_size 256
  .arg by_value 0 88

  s_mov_b32   s24, s4
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0_va, src1_va
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst_va
  s_load_b64  s[10:11], s[0:1], 0x18      ; ne0_d, split_n
  s_load_b128 s[12:15], s[0:1], 0x20      ; ne1_d (in dim), nb00, nb01, nb02
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb10, nb11, nb12, nb0
  s_load_b64  s[20:21], s[0:1], 0x40      ; nb1, nb2
  s_load_b128 s[32:35], s[0:1], 0x48      ; ne2_d, nb03, nb13, nb3
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s36, 0
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Lcatt_z4d_done
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lcatt_z4d_done
  v_cvt_f32_u32_e32 v1, s24
  v_cvt_f32_u32_e32 v2, s32
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s36, v1
  s_mul_i32         s26, s36, s32
  s_cmp_gt_u32      s26, s24
  s_cbranch_scc0    .Lcatt_z4d_lo
  s_sub_u32         s36, s36, 1
  s_sub_u32         s26, s26, s32
.Lcatt_z4d_lo:
  s_sub_u32         s24, s24, s26
  s_cmp_ge_u32      s24, s32
  s_cbranch_scc0    .Lcatt_z4d_done
  s_add_u32         s36, s36, 1
  s_sub_u32         s24, s24, s32
.Lcatt_z4d_done:
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .Lcatt_i3_done
  s_mul_i32    s26, s36, s33
  s_mul_hi_u32 s27, s36, s33
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s36, s34
  s_mul_hi_u32 s27, s36, s34
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s36, s35
  s_mul_hi_u32 s27, s36, s35
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
.Lcatt_i3_done:
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lcatt_i2_done
  s_mul_i32    s26, s24, s15
  s_mul_hi_u32 s27, s24, s15
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_mul_i32    s26, s24, s18
  s_mul_hi_u32 s27, s24, s18
  s_add_u32    s6,  s6,  s26
  s_addc_u32   s7,  s7,  s27
  s_mul_i32    s26, s24, s21
  s_mul_hi_u32 s27, s24, s21
  s_add_u32    s8,  s8,  s26
  s_addc_u32   s9,  s9,  s27
.Lcatt_i2_done:

  s_lshl_b32 s26, s3, 5                   ; base0 = wg_y * 32
  s_lshl_b32 s27, s2, 5                   ; base1 = wg_x * 32
  v_and_b32_e32     v1, 31, v0            ; lx (0..31)
  v_lshrrev_b32_e32 v2, 5,  v0            ; wave (0..7)
  v_readfirstlane_b32 s30, v2             ; s_wave (0..7)

  ; Phase 1: Load 32x32 tile coalesced along i1 (lx) into LDS[i1_local * 33 + i0_local].
  ; Dispatch requires dim == 0 with nb00 == 4, src1->nb[1] == 4, and op->nb[0] == 4.
  v_add_nc_u32_e32  v3, s27, v1           ; i1 = base1 + lx
  v_cmp_gt_u32_e32  vcc_lo, s12, v3       ; i1 < ne1_d
  s_mov_b32         s28, vcc_lo           ; i1_valid mask
  v_mul_lo_u32      v4, v1, 132           ; lds_w_base = lx * 33 * 4
  v_lshlrev_b32_e32 v5, 2,  v3            ; src1_off = i1 * 4
  v_mul_lo_u32      v6, v3, s14           ; src0_row_off = i1 * nb01

  s_and_saveexec_b32 s40, s28
  s_cbranch_execz .Lcatt_ld_done
  ; Fast path when entire 32-col tile is in src1 & in-bounds (98% of tiles!)
  s_add_u32    s37, s26, 32
  s_cmp_gt_u32 s37, s10
  s_cbranch_scc1 .Lcatt_ld_slow
  s_cmp_lt_u32 s26, s11
  s_cbranch_scc1 .Lcatt_ld_slow
  s_add_u32    s41, s26, s30
  s_sub_u32    s41, s41, s11              ; c0 = base0 + s_wave - split_n
  s_mul_i32    s38, s41, s16
  s_mul_hi_u32 s39, s41, s16
  s_add_u32    s38, s6,  s38
  s_addc_u32   s39, s7,  s39
  s_mul_i32    s29, s16, 8                ; step8_lo = 8 * nb10
  s_mul_hi_u32 s31, s16, 8                ; step8_hi
  global_load_b32 v8,  v5, s[38:39]
  s_add_u32    s38, s38, s29
  s_addc_u32   s39, s39, s31
  global_load_b32 v9,  v5, s[38:39]
  s_add_u32    s38, s38, s29
  s_addc_u32   s39, s39, s31
  global_load_b32 v10, v5, s[38:39]
  s_add_u32    s38, s38, s29
  s_addc_u32   s39, s39, s31
  global_load_b32 v11, v5, s[38:39]
  s_lshl_b32       s41, s30, 2            ; s_wave * 4
  v_add_nc_u32_e32 v7,  s41, v4           ; lds_w_off0
  s_waitcnt vmcnt(0)
  ds_store_b32 v7, v8  offset:0
  ds_store_b32 v7, v9  offset:32
  ds_store_b32 v7, v10 offset:64
  ds_store_b32 v7, v11 offset:96
  s_branch .Lcatt_ld_done

.Lcatt_ld_slow:
  s_mov_b32 s29, 0                        ; r_off = 0, 8, 16, 24
.Lcatt_ld_loop:
  s_add_u32    s31, s30, s29              ; c_idx = s_wave + r_off (0..31)
  s_add_u32    s37, s26, s31              ; i0 = base0 + c_idx
  s_cmp_ge_u32 s37, s10                   ; i0 >= ne0_d?
  s_cbranch_scc1 .Lcatt_ld_next
  s_cmp_lt_u32 s37, s11                   ; i0 < split_n?
  s_cbranch_scc1 .Lcatt_ld_src0
  s_sub_u32    s41, s37, s11
  s_mul_i32    s38, s41, s16
  s_mul_hi_u32 s39, s41, s16
  s_add_u32    s38, s6,  s38
  s_addc_u32   s39, s7,  s39
  global_load_b32 v8, v5, s[38:39]
  s_branch .Lcatt_ld_wait
.Lcatt_ld_src0:
  s_lshl_b32   s38, s37, 2
  s_add_u32    s38, s4,  s38
  s_addc_u32   s39, s5,  0
  global_load_b32 v8, v6, s[38:39]
.Lcatt_ld_wait:
  s_lshl_b32       s41, s31, 2
  v_add_nc_u32_e32 v7,  s41, v4
  s_waitcnt vmcnt(0)
  ds_store_b32     v7,  v8
.Lcatt_ld_next:
  s_add_u32    s29, s29, 8
  s_cmp_lt_u32 s29, 32
  s_cbranch_scc1 .Lcatt_ld_loop
.Lcatt_ld_done:
  s_mov_b32 exec_lo, s40

  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Phase 2: Store 32x32 tile coalesced along i0 (lx, guarded < ne0_d) from LDS[r_idx * 33 + lx] (r_idx = i1_local, guarded < ne1_d)
  v_add_nc_u32_e32  v3, s26, v1           ; i0 = base0 + lx
  v_cmp_gt_u32_e32  vcc_lo, s10, v3       ; i0 < ne0_d
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lcatt_done
  v_lshlrev_b32_e32 v5, 2, v3             ; dst_col_off = i0 * 4
  v_lshlrev_b32_e32 v4, 2, v1             ; lx * 4

  s_add_u32    s37, s27, 32
  s_cmp_gt_u32 s37, s12
  s_cbranch_scc1 .Lcatt_st_slow
  s_mul_i32        s41, s30, 132
  v_add_nc_u32_e32 v7,  s41, v4
  ds_load_b32 v8,  v7 offset:0
  ds_load_b32 v9,  v7 offset:1056
  ds_load_b32 v10, v7 offset:2112
  ds_load_b32 v11, v7 offset:3168
  s_add_u32    s37, s27, s30
  s_mul_i32    s38, s37, s20
  s_mul_hi_u32 s39, s37, s20
  s_add_u32    s38, s8,  s38
  s_addc_u32   s39, s9,  s39
  s_mul_i32    s29, s20, 8
  s_mul_hi_u32 s31, s20, 8
  s_waitcnt lgkmcnt(0)
  global_store_b32 v5, v8,  s[38:39]
  s_add_u32    s38, s38, s29
  s_addc_u32   s39, s39, s31
  global_store_b32 v5, v9,  s[38:39]
  s_add_u32    s38, s38, s29
  s_addc_u32   s39, s39, s31
  global_store_b32 v5, v10, s[38:39]
  s_add_u32    s38, s38, s29
  s_addc_u32   s39, s39, s31
  global_store_b32 v5, v11, s[38:39]
  s_endpgm

.Lcatt_st_slow:
  s_mov_b32 s29, 0
.Lcatt_st_loop:
  s_add_u32    s31, s30, s29              ; r_idx = s_wave + r_off (0..31)
  s_add_u32    s37, s27, s31              ; i1 = base1 + r_idx
  s_cmp_ge_u32 s37, s12                   ; i1 >= ne1_d?
  s_cbranch_scc1 .Lcatt_st_next
  s_mul_i32        s41, s31, 132          ; r_idx * 132
  v_add_nc_u32_e32 v7,  s41, v4           ; lds_r_off = r_idx * 132 + lx * 4
  ds_load_b32      v8,  v7
  s_mul_i32        s38, s37, s20          ; i1 * nb1
  s_mul_hi_u32     s39, s37, s20
  s_add_u32        s38, s8,  s38
  s_addc_u32       s39, s9,  s39
  s_waitcnt lgkmcnt(0)
  global_store_b32 v5,  v8,  s[38:39]
.Lcatt_st_next:
  s_add_u32    s29, s29, 8
  s_cmp_lt_u32 s29, 32
  s_cbranch_scc1 .Lcatt_st_loop

.Lcatt_done:
  s_endpgm
.end_kernel

.kernel situ_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 36
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va, up_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va, ne0, nb_g1
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb_g2, nb_u1, nb_u2, nb_d1
  s_load_b64  s[20:21], s[0:1], 0x30      ; nb_d2, pad0
  s_load_b128 s[24:27], s[0:1], 0x38      ; s0, b0, s1, b1
  s_load_b128 s[28:31], s[0:1], 0x48      ; s2, b2, s3, b3
  s_waitcnt lgkmcnt(0)

  s_lshl_b32         s32, s2, 6
  v_add_nc_u32_e32   v1,  s32, v0         ; col = wg_x * 64 + tid
  v_cmp_gt_u32_e32   vcc_lo, s14, v1      ; col < ne0
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz    .Lsitu_exit

  ; Advance gate_va += wg_y*nb_g1 + wg_z*nb_g2
  s_mul_i32    s32, s3, s15
  s_mul_hi_u32 s33, s3, s15
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s4, s16
  s_mul_hi_u32 s33, s4, s16
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; Advance up_va += wg_y*nb_u1 + wg_z*nb_u2
  s_mul_i32    s32, s3, s17
  s_mul_hi_u32 s33, s3, s17
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s18
  s_mul_hi_u32 s33, s4, s18
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33

  ; Advance dst_va += wg_y*nb_d1 + wg_z*nb_d2
  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
  s_mul_i32    s32, s4, s20
  s_mul_hi_u32 s33, s4, s20
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33

  v_lshlrev_b32_e32 v2, 2, v1             ; col * 4
  global_load_b32   v3, v2, s[8:9]        ; g
  global_load_b32   v4, v2, s[10:11]      ; u
  s_waitcnt vmcnt(0)

  ; gt = s1 * tanh(s0 * g + b0) + b1
  v_mov_b32_e32  v5, s25                  ; b0
  v_fmac_f32_e32 v5, s24, v3              ; s0*g + b0
  v_max_f32_e32  v5, 0xc1200000, v5       ; clamp [-10, 10]
  v_min_f32_e32  v5, 0x41200000, v5
  v_mul_f32_e32  v5, 0x4038aa3b, v5       ; 2*log2(e) * z
  v_exp_f32_e32  v5, v5                   ; e = exp(2*z)
  v_add_f32_e32  v6, 0x3f800000, v5       ; e + 1
  v_add_f32_e32  v5, 0xbf800000, v5       ; e - 1
  v_rcp_f32_e32  v6, v6
  v_mul_f32_e32  v5, v5, v6               ; tanh(s0*g + b0)
  v_mov_b32_e32  v6, s27                  ; b1
  v_fmac_f32_e32 v6, s26, v5              ; gt

  ; sig = 1 / (1 + exp(-g))
  v_mul_f32_e32  v7, 0xbfb8aa3b, v3       ; -g * log2(e)
  v_exp_f32_e32  v7, v7
  v_add_f32_e32  v7, 0x3f800000, v7
  v_rcp_f32_e32  v7, v7                   ; sig
  v_mul_f32_e32  v6, v6, v7               ; gt * sig

  ; ut = s3 * tanh(s2 * u + b2) + b3
  v_mov_b32_e32  v8, s29                  ; b2
  v_fmac_f32_e32 v8, s28, v4              ; s2*u + b2
  v_max_f32_e32  v8, 0xc1200000, v8
  v_min_f32_e32  v8, 0x41200000, v8
  v_mul_f32_e32  v8, 0x4038aa3b, v8
  v_exp_f32_e32  v8, v8
  v_add_f32_e32  v9, 0x3f800000, v8
  v_add_f32_e32  v8, 0xbf800000, v8
  v_rcp_f32_e32  v9, v9
  v_mul_f32_e32  v8, v8, v9               ; tanh(s2*u + b2)
  v_mov_b32_e32  v9, s31                  ; b3
  v_fmac_f32_e32 v9, s30, v8              ; ut

  v_mul_f32_e32  v6, v6, v9               ; gt * sig * ut
  global_store_b32 v2, v6, s[12:13]
.Lsitu_exit:
  s_endpgm
.end_kernel
)ASM";
    s += R"ASM(

; =========================================================================
; 10. inkling_l2_clip_scale_f32: 1-pass [MUL(scale)] + L2_NORM(eps) + SCALE(out_scale)
;     Handles ne0 <= 128 (Inkling2 Q=128, K=128, R=64) in 1 WG of 64 threads per row!
;     grid = { ne1, ne2, 1 }, wg = { 64, 1, 1 }, lds = 8
; =========================================================================
.kernel inkling_l2_clip_scale_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 28
  .lds 8
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va(4:5), scale_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), ne0(10), nb01(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb02(12), nbd1(13), nbd2(14), nbs1(15)
  s_load_b64  s[16:17], s[0:1], 0x30      ; eps(16), out_scale(17)
  s_waitcnt lgkmcnt(0)

  ; src_va += wg_y * nb02 + wg_x * nb01
  s_mul_i32    s18, s3, s12
  s_mul_hi_u32 s19, s3, s12
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19
  s_mul_i32    s18, s2, s11
  s_mul_hi_u32 s19, s2, s11
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19

  ; dst_va += wg_y * nbd2 + wg_x * nbd1
  s_mul_i32    s18, s3, s14
  s_mul_hi_u32 s19, s3, s14
  s_add_u32    s8,  s8, s18
  s_addc_u32   s9,  s9, s19
  s_mul_i32    s18, s2, s13
  s_mul_hi_u32 s19, s2, s13
  s_add_u32    s8,  s8, s18
  s_addc_u32   s9,  s9, s19

  ; scale_va (if != 0) += wg_x * nbs1
  s_or_b32     s20, s6, s7
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Linkcl_nosc_off
  s_mul_i32    s18, s2, s15
  s_mul_hi_u32 s19, s2, s15
  s_add_u32    s6,  s6, s18
  s_addc_u32   s7,  s7, s19
.Linkcl_nosc_off:

  v_mov_b32_e32     v4, 0                 ; elem 0
  v_mov_b32_e32     v5, 0                 ; elem 1
  v_lshlrev_b32_e32 v6, 2, v0             ; tid * 4
  v_add_nc_u32_e32  v7, 64, v0            ; tid + 64
  v_lshlrev_b32_e32 v8, 2, v7             ; (tid + 64) * 4

  ; Load elem 0 if tid < ne0
  v_cmp_gt_u32_e32  vcc_lo, s10, v0
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Linkcl_sk0
  global_load_b32 v4, v6, s[4:5]
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Linkcl_w0
  global_load_b32 v9, v6, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v9
  s_branch .Linkcl_sk0
.Linkcl_w0:
  s_waitcnt vmcnt(0)
.Linkcl_sk0:
  s_mov_b32 exec_lo, s21

  ; Load elem 1 if tid + 64 < ne0
  v_cmp_gt_u32_e32  vcc_lo, s10, v7
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Linkcl_sk1
  global_load_b32 v5, v8, s[4:5]
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Linkcl_w1
  global_load_b32 v9, v8, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v5, v5, v9
  s_branch .Linkcl_sk1
.Linkcl_w1:
  s_waitcnt vmcnt(0)
.Linkcl_sk1:
  s_mov_b32 exec_lo, s21

  ; sum_sq = v4*v4 + v5*v5, reduce across 2 wave32s
  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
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
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Linkcl_lsk
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1
.Linkcl_lsk:
  s_mov_b32 exec_lo, s21
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b64   v[2:3], v3
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v2, v3
  v_sqrt_f32_e32 v1, v1
  v_max_f32_e32  v1, s16, v1              ; max(norm, eps)
  v_rcp_f32_e32  v1, v1
  v_mul_f32_e32  v1, s17, v1              ; out_scale / max(norm, eps)

  v_cmp_gt_u32_e32  vcc_lo, s10, v0
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Linkcl_st0
  v_mul_f32_e32 v4, v4, v1
  global_store_b32 v6, v4, s[8:9]
.Linkcl_st0:
  s_mov_b32 exec_lo, s21

  v_cmp_gt_u32_e32  vcc_lo, s10, v7
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Linkcl_exit
  v_mul_f32_e32 v5, v5, v1
  global_store_b32 v8, v5, s[8:9]
.Linkcl_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 11. inkling_tanh_msg_gate_f32: fused dst = h - tanh(fg)*h + tanh(mg)*msg
;     Replaces TANH + MUL + SUB + TANH + MUL + ADD (6 ops -> 1) in control()!
;     Uses ka_msg_gate_t, grid = { ceil(n/256), 1, 1 }, wg = { 64, 1, 1 }
; =========================================================================
.kernel inkling_tanh_msg_gate_f32
  .workgroup_id x
  .vgprs 28
  .sgprs 24
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; h_va, fg_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; mg_va, msg_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, n(14), pad(15)
  v_lshl_add_u32 v1, s2, 6, v0            ; idx4 = wg_x*64 + tid
  v_lshlrev_b32_e32 v2, 2, v1             ; elem0 = idx4 * 4
  s_mov_b32 s18, 0x80000000               ; sign mask
  s_mov_b32 s19, 0x7fffffff               ; abs mask
  s_mov_b32 s20, 0xc038aa3b               ; -2 * log2(e)
  s_waitcnt lgkmcnt(0)

  v_add_nc_u32_e32 v3, 4, v2
  v_cmp_ge_u32_e32 vcc_lo, s14, v3        ; elem0 + 4 <= n
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Ltmg_tail
  v_lshlrev_b32_e32 v4, 2, v2             ; byte_off
  global_load_b128 v[8:11],  v4, s[4:5]   ; h
  global_load_b128 v[12:15], v4, s[6:7]   ; raw_fg
  global_load_b128 v[16:19], v4, s[8:9]   ; raw_mg
  global_load_b128 v[20:23], v4, s[10:11] ; msg
  s_waitcnt vmcnt(0)
)ASM";
    for (int k = 12; k <= 19; ++k) {
        char tb[320];
        std::snprintf(tb, sizeof(tb),
            "  v_and_b32_e32 v24, s18, v%d\n"
            "  v_and_b32_e32 v25, s19, v%d\n"
            "  v_mul_f32_e32 v25, s20, v25\n"
            "  v_exp_f32_e32 v25, v25\n"
            "  v_sub_f32_e32 v26, 1.0, v25\n"
            "  v_add_f32_e32 v25, 1.0, v25\n"
            "  v_rcp_f32_e32 v25, v25\n"
            "  v_mul_f32_e32 v25, v26, v25\n"
            "  v_or_b32_e32  v%d, v24, v25\n",
            k, k, k);
        s += tb;
    }
    s += R"ASM(
  v_mul_f32_e32  v12, v12, v8
  v_mul_f32_e32  v13, v13, v9
  v_mul_f32_e32  v14, v14, v10
  v_mul_f32_e32  v15, v15, v11
  v_sub_f32_e32  v8,  v8,  v12
  v_sub_f32_e32  v9,  v9,  v13
  v_sub_f32_e32  v10, v10, v14
  v_sub_f32_e32  v11, v11, v15
  v_fmac_f32_e32 v8,  v16, v20
  v_fmac_f32_e32 v9,  v17, v21
  v_fmac_f32_e32 v10, v18, v22
  v_fmac_f32_e32 v11, v19, v23
  global_store_b128 v4, v[8:11], s[12:13]
.Ltmg_tail:
  s_andn2_b32 exec_lo, s16, exec_lo
  s_cbranch_execz .Ltmg_done
  v_mov_b32_e32 v5, 0
.Ltmg_slp:
  v_add_nc_u32_e32 v3, v2, v5
  v_cmp_gt_u32_e32 vcc_lo, s14, v3
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Ltmg_done
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32 v8,  v4, s[4:5]
  global_load_b32 v12, v4, s[6:7]
  global_load_b32 v16, v4, s[8:9]
  global_load_b32 v20, v4, s[10:11]
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v24, s18, v12
  v_and_b32_e32 v25, s19, v12
  v_mul_f32_e32 v25, s20, v25
  v_exp_f32_e32 v25, v25
  v_sub_f32_e32 v26, 1.0, v25
  v_add_f32_e32 v25, 1.0, v25
  v_rcp_f32_e32 v25, v25
  v_mul_f32_e32 v25, v26, v25
  v_or_b32_e32  v12, v24, v25
  v_and_b32_e32 v24, s18, v16
  v_and_b32_e32 v25, s19, v16
  v_mul_f32_e32 v25, s20, v25
  v_exp_f32_e32 v25, v25
  v_sub_f32_e32 v26, 1.0, v25
  v_add_f32_e32 v25, 1.0, v25
  v_rcp_f32_e32 v25, v25
  v_mul_f32_e32 v25, v26, v25
  v_or_b32_e32  v16, v24, v25
  v_mul_f32_e32  v12, v12, v8
  v_sub_f32_e32  v8,  v8,  v12
  v_fmac_f32_e32 v8,  v16, v20
  global_store_b32 v4, v8, s[12:13]
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32 v5, 1, v5
  v_cmp_gt_u32_e32 vcc_lo, 4, v5
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execnz .Ltmg_slp
.Ltmg_done:
  s_endpgm
.end_kernel

; =========================================================================
; 12. inkling_sconv_d3_mN_f32: 2D-chunked multi-token causal ShortConv (d_conv=3, M>=1)
;     + 4-way batched x/res loads & zero-shift register pipeline + state update + residual + scale
;     grid = { ceil(C/64), ceil(M/32) [or 1 if in-place], 1 }, wg = { 64, 1, 1 }
; =========================================================================
.kernel inkling_sconv_d3_mN_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 44
  .lds 0
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va(4:5), prev_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va(8:9), dst_state_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_out_va(12:13), res_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), M(17), w_nb1(18), scale(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; x_nb1(20), out_nb1(21), res_nb1(22), kw(23)
  s_load_b64  s[28:29], s[0:1], 0x50      ; slot_stride(28:29)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32        s25, s2, 6            ; wg_x * 64
  v_add_nc_u32_e32  v1,  s25, v0          ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32  vcc_lo, s16, v1       ; c < C
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz   .Linksm_exit

  ; 2D chunking: bit 31 of kw (s23) = unchunked mode (single WG covers 0..M); otherwise t_start = wg_y*32, t_end = min(t_start+32, M)
  s_bitcmp1_b32 s23, 31
  s_cbranch_scc0 .Linksm_chunked
  s_and_b32   s23, s23, 0x7fffffff        ; clear unchunked flag, restore real kw
  s_mov_b32   s35, 0                      ; t_start = 0
  s_mov_b32   s36, s17                    ; t_end = M
  s_branch    .Linksm_range_done
.Linksm_chunked:
  s_lshl_b32  s35, s3, 5                  ; t_start = wg_y * 32
  s_cmp_ge_u32 s35, s17
  s_cbranch_scc1 .Linksm_exit
  s_add_u32   s36, s35, 32
  s_min_u32   s36, s36, s17               ; t_end = min(t_start + 32, M)
.Linksm_range_done:

  ; prev_off = c * 12 -> v2; w_off = c * w_nb1 -> v3; col_off = c * 4 -> v4
  v_mul_lo_u32      v2, 12, v1
  v_mul_lo_u32      v3, v1, s18
  v_lshlrev_b32_e32 v4, 2,  v1

  ; Load weights w0..w3 (v8..v11)
  global_load_b32 v8,  v3, s[8:9]
  global_load_b32 v9,  v3, s[8:9] offset:4
  global_load_b32 v10, v3, s[8:9] offset:8
  global_load_b32 v11, v3, s[8:9] offset:12

  ; Load initial state s0, s1, s2 (v5..v7): from prev_va if t_start==0, else x[t_start-3..t_start-1]
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Linksm_init_chunk
  global_load_b32 v5,  v2, s[6:7]
  global_load_b32 v6,  v2, s[6:7] offset:4
  global_load_b32 v7,  v2, s[6:7] offset:8
  s_branch .Linksm_init_done
.Linksm_init_chunk:
  ; t_start >= 32 >= 3: load x[t_start-3], x[t_start-2], x[t_start-1]
  s_sub_u32    s37, s35, 3
  s_mul_i32    s38, s37, s20
  s_mul_hi_u32 s39, s37, s20
  s_add_u32    s38, s4,  s38
  s_addc_u32   s39, s5,  s39
  global_load_b32 v5, v4, s[38:39]
  s_add_u32    s38, s38, s20
  s_addc_u32   s39, s39, 0
  global_load_b32 v6, v4, s[38:39]
  s_add_u32    s38, s38, s20
  s_addc_u32   s39, s39, 0
  global_load_b32 v7, v4, s[38:39]
  ; Advance x_va, dst_out_va, res_va by t_start * stride
  s_add_u32    s4,  s38, s20
  s_addc_u32   s5,  s39, 0
  s_mul_i32    s38, s35, s21
  s_mul_hi_u32 s39, s35, s21
  s_add_u32    s12, s12, s38
  s_addc_u32   s13, s13, s39
  s_mul_i32    s38, s35, s22
  s_mul_hi_u32 s39, s35, s22
  s_add_u32    s14, s14, s38
  s_addc_u32   s15, s15, s39
.Linksm_init_done:

  s_or_b32        s24, s14, s15           ; has_res = (res_va != 0)
  ; t_start_save (s30) = (kw > 0) ? (M - kw) : M
  s_sub_u32       s30, s17, s23
  s_waitcnt vmcnt(0)
  v_add_f32_e32   v11, 1.0, v11           ; w3 + 1.0f (folds residual + x)

  s_mov_b32 s27, s35                      ; t = t_start
  s_min_u32 s40, s36, s30                 ; fast_end = min(t_end, t_start_save)

  ; 4-way pipelined fast loop (no rollback needed, up to 8 loads in flight, 100% in-place safe!)
.Linksm_lp4:
  s_add_u32 s31, s27, 4
  s_cmp_le_u32 s31, s40
  s_cbranch_scc0 .Linksm_lp

  global_load_b32 v12, v4, s[4:5]         ; x[t+0]
  s_add_u32  s4,  s4,  s20
  s_addc_u32 s5,  s5,  0
  global_load_b32 v16, v4, s[4:5]         ; x[t+1]
  s_add_u32  s4,  s4,  s20
  s_addc_u32 s5,  s5,  0
  global_load_b32 v17, v4, s[4:5]         ; x[t+2]
  s_add_u32  s4,  s4,  s20
  s_addc_u32 s5,  s5,  0
  global_load_b32 v18, v4, s[4:5]         ; x[t+3]
  s_add_u32  s4,  s4,  s20
  s_addc_u32 s5,  s5,  0

  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Linksm_lp4_nores_ld
  global_load_b32 v13, v4, s[14:15]       ; res[t+0]
  s_add_u32  s14, s14, s22
  s_addc_u32 s15, s15, 0
  global_load_b32 v19, v4, s[14:15]       ; res[t+1]
  s_add_u32  s14, s14, s22
  s_addc_u32 s15, s15, 0
  global_load_b32 v20, v4, s[14:15]       ; res[t+2]
  s_add_u32  s14, s14, s22
  s_addc_u32 s15, s15, 0
  global_load_b32 v21, v4, s[14:15]       ; res[t+3]
  s_add_u32  s14, s14, s22
  s_addc_u32 s15, s15, 0
.Linksm_lp4_nores_ld:
  s_waitcnt vmcnt(0)

  ; Zero-shift register convolution for t+0..t+3
  v_mul_f32_e32  v22, v5,  v8
  v_fmac_f32_e32 v22, v6,  v9
  v_fmac_f32_e32 v22, v7,  v10
  v_fmac_f32_e32 v22, v12, v11
  v_mul_f32_e32  v22, s19, v22

  v_mul_f32_e32  v23, v6,  v8
  v_fmac_f32_e32 v23, v7,  v9
  v_fmac_f32_e32 v23, v12, v10
  v_fmac_f32_e32 v23, v16, v11
  v_mul_f32_e32  v23, s19, v23

  v_mul_f32_e32  v24, v7,  v8
  v_fmac_f32_e32 v24, v12, v9
  v_fmac_f32_e32 v24, v16, v10
  v_fmac_f32_e32 v24, v17, v11
  v_mul_f32_e32  v24, s19, v24

  v_mul_f32_e32  v25, v12, v8
  v_fmac_f32_e32 v25, v16, v9
  v_fmac_f32_e32 v25, v17, v10
  v_fmac_f32_e32 v25, v18, v11
  v_mul_f32_e32  v25, s19, v25

  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Linksm_lp4_nores_add
  v_add_f32_e32 v22, v22, v13
  v_add_f32_e32 v23, v23, v19
  v_add_f32_e32 v24, v24, v20
  v_add_f32_e32 v25, v25, v21
.Linksm_lp4_nores_add:
  global_store_b32 v4, v22, s[12:13]
  s_add_u32  s12, s12, s21
  s_addc_u32 s13, s13, 0
  global_store_b32 v4, v23, s[12:13]
  s_add_u32  s12, s12, s21
  s_addc_u32 s13, s13, 0
  global_store_b32 v4, v24, s[12:13]
  s_add_u32  s12, s12, s21
  s_addc_u32 s13, s13, 0
  global_store_b32 v4, v25, s[12:13]
  s_add_u32  s12, s12, s21
  s_addc_u32 s13, s13, 0

  v_mov_b32_e32 v5, v16
  v_mov_b32_e32 v6, v17
  v_mov_b32_e32 v7, v18
  s_add_u32 s27, s27, 4
  s_branch .Linksm_lp4

.Linksm_lp:
  s_cmp_lt_u32 s27, s36
  s_cbranch_scc0 .Linksm_st_state

  global_load_b32 v12, v4, s[4:5]         ; x_t
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Linksm_nores_ld
  global_load_b32 v13, v4, s[14:15]       ; res_t
.Linksm_nores_ld:
  s_waitcnt vmcnt(0)

  v_mul_f32_e32  v14, v5,  v8
  v_fmac_f32_e32 v14, v6,  v9
  v_fmac_f32_e32 v14, v7,  v10
  v_fmac_f32_e32 v14, v12, v11
  v_mul_f32_e32  v14, s19, v14
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Linksm_nores_add
  v_add_f32_e32  v14, v14, v13
.Linksm_nores_add:
  global_store_b32 v4, v14, s[12:13]

  v_mov_b32_e32 v5, v6
  v_mov_b32_e32 v6, v7
  v_mov_b32_e32 v7, v12

  ; Rollback slot store when kw > 0 and t >= M - kw: slot = (M - 1) - t
  s_cmp_ge_u32 s27, s30
  s_cbranch_scc0 .Linksm_nosave
  s_sub_u32    s31, s17, 1
  s_sub_u32    s31, s31, s27              ; slot = (M - 1) - t
  s_mul_i32    s32, s31, s28
  s_mul_hi_u32 s33, s31, s28
  s_mul_i32    s34, s31, s29
  s_add_u32    s33, s33, s34
  s_add_u32    s32, s10, s32
  s_addc_u32   s33, s11, s33
  global_store_b32 v2, v5, s[32:33]
  global_store_b32 v2, v6, s[32:33] offset:4
  global_store_b32 v2, v7, s[32:33] offset:8
.Linksm_nosave:

  s_add_u32  s4,  s4,  s20
  s_addc_u32 s5,  s5,  0
  s_add_u32  s12, s12, s21
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s22
  s_addc_u32 s15, s15, 0
  s_add_u32  s27, s27, 1
  s_branch .Linksm_lp

.Linksm_st_state:
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc0 .Linksm_exit
  s_cmp_eq_u32 s36, s17                   ; only final chunk writes dst_state!
  s_cbranch_scc0 .Linksm_exit
  global_store_b32 v2, v5, s[10:11]
  global_store_b32 v2, v6, s[10:11] offset:4
  global_store_b32 v2, v7, s[10:11] offset:8
.Linksm_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 13. inkling_dsconv_d3_mN_f32: fused dynamic ShortConv (d_conv=3, M>=1)
;     Replaces CONCAT + CPY + SSM_CONV + 4*(CONT(TRANSPOSE)+MUL+ADD) + ADD + SCALE (16 launches -> 1!)
;     grid = { ceil(C/64), 1, 1 }, wg = { 64, 1, 1 }
; =========================================================================
.kernel inkling_dsconv_d3_mN_f32
  .workgroup_id x
  .vgprs 24
  .sgprs 32
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va(4:5), prev_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va(8:9), dyn_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_state_va(12:13), dst_out_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), M(17), w_nb1(18), scale(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; x_nb1(20), out_nb1(21), dyn_nb2(22), hd_shift(23)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32        s25, s2, 6
  v_add_nc_u32_e32  v1,  s25, v0          ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32  vcc_lo, s16, v1
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz   .Linkds_exit

  v_mul_lo_u32      v2,  12, v1           ; prev_off = c * 12
  v_mul_lo_u32      v3,  v1, s18          ; w_off = c * w_nb1
  v_lshlrev_b32_e32 v4,  2,  v1           ; col_off = c * 4
  v_lshrrev_b32_e32 v15, s23, v1          ; h = c >> hd_shift
  v_lshlrev_b32_e32 v15, 4,  v15          ; dyn_off = h * 16 (4 floats per head)

  global_load_b32 v5,  v2, s[6:7]
  global_load_b32 v6,  v2, s[6:7] offset:4
  global_load_b32 v7,  v2, s[6:7] offset:8
  global_load_b32 v8,  v3, s[8:9]
  global_load_b32 v9,  v3, s[8:9] offset:4
  global_load_b32 v10, v3, s[8:9] offset:8
  global_load_b32 v11, v3, s[8:9] offset:12
  s_waitcnt vmcnt(0)
  v_add_f32_e32   v11, 1.0, v11           ; w3 + 1.0f

  s_mov_b32 s27, 0
.Linkds_lp:
  s_cmp_lt_u32 s27, s17
  s_cbranch_scc0 .Linkds_st_state

  global_load_b32  v12,      v4,  s[4:5]  ; x_t
  global_load_b128 v[16:19], v15, s[10:11] ; dyn[lag=0..3, h, t]
  s_waitcnt vmcnt(0)

  v_add_f32_e32  v20, v8,  v19            ; w0 + dyn[3]
  v_add_f32_e32  v21, v9,  v18            ; w1 + dyn[2]
  v_add_f32_e32  v22, v10, v17            ; w2 + dyn[1]
  v_add_f32_e32  v23, v11, v16            ; w3 + 1 + dyn[0]
  v_mul_f32_e32  v14, v5,  v20
  v_fmac_f32_e32 v14, v6,  v21
  v_fmac_f32_e32 v14, v7,  v22
  v_fmac_f32_e32 v14, v12, v23
  v_mul_f32_e32  v14, s19, v14
  global_store_b32 v4, v14, s[14:15]

  v_mov_b32_e32 v5, v6
  v_mov_b32_e32 v6, v7
  v_mov_b32_e32 v7, v12

  s_add_u32  s4,  s4,  s20
  s_addc_u32 s5,  s5,  0
  s_add_u32  s14, s14, s21
  s_addc_u32 s15, s15, 0
  s_add_u32  s10, s10, s22
  s_addc_u32 s11, s11, 0
  s_add_u32  s27, s27, 1
  s_branch .Linkds_lp

.Linkds_st_state:
  global_store_b32 v2, v5, s[12:13]
  global_store_b32 v2, v6, s[12:13] offset:4
  global_store_b32 v2, v7, s[12:13] offset:8
.Linkds_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 14. inkling_attn_res_mix_2304_f32: fused Inkling-2 depth-attention mix()!
;     Replaces [RMS_NORM(cur) + CONCAT] + [REPEAT] + MUL_MAT + SOFT_MAX + CONT(TRANSPOSE) + MUL_MAT (5-8 ops -> 1!)
;     states [2304, S_prev, T], optional cur [2304, T] (rms-normed inline as slice S_prev), query [2304, Q, 1] -> dst [Q, 2304, T]
;     grid = { Q, T, 1 }, wg = { 288, 1, 1 } (9 wave32s x 8 floats = 2304 exact), lds = 104
; =========================================================================
.kernel inkling_attn_res_mix_2304_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 44
  .lds 104
  .kernarg_size 64
  .max_workgroup_size 288
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; states_va(4:5), query_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), S_prev(10), Q(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; st_nb1(12), st_nb2(13), q_nb1(14), scale(15)
  s_load_b128 s[28:31], s[0:1], 0x30      ; cur_va(28:29), cur_nb1(30), cur_eps(31)
  s_waitcnt lgkmcnt(0)

  ; has_cur (s32) = (cur_va != 0); S_total (s33) = S_prev + (has_cur ? 1 : 0)
  s_or_b32     s32, s28, s29
  s_mov_b32    s33, s10
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Larm_nocur_off
  s_add_u32    s33, s10, 1
  s_mul_i32    s16, s3, s30
  s_mul_hi_u32 s17, s3, s30
  s_add_u32    s28, s28, s16
  s_addc_u32   s29, s29, s17
.Larm_nocur_off:

  ; states_base = states_va + t * st_nb2 -> s[22:23] and s[4:5]
  s_mul_i32    s16, s3, s13
  s_mul_hi_u32 s17, s3, s13
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mov_b32    s22, s4
  s_mov_b32    s23, s5

  ; query_va += q * q_nb1
  s_mul_i32    s16, s2, s14
  s_mul_hi_u32 s17, s2, s14
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17

  ; dst_va += t * (Q * 9216) + q * 4
  s_mul_i32    s18, s11, 9216
  s_mul_i32    s16, s3,  s18
  s_mul_hi_u32 s17, s3,  s18
  s_add_u32    s8,  s8,  s16
  s_addc_u32   s9,  s9,  s17
  s_lshl_b32   s16, s2,  2
  s_add_u32    s8,  s8,  s16
  s_addc_u32   s9,  s9,  0

  v_lshlrev_b32_e32 v20, 4, v0            ; tid * 16
  v_add_nc_u32_e32  v21, 4608, v20        ; tid * 16 + 4608
  v_and_b32_e32     v2,  31, v0           ; lane
  v_lshrrev_b32_e32 v3,  5,  v0           ; wave (0..8)

  ; Load query once into v[4:11]
  global_load_b128 v[4:7],  v20, s[6:7]
  global_load_b128 v[8:11], v21, s[6:7]

  ; Pass 1: dot(states[:, s, t], query[:, q]) for s = 0..S_prev-1
  s_mov_b32 s24, 0
.Larm_p1:
  s_cmp_lt_u32 s24, s10
  s_cbranch_scc0 .Larm_p1_cur

  global_load_b128 v[12:15], v20, s[4:5]
  global_load_b128 v[16:19], v21, s[4:5]
  s_waitcnt vmcnt(0)

  v_mul_f32_e32  v1,  v4,  v12
  v_mul_f32_e32  v22, v5,  v13
  v_fmac_f32_e32 v1,  v6,  v14
  v_fmac_f32_e32 v22, v7,  v15
  v_fmac_f32_e32 v1,  v8,  v16
  v_fmac_f32_e32 v22, v9,  v17
  v_fmac_f32_e32 v1,  v10, v18
  v_fmac_f32_e32 v22, v11, v19
  v_add_f32_e32  v1,  v1,  v22

  ds_swizzle_b32 v22, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v22
  ds_swizzle_b32 v22, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v22
  ds_swizzle_b32 v22, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v22
  ds_swizzle_b32 v22, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v22
  ds_swizzle_b32 v22, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v22

  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Larm_wsk
  v_lshlrev_b32_e32 v22, 2, v3
  ds_store_b32 v22, v1
.Larm_wsk:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Thread 0 sums 9 waves -> scales -> stores to lds[36 + s*4]
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Larm_t0sk
  v_mov_b32_e32 v27, 0
  ds_load_b128  v[22:25], v27
  ds_load_b64   v[12:13], v27 offset:16
  ds_load_b64   v[14:15], v27 offset:24
  ds_load_b32   v26,      v27 offset:32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v22, v22, v24
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v12, v12, v26
  v_add_f32_e32 v22, v22, v12
  v_mul_f32_e32 v22, s15, v22             ; score * scale
  s_lshl_b32    s26, s24, 2
  v_mov_b32_e32 v27, s26
  ds_store_b32  v27, v22 offset:36
.Larm_t0sk:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_add_u32  s4, s4, s12
  s_addc_u32 s5, s5, 0
  s_add_u32  s24, s24, 1
  s_branch .Larm_p1

  ; Optional inline cur slice: compute sum_sq(cur) -> rrms (lds[100]) AND dot(query, cur)*rrms*scale -> lds[36 + S_prev*4]!
.Larm_p1_cur:
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Larm_sm

  global_load_b128 v[12:15], v20, s[28:29]
  global_load_b128 v[16:19], v21, s[28:29]
  s_waitcnt vmcnt(0)

  ; 1) sum_sq -> v24
  v_mul_f32_e32  v24, v12, v12
  v_mul_f32_e32  v25, v13, v13
  v_fmac_f32_e32 v24, v14, v14
  v_fmac_f32_e32 v25, v15, v15
  v_fmac_f32_e32 v24, v16, v16
  v_fmac_f32_e32 v25, v17, v17
  v_fmac_f32_e32 v24, v18, v18
  v_fmac_f32_e32 v25, v19, v19
  v_add_f32_e32  v24, v24, v25

  ; 2) dot(query, cur) -> v1
  v_mul_f32_e32  v1,  v4,  v12
  v_mul_f32_e32  v22, v5,  v13
  v_fmac_f32_e32 v1,  v6,  v14
  v_fmac_f32_e32 v22, v7,  v15
  v_fmac_f32_e32 v1,  v8,  v16
  v_fmac_f32_e32 v22, v9,  v17
  v_fmac_f32_e32 v1,  v10, v18
  v_fmac_f32_e32 v22, v11, v19
  v_add_f32_e32  v1,  v1,  v22

  ; Wave32 reduce BOTH sum_sq (v24) and dot (v1)
  ds_swizzle_b32 v25, v24 offset:0x401f
  ds_swizzle_b32 v22, v1  offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v1,  v1,  v22
  ds_swizzle_b32 v25, v24 offset:0x201f
  ds_swizzle_b32 v22, v1  offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v1,  v1,  v22
  ds_swizzle_b32 v25, v24 offset:0x101f
  ds_swizzle_b32 v22, v1  offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v1,  v1,  v22
  ds_swizzle_b32 v25, v24 offset:0x081f
  ds_swizzle_b32 v22, v1  offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v1,  v1,  v22
  ds_swizzle_b32 v25, v24 offset:0x041f
  ds_swizzle_b32 v22, v1  offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v1,  v1,  v22

  ; Reduce sum_sq across 9 waves via lds[0..32] -> rrms in lds[100]
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Larm_csq_sk
  v_lshlrev_b32_e32 v22, 2, v3
  ds_store_b32 v22, v24
.Larm_csq_sk:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Larm_csq_t0
  v_mov_b32_e32 v27, 0
  ds_load_b128  v[22:25], v27
  ds_load_b64   v[12:13], v27 offset:16
  ds_load_b64   v[14:15], v27 offset:24
  ds_load_b32   v26,      v27 offset:32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v22, v22, v24
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v12, v12, v26
  v_add_f32_e32 v22, v22, v12
  v_mul_f32_e32 v22, 0x39e38e39, v22      ; * (1/2304)
  v_add_f32_e32 v22, s31, v22             ; + cur_eps
  v_rsq_f32_e32 v22, v22                  ; rrms
  ds_store_b32  v27, v22 offset:100
.Larm_csq_t0:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Reduce dot(query, cur) across 9 waves via lds[0..32] -> dot*rrms*scale in lds[36 + S_prev*4]
  v_cmp_eq_u32_e32  vcc_lo, 0, v2
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Larm_cdt_sk
  v_lshlrev_b32_e32 v22, 2, v3
  ds_store_b32 v22, v1
.Larm_cdt_sk:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Larm_cdt_t0
  v_mov_b32_e32 v27, 0
  ds_load_b128  v[22:25], v27
  ds_load_b64   v[12:13], v27 offset:16
  ds_load_b64   v[14:15], v27 offset:24
  ds_load_b32   v26,      v27 offset:32
  ds_load_b32   v16,      v27 offset:100  ; rrms
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v22, v22, v24
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v12, v12, v26
  v_add_f32_e32 v22, v22, v12
  v_mul_f32_e32 v22, v22, v16             ; * rrms
  v_mul_f32_e32 v22, s15, v22             ; * scale
  s_lshl_b32    s26, s10, 2               ; S_prev * 4
  v_mov_b32_e32 v27, s26
  ds_store_b32  v27, v22 offset:36
.Larm_cdt_t0:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Thread 0 computes softmax over lds[36 .. 36 + 4*S_total)
.Larm_sm:
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Larm_p2_sync
  v_mov_b32_e32 v27, 0
  ds_load_b32   v22, v27 offset:36        ; max_val = score[0]
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s24, 1
.Larm_max_lp:
  s_cmp_lt_u32 s24, s33
  s_cbranch_scc0 .Larm_exp_init
  s_lshl_b32    s26, s24, 2
  v_mov_b32_e32 v27, s26
  ds_load_b32   v23, v27 offset:36
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v22, v22, v23
  s_add_u32 s24, s24, 1
  s_branch .Larm_max_lp

.Larm_exp_init:
  v_mov_b32_e32 v24, 0                    ; sum = 0
  s_mov_b32 s24, 0
.Larm_exp_lp:
  s_cmp_lt_u32 s24, s33
  s_cbranch_scc0 .Larm_norm_init
  s_lshl_b32    s26, s24, 2
  v_mov_b32_e32 v27, s26
  ds_load_b32   v23, v27 offset:36
  s_waitcnt lgkmcnt(0)
  v_sub_f32_e32 v23, v23, v22
  v_mul_f32_e32 v23, 0x3fb8aa3b, v23      ; * log2(e)
  v_exp_f32_e32 v23, v23
  ds_store_b32  v27, v23 offset:36
  v_add_f32_e32 v24, v24, v23
  s_add_u32 s24, s24, 1
  s_branch .Larm_exp_lp

.Larm_norm_init:
  v_rcp_f32_e32 v24, v24                  ; inv_sum
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s24, 0
.Larm_norm_lp:
  s_cmp_lt_u32 s24, s33
  s_cbranch_scc0 .Larm_p2_sync
  s_lshl_b32    s26, s24, 2
  v_mov_b32_e32 v27, s26
  ds_load_b32   v23, v27 offset:36
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v23, v23, v24
  ds_store_b32  v27, v23 offset:36
  s_add_u32 s24, s24, 1
  s_branch .Larm_norm_lp

.Larm_p2_sync:
  s_mov_b32 exec_lo, s25
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Pass 2: weighted sum out = sum_{s < S_prev} w[s]*states[:, s, t] [+ w[S_prev]*rrms*cur[:, t]]
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  s_mov_b32 s4, s22
  s_mov_b32 s5, s23
  s_mov_b32 s24, 0
.Larm_p2:
  s_cmp_lt_u32 s24, s10
  s_cbranch_scc0 .Larm_p2_cur
  s_lshl_b32    s26, s24, 2
  v_mov_b32_e32 v27, s26
  ds_load_b32   v22, v27 offset:36
  global_load_b128 v[12:15], v20, s[4:5]
  global_load_b128 v[16:19], v21, s[4:5]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32 v4,  v22, v12
  v_fmac_f32_e32 v5,  v22, v13
  v_fmac_f32_e32 v6,  v22, v14
  v_fmac_f32_e32 v7,  v22, v15
  v_fmac_f32_e32 v8,  v22, v16
  v_fmac_f32_e32 v9,  v22, v17
  v_fmac_f32_e32 v10, v22, v18
  v_fmac_f32_e32 v11, v22, v19
  s_add_u32  s4, s4, s12
  s_addc_u32 s5, s5, 0
  s_add_u32  s24, s24, 1
  s_branch .Larm_p2

.Larm_p2_cur:
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Larm_store
  s_lshl_b32    s26, s10, 2
  v_mov_b32_e32 v27, s26
  ds_load_b32   v22, v27 offset:36        ; w[S_prev]
  v_mov_b32_e32 v27, 0
  ds_load_b32   v23, v27 offset:100       ; rrms
  global_load_b128 v[12:15], v20, s[28:29]
  global_load_b128 v[16:19], v21, s[28:29]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32  v22, v22, v23            ; w_eff = w[S_prev] * rrms
  v_fmac_f32_e32 v4,  v22, v12
  v_fmac_f32_e32 v5,  v22, v13
  v_fmac_f32_e32 v6,  v22, v14
  v_fmac_f32_e32 v7,  v22, v15
  v_fmac_f32_e32 v8,  v22, v16
  v_fmac_f32_e32 v9,  v22, v17
  v_fmac_f32_e32 v10, v22, v18
  v_fmac_f32_e32 v11, v22, v19

.Larm_store:
  s_cmp_eq_u32 s11, 1
  s_cbranch_scc0 .Larm_strided
  global_store_b128 v20, v[4:7],  s[8:9]
  global_store_b128 v21, v[8:11], s[8:9]
  s_endpgm

.Larm_strided:
  ; dst stride per embd elem = Q * 4 -> s26
  s_lshl_b32        s26, s11, 2
  v_lshlrev_b32_e32 v22, 2,   v0          ; d0 = tid * 4
  v_mul_lo_u32      v23, v22, s26         ; d0 * Q * 4
  global_store_b32  v23, v4, s[8:9]
  v_add_nc_u32_e32  v23, s26, v23
  global_store_b32  v23, v5, s[8:9]
  v_add_nc_u32_e32  v23, s26, v23
  global_store_b32  v23, v6, s[8:9]
  v_add_nc_u32_e32  v23, s26, v23
  global_store_b32  v23, v7, s[8:9]

  v_add_nc_u32_e32  v22, 1152, v22        ; d1 = tid * 4 + 1152
  v_mul_lo_u32      v23, v22, s26
  global_store_b32  v23, v8, s[8:9]
  v_add_nc_u32_e32  v23, s26, v23
  global_store_b32  v23, v9, s[8:9]
  v_add_nc_u32_e32  v23, s26, v23
  global_store_b32  v23, v10, s[8:9]
  v_add_nc_u32_e32  v23, s26, v23
  global_store_b32  v23, v11, s[8:9]
  s_endpgm
.end_kernel

; =========================================================================
; 15. inkling_rel_bias_wmma_f32: fused PAD(0,1,0,0) + MUL_MAT(K=16) + SUB(sinks)!
;     64x32 FP16-WMMA tile, 4 waves, 3 KB LDS, 1 single WMMA step (K=16 exact)!
;     grid = { ceil(N_pad/64), ceil(M_total/32), 1 }, wg = { 128, 1, 1 }, lds = 3072
; =========================================================================
.kernel inkling_rel_bias_wmma_f32
  .workgroup_id x y
  .vgprs 48
  .sgprs 48
  .lds 3072
  .kernarg_size 48
  .max_workgroup_size 128
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; a_va(4:5), b_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; sinks_va(8:9), dst_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; N_unpad(12), N_pad(13), M_total(14), a_nb1(15)
  v_mov_b32_e32     v43, v0               ; save tid (0..127)
  v_lshrrev_b32_e32 v45, 5,  v0           ; wave (0..3)
  v_and_b32_e32     v44, 31, v0           ; lane (0..31)
  v_readfirstlane_b32 s16, v45            ; wave_id (0..3)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32 s17, s2, 6                   ; n_base = wg_x * 64
  s_lshl_b32 s18, s3, 5                   ; m_base = wg_y * 32

  ; --- Step 1: Load A_tile[64 x 16] F32 -> F16 into LDS[0..2047] (zero-pad >= N_unpad) ---
  v_lshrrev_b32_e32 v45, 1, v43           ; r = tid >> 1 (0..63)
  v_and_b32_e32     v46, 1, v43           ; half = tid & 1 (0 = cols 0..7, 1 = cols 8..15)
  v_add_nc_u32_e32  v47, s17, v45         ; n_glob = n_base + r
  ; LDS offset = r * 32 + half * 16
  v_lshlrev_b32_e32 v40, 5, v45
  v_lshlrev_b32_e32 v41, 4, v46
  v_add_nc_u32_e32  v40, v40, v41         ; a_lds_off

  v_cmp_gt_u32_e32  vcc_lo, s12, v47      ; n_glob < N_unpad
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lrbw_azero
  ; byte_off = n_glob * a_nb1 + half * 32
  v_mul_lo_u32      v41, v47, s15
  v_mul_hi_u32      v42, v47, s15
  v_lshlrev_b32_e32 v39, 5, v46
  v_add_co_u32      v41, vcc_lo, v41, v39
  v_add_co_ci_u32_e32 v42, vcc_lo, 0, v42, vcc_lo
  v_add_co_u32      v41, vcc_lo, s4, v41
  v_add_co_ci_u32_e32 v42, vcc_lo, s5, v42, vcc_lo
  global_load_b128 v[0:3], v[41:42], off
  global_load_b128 v[4:7], v[41:42], off offset:16
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v0, v0, v1
  v_cvt_pkrtz_f16_f32_e32 v1, v2, v3
  v_cvt_pkrtz_f16_f32_e32 v2, v4, v5
  v_cvt_pkrtz_f16_f32_e32 v3, v6, v7
  ds_store_b128 v40, v[0:3], offset:0
.Lrbw_azero:
  s_andn2_b32 exec_lo, s20, exec_lo
  s_cbranch_execz .Lrbw_adone
  v_mov_b32_e32 v0, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  ds_store_b128 v40, v[0:3], offset:0
.Lrbw_adone:
  s_mov_b32 exec_lo, s20

  ; --- Step 2: Load B_tile[32 x 16] F32 -> F16 into LDS[2048..3071] ---
  v_lshrrev_b32_e32 v45, 2, v43           ; c = tid >> 2 (0..31)
  v_and_b32_e32     v46, 3, v43           ; q = tid & 3 (0..3, 4 floats = 8 B FP16)
  v_add_nc_u32_e32  v47, s18, v45         ; m_glob = m_base + c
  v_lshlrev_b32_e32 v40, 5, v45           ; c * 32
  v_lshlrev_b32_e32 v41, 3, v46           ; q * 8
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, 2048, v40        ; b_lds_off

  v_cmp_gt_u32_e32  vcc_lo, s14, v47      ; m_glob < M_total
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lrbw_bzero
  ; byte_off = m_glob * 64 + q * 16
  v_lshlrev_b32_e32 v41, 6, v47
  v_lshrrev_b32_e32 v42, 26, v47
  v_lshlrev_b32_e32 v39, 4, v46
  v_add_co_u32      v41, vcc_lo, v41, v39
  v_add_co_ci_u32_e32 v42, vcc_lo, 0, v42, vcc_lo
  v_add_co_u32      v41, vcc_lo, s6, v41
  v_add_co_ci_u32_e32 v42, vcc_lo, s7, v42, vcc_lo
  global_load_b128 v[0:3], v[41:42], off
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v0, v0, v1
  v_cvt_pkrtz_f16_f32_e32 v1, v2, v3
  ds_store_b64 v40, v[0:1], offset:0
.Lrbw_bzero:
  s_andn2_b32 exec_lo, s20, exec_lo
  s_cbranch_execz .Lrbw_bdone
  v_mov_b32_e32 v0, 0
  v_mov_b32_e32 v1, 0
  ds_store_b64 v40, v[0:1], offset:0
.Lrbw_bdone:
  s_mov_b32 exec_lo, s20
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; --- Step 3: 1 single K=16 WMMA step x 2 M-tiles of 16 -> v[0:7] & v[8:15] ---
  v_and_b32_e32     v45, 15, v44          ; l = lane & 15
  s_lshl_b32        s21, s16, 4           ; wave_row_base = wave_id * 16
  v_add_nc_u32_e32  v40, s21, v45         ; a_row = wave_id*16 + l
  v_lshlrev_b32_e32 v40, 5, v40           ; a_lds = a_row * 32
  v_lshlrev_b32_e32 v41, 5, v45
  v_add_nc_u32_e32  v41, 2048, v41        ; b0_lds = 2048 + l * 32
  v_add_nc_u32_e32  v42, 512,  v41        ; b1_lds = 2048 + (16+l) * 32

  v_mov_b32_e32 v0,  0
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  v_mov_b32_e32 v3,  0
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v13, 0
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v15, 0
  ds_load_b128 v[16:19], v40 offset:0
  ds_load_b128 v[20:23], v40 offset:16
  ds_load_b128 v[24:27], v41 offset:0
  ds_load_b128 v[28:31], v41 offset:16
  ds_load_b128 v[32:35], v42 offset:0
  ds_load_b128 v[36:39], v42 offset:16
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[0:7],  v[24:31], v[16:23], v[0:7]
  v_wmma_f32_16x16x16_f16 v[8:15], v[32:39], v[16:23], v[8:15]
)ASM";
    s += R"ASM(
  ; --- Step 4: Cache 32 sinks[m_base..+31] in LDS[0..127] (wave 0 only), subtract & store ---
  s_barrier
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc0 .Lrbw_sk_dn
  v_add_nc_u32_e32  v46, s18, v44         ; m_glob = m_base + lane
  v_cmp_gt_u32_e32  vcc_lo, s14, v46
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lrbw_sk_z
  v_lshlrev_b32_e32 v47, 2, v46
  global_load_b32   v24, v47, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v47, 2, v44
  ds_store_b32      v47, v24
.Lrbw_sk_z:
  s_mov_b32 exec_lo, s22
.Lrbw_sk_dn:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; n_out = n_base + wave_id*16 + (lane & 15)
  s_add_u32         s23, s17, s21
  v_add_nc_u32_e32  v40, s23, v45         ; n_out
  v_cmp_gt_u32_e32  vcc_lo, s13, v40      ; n_out < N_pad
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lrbw_exit
  v_bfe_u32         v41, v44, 4, 1        ; half = lane >> 4 (0 or 1)
  v_lshlrev_b32_e32 v42, 2, v40           ; n_out * 4
  s_lshl_b32        s24, s13, 2           ; dst_nb1 = N_pad * 4
)ASM";
    for (int mh = 0; mh < 2; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int reg = mh * 8 + r;
            const int m_off = mh * 16 + r * 2;
            char sb[768];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v46, %d, v41\n"
                "  v_add_nc_u32_e32 v47, s18, v46\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s14, v47\n"
                "  s_and_saveexec_b32 s25, vcc_lo\n"
                "  s_cbranch_execz .Lrbw_st_%d\n"
                "  v_lshlrev_b32_e32 v24, 2, v46\n"
                "  ds_load_b32       v24, v24\n"
                "  v_mul_lo_u32      v25, v47, s24\n"
                "  v_mul_hi_u32      v26, v47, s24\n"
                "  v_add_co_u32      v25, vcc_lo, v25, v42\n"
                "  v_add_co_ci_u32_e32 v26, vcc_lo, 0, v26, vcc_lo\n"
                "  v_add_co_u32      v25, vcc_lo, s10, v25\n"
                "  v_add_co_ci_u32_e32 v26, vcc_lo, s11, v26, vcc_lo\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_sub_f32_e32     v%d, v%d, v24\n"
                "  global_store_b32  v[25:26], v%d, off\n"
                ".Lrbw_st_%d:\n"
                "  s_mov_b32 exec_lo, s25\n",
                m_off, reg, reg, reg, reg, reg);
            s += sb;
        }
    }
    s += R"ASM(.Lrbw_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 16. inkling_ctrl_norm_2304_f32: fused CONCAT(a, b, 1) + RMS_NORM(2304, eps)
;     Replaces 96x concat_2d_vec4_b32 + rms_norm_f32 in Inkling-2 control()!
;     grid = { 2, T, 1 }, wg = { 288, 1, 1 } (9 wave32s x 8 floats = 2304 exact), lds = 36
; =========================================================================
.kernel inkling_ctrl_norm_2304_f32
  .workgroup_id x y
  .vgprs 24
  .sgprs 28
  .lds 36
  .kernarg_size 48
  .max_workgroup_size 288
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; a_va(4:5), b_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), a_nb2(10), b_nb2(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; d_nb1(12), d_nb2(13), eps(14), pad(15)
  s_waitcnt lgkmcnt(0)

  ; Pick src = (wg_x == 0) ? (a_va + t*a_nb2) : (b_va + t*b_nb2)
  s_cmp_eq_u32 s2, 0
  s_cbranch_scc0 .Lcn23_b
  s_mul_i32    s16, s3, s10
  s_mul_hi_u32 s17, s3, s10
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_branch .Lcn23_dst
.Lcn23_b:
  s_mul_i32    s16, s3, s11
  s_mul_hi_u32 s17, s3, s11
  s_add_u32    s4,  s6, s16
  s_addc_u32   s5,  s7, s17
.Lcn23_dst:
  ; dst_va += t * d_nb2 + wg_x * d_nb1
  s_mul_i32    s16, s3, s13
  s_mul_hi_u32 s17, s3, s13
  s_add_u32    s8,  s8, s16
  s_addc_u32   s9,  s9, s17
  s_mul_i32    s16, s2, s12
  s_add_u32    s8,  s8, s16
  s_addc_u32   s9,  s9, 0

  v_lshlrev_b32_e32 v12, 4, v0            ; tid * 16
  v_add_nc_u32_e32  v13, 4608, v12        ; tid * 16 + 4608
  global_load_b128  v[4:7],  v12, s[4:5]
  global_load_b128  v[8:11], v13, s[4:5]
  s_waitcnt vmcnt(0)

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
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lcn23_wsk
  v_lshlrev_b32_e32 v3, 2, v3
  ds_store_b32 v3, v1
.Lcn23_wsk:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[14:17], v3
  ds_load_b64   v[18:19], v3 offset:16
  ds_load_b64   v[20:21], v3 offset:24
  ds_load_b32   v22,      v3 offset:32
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v14, v14, v16
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v20, v20, v21
  v_add_f32_e32 v18, v18, v20
  v_add_f32_e32 v18, v18, v22
  v_add_f32_e32 v1,  v14, v18
  v_mul_f32_e32 v1,  0x39e38e39, v1       ; * (1/2304)
  v_add_f32_e32 v1,  s14, v1
  v_rsq_f32_e32 v1,  v1

  v_mul_f32_e32 v4,  v4,  v1
  v_mul_f32_e32 v5,  v5,  v1
  v_mul_f32_e32 v6,  v6,  v1
  v_mul_f32_e32 v7,  v7,  v1
  v_mul_f32_e32 v8,  v8,  v1
  v_mul_f32_e32 v9,  v9,  v1
  v_mul_f32_e32 v10, v10, v1
  v_mul_f32_e32 v11, v11, v1
  global_store_b128 v12, v[4:7],  s[8:9]
  global_store_b128 v13, v[8:11], s[8:9]
  s_endpgm
.end_kernel

; =========================================================================
; 18. inkling_sconv_tree_d3_mN_f32: Tree-causal ShortConv (d_conv=3, M=1..64)
;     LDS-cached [prev(0..2), x(3..3+M-1)] -> branchless tap lookup, 100% in-place safe
;     + 8-way batched x staging + 4-way unrolled tap/res pipelining + b64 snapshot stores
;     grid = { ceil(C/64), 1, 1 }, wg = { 64, 1, 1 }, lds = 17152 (67 * 64 * 4)
; =========================================================================
.kernel inkling_sconv_tree_d3_mN_f32
  .workgroup_id x
  .vgprs 28
  .sgprs 48
  .lds 17152
  .kernarg_size 96
  .max_workgroup_size 64
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va(4:5), prev_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va(8:9), dst_state_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_out_va(12:13), res_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; taps_va(16:17), slot_stride(18:19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; C(20), M(21), w_nb1(22), scale(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; x_nb1(24), out_nb1(25), res_nb1(26), _pad(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32        s28, s2, 6            ; wg_x * 64
  v_add_nc_u32_e32  v1,  s28, v0          ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32  vcc_lo, s20, v1       ; c < C
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz   .Linkst_exit

  v_mul_lo_u32      v2,  12, v1           ; prev_off = c * 12
  v_mul_lo_u32      v3,  v1, s22          ; w_off = c * w_nb1
  v_lshlrev_b32_e32 v4,  2,  v1           ; col_off = c * 4
  v_lshlrev_b32_e32 v15, 2,  v0           ; tid4 = tid * 4

  ; Load prev[0..2] and weights w[0..3] once
  global_load_b32 v5,  v2, s[6:7]
  global_load_b32 v6,  v2, s[6:7] offset:4
  global_load_b32 v7,  v2, s[6:7] offset:8
  global_load_b32 v8,  v3, s[8:9]
  global_load_b32 v9,  v3, s[8:9] offset:4
  global_load_b32 v10, v3, s[8:9] offset:8
  global_load_b32 v11, v3, s[8:9] offset:12
  s_waitcnt vmcnt(0)
  v_add_f32_e32   v11, 1.0, v11           ; w3 + 1.0f

  ; Stage prev[0..2] into LDS slots 0..2
  ds_store_b32 v15, v5
  ds_store_b32 v15, v6 offset:256
  ds_store_b32 v15, v7 offset:512

  ; Stage x[0..M-1] into LDS slots 3..3+M-1 (8-way batched, 100% safe for in-place dst_out == x)
  s_mov_b32 s30, 0                        ; t = 0
  s_mov_b32 s32, s4                       ; cur_x_lo
  s_mov_b32 s33, s5                       ; cur_x_hi
  s_mov_b32 s31, 768                      ; lds_slot_off = 3 * 256
.Linkst_stage8:
  s_add_u32 s34, s30, 8
  s_cmp_le_u32 s34, s21
  s_cbranch_scc0 .Linkst_stage1
  global_load_b32 v12, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v20, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v21, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v22, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v23, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v24, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v25, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v26, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  v_add_nc_u32_e32 v16, s31, v15
  s_waitcnt vmcnt(0)
  ds_store_b32 v16, v12
  ds_store_b32 v16, v20 offset:256
  ds_store_b32 v16, v21 offset:512
  ds_store_b32 v16, v22 offset:768
  ds_store_b32 v16, v23 offset:1024
  ds_store_b32 v16, v24 offset:1280
  ds_store_b32 v16, v25 offset:1536
  ds_store_b32 v16, v26 offset:1792
  s_add_u32  s31, s31, 2048
  s_add_u32  s30, s30, 8
  s_branch .Linkst_stage8
.Linkst_stage1:
  s_cmp_lt_u32 s30, s21
  s_cbranch_scc0 .Linkst_stage_done
  global_load_b32  v12, v4, s[32:33]
  v_add_nc_u32_e32 v16, s31, v15
  s_waitcnt vmcnt(0)
  ds_store_b32     v16, v12
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  s_add_u32  s31, s31, 256
  s_add_u32  s30, s30, 1
  s_branch .Linkst_stage1
.Linkst_stage_done:
  s_waitcnt lgkmcnt(0)

  s_or_b32  s36, s14, s15                 ; has_res
  s_mov_b32 s30, 0                        ; u = 0
  s_mov_b32 s38, s10                      ; cur_slot_lo
  s_mov_b32 s39, s11                      ; cur_slot_hi

  ; 4-way unrolled main loop: 1 s_load_b128 + 4 overlapped res loads + b64 snapshot stores
.Linkst_lp4:
  s_add_u32 s34, s30, 4
  s_cmp_le_u32 s34, s21
  s_cbranch_scc0 .Linkst_lp

  s_lshl_b32 s31, s30, 2                  ; u * 4 (16B aligned)
  s_load_b128 s[40:43], s[16:17], s31     ; packed taps[u..u+3]
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .Linkst_lp4_nores_ld
  global_load_b32 v13, v4, s[14:15]
  s_add_u32  s14, s14, s26
  s_addc_u32 s15, s15, 0
  global_load_b32 v20, v4, s[14:15]
  s_add_u32  s14, s14, s26
  s_addc_u32 s15, s15, 0
  global_load_b32 v21, v4, s[14:15]
  s_add_u32  s14, s14, s26
  s_addc_u32 s15, s15, 0
  global_load_b32 v22, v4, s[14:15]
  s_add_u32  s14, s14, s26
  s_addc_u32 s15, s15, 0
.Linkst_lp4_nores_ld:
  s_waitcnt lgkmcnt(0)

  ; j = 0 (u + 0, s40 -> v23)
  s_and_b32        s35, s40, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v16, s35, v15
  s_lshr_b32       s35, s40, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v17, s35, v15
  s_lshr_b32       s35, s40, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v18, s35, v15
  s_add_u32        s35, s30, 3
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v19, s35, v15
  ds_load_b32 v5,  v16
  ds_load_b32 v6,  v17
  ds_load_b32 v7,  v18
  ds_load_b32 v12, v19
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v23, v5,  v8
  v_fmac_f32_e32 v23, v6,  v9
  v_fmac_f32_e32 v23, v7,  v10
  v_fmac_f32_e32 v23, v12, v11
  v_mul_f32_e32  v23, s23, v23
  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8
  s_add_u32  s38, s38, s18
  s_addc_u32 s39, s39, s19

  ; j = 1 (u + 1, s41 -> v24)
  s_and_b32        s35, s41, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v16, s35, v15
  s_lshr_b32       s35, s41, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v17, s35, v15
  s_lshr_b32       s35, s41, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v18, s35, v15
  s_add_u32        s35, s30, 4
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v19, s35, v15
  ds_load_b32 v5,  v16
  ds_load_b32 v6,  v17
  ds_load_b32 v7,  v18
  ds_load_b32 v12, v19
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v24, v5,  v8
  v_fmac_f32_e32 v24, v6,  v9
  v_fmac_f32_e32 v24, v7,  v10
  v_fmac_f32_e32 v24, v12, v11
  v_mul_f32_e32  v24, s23, v24
  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8
  s_add_u32  s38, s38, s18
  s_addc_u32 s39, s39, s19

  ; j = 2 (u + 2, s42 -> v25)
  s_and_b32        s35, s42, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v16, s35, v15
  s_lshr_b32       s35, s42, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v17, s35, v15
  s_lshr_b32       s35, s42, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v18, s35, v15
  s_add_u32        s35, s30, 5
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v19, s35, v15
  ds_load_b32 v5,  v16
  ds_load_b32 v6,  v17
  ds_load_b32 v7,  v18
  ds_load_b32 v12, v19
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v25, v5,  v8
  v_fmac_f32_e32 v25, v6,  v9
  v_fmac_f32_e32 v25, v7,  v10
  v_fmac_f32_e32 v25, v12, v11
  v_mul_f32_e32  v25, s23, v25
  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8
  s_add_u32  s38, s38, s18
  s_addc_u32 s39, s39, s19

  ; j = 3 (u + 3, s43 -> v26)
  s_and_b32        s35, s43, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v16, s35, v15
  s_lshr_b32       s35, s43, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v17, s35, v15
  s_lshr_b32       s35, s43, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v18, s35, v15
  s_add_u32        s35, s30, 6
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v19, s35, v15
  ds_load_b32 v5,  v16
  ds_load_b32 v6,  v17
  ds_load_b32 v7,  v18
  ds_load_b32 v12, v19
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v26, v5,  v8
  v_fmac_f32_e32 v26, v6,  v9
  v_fmac_f32_e32 v26, v7,  v10
  v_fmac_f32_e32 v26, v12, v11
  v_mul_f32_e32  v26, s23, v26
  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8
  s_add_u32  s38, s38, s18
  s_addc_u32 s39, s39, s19

  ; Add all 4 residuals (already in flight across all 4 j steps!) & store 4 outputs
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .Linkst_lp4_nores_add
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v23, v23, v13
  v_add_f32_e32 v24, v24, v20
  v_add_f32_e32 v25, v25, v21
  v_add_f32_e32 v26, v26, v22
.Linkst_lp4_nores_add:
  global_store_b32 v4, v23, s[12:13]
  s_add_u32  s12, s12, s25
  s_addc_u32 s13, s13, 0
  global_store_b32 v4, v24, s[12:13]
  s_add_u32  s12, s12, s25
  s_addc_u32 s13, s13, 0
  global_store_b32 v4, v25, s[12:13]
  s_add_u32  s12, s12, s25
  s_addc_u32 s13, s13, 0
  global_store_b32 v4, v26, s[12:13]
  s_add_u32  s12, s12, s25
  s_addc_u32 s13, s13, 0

  s_add_u32 s30, s30, 4
  s_branch .Linkst_lp4

  ; Tail loop for M % 4 != 0
.Linkst_lp:
  s_cmp_lt_u32 s30, s21
  s_cbranch_scc0 .Linkst_exit

  s_lshl_b32 s31, s30, 2                  ; u * 4
  s_load_b32 s34, s[16:17], s31           ; packed taps[u]
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .Linkst_nores_ld
  global_load_b32 v13, v4, s[14:15]
.Linkst_nores_ld:
  s_waitcnt lgkmcnt(0)

  ; Branchless LDS gather of t0, t1, t2, t3=(u+3)
  s_and_b32        s35, s34, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v16, s35, v15
  s_lshr_b32       s35, s34, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v17, s35, v15
  s_lshr_b32       s35, s34, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v18, s35, v15
  s_add_u32        s35, s30, 3
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v19, s35, v15

  ds_load_b32 v5,  v16
  ds_load_b32 v6,  v17
  ds_load_b32 v7,  v18
  ds_load_b32 v12, v19
  s_waitcnt lgkmcnt(0)

  v_mul_f32_e32  v14, v5,  v8
  v_fmac_f32_e32 v14, v6,  v9
  v_fmac_f32_e32 v14, v7,  v10
  v_fmac_f32_e32 v14, v12, v11
  v_mul_f32_e32  v14, s23, v14
  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8
  s_cmp_eq_u32 s36, 0
  s_cbranch_scc1 .Linkst_nores_add
  s_waitcnt vmcnt(0)
  v_add_f32_e32  v14, v14, v13
.Linkst_nores_add:
  global_store_b32 v4, v14, s[12:13]

  s_add_u32  s12, s12, s25                ; dst_out += out_nb1
  s_addc_u32 s13, s13, 0
  s_add_u32  s14, s14, s26                ; res += res_nb1
  s_addc_u32 s15, s15, 0
  s_add_u32  s38, s38, s18                ; slot += slot_stride
  s_addc_u32 s39, s39, s19
  s_add_u32  s30, s30, 1
  s_branch .Linkst_lp
.Linkst_exit:
  s_endpgm
.end_kernel

; =========================================================================
; 19. inkling_dsconv_tree_d3_mN_f32: Tree-causal dynamic ShortConv (d_conv=3, M=1..64)
;     LDS-cached [prev(0..2), x(3..3+M-1)] -> branchless tap lookup, 100% in-place safe
;     + 8-way batched x staging + 2-way unrolled tap/dyn pipelining + b64 snapshot stores
;     grid = { ceil(C/64), 1, 1 }, wg = { 64, 1, 1 }, lds = 17152 (67 * 64 * 4)
; =========================================================================
.kernel inkling_dsconv_tree_d3_mN_f32
  .workgroup_id x
  .vgprs 32
  .sgprs 48
  .lds 17152
  .kernarg_size 96
  .max_workgroup_size 64
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x_va(4:5), prev_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va(8:9), dyn_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_state_va(12:13), dst_out_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; taps_va(16:17), slot_stride(18:19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; C(20), M(21), w_nb1(22), scale(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; x_nb1(24), out_nb1(25), dyn_nb2(26), hd_shift(27)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32        s28, s2, 6
  v_add_nc_u32_e32  v1,  s28, v0          ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32  vcc_lo, s20, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz   .Linkdst_exit

  v_mul_lo_u32      v2,  12, v1           ; prev_off = c * 12
  v_mul_lo_u32      v3,  v1, s22          ; w_off = c * w_nb1
  v_lshlrev_b32_e32 v4,  2,  v1           ; col_off = c * 4
  v_lshrrev_b32_e32 v15, s27, v1          ; h = c >> hd_shift
  v_lshlrev_b32_e32 v15, 4,  v15          ; dyn_off = h * 16
  v_lshlrev_b32_e32 v24, 2,  v0           ; tid4 = tid * 4

  global_load_b32 v5,  v2, s[6:7]
  global_load_b32 v6,  v2, s[6:7] offset:4
  global_load_b32 v7,  v2, s[6:7] offset:8
  global_load_b32 v8,  v3, s[8:9]
  global_load_b32 v9,  v3, s[8:9] offset:4
  global_load_b32 v10, v3, s[8:9] offset:8
  global_load_b32 v11, v3, s[8:9] offset:12
  s_waitcnt vmcnt(0)
  v_add_f32_e32   v11, 1.0, v11

  ds_store_b32 v24, v5
  ds_store_b32 v24, v6 offset:256
  ds_store_b32 v24, v7 offset:512

  ; 8-way batched x staging into LDS
  s_mov_b32 s30, 0
  s_mov_b32 s32, s4
  s_mov_b32 s33, s5
  s_mov_b32 s31, 768
.Linkdst_stage8:
  s_add_u32 s34, s30, 8
  s_cmp_le_u32 s34, s21
  s_cbranch_scc0 .Linkdst_stage1
  global_load_b32 v12, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v16, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v17, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v18, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v19, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v20, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v21, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  global_load_b32 v22, v4, s[32:33]
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  v_add_nc_u32_e32 v25, s31, v24
  s_waitcnt vmcnt(0)
  ds_store_b32 v25, v12
  ds_store_b32 v25, v16 offset:256
  ds_store_b32 v25, v17 offset:512
  ds_store_b32 v25, v18 offset:768
  ds_store_b32 v25, v19 offset:1024
  ds_store_b32 v25, v20 offset:1280
  ds_store_b32 v25, v21 offset:1536
  ds_store_b32 v25, v22 offset:1792
  s_add_u32  s31, s31, 2048
  s_add_u32  s30, s30, 8
  s_branch .Linkdst_stage8
.Linkdst_stage1:
  s_cmp_lt_u32 s30, s21
  s_cbranch_scc0 .Linkdst_stage_done
  global_load_b32  v12, v4, s[32:33]
  v_add_nc_u32_e32 v25, s31, v24
  s_waitcnt vmcnt(0)
  ds_store_b32     v25, v12
  s_add_u32  s32, s32, s24
  s_addc_u32 s33, s33, 0
  s_add_u32  s31, s31, 256
  s_add_u32  s30, s30, 1
  s_branch .Linkdst_stage1
.Linkdst_stage_done:
  s_waitcnt lgkmcnt(0)

  s_mov_b32 s30, 0                        ; u = 0
  s_mov_b32 s38, s12                      ; cur_slot_lo
  s_mov_b32 s39, s13                      ; cur_slot_hi

  ; 2-way unrolled main loop: 1 s_load_b64 + 2 overlapped dyn global_load_b128 + b64 snapshot stores
.Linkdst_lp2:
  s_add_u32 s34, s30, 2
  s_cmp_le_u32 s34, s21
  s_cbranch_scc0 .Linkdst_lp

  s_lshl_b32 s31, s30, 2                  ; u * 4 (8B aligned)
  s_load_b64 s[40:41], s[16:17], s31      ; taps[u], taps[u+1]
  global_load_b128 v[16:19], v15, s[10:11] ; dyn[0..3, h, u]
  s_add_u32  s10, s10, s26
  s_addc_u32 s11, s11, 0
  global_load_b128 v[28:31], v15, s[10:11] ; dyn[0..3, h, u+1]
  s_add_u32  s10, s10, s26
  s_addc_u32 s11, s11, 0
  s_waitcnt lgkmcnt(0)

  ; j = 0 (u + 0, s40, dyn v[16:19])
  s_and_b32        s35, s40, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v25, s35, v24
  s_lshr_b32       s35, s40, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v26, s35, v24
  s_lshr_b32       s35, s40, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v27, s35, v24
  s_add_u32        s35, s30, 3
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v13, s35, v24
  ds_load_b32 v5,  v25
  ds_load_b32 v6,  v26
  ds_load_b32 v7,  v27
  ds_load_b32 v12, v13
  s_waitcnt lgkmcnt(0) vmcnt(0)

  v_add_f32_e32  v20, v8,  v19
  v_add_f32_e32  v21, v9,  v18
  v_add_f32_e32  v22, v10, v17
  v_add_f32_e32  v23, v11, v16
  v_mul_f32_e32  v14, v5,  v20
  v_fmac_f32_e32 v14, v6,  v21
  v_fmac_f32_e32 v14, v7,  v22
  v_fmac_f32_e32 v14, v12, v23
  v_mul_f32_e32  v14, s23, v14
  global_store_b32 v4, v14, s[14:15]
  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8
  s_add_u32  s14, s14, s25
  s_addc_u32 s15, s15, 0
  s_add_u32  s38, s38, s18
  s_addc_u32 s39, s39, s19

  ; j = 1 (u + 1, s41, dyn v[28:31] already loaded!)
  s_and_b32        s35, s41, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v25, s35, v24
  s_lshr_b32       s35, s41, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v26, s35, v24
  s_lshr_b32       s35, s41, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v27, s35, v24
  s_add_u32        s35, s30, 4
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v13, s35, v24
  ds_load_b32 v5,  v25
  ds_load_b32 v6,  v26
  ds_load_b32 v7,  v27
  ds_load_b32 v12, v13
  s_waitcnt lgkmcnt(0)

  v_add_f32_e32  v20, v8,  v31
  v_add_f32_e32  v21, v9,  v30
  v_add_f32_e32  v22, v10, v29
  v_add_f32_e32  v23, v11, v28
  v_mul_f32_e32  v14, v5,  v20
  v_fmac_f32_e32 v14, v6,  v21
  v_fmac_f32_e32 v14, v7,  v22
  v_fmac_f32_e32 v14, v12, v23
  v_mul_f32_e32  v14, s23, v14
  global_store_b32 v4, v14, s[14:15]
  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8
  s_add_u32  s14, s14, s25
  s_addc_u32 s15, s15, 0
  s_add_u32  s38, s38, s18
  s_addc_u32 s39, s39, s19

  s_add_u32 s30, s30, 2
  s_branch .Linkdst_lp2

  ; Tail loop for odd M
.Linkdst_lp:
  s_cmp_lt_u32 s30, s21
  s_cbranch_scc0 .Linkdst_exit

  s_lshl_b32 s31, s30, 2
  s_load_b32 s34, s[16:17], s31
  global_load_b128 v[16:19], v15, s[10:11] ; dyn[0..3, h, u]
  s_waitcnt lgkmcnt(0)

  s_and_b32        s35, s34, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v25, s35, v24
  s_lshr_b32       s35, s34, 8
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v26, s35, v24
  s_lshr_b32       s35, s34, 16
  s_and_b32        s35, s35, 0xff
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v27, s35, v24
  s_add_u32        s35, s30, 3
  s_lshl_b32       s35, s35, 8
  v_add_nc_u32_e32 v13, s35, v24

  ds_load_b32 v5,  v25
  ds_load_b32 v6,  v26
  ds_load_b32 v7,  v27
  ds_load_b32 v12, v13
  s_waitcnt lgkmcnt(0) vmcnt(0)

  v_add_f32_e32  v20, v8,  v19            ; w0 + dyn[3]
  v_add_f32_e32  v21, v9,  v18            ; w1 + dyn[2]
  v_add_f32_e32  v22, v10, v17            ; w2 + dyn[1]
  v_add_f32_e32  v23, v11, v16            ; w3 + 1 + dyn[0]
  v_mul_f32_e32  v14, v5,  v20
  v_fmac_f32_e32 v14, v6,  v21
  v_fmac_f32_e32 v14, v7,  v22
  v_fmac_f32_e32 v14, v12, v23
  v_mul_f32_e32  v14, s23, v14
  global_store_b32 v4, v14, s[14:15]

  global_store_b64 v2, v[6:7], s[38:39]
  global_store_b32 v2, v12,    s[38:39] offset:8

  s_add_u32  s14, s14, s25                ; dst_out += out_nb1
  s_addc_u32 s15, s15, 0
  s_add_u32  s10, s10, s26                ; dyn += dyn_nb2
  s_addc_u32 s11, s11, 0
  s_add_u32  s38, s38, s18                ; slot += slot_stride
  s_addc_u32 s39, s39, s19
  s_add_u32  s30, s30, 1
  s_branch .Linkdst_lp
.Linkdst_exit:
  s_endpgm
.end_kernel
)ASM";
}

} // namespace ggml_kiln
