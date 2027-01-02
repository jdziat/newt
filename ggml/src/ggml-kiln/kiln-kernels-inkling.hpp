#pragma once

// Cross-architecture (GFX11 Strix Halo Wave32 + GFX9 CDNA3 lowered) mega-fusion kernels
// for Inkling-2-Mini (and general small-ne0 strided copies):
//   1. cpy_small0_f32            : 64-row/WG fast copy for ne0 <= 16, ne1 >= 64 (fixes 143ms cpy_2d!)
//   2. inkling_situ_f32          : fused 9-op SITU MoE activation (beta*tanh(g/beta)*sig(g)*lb*tanh(u/lb))
//   3. inkling_clip_f32          : fused [MUL(scale)] + L2_NORM(thresh) + SCALE(thresh) [+ MUL(tau)]
//   4. inkling_rel_bias_f32      : fused PAD(rel_bias,0,1) @ Rcur - sinks (n_rel=16 scalar broadcast)
//   5. inkling_sconv_m_f32       : multi-token (M=1..512) ShortConv + state update + scale [+ residual add]
//   6. inkling_mix_scores_f32    : fused mix() [REPEAT] + MUL_MAT + SOFT_MAX_EXT (0 repeat, 0 scratch)
//   7. inkling_mix_apply_f32     : fused mix() TRANSPOSE + CONT + MUL_MAT (0 transpose, 0 cpy_2d!)
//   8. inkling_ctrl_down_f32     : fused control() CONCAT + RMS_NORM + MUL_MAT(ctrl_down) via dot linearity
//   9. inkling_ctrl_apply_f32    : fused control() gain/forget GEMMs + 2x TANH + (1-f)*cur + g*msg
//  10. inkling_moe_route_sig_f32 : Wave32 GFX11 Sigmoid+TopK+Norm+Scale MoE router (Strix Halo!)

#include <cstdint>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_cpy_small0_t {
    uint64_t src_va;  // 0x00
    uint64_t dst_va;  // 0x08
    uint32_t ne0;     // 0x10 (1..16)
    uint32_t ne1;     // 0x14
    uint32_t ne2;     // 0x18 (0 if 3D only, else ne2 for 4D z-split)
    uint32_t nb00;    // 0x1C
    uint32_t nb01;    // 0x20
    uint32_t nb02;    // 0x24
    uint32_t nb03;    // 0x28
    uint32_t nb0;     // 0x2C
    uint32_t nb1;     // 0x30
    uint32_t nb2;     // 0x34
    uint32_t nb3;     // 0x38
    uint32_t pad;     // 0x3C
};
static_assert(sizeof(ka_cpy_small0_t) == 64, "ka_cpy_small0_t size");

struct alignas(8) ka_inkling_situ_t {
    uint64_t gate_va;   // 0x00
    uint64_t up_va;     // 0x08
    uint64_t dst_va;    // 0x10
    uint32_t n_ff;      // 0x18
    uint32_t g_nb1;     // 0x1C
    uint32_t g_nb2;     // 0x20
    uint32_t u_nb1;     // 0x24
    uint32_t u_nb2;     // 0x28
    uint32_t d_nb1;     // 0x2C
    uint32_t d_nb2;     // 0x30
    float    inv_beta;  // 0x34 (1/beta)
    float    beta;      // 0x38
    float    inv_lb;    // 0x3C (1/lb, or 0 if lb <= 0)
    float    lb;        // 0x40 (or 0 if lb <= 0)
    uint32_t pad;       // 0x44
};
static_assert(sizeof(ka_inkling_situ_t) == 72, "ka_inkling_situ_t size");

struct alignas(8) ka_inkling_clip_t {
    uint64_t src_va;    // 0x00 [D, H, T]
    uint64_t scale_va;  // 0x08 [D, H] (optional, flags & 1)
    uint64_t tau_va;    // 0x10 [1, 1, T] (optional, flags & 2)
    uint64_t dst_va;    // 0x18 [D, H, T]
    uint32_t D;         // 0x20 (e.g. 128 or 16)
    uint32_t s_nb1;     // 0x24 src->nb[1]
    uint32_t s_nb2;     // 0x28 src->nb[2]
    uint32_t sc_nb1;    // 0x2C scale->nb[1]
    uint32_t d_nb1;     // 0x30 dst->nb[1]
    uint32_t d_nb2;     // 0x34 dst->nb[2]
    float    thresh;    // 0x38
    uint32_t flags;     // 0x3C bit0=has_scale, bit1=has_tau
};
static_assert(sizeof(ka_inkling_clip_t) == 64, "ka_inkling_clip_t size");

struct alignas(8) ka_inkling_rel_bias_t {
    uint64_t bias_va;   // 0x00 attn_rel_bias [16, E] F32
    uint64_t rcur_va;   // 0x08 Rcur [16, H, T] F32 (clipped or raw if flags & 4)
    uint64_t sinks_va;  // 0x10 sinks [1, H, T] F32
    uint64_t dst_va;    // 0x18 bias_out [E+1, H, T] F32
    uint32_t E;         // 0x20 n_extent (e.g. 1024)
    uint32_t b_nb1;     // 0x24 attn_rel_bias->nb[1] (64)
    uint32_t r_nb1;     // 0x28 Rcur->nb[1]
    uint32_t r_nb2;     // 0x2C Rcur->nb[2]
    uint32_t sk_nb1;    // 0x30 sinks->nb[1]
    uint32_t sk_nb2;    // 0x34 sinks->nb[2]
    uint32_t d_nb1;     // 0x38 dst->nb[1]
    uint32_t d_nb2;     // 0x3C dst->nb[2]
    uint64_t scale_va;  // 0x40 optional attn_rel_clip [16, H] F32 (flags & 1)
    uint64_t tau_va;    // 0x48 optional tau [1, 1, T] F32 (flags & 2)
    uint32_t sc_nb1;    // 0x50 scale->nb[1]
    float    thresh;    // 0x54 f_relative_clip
    uint32_t flags;     // 0x58 bit0=has_scale, bit1=has_tau, bit2=inline_clip
    uint32_t pad;       // 0x5C
};
static_assert(sizeof(ka_inkling_rel_bias_t) == 96, "ka_inkling_rel_bias_t size");

struct alignas(8) ka_inkling_sconv_m_t {
    uint64_t x_va;          // 0x00 [C, T] F32
    uint64_t prev_va;       // 0x08 [d_conv, C] F32
    uint64_t w_va;          // 0x10 [d_conv+1, C] F32
    uint64_t dst_state_va;  // 0x18 [d_conv, C] F32
    uint64_t dst_out_va;    // 0x20 [C, T] F32
    uint64_t res_va;        // 0x28 [C, T] F32 (optional, flags & 1)
    uint32_t C;             // 0x30
    uint32_t T;             // 0x34
    uint32_t d_conv;        // 0x38 (1..4)
    uint32_t x_nb1;         // 0x3C
    uint32_t w_nb1;         // 0x40
    uint32_t dst_nb1;       // 0x44
    uint32_t res_nb1;       // 0x48
    float    scale;         // 0x4C
    uint32_t flags;         // 0x50 bit0=has_res, bit1=rev_inplace
    uint32_t n_slots;       // 0x54 rollback slot count (1 for CPY, Kw for SET_ROWS)
    uint32_t slot_stride;   // 0x58 byte stride between rollback slots (slots->nb[1])
    uint32_t pad2;          // 0x5C
};
static_assert(sizeof(ka_inkling_sconv_m_t) == 96, "ka_inkling_sconv_m_t size");

struct alignas(8) ka_inkling_mix_t {
    uint64_t states_va;  // 0x00 [D, K_tot, T] F32
    uint64_t query_va;   // 0x08 [D, n_q] F32 (scores) or unused (apply)
    uint64_t probs_va;   // 0x10 [K_tot, n_q, T] F32
    uint64_t dst_va;     // 0x18 [n_q, D, T] F32 (apply)
    uint32_t D;          // 0x20
    uint32_t K_tot;      // 0x24 (1..16)
    uint32_t n_q;        // 0x28 (1..8)
    uint32_t st_nb1;     // 0x2C states->nb[1]
    uint32_t st_nb2;     // 0x30 states->nb[2]
    uint32_t q_nb1;      // 0x34 query->nb[1]
    uint32_t p_nb1;      // 0x38 probs->nb[1]
    uint32_t p_nb2;      // 0x3C probs->nb[2]
    uint32_t d_nb1;      // 0x40 dst->nb[1]
    uint32_t d_nb2;      // 0x44 dst->nb[2]
    float    scale;      // 0x48 1/sqrt(D)
    uint32_t pad;        // 0x4C
};
static_assert(sizeof(ka_inkling_mix_t) == 80, "ka_inkling_mix_t size");

struct alignas(8) ka_inkling_ctrl_down_t {
    uint64_t w_va;      // 0x00 ctrl_down [2*D, R] F32
    uint64_t cur_va;    // 0x08 cur [D, T] F32
    uint64_t msg_va;    // 0x10 msg (base + ctrl*4 if strided) F32
    uint64_t dst_va;    // 0x18 h [R, T] F32
    uint32_t D;         // 0x20
    uint32_t R;         // 0x24
    uint32_t w_nb1;     // 0x28 (2*D*4)
    uint32_t cur_nb1;   // 0x2C
    uint32_t msg_nb0;   // 0x30 (4 if contiguous, else messages->nb[1])
    uint32_t msg_nb1;   // 0x34 (D*4 if contiguous, else messages->nb[2])
    uint32_t dst_nb1;   // 0x38
    float    eps;       // 0x3C (1e-6f)
    float    inv_D;     // 0x40 (1.0f / D)
    uint32_t pad;       // 0x44
};
static_assert(sizeof(ka_inkling_ctrl_down_t) == 72, "ka_inkling_ctrl_down_t size");

struct alignas(8) ka_inkling_ctrl_apply_t {
    uint64_t h_va;      // 0x00 h [R=64, T] F32
    uint64_t wg_va;     // 0x08 ctrl_gain [64, D] F32
    uint64_t wf_va;     // 0x10 ctrl_forget [64, D] F32
    uint64_t cur_va;    // 0x18 cur [D, T] F32
    uint64_t msg_va;    // 0x20 msg F32
    uint64_t dst_va;    // 0x28 out [D, T] F32
    uint32_t D;         // 0x30
    uint32_t h_nb1;     // 0x34
    uint32_t wg_nb1;    // 0x38
    uint32_t wf_nb1;    // 0x3C
    uint32_t cur_nb1;   // 0x40
    uint32_t msg_nb0;   // 0x44
    uint32_t msg_nb1;   // 0x48
    uint32_t dst_nb1;   // 0x4C
};
static_assert(sizeof(ka_inkling_ctrl_apply_t) == 80, "ka_inkling_ctrl_apply_t size");

struct alignas(8) ka_inkling_moe_route_sig_t {
    uint64_t logits_va;  // 0x00 [E, T] F32
    uint64_t ids_va;     // 0x08 [K, T] I32
    uint64_t weights_va; // 0x10 [K, T] F32
    uint64_t bias_va;    // 0x18 [E] F32 (optional, flags & 4)
    uint32_t E;          // 0x20 (1..256)
    uint32_t K;          // 0x24 (1..16)
    uint32_t ids_nb1;    // 0x28
    uint32_t logits_nb1; // 0x2C
    float    eps;        // 0x30 (1e-20f)
    float    scale;      // 0x34 (8.0f)
    uint32_t flags;      // 0x38 bit0=norm_w, bit1=use_clamp (else +eps), bit2=has_bias, bit3=bias_on_logits
    float    clamp_max;  // 0x3C
};
static_assert(sizeof(ka_inkling_moe_route_sig_t) == 64, "ka_inkling_moe_route_sig_t size");

struct alignas(8) ka_inkling_moe_route_sig_spec_t {
    uint64_t logits_va;   // 0x00 [E, T] F32
    uint64_t ids_va;      // 0x08 [K, T] I32
    uint64_t weights_va;  // 0x10 [K, T] F32
    uint64_t bias_va;     // 0x18 [E] F32 (optional, flags & 4)
    uint32_t E;           // 0x20 (1..256)
    uint32_t K;           // 0x24 (1..16)
    uint32_t T;           // 0x28 (>= 1)
    uint32_t budget;      // 0x2C (B)
    uint32_t n_protected; // 0x30 (P)
    uint32_t ids_nb1;     // 0x34
    uint32_t logits_nb1;  // 0x38
    float    eps;         // 0x3C
    float    scale;       // 0x40
    uint32_t flags;       // 0x44 bit0=norm_w, bit1=use_clamp, bit2=has_bias, bit3=bias_on_logits
    float    clamp_max;   // 0x48
    uint32_t pad;         // 0x4C
};
static_assert(sizeof(ka_inkling_moe_route_sig_spec_t) == 80, "ka_inkling_moe_route_sig_spec_t size");

struct alignas(8) ka_inkling_ctrl_combine_t {
    uint64_t cur_va;    // 0x00 [D, T] F32
    uint64_t msg_va;    // 0x08 strided msg F32
    uint64_t fg_va;     // 0x10 [D, T] F32 (pre-tanh forget)
    uint64_t gn_va;     // 0x18 [D, T] F32 (pre-tanh gain)
    uint64_t dst_va;    // 0x20 [D, T] F32
    uint32_t D;         // 0x28
    uint32_t cur_nb1;   // 0x2C
    uint32_t msg_nb0;   // 0x30
    uint32_t msg_nb1;   // 0x34
    uint32_t fg_nb1;    // 0x38
    uint32_t gn_nb1;    // 0x3C
    uint32_t dst_nb1;   // 0x40
    uint32_t pad;       // 0x44
};
static_assert(sizeof(ka_inkling_ctrl_combine_t) == 72, "ka_inkling_ctrl_combine_t size");

struct alignas(8) ka_inkling_ctrl_prep_t {
    uint64_t cur_va;    // 0x00 [D, T] F32
    uint64_t msg_va;    // 0x08 strided msg F32
    uint64_t dst_va;    // 0x10 [D, 2, T] F32 (rn_n / rsh_n)
    uint32_t D;         // 0x18 (multiple of 4)
    uint32_t cur_nb1;   // 0x1C
    uint32_t msg_nb0;   // 0x20
    uint32_t msg_nb1;   // 0x24
    uint32_t dst_nb1;   // 0x28 (D*4)
    uint32_t dst_nb2;   // 0x2C (2*D*4)
    float    eps;       // 0x30
    float    inv_D;     // 0x34
    uint32_t pad0;      // 0x38
    uint32_t pad1;      // 0x3C
};
static_assert(sizeof(ka_inkling_ctrl_prep_t) == 64, "ka_inkling_ctrl_prep_t size");

struct alignas(8) ka_inkling_dsconv_t {
    uint64_t x_va;          // 0x00 [C, T] F32
    uint64_t prev_va;       // 0x08 [d_conv, C] F32
    uint64_t w_va;          // 0x10 static weight F32
    uint64_t dyn_va;        // 0x18 dynamic taps [d_conv+1, H, T] F32
    uint64_t dst_state_va;  // 0x20 [d_conv, C] F32
    uint64_t dst_out_va;    // 0x28 [C, T] F32
    uint32_t C;             // 0x30
    uint32_t T;             // 0x34
    uint32_t d_conv;        // 0x38 (1..4)
    uint32_t hd_shift;      // 0x3C log2(head_dim), e.g. 7 for hd=128
    uint32_t x_nb1;         // 0x40
    uint32_t w_nb1;         // 0x44
    uint32_t dyn_nb1;       // 0x48 (d_conv+1)*4
    uint32_t dyn_nb2;       // 0x4C H*(d_conv+1)*4
    uint32_t dst_nb1;       // 0x50
    float    scale;         // 0x54 1/sqrt(2*(d_conv+1)+1)
    uint32_t flags;         // 0x58 bit0=legacy_w_layout ([C, n_conv] instead of [n_conv, C])
    uint32_t n_slots;       // 0x5C rollback slot count (1 for CPY, Kw for SET_ROWS)
    uint32_t slot_stride;   // 0x60 byte stride between rollback slots (slots->nb[1])
    uint32_t pad2;          // 0x64
};
static_assert(sizeof(ka_inkling_dsconv_t) == 104, "ka_inkling_dsconv_t size");

struct alignas(8) ka_inkling_mix_1k_t {
    uint64_t blocks_va;  // 0x00 [D, n_b, T] F32 (or 0 if n_b==0)
    uint64_t cur_va;     // 0x08 [D, T] F32 (raw cur if flags&2, already-normed cur if flags&4)
    uint64_t query_va;   // 0x10 [D, n_q] F32
    uint64_t norm_w_va;  // 0x18 [D] F32 (optional, flags&1 && n_q==1)
    uint64_t dst_va;     // 0x20 [n_q, D, T] F32
    uint32_t D;          // 0x28 (multiple of 4)
    uint32_t n_b;        // 0x2C (0..14)
    uint32_t n_q;        // 0x30 (1..4)
    uint32_t flags;      // 0x34 bit0=has_out_norm, bit1=norm_cur_inline, bit2=cur_already_normed
    uint32_t b_nb1;      // 0x38 blocks->nb[1]
    uint32_t b_nb2;      // 0x3C blocks->nb[2]
    uint32_t c_nb1;      // 0x40 cur->nb[1]
    uint32_t q_nb1;      // 0x44 query->nb[1]
    uint32_t d_nb1;      // 0x48 dst->nb[1]
    uint32_t d_nb2;      // 0x4C dst->nb[2]
    float    scale;      // 0x50 1/sqrt(D)
    float    eps_cur;    // 0x54 1e-6f
    float    eps_out;    // 0x58 rms_eps for trailing norm
    float    inv_D;      // 0x5C 1.0f / D
};
static_assert(sizeof(ka_inkling_mix_1k_t) == 96, "ka_inkling_mix_1k_t size");

struct alignas(8) ka_inkling_wsum_sconv_bs1_t {
    uint64_t exps_va;      // 0x00 [C, n_used, T] F32
    uint64_t ew_va;        // 0x08 [n_used, T] F32
    uint64_t prev_va;      // 0x10 [d_conv, C] F32
    uint64_t cw_va;        // 0x18 [d_conv+1, C] F32
    uint64_t dst_state_va; // 0x20 [d_conv, C] or [d_conv, K_rb, C] F32
    uint64_t dst_out_va;   // 0x28 [C, T] F32
    uint64_t res_va;       // 0x30 [C, T] F32 (optional, flags & 1)
    uint32_t C;            // 0x38
    uint32_t n_used;       // 0x3C (1..16)
    uint32_t d_conv;       // 0x40 (1..4)
    uint32_t T;            // 0x44 (1..8)
    uint32_t e_nb1;        // 0x48 exps->nb[1]
    uint32_t e_nb2;        // 0x4C exps->nb[2]
    uint32_t ew_nb1;       // 0x50 ew->nb[1]
    uint32_t cw_nb1;       // 0x54 cw->nb[1]
    uint32_t dst_nb1;      // 0x58 dst_out->nb[1]
    uint32_t res_nb1;      // 0x5C res->nb[1]
    float    scale;        // 0x60
    uint32_t flags;        // 0x64 bit0=has_res
    uint32_t n_slots;      // 0x68 rollback slot count (1 for CPY, Kw for SET_ROWS)
    uint32_t slot_stride;  // 0x6C byte stride between rollback slots (dst_slice->nb[1])
};
static_assert(sizeof(ka_inkling_wsum_sconv_bs1_t) == 112, "ka_inkling_wsum_sconv_bs1_t size");

struct alignas(8) ka_dspark_argmax_prob_t {
    uint64_t logits_va; // 0x00 [V, B] F32
    uint64_t prev_va;   // 0x08 [B] I32
    uint64_t packed_va; // 0x10 [D, B] F32
    uint32_t V;         // 0x18 vocab size
    uint32_t D;         // 0x1C n_embd (>= 2)
    uint32_t l_nb1;     // 0x20 logits->nb[1]
    uint32_t p_nb1;     // 0x24 packed->nb[1]
};
static_assert(sizeof(ka_dspark_argmax_prob_t) == 40, "ka_dspark_argmax_prob_t size");

struct alignas(8) ka_argmax_p1_t {
    uint64_t src_va;      // 0x00 [ne0, nrows] F32
    uint64_t part_val_va; // 0x08 [n_tiles, nrows] F32 (unused if n_tiles==1 && !write_max)
    uint64_t part_idx_va; // 0x10 [n_tiles, nrows] I32 (or dst_idx_va directly if n_tiles==1)
    uint32_t ne0;         // 0x18
    uint32_t src_nb1;     // 0x1C
    uint32_t n_tiles;     // 0x20 (1..64)
    uint32_t chunk;       // 0x24 aligned to 4
};
static_assert(sizeof(ka_argmax_p1_t) == 40, "ka_argmax_p1_t size");

struct alignas(8) ka_argmax_p2_t {
    uint64_t part_val_va; // 0x00 [n_tiles, nrows] F32
    uint64_t part_idx_va; // 0x08 [n_tiles, nrows] I32
    uint64_t dst_idx_va;  // 0x10 [nrows] I32
    uint64_t dst_max_va;  // 0x18 [nrows] F32 (optional, flags & 1)
    uint32_t n_tiles;     // 0x20 (1..64)
    uint32_t flags;       // 0x24 bit0=write_dst_max
};
static_assert(sizeof(ka_argmax_p2_t) == 40, "ka_argmax_p2_t size");

struct alignas(8) ka_dspark_sumexp_p1_t {
    uint64_t src_va;      // 0x00 [ne0, nrows] F32
    uint64_t gmax_va;     // 0x08 [nrows] F32
    uint64_t part_sum_va; // 0x10 [n_tiles, nrows] F32
    uint32_t ne0;         // 0x18
    uint32_t src_nb1;     // 0x1C
    uint32_t n_tiles;     // 0x20 (1..64)
    uint32_t chunk;       // 0x24 aligned to 4
};
static_assert(sizeof(ka_dspark_sumexp_p1_t) == 40, "ka_dspark_sumexp_p1_t size");

struct alignas(8) ka_dspark_sumexp_p2_t {
    uint64_t part_sum_va; // 0x00 [n_tiles, nrows] F32
    uint64_t dst_idx_va;  // 0x08 [nrows] I32
    uint64_t packed_va;   // 0x10 [D, nrows] F32
    uint32_t n_tiles;     // 0x18 (1..64)
    uint32_t D;           // 0x1C (>= 2)
    uint32_t p_nb1;       // 0x20 packed->nb[1]
    uint32_t pad;         // 0x24
};
static_assert(sizeof(ka_dspark_sumexp_p2_t) == 40, "ka_dspark_sumexp_p2_t size");

inline void emit_w32_argmax_bfly(std::string & s, int st1, int st2, int st3) {
    // Wave32 exact tie-breaking argmax butterfly on (v4 = val, v5 = idx, 0xffffffff = empty),
    // clobbering v9, v10 and scalar temps st1, st2, st3. All 32 lanes get the identical winner.
    // 4x 1-cycle DPP (quad_perm + row_half_mirror + row_mirror) + 1x ds_swizzle (5x fewer lgkmcnt stalls!)
    static const char * dpp_ops[4] = {
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_half_mirror row_mask:0xf bank_mask:0xf",
        "row_mirror row_mask:0xf bank_mask:0xf",
    };
    char buf[1024];
    for (int m = 0; m < 5; ++m) {
        if (m < 4) {
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_dpp     v9,  v4 %s\n"
                "  v_mov_b32_dpp     v10, v5 %s\n",
                dpp_ops[m], dpp_ops[m]);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  ds_swizzle_b32    v9,  v4 offset:0x401f\n"
                "  ds_swizzle_b32    v10, v5 offset:0x401f\n"
                "  s_waitcnt lgkmcnt(0)\n");
        }
        s += buf;
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_ne_u32_e32  vcc_lo, 0xffffffff, v10\n"
            "  s_mov_b32         s%d, vcc_lo\n"
            "  v_cmp_eq_u32_e32  vcc_lo, 0xffffffff, v5\n"
            "  s_mov_b32         s%d, vcc_lo\n"
            "  v_cmp_gt_f32_e32  vcc_lo, v9, v4\n"
            "  s_or_b32          s%d, s%d, vcc_lo\n"
            "  v_cmp_eq_f32_e32  vcc_lo, v9, v4\n"
            "  s_mov_b32         s%d, vcc_lo\n"
            "  v_cmp_lt_u32_e32  vcc_lo, v10, v5\n"
            "  s_and_b32         s%d, s%d, vcc_lo\n"
            "  s_or_b32          s%d, s%d, s%d\n"
            "  s_and_b32         vcc_lo, s%d, s%d\n"
            "  v_cndmask_b32_e32 v4, v4, v9,  vcc_lo\n"
            "  v_cndmask_b32_e32 v5, v5, v10, vcc_lo\n",
            st1, st2, st2, st2, st3, st3, st3, st2, st2, st3, st1, st2);
        s += buf;
    }
}

inline void emit_reg4_local_max(std::string & s, int st1, int st2) {
    // Compute local best (v4 = val, v5 = idx) across register-resident v16..v19 (e_c = v0 + 32*c).
    // Invalid or already-picked experts hold NaN (0xffc00000).
    s += "  v_mov_b32_e32 v4, 0xff800000\n"
         "  v_mov_b32_e32 v5, 0xffffffff\n";
    char buf[512];
    for (int c = 0; c < 4; ++c) {
        const int vr = 16 + c;
        if (c == 0) {
            s += "  v_mov_b32_e32 v1, v0\n";
        } else {
            std::snprintf(buf, sizeof(buf), "  v_add_nc_u32_e32 v1, %d, v0\n", c * 32);
            s += buf;
        }
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_eq_f32_e32  vcc_lo, v%d, v%d\n"
            "  s_mov_b32         s%d, vcc_lo\n"
            "  v_cmp_gt_f32_e32  vcc_lo, v%d, v4\n"
            "  s_mov_b32         s%d, vcc_lo\n"
            "  v_cmp_eq_u32_e32  vcc_lo, 0xffffffff, v5\n"
            "  s_or_b32          s%d, s%d, vcc_lo\n"
            "  s_and_b32         vcc_lo, s%d, s%d\n"
            "  v_cndmask_b32_e32 v4, v4, v%d, vcc_lo\n"
            "  v_cndmask_b32_e32 v5, v5, v1,  vcc_lo\n",
            vr, vr, st1, vr, st2, st2, st2, st1, st2, vr);
        s += buf;
    }
}

inline void emit_reg4_mask_winner(std::string & s, bool set_bit_v28, bool extract_prob_v11) {
    // Mask winning expert v5 out of v16..v19 (set to NaN).
    // Optionally set bit (1<<c) in v28, or extract matching prob v[20+c] into v11 (and v12=1 on winner lane).
    s += "  v_mov_b32_e32 v3, 0xffc00000\n";
    if (extract_prob_v11) {
        s += "  v_mov_b32_e32 v11, 0\n"
             "  v_mov_b32_e32 v12, 0\n";
    }
    char buf[512];
    for (int c = 0; c < 4; ++c) {
        const int vr = 16 + c;
        if (c == 0) {
            s += "  v_mov_b32_e32 v1, v0\n";
        } else {
            std::snprintf(buf, sizeof(buf), "  v_add_nc_u32_e32 v1, %d, v0\n", c * 32);
            s += buf;
        }
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_eq_u32_e32  vcc_lo, v5, v1\n"
            "  v_cndmask_b32_e32 v%d, v%d, v3, vcc_lo\n",
            vr, vr);
        s += buf;
        if (set_bit_v28) {
            std::snprintf(buf, sizeof(buf),
                "  v_or_b32_e32      v2, %d, v28\n"
                "  v_cndmask_b32_e32 v28, v28, v2, vcc_lo\n",
                1 << c);
            s += buf;
        }
        if (extract_prob_v11) {
            std::snprintf(buf, sizeof(buf),
                "  v_cndmask_b32_e32 v11, v11, v%d, vcc_lo\n"
                "  v_mov_b32_e32     v2, 1\n"
                "  v_cndmask_b32_e32 v12, v12, v2, vcc_lo\n",
                20 + c);
            s += buf;
        }
    }
}

inline void append_inkling_kernels(std::string & s) {
    s += R"ASM(
; =============================================================================
; 1. cpy_small0_f32: 64 rows/WG copy for ne0 <= 16, ne1 >= 64 (F32->F32)
;    grid = { ceil(ne1/64), ne2*ne3, 1 }, wg = { 64, 1, 1 }
; =============================================================================
.kernel cpy_small0_f32
  .workgroup_id x y
  .vgprs 12
  .sgprs 32
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_mov_b32   s20, s3                     ; z = wg_y (i2 or i3*ne2 + i2)
  s_load_b128 s[4:7],   s[0:1], 0x00      ; src_va[4:5], dst_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0(8), ne1(9), ne2(10), nb00(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb01(12), nb02(13), nb03(14), nb0(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1(16), nb2(17), nb3(18), pad(19)
  s_waitcnt lgkmcnt(0)

  s_mov_b32 s21, 0                        ; i3 = 0
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc1 .Lcsm_z_ok
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lcsm_z_ok
  v_cvt_f32_u32_e32 v1, s20
  v_cvt_f32_u32_e32 v2, s10
  v_rcp_f32_e32     v2, v2
  s_nop 0
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s21, v1
  s_mul_i32         s22, s21, s10
  s_cmp_gt_u32      s22, s20
  s_cbranch_scc0    .Lcsm_zlo
  s_sub_u32         s21, s21, 1
  s_sub_u32         s22, s22, s10
.Lcsm_zlo:
  s_sub_u32         s20, s20, s22
  s_cmp_ge_u32      s20, s10
  s_cbranch_scc0    .Lcsm_z_ok
  s_add_u32         s21, s21, 1
  s_sub_u32         s20, s20, s10
.Lcsm_z_ok:
  ; Advance src_va += i2*nb02 + i3*nb03, dst_va += i2*nb2 + i3*nb3
  s_mul_i32    s22, s20, s13
  s_mul_hi_u32 s23, s20, s13
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23
  s_mul_i32    s22, s21, s14
  s_mul_hi_u32 s23, s21, s14
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23

  s_mul_i32    s22, s20, s17
  s_mul_hi_u32 s23, s20, s17
  s_add_u32    s6,  s6,  s22
  s_addc_u32   s7,  s7,  s23
  s_mul_i32    s22, s21, s18
  s_mul_hi_u32 s23, s21, s18
  s_add_u32    s6,  s6,  s22
  s_addc_u32   s7,  s7,  s23

  s_lshl_b32       s22, s2, 6
  v_add_nc_u32_e32 v1,  s22, v0           ; i1 = wg_x*64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s9, v1         ; i1 < ne1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz  .Lcsm_exit

  ; 64-bit src_ptr = src_va + i1*nb01, dst_ptr = dst_va + i1*nb1
  v_mul_lo_u32 v2, v1, s12
  v_mul_hi_u32 v3, v1, s12
  v_mov_b32_e32 v6, s5
  v_add_co_u32  v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, v6, v3, vcc_lo

  v_mul_lo_u32 v4, v1, s16
  v_mul_hi_u32 v5, v1, s16
  v_mov_b32_e32 v6, s7
  v_add_co_u32  v4, vcc_lo, s6, v4
  v_add_co_ci_u32_e32 v5, vcc_lo, v6, v5, vcc_lo

  s_mov_b32 s25, 0
.Lcsm_lp:
  s_cmp_lt_u32 s25, s8
  s_cbranch_scc0 .Lcsm_exit
  global_load_b32  v7, v[2:3], off
  s_waitcnt vmcnt(0)
  global_store_b32 v[4:5], v7, off
  v_add_co_u32        v2, vcc_lo, s11, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, 0,   v3, vcc_lo
  v_add_co_u32        v4, vcc_lo, s15, v4
  v_add_co_ci_u32_e32 v5, vcc_lo, 0,   v5, vcc_lo
  s_add_u32 s25, s25, 1
  s_branch .Lcsm_lp

.Lcsm_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 2. inkling_situ_f32: fused 9-op SITU MoE activation
;    out = beta*tanh(g/beta)*sigmoid(g) * (lb > 0 ? lb*tanh(u/lb) : u)
;    grid = { ceil(n_ff/64), n_used, n_tok }, wg = { 64, 1, 1 }
; =============================================================================
.kernel inkling_situ_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 32
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 64
  .arg by_value 0 72

  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst_va[12:13], n_ff(14), g_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x20      ; g_nb2(16), u_nb1(17), u_nb2(18), d_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; d_nb2(20), inv_beta(21), beta(22), inv_lb(23)
  s_load_b32  s24,      s[0:1], 0x40      ; lb(24)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32       s25, s2, 6
  v_add_nc_u32_e32 v1,  s25, v0           ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz  .Lsitu_exit

  ; Advance pointers by u=wg_y(s3), t=wg_z(s4)
  s_mul_i32    s27, s3, s15
  s_mul_hi_u32 s28, s3, s15
  s_add_u32    s8,  s8, s27
  s_addc_u32   s9,  s9, s28
  s_mul_i32    s27, s4, s16
  s_mul_hi_u32 s28, s4, s16
  s_add_u32    s8,  s8, s27
  s_addc_u32   s9,  s9, s28

  s_mul_i32    s27, s3, s17
  s_mul_hi_u32 s28, s3, s17
  s_add_u32    s10, s10, s27
  s_addc_u32   s11, s11, s28
  s_mul_i32    s27, s4, s18
  s_mul_hi_u32 s28, s4, s18
  s_add_u32    s10, s10, s27
  s_addc_u32   s11, s11, s28

  s_mul_i32    s27, s3, s19
  s_mul_hi_u32 s28, s3, s19
  s_add_u32    s12, s12, s27
  s_addc_u32   s13, s13, s28
  s_mul_i32    s27, s4, s20
  s_mul_hi_u32 s28, s4, s20
  s_add_u32    s12, s12, s27
  s_addc_u32   s13, s13, s28

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[8:9]          ; g
  global_load_b32 v4, v2, s[10:11]        ; u
  s_waitcnt vmcnt(0)

  ; sig = 1 / (1 + exp(-g))
  v_mul_f32_e32 v5, 0xbfb8aa3b, v3        ; -log2(e) * g
  v_exp_f32_e32 v5, v5
  s_nop 0
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  s_nop 0

  ; tg = beta * tanh(g * inv_beta), tanh(z) = 1 - 2/(exp(clamp(2z,-20,20)) + 1)
  v_mul_f32_e32 v6, s21, v3
  v_add_f32_e32 v6, v6,  v6               ; 2z
  v_max_f32_e32 v6, 0xc1a00000, v6
  v_min_f32_e32 v6, 0x41a00000, v6
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_exp_f32_e32 v6, v6
  s_nop 0
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v6, v6
  s_nop 0
  v_mul_f32_e32 v6, 0xc0000000, v6        ; -2 / (exp(2z)+1)
  v_add_f32_e32 v6, 0x3f800000, v6        ; tanh(z)
  v_mul_f32_e32 v6, s22, v6               ; beta * tanh
  v_mul_f32_e32 v5, v6,  v5               ; act = beta*tanh * sig

  ; If lb != 0: u = lb * tanh(u * inv_lb)
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lsitu_nolb
  v_mul_f32_e32 v7, s23, v4
  v_add_f32_e32 v7, v7,  v7
  v_max_f32_e32 v7, 0xc1a00000, v7
  v_min_f32_e32 v7, 0x41a00000, v7
  v_mul_f32_e32 v7, 0x3fb8aa3b, v7
  v_exp_f32_e32 v7, v7
  s_nop 0
  v_add_f32_e32 v7, 0x3f800000, v7
  v_rcp_f32_e32 v7, v7
  s_nop 0
  v_mul_f32_e32 v7, 0xc0000000, v7
  v_add_f32_e32 v7, 0x3f800000, v7
  v_mul_f32_e32 v4, s24, v7
.Lsitu_nolb:
  v_mul_f32_e32 v5, v5, v4
  global_store_b32 v2, v5, s[12:13]
.Lsitu_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 3. inkling_clip_f32: fused [MUL(scale)] + L2_NORM(thresh) + SCALE(thresh) [+ MUL(tau)]
;    grid = { H, T, 1 }, wg = { 64, 1, 1 }, LDS = 256 B
;    Supports any D (fast register cache for D <= 128 -> single global read!)
; =============================================================================
.kernel inkling_clip_f32
  .workgroup_id x y
  .vgprs 12
  .sgprs 32
  .lds 256
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x00      ; src_va[4:5], scale_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; tau_va[8:9], dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; D(12), s_nb1(13), s_nb2(14), sc_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; d_nb1(16), d_nb2(17), thresh(18), flags(19)
  s_waitcnt lgkmcnt(0)

  ; Advance src, scale, dst by h=wg_x(s2), t=wg_y(s3)
  s_mul_i32    s20, s2, s13
  s_mul_hi_u32 s21, s2, s13
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21
  s_mul_i32    s20, s3, s14
  s_mul_hi_u32 s21, s3, s14
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21

  s_mul_i32    s20, s2, s15
  s_mul_hi_u32 s21, s2, s15
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21

  s_mul_i32    s20, s2, s16
  s_mul_hi_u32 s21, s2, s16
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21
  s_mul_i32    s20, s3, s17
  s_mul_hi_u32 s21, s3, s17
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21

  ; Preload tau[t] into s22 (1.0f if !(flags & 2))
  s_mov_b32 s22, 0x3f800000
  s_and_b32 s20, s19, 2
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Liclp_notau
  s_lshl_b32 s20, s3, 2
  v_mov_b32_e32 v1, s20
  global_load_b32 v1, v1, s[8:9]
  s_waitcnt vmcnt(0)
  s_nop 1
  v_readfirstlane_b32 s22, v1
.Liclp_notau:
  s_and_b32 s23, s19, 1                   ; has_scale

  ; Fast single-pass register-cached path when D <= 128 (covers Q/K D=128 and R D=16!)
  s_cmp_le_u32 s12, 128
  s_cbranch_scc0 .Liclp_gen

  v_mov_b32_e32 v1, 0                     ; ss
  v_mov_b32_e32 v4, 0                     ; x0
  v_mov_b32_e32 v5, 0                     ; x1

  v_cmp_gt_u32_e32 vcc_lo, s12, v0        ; tid < D
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Liclp_f0_dn
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v4, v2, s[4:5]
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Liclp_f0_nosc
  global_load_b32 v6, v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v6
  s_branch .Liclp_f0_sq
.Liclp_f0_nosc:
  s_waitcnt vmcnt(0)
.Liclp_f0_sq:
  v_fmac_f32_e32 v1, v4, v4
.Liclp_f0_dn:
  s_mov_b32 exec_lo, s24

  v_add_nc_u32_e32 v3, 64, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v3        ; tid + 64 < D
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Liclp_f1_dn
  v_lshlrev_b32_e32 v2, 2, v3
  global_load_b32 v5, v2, s[4:5]
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Liclp_f1_nosc
  global_load_b32 v6, v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v5, v5, v6
  s_branch .Liclp_f1_sq
.Liclp_f1_nosc:
  s_waitcnt vmcnt(0)
.Liclp_f1_sq:
  v_fmac_f32_e32 v1, v5, v5
.Liclp_f1_dn:
  s_mov_b32 exec_lo, s24

  ; Reduce v1 across 64 lanes in LDS -> factor = (thresh / max(sqrt(ss), thresh)) * tau
  v_lshlrev_b32_e32 v7, 2, v0
  ds_store_b32 v7, v1
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Liclp_r32
  v_add_nc_u32_e32 v8, 128, v7
  ds_load_b32 v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v9
  ds_store_b32 v7, v1
  s_waitcnt lgkmcnt(0)
.Liclp_r32:
  s_mov_b32 exec_lo, s28
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Liclp_r0
  s_mov_b32 s25, 4
.Liclp_r0lp:
  s_cmp_lt_u32 s25, 128
  s_cbranch_scc0 .Liclp_r0dn
  v_mov_b32_e32 v8, s25
  ds_load_b32 v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v9
  s_add_u32 s25, s25, 4
  s_branch .Liclp_r0lp
.Liclp_r0dn:
  v_sqrt_f32_e32 v1, v1
  s_nop 0
  v_max_f32_e32  v1, s18, v1
  v_rcp_f32_e32  v1, v1
  s_nop 0
  v_mul_f32_e32  v1, s18, v1
  v_mul_f32_e32  v1, s22, v1
  v_mov_b32_e32  v8, 0
  ds_store_b32   v8, v1
  s_waitcnt lgkmcnt(0)
.Liclp_r0:
  s_mov_b32 exec_lo, s28
  s_barrier
  v_mov_b32_e32 v8, 0
  ds_load_b32   v1, v8
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s12, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Liclp_w0_dn
  v_mul_f32_e32 v4, v4, v1
  v_lshlrev_b32_e32 v2, 2, v0
  global_store_b32 v2, v4, s[10:11]
.Liclp_w0_dn:
  s_mov_b32 exec_lo, s28

  v_cmp_gt_u32_e32 vcc_lo, s12, v3
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Liclp_exit
  v_mul_f32_e32 v5, v5, v1
  v_lshlrev_b32_e32 v2, 2, v3
  global_store_b32 v2, v5, s[10:11]
  s_branch .Liclp_exit

.Liclp_gen:
  ; Generic 2-pass path for D > 128
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32 s25, 0
.Liclp_gp1:
  s_cmp_lt_u32 s25, s12
  s_cbranch_scc0 .Liclp_gred
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Liclp_gp1n
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Liclp_gp1ns
  global_load_b32 v6, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v6
  s_branch .Liclp_gp1sq
.Liclp_gp1ns:
  s_waitcnt vmcnt(0)
.Liclp_gp1sq:
  v_fmac_f32_e32 v1, v4, v4
.Liclp_gp1n:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s25, s25, 64
  s_branch .Liclp_gp1

.Liclp_gred:
  v_lshlrev_b32_e32 v7, 2, v0
  ds_store_b32 v7, v1
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Liclp_gr0
  s_mov_b32 s25, 4
.Liclp_gr0lp:
  s_cmp_lt_u32 s25, 256
  s_cbranch_scc0 .Liclp_gr0dn
  v_mov_b32_e32 v8, s25
  ds_load_b32 v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v9
  s_add_u32 s25, s25, 4
  s_branch .Liclp_gr0lp
.Liclp_gr0dn:
  v_sqrt_f32_e32 v1, v1
  s_nop 0
  v_max_f32_e32  v1, s18, v1
  v_rcp_f32_e32  v1, v1
  s_nop 0
  v_mul_f32_e32  v1, s18, v1
  v_mul_f32_e32  v1, s22, v1
  v_mov_b32_e32  v8, 0
  ds_store_b32   v8, v1
  s_waitcnt lgkmcnt(0)
.Liclp_gr0:
  s_mov_b32 exec_lo, s28
  s_barrier
  v_mov_b32_e32 v8, 0
  ds_load_b32   v1, v8
  s_waitcnt lgkmcnt(0)

  v_mov_b32_e32 v2, v0
  s_mov_b32 s25, 0
.Liclp_gp2:
  s_cmp_lt_u32 s25, s12
  s_cbranch_scc0 .Liclp_exit
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Liclp_gp2n
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Liclp_gp2ns
  global_load_b32 v6, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v6
  s_branch .Liclp_gp2st
.Liclp_gp2ns:
  s_waitcnt vmcnt(0)
.Liclp_gp2st:
  v_mul_f32_e32 v4, v4, v1
  global_store_b32 v3, v4, s[10:11]
.Liclp_gp2n:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s25, s25, 64
  s_branch .Liclp_gp2

.Liclp_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 4. inkling_rel_bias_f32: fused [R_clip] + PAD(attn_rel_bias [16, E], 0, 1) @ Rcur - sinks
;    grid = { ceil((E+1)/64), H, T }, wg = { 64, 1, 1 }, 0 LDS!
; =============================================================================
.kernel inkling_rel_bias_f32
  .workgroup_id x y z
  .vgprs 20
  .sgprs 72
  .lds 0
  .kernarg_size 96
  .max_workgroup_size 64
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; bias_va[8:9], rcur_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; sinks_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; E(16), b_nb1(17), r_nb1(18), r_nb2(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; sk_nb1(20), sk_nb2(21), d_nb1(22), d_nb2(23)
  s_load_b128 s[48:51], s[0:1], 0x40      ; scale_va[48:49], tau_va[50:51]
  s_load_b128 s[52:55], s[0:1], 0x50      ; sc_nb1(52), thresh(53), flags(54), pad(55)
  s_waitcnt lgkmcnt(0)

  ; Advance Rcur, sinks, dst by h=wg_y(s3), t=wg_z(s4)
  s_mul_i32    s42, s3, s18
  s_mul_hi_u32 s43, s3, s18
  s_add_u32    s10, s10, s42
  s_addc_u32   s11, s11, s43
  s_mul_i32    s42, s4, s19
  s_mul_hi_u32 s43, s4, s19
  s_add_u32    s10, s10, s42
  s_addc_u32   s11, s11, s43

  s_mul_i32    s42, s3, s20
  s_mul_hi_u32 s43, s3, s20
  s_add_u32    s12, s12, s42
  s_addc_u32   s13, s13, s43
  s_mul_i32    s42, s4, s21
  s_mul_hi_u32 s43, s4, s21
  s_add_u32    s12, s12, s42
  s_addc_u32   s13, s13, s43

  s_mul_i32    s42, s3, s22
  s_mul_hi_u32 s43, s3, s22
  s_add_u32    s14, s14, s42
  s_addc_u32   s15, s15, s43
  s_mul_i32    s42, s4, s23
  s_mul_hi_u32 s43, s4, s23
  s_add_u32    s14, s14, s42
  s_addc_u32   s15, s15, s43

  ; Broadcast-load all 16 floats of Rcur[:, h, t] into s[24:39] and sink into s40!
  s_load_b128 s[24:27], s[10:11], 0x00
  s_load_b128 s[28:31], s[10:11], 0x10
  s_load_b128 s[32:35], s[10:11], 0x20
  s_load_b128 s[36:39], s[10:11], 0x30
  s_load_b32  s40,      s[12:13], 0x00
  s_waitcnt lgkmcnt(0)

  ; Optional inline R_clip (flags & 4): [MUL(scale)] + L2_NORM(thresh) * thresh [+ MUL(tau)]
  s_and_b32 s42, s54, 4
  s_cmp_eq_u32 s42, 0
  s_cbranch_scc1 .Lrb_noclip

  v_mov_b32_e32 v4,  s24
  v_mov_b32_e32 v5,  s25
  v_mov_b32_e32 v6,  s26
  v_mov_b32_e32 v7,  s27
  v_mov_b32_e32 v8,  s28
  v_mov_b32_e32 v9,  s29
  v_mov_b32_e32 v10, s30
  v_mov_b32_e32 v11, s31
  v_mov_b32_e32 v12, s32
  v_mov_b32_e32 v13, s33
  v_mov_b32_e32 v14, s34
  v_mov_b32_e32 v15, s35
  v_mov_b32_e32 v16, s36
  v_mov_b32_e32 v17, s37
  v_mov_b32_e32 v18, s38
  v_mov_b32_e32 v19, s39

  s_and_b32 s42, s54, 1
  s_cmp_eq_u32 s42, 0
  s_cbranch_scc1 .Lrb_nosc
  s_mul_i32    s42, s3, s52
  s_mul_hi_u32 s43, s3, s52
  s_add_u32    s48, s48, s42
  s_addc_u32   s49, s49, s43
  s_load_b128 s[56:59], s[48:49], 0x00
  s_load_b128 s[60:63], s[48:49], 0x10
  s_load_b128 s[64:67], s[48:49], 0x20
  s_load_b128 s[68:71], s[48:49], 0x30
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v4,  s56, v4
  v_mul_f32_e32 v5,  s57, v5
  v_mul_f32_e32 v6,  s58, v6
  v_mul_f32_e32 v7,  s59, v7
  v_mul_f32_e32 v8,  s60, v8
  v_mul_f32_e32 v9,  s61, v9
  v_mul_f32_e32 v10, s62, v10
  v_mul_f32_e32 v11, s63, v11
  v_mul_f32_e32 v12, s64, v12
  v_mul_f32_e32 v13, s65, v13
  v_mul_f32_e32 v14, s66, v14
  v_mul_f32_e32 v15, s67, v15
  v_mul_f32_e32 v16, s68, v16
  v_mul_f32_e32 v17, s69, v17
  v_mul_f32_e32 v18, s70, v18
  v_mul_f32_e32 v19, s71, v19
.Lrb_nosc:
  v_mul_f32_e32  v2, v4,  v4
  v_fmac_f32_e32 v2, v5,  v5
  v_fmac_f32_e32 v2, v6,  v6
  v_fmac_f32_e32 v2, v7,  v7
  v_fmac_f32_e32 v2, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v2, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_fmac_f32_e32 v2, v12, v12
  v_fmac_f32_e32 v2, v13, v13
  v_fmac_f32_e32 v2, v14, v14
  v_fmac_f32_e32 v2, v15, v15
  v_fmac_f32_e32 v2, v16, v16
  v_fmac_f32_e32 v2, v17, v17
  v_fmac_f32_e32 v2, v18, v18
  v_fmac_f32_e32 v2, v19, v19
  v_sqrt_f32_e32 v2, v2
  s_nop 0
  v_max_f32_e32  v2, s53, v2
  v_rcp_f32_e32  v2, v2
  s_nop 0
  v_mul_f32_e32  v2, s53, v2
  s_and_b32 s42, s54, 2
  s_cmp_eq_u32 s42, 0
  s_cbranch_scc1 .Lrb_notau
  s_lshl_b32 s42, s4, 2
  s_load_b32 s56, s[50:51], s42
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v2, s56, v2
.Lrb_notau:
  v_mul_f32_e32 v4,  v4,  v2
  v_mul_f32_e32 v5,  v5,  v2
  v_mul_f32_e32 v6,  v6,  v2
  v_mul_f32_e32 v7,  v7,  v2
  v_mul_f32_e32 v8,  v8,  v2
  v_mul_f32_e32 v9,  v9,  v2
  v_mul_f32_e32 v10, v10, v2
  v_mul_f32_e32 v11, v11, v2
  v_mul_f32_e32 v12, v12, v2
  v_mul_f32_e32 v13, v13, v2
  v_mul_f32_e32 v14, v14, v2
  v_mul_f32_e32 v15, v15, v2
  v_mul_f32_e32 v16, v16, v2
  v_mul_f32_e32 v17, v17, v2
  v_mul_f32_e32 v18, v18, v2
  v_mul_f32_e32 v19, v19, v2
  s_nop 1
  v_readfirstlane_b32 s24, v4
  v_readfirstlane_b32 s25, v5
  v_readfirstlane_b32 s26, v6
  v_readfirstlane_b32 s27, v7
  v_readfirstlane_b32 s28, v8
  v_readfirstlane_b32 s29, v9
  v_readfirstlane_b32 s30, v10
  v_readfirstlane_b32 s31, v11
  v_readfirstlane_b32 s32, v12
  v_readfirstlane_b32 s33, v13
  v_readfirstlane_b32 s34, v14
  v_readfirstlane_b32 s35, v15
  v_readfirstlane_b32 s36, v16
  v_readfirstlane_b32 s37, v17
  v_readfirstlane_b32 s38, v18
  v_readfirstlane_b32 s39, v19
.Lrb_noclip:

  s_lshl_b32       s42, s2, 6
  v_add_nc_u32_e32 v1,  s42, v0           ; e = wg_x*64 + tid
  s_add_u32        s41, s16, 1            ; E + 1
  v_cmp_gt_u32_e32 vcc_lo, s41, v1        ; e < E + 1
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz  .Lrb_exit

  ; Default acc = 0.0f (for e == E padded zero row!)
  v_mov_b32_e32 v3, 0

  v_cmp_gt_u32_e32 vcc_lo, s16, v1        ; e < E
  s_and_saveexec_b32 s46, vcc_lo
  s_cbranch_execz  .Lrb_store

  v_mul_lo_u32 v2, v1, s17
  global_load_b128 v[4:7],   v2, s[8:9] offset:0
  global_load_b128 v[8:11],  v2, s[8:9] offset:16
  global_load_b128 v[12:15], v2, s[8:9] offset:32
  global_load_b128 v[16:19], v2, s[8:9] offset:48
  s_waitcnt vmcnt(0)

  v_mul_f32_e32  v3, s24, v4
  v_fmac_f32_e32 v3, s25, v5
  v_fmac_f32_e32 v3, s26, v6
  v_fmac_f32_e32 v3, s27, v7
  v_fmac_f32_e32 v3, s28, v8
  v_fmac_f32_e32 v3, s29, v9
  v_fmac_f32_e32 v3, s30, v10
  v_fmac_f32_e32 v3, s31, v11
  v_fmac_f32_e32 v3, s32, v12
  v_fmac_f32_e32 v3, s33, v13
  v_fmac_f32_e32 v3, s34, v14
  v_fmac_f32_e32 v3, s35, v15
  v_fmac_f32_e32 v3, s36, v16
  v_fmac_f32_e32 v3, s37, v17
  v_fmac_f32_e32 v3, s38, v18
  v_fmac_f32_e32 v3, s39, v19

.Lrb_store:
  s_mov_b32 exec_lo, s46
  v_subrev_f32_e32 v3, s40, v3            ; acc - sink
  v_lshlrev_b32_e32 v2, 2, v1
  global_store_b32 v2, v3, s[14:15]

.Lrb_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 5. inkling_sconv_m_f32: multi-token (T >= 1, d_conv <= 4) ShortConv + state + scale [+ residual]
;    grid = { ceil(C/64), ceil(T/16), 1 }, wg = { 64, 1, 1 }, 0 LDS!
; =============================================================================
.kernel inkling_sconv_m_f32
  .workgroup_id x y
  .vgprs 24
  .sgprs 48
  .lds 0
  .kernarg_size 96
  .max_workgroup_size 64
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], prev_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va[8:9], dst_state_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_out_va[12:13], res_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), T(17), d_conv(18), x_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; w_nb1(20), dst_nb1(21), res_nb1(22), scale(23)
  s_load_b32  s24,      s[0:1], 0x50      ; flags(24): bit0=has_res, bit1=rev_inplace
  s_load_b32  s37,      s[0:1], 0x54      ; n_slots(37)
  s_load_b32  s38,      s[0:1], 0x58      ; slot_stride(38)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32       s25, s2, 6
  v_add_nc_u32_e32 v1,  s25, v0           ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s16, v1        ; c < C
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz  .Lscm_exit

  ; Base offsets per channel c
  v_mul_lo_u32      v2, v1, s18
  v_lshlrev_b32_e32 v2, 2,  v2            ; prev_off = c * d_conv * 4
  v_mul_lo_u32      v3, v1, s20           ; w_off    = c * w_nb1
  v_lshlrev_b32_e32 v4, 2,  v1            ; c_off    = c * 4

  ; Load up to 5 weights w[0..d_conv] -> v[8:12] AND prev[0..d_conv-1] -> v[20:23] ONCE!
  ; Caching prev in v[20:23] eliminates all prev_va==dst_state_va aliasing AND saves global loads!
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 0
  v_mov_b32_e32 v23, 0
  global_load_b32 v8, v3, s[8:9] offset:0
  s_cmp_ge_u32 s18, 1
  s_cbranch_scc0 .Lscm_w_dn
  global_load_b32 v9,  v3, s[8:9] offset:4
  global_load_b32 v20, v2, s[6:7] offset:0
  s_cmp_ge_u32 s18, 2
  s_cbranch_scc0 .Lscm_w_dn
  global_load_b32 v10, v3, s[8:9] offset:8
  global_load_b32 v21, v2, s[6:7] offset:4
  s_cmp_ge_u32 s18, 3
  s_cbranch_scc0 .Lscm_w_dn
  global_load_b32 v11, v3, s[8:9] offset:12
  global_load_b32 v22, v2, s[6:7] offset:8
  s_cmp_ge_u32 s18, 4
  s_cbranch_scc0 .Lscm_w_dn
  global_load_b32 v12, v3, s[8:9] offset:16
  global_load_b32 v23, v2, s[6:7] offset:12
.Lscm_w_dn:
  s_waitcnt vmcnt(0)

  ; Check flags & 2: in-place reverse-time mode (grid_y = 1, saves state first, loops t = T-1..0)
  s_and_b32 s35, s24, 2
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lscm_fwd_init

  ; Save n_slots rollback states (r = 0..n_slots-1, pos_base = T - r) BEFORE overwriting x!
  s_mov_b32 s39, 0
.Lscm_rslot_lp:
  s_cmp_lt_u32 s39, s37
  s_cbranch_scc0 .Lscm_rev_init
  s_mul_i32    s30, s39, s38
  s_mul_hi_u32 s31, s39, s38
  s_add_u32    s42, s10, s30
  s_addc_u32   s43, s11, s31
  s_sub_u32    s40, s17, s39              ; pos_base = T - r
  s_mov_b32    s34, 0
.Lscm_rslp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lscm_rslot_nx
  s_add_u32 s35, s40, s34
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lscm_rsx
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscm_rsp1
  v_mov_b32_e32 v18, v20
  s_branch .Lscm_rsw2
.Lscm_rsp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lscm_rsp2
  v_mov_b32_e32 v18, v21
  s_branch .Lscm_rsw2
.Lscm_rsp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lscm_rsp3
  v_mov_b32_e32 v18, v22
  s_branch .Lscm_rsw2
.Lscm_rsp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lscm_rsw2
.Lscm_rsx:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s19
  s_mul_hi_u32 s31, s36, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lscm_rsw2:
  s_lshl_b32       s36, s34, 2
  v_add_nc_u32_e32 v17, s36, v2
  global_store_b32 v17, v18, s[42:43]
  s_add_u32 s34, s34, 1
  s_branch .Lscm_rslp
.Lscm_rslot_nx:
  s_add_u32 s39, s39, 1
  s_branch .Lscm_rslot_lp

.Lscm_rev_init:
  s_mov_b32 s27, 0                        ; sentinel
  s_mov_b32 s28, 0                        ; t_end = 0 (skip trailing state write)
  s_sub_u32 s29, s17, 1                   ; t = T - 1
  s_branch .Lscm_tlp

.Lscm_fwd_init:
  ; Tile range: t0 = wg_y * 16, t_end = min(t0 + 16, T)
  s_lshl_b32 s27, s3, 4                   ; t0
  s_add_u32  s28, s27, 16
  s_min_u32  s28, s28, s17                ; t_end

  ; Loop t = t0 .. t_end - 1 (or T-1 .. 0 if flags & 2)
  s_mov_b32 s29, s27
.Lscm_tlp:
  s_and_b32 s35, s24, 2
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscm_rev_chk
  s_cmp_lt_u32 s29, s28
  s_cbranch_scc0 .Lscm_state
  s_branch .Lscm_body
.Lscm_rev_chk:
  s_cmp_lt_u32 s29, s17
  s_cbranch_scc0 .Lscm_exit
.Lscm_body:

  ; Compute acc = sum_{k=0..d_conv} w[k] * input(t + k - d_conv)
  ; First load x_cur = x[c, t] -> v15
  s_mul_i32    s30, s29, s19
  s_mul_hi_u32 s31, s29, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v15, v4, s[32:33]
  s_waitcnt vmcnt(0)

  ; Accumulate k = 0 .. d_conv - 1
  v_mov_b32_e32 v16, 0                    ; acc
  s_mov_b32 s34, 0                        ; k = 0
.Lscm_klp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lscm_k_last
  s_add_u32 s35, s29, s34                 ; pos = t + k (index into [prev(0..d_conv-1), x(0..T-1)])
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lscm_from_x
  ; Read cached prev[pos] from v[20:23] (0 global loads, 0 aliasing!)
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscm_kp1
  v_mov_b32_e32 v18, v20
  s_branch .Lscm_k_ready
.Lscm_kp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lscm_kp2
  v_mov_b32_e32 v18, v21
  s_branch .Lscm_k_ready
.Lscm_kp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lscm_kp3
  v_mov_b32_e32 v18, v22
  s_branch .Lscm_k_ready
.Lscm_kp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lscm_k_ready
.Lscm_from_x:
  ; Read x[c, pos - d_conv]
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s19
  s_mul_hi_u32 s31, s36, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lscm_k_ready:
  ; Select w[k] from v[8..11]
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc0 .Lscm_kw1
  v_fmac_f32_e32 v16, v18, v8
  s_branch .Lscm_knx
.Lscm_kw1:
  s_cmp_eq_u32 s34, 1
  s_cbranch_scc0 .Lscm_kw2
  v_fmac_f32_e32 v16, v18, v9
  s_branch .Lscm_knx
.Lscm_kw2:
  s_cmp_eq_u32 s34, 2
  s_cbranch_scc0 .Lscm_kw3
  v_fmac_f32_e32 v16, v18, v10
  s_branch .Lscm_knx
.Lscm_kw3:
  v_fmac_f32_e32 v16, v18, v11
.Lscm_knx:
  s_add_u32 s34, s34, 1
  s_branch .Lscm_klp

.Lscm_k_last:
  ; Select w[d_conv] for x_cur (v15)
  s_cmp_eq_u32 s18, 1
  s_cbranch_scc0 .Lscm_wl2
  v_fmac_f32_e32 v16, v15, v9
  s_branch .Lscm_out
.Lscm_wl2:
  s_cmp_eq_u32 s18, 2
  s_cbranch_scc0 .Lscm_wl3
  v_fmac_f32_e32 v16, v15, v10
  s_branch .Lscm_out
.Lscm_wl3:
  s_cmp_eq_u32 s18, 3
  s_cbranch_scc0 .Lscm_wl4
  v_fmac_f32_e32 v16, v15, v11
  s_branch .Lscm_out
.Lscm_wl4:
  v_fmac_f32_e32 v16, v15, v12

.Lscm_out:
  ; out = (conv + x_cur) * scale [+ res]
  v_add_f32_e32 v16, v16, v15
  v_mul_f32_e32 v16, s23, v16
  s_and_b32 s35, s24, 1
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lscm_st_out
  s_mul_i32    s30, s29, s22
  s_mul_hi_u32 s31, s29, s22
  s_add_u32    s32, s14, s30
  s_addc_u32   s33, s15, s31
  global_load_b32 v19, v4, s[32:33]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v16, v16, v19
.Lscm_st_out:
  s_mul_i32    s30, s29, s21
  s_mul_hi_u32 s31, s29, s21
  s_add_u32    s32, s12, s30
  s_addc_u32   s33, s13, s31
  global_store_b32 v4, v16, s[32:33]

  s_and_b32 s35, s24, 2
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lscm_tinc
  s_sub_u32 s29, s29, 1
  s_branch .Lscm_tlp
.Lscm_tinc:
  s_add_u32 s29, s29, 1
  s_branch .Lscm_tlp

.Lscm_state:
  ; Only the last tile (t_end == T) writes n_slots rollback states (r = 0..n_slots-1, pos_base = T - r)
  s_cmp_eq_u32 s28, s17
  s_cbranch_scc0 .Lscm_exit
  s_mov_b32 s39, 0
.Lscm_slot_lp:
  s_cmp_lt_u32 s39, s37
  s_cbranch_scc0 .Lscm_exit
  s_mul_i32    s30, s39, s38
  s_mul_hi_u32 s31, s39, s38
  s_add_u32    s42, s10, s30
  s_addc_u32   s43, s11, s31
  s_sub_u32    s40, s17, s39              ; pos_base = T - r
  s_mov_b32    s34, 0
.Lscm_slp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lscm_slot_nx
  s_add_u32 s35, s40, s34                 ; pos in [prev, x] = T - r + j
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lscm_sx
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscm_sp1
  v_mov_b32_e32 v18, v20
  s_branch .Lscm_sw2
.Lscm_sp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lscm_sp2
  v_mov_b32_e32 v18, v21
  s_branch .Lscm_sw2
.Lscm_sp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lscm_sp3
  v_mov_b32_e32 v18, v22
  s_branch .Lscm_sw2
.Lscm_sp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lscm_sw2
.Lscm_sx:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s19
  s_mul_hi_u32 s31, s36, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lscm_sw2:
  s_lshl_b32       s36, s34, 2
  v_add_nc_u32_e32 v17, s36, v2
  global_store_b32 v17, v18, s[42:43]
  s_add_u32 s34, s34, 1
  s_branch .Lscm_slp
.Lscm_slot_nx:
  s_add_u32 s39, s39, 1
  s_branch .Lscm_slot_lp

.Lscm_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 6. inkling_mix_scores_f32: fused [REPEAT] + MUL_MAT(states, query) + SOFT_MAX_EXT
;    Turbo 4-wide b128 single-pass over query (for K_tot<=12) + parallel 2-stage reduction!
;    grid = { n_q, T, 1 }, wg = { 64, 1, 1 }, LDS = 512 B
; =============================================================================
.kernel inkling_mix_scores_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 40
  .lds 512
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x00      ; states_va[4:5], query_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; probs_va[8:9], dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; D(12), K_tot(13), n_q(14), st_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; st_nb2(16), q_nb1(17), p_nb1(18), p_nb2(19)
  s_load_b32  s20,      s[0:1], 0x48      ; scale(20)
  s_waitcnt lgkmcnt(0)

  ; Advance states by t=wg_y(s3), query by q=wg_x(s2), probs by (q, t)
  s_mul_i32    s22, s3, s16
  s_mul_hi_u32 s23, s3, s16
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23

  s_mul_i32    s22, s2, s17
  s_mul_hi_u32 s23, s2, s17
  s_add_u32    s6,  s6, s22
  s_addc_u32   s7,  s7, s23

  s_mul_i32    s22, s2, s18
  s_mul_hi_u32 s23, s2, s18
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, s23
  s_mul_i32    s22, s3, s19
  s_mul_hi_u32 s23, s3, s19
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, s23

  v_lshlrev_b32_e32 v7, 2, v0             ; tid * 4

  ; Check 4-wide b128 eligibility: (D & 3) == 0
  s_and_b32 s22, s12, 3
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Lmxs_scalar

  ; Fast 4-wide b128 path: 256 floats/iter (only 9 iters for D=2304!), parallel tree reduction!
  s_mov_b32 s24, 0                        ; k = 0
.Lmxs_v4_klp:
  s_cmp_lt_u32 s24, s13
  s_cbranch_scc0 .Lmxs_sm
  s_mul_i32    s22, s24, s15
  s_mul_hi_u32 s23, s24, s15
  s_add_u32    s26, s4,  s22
  s_addc_u32   s27, s5,  s23

  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v14, 0
  v_lshlrev_b32_e32 v2, 2, v0             ; d0 = tid * 4
  s_mov_b32         s25, 0
.Lmxs_v4_dlp:
  s_cmp_lt_u32 s25, s12
  s_cbranch_scc0 .Lmxs_v4_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lmxs_v4_dnx
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b128 v[16:19], v3, s[26:27]
  global_load_b128 v[20:23], v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1,  v16, v20
  v_fmac_f32_e32 v14, v17, v21
  v_fmac_f32_e32 v1,  v18, v22
  v_fmac_f32_e32 v14, v19, v23
.Lmxs_v4_dnx:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s25, s25, 256
  s_branch .Lmxs_v4_dlp

.Lmxs_v4_red:
  v_add_f32_e32 v1, v1, v14
  ds_store_b32  v7, v1 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  ; Parallel 64 -> 16 -> 4 -> 1 reduction (0 serial loops!)
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lmxs_v4_r16
  v_lshlrev_b32_e32 v8, 4, v0             ; tid * 16
  ds_load_b32 v9,  v8 offset:0
  ds_load_b32 v10, v8 offset:4
  ds_load_b32 v11, v8 offset:8
  ds_load_b32 v12, v8 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v9,  v9,  v10
  v_add_f32_e32 v11, v11, v12
  v_add_f32_e32 v9,  v9,  v11
  ds_store_b32  v7,  v9 offset:320
  s_waitcnt lgkmcnt(0)
.Lmxs_v4_r16:
  s_mov_b32 exec_lo, s28
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lmxs_v4_r0
  v_mov_b32_e32 v8, 0
  ds_load_b32 v9,  v8 offset:320
  ds_load_b32 v10, v8 offset:324
  ds_load_b32 v11, v8 offset:328
  ds_load_b32 v12, v8 offset:332
  ds_load_b32 v13, v8 offset:336
  ds_load_b32 v14, v8 offset:340
  ds_load_b32 v15, v8 offset:344
  ds_load_b32 v16, v8 offset:348
  ds_load_b32 v17, v8 offset:352
  ds_load_b32 v18, v8 offset:356
  ds_load_b32 v19, v8 offset:360
  ds_load_b32 v20, v8 offset:364
  ds_load_b32 v21, v8 offset:368
  ds_load_b32 v22, v8 offset:372
  ds_load_b32 v23, v8 offset:376
  ds_load_b32 v24, v8 offset:380
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v9,  v9,  v10
  v_add_f32_e32 v11, v11, v12
  v_add_f32_e32 v13, v13, v14
  v_add_f32_e32 v15, v15, v16
  v_add_f32_e32 v17, v17, v18
  v_add_f32_e32 v19, v19, v20
  v_add_f32_e32 v21, v21, v22
  v_add_f32_e32 v23, v23, v24
  v_add_f32_e32 v9,  v9,  v11
  v_add_f32_e32 v13, v13, v15
  v_add_f32_e32 v17, v17, v19
  v_add_f32_e32 v21, v21, v23
  v_add_f32_e32 v9,  v9,  v13
  v_add_f32_e32 v17, v17, v21
  v_add_f32_e32 v1,  v9,  v17
  v_mul_f32_e32 v1,  s20, v1
  s_lshl_b32    s25, s24, 2
  v_mov_b32_e32 v8,  s25
  ds_store_b32  v8,  v1 offset:256
  s_waitcnt lgkmcnt(0)
.Lmxs_v4_r0:
  s_mov_b32 exec_lo, s28
  s_barrier
  s_add_u32 s24, s24, 1
  s_branch .Lmxs_v4_klp

.Lmxs_scalar:
  s_mov_b32 s24, 0                        ; k = 0
.Lmxs_klp:
  s_cmp_lt_u32 s24, s13
  s_cbranch_scc0 .Lmxs_sm

  ; state_k_va = states + k * st_nb1 -> s[26:27]
  s_mul_i32    s22, s24, s15
  s_mul_hi_u32 s23, s24, s15
  s_add_u32    s26, s4,  s22
  s_addc_u32   s27, s5,  s23

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32 s25, 0
.Lmxs_dlp:
  s_cmp_lt_u32 s25, s12
  s_cbranch_scc0 .Lmxs_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lmxs_dnx
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[26:27]
  global_load_b32 v5, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v5
.Lmxs_dnx:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s25, s25, 64
  s_branch .Lmxs_dlp

.Lmxs_red:
  ds_store_b32 v7, v1
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lmxs_r32
  v_add_nc_u32_e32 v8, 128, v7
  ds_load_b32 v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v9
  ds_store_b32 v7, v1
  s_waitcnt lgkmcnt(0)
.Lmxs_r32:
  s_mov_b32 exec_lo, s28
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lmxs_r0
  s_mov_b32 s25, 4
.Lmxs_r0lp:
  s_cmp_lt_u32 s25, 128
  s_cbranch_scc0 .Lmxs_r0dn
  v_mov_b32_e32 v8, s25
  ds_load_b32 v9, v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v9
  s_add_u32 s25, s25, 4
  s_branch .Lmxs_r0lp
.Lmxs_r0dn:
  v_mul_f32_e32 v1, s20, v1
  s_lshl_b32    s25, s24, 2
  v_mov_b32_e32 v8,  s25
  ds_store_b32  v8,  v1 offset:256
  s_waitcnt lgkmcnt(0)
.Lmxs_r0:
  s_mov_b32 exec_lo, s28
  s_barrier
  s_add_u32 s24, s24, 1
  s_branch .Lmxs_klp

.Lmxs_sm:
  ; Lane 0 computes softmax over scores[0..K_tot-1] at LDS+256 -> writes probs_va[0..K_tot-1]
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lmxs_exit
  v_mov_b32_e32 v8, 0
  ds_load_b32   v1, v8 offset:256         ; max_v = scores[0]
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s24, 1
.Lmxs_maxlp:
  s_cmp_lt_u32 s24, s13
  s_cbranch_scc0 .Lmxs_explp_init
  s_lshl_b32 s25, s24, 2
  v_mov_b32_e32 v8, s25
  ds_load_b32 v9, v8 offset:256
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v1, v1, v9
  s_add_u32 s24, s24, 1
  s_branch .Lmxs_maxlp

.Lmxs_explp_init:
  v_mov_b32_e32 v2, 0                     ; sum_exp = 0
  s_mov_b32 s24, 0
.Lmxs_explp:
  s_cmp_lt_u32 s24, s13
  s_cbranch_scc0 .Lmxs_norm_init
  s_lshl_b32 s25, s24, 2
  v_mov_b32_e32 v8, s25
  ds_load_b32 v9, v8 offset:256
  s_waitcnt lgkmcnt(0)
  v_sub_f32_e32 v9, v9, v1
  v_mul_f32_e32 v9, 0x3fb8aa3b, v9
  v_exp_f32_e32 v9, v9
  s_nop 0
  v_add_f32_e32 v2, v2, v9
  ds_store_b32  v8, v9 offset:256
  s_waitcnt lgkmcnt(0)
  s_add_u32 s24, s24, 1
  s_branch .Lmxs_explp

.Lmxs_norm_init:
  v_rcp_f32_e32 v2, v2
  s_nop 0
  s_mov_b32 s24, 0
.Lmxs_normlp:
  s_cmp_lt_u32 s24, s13
  s_cbranch_scc0 .Lmxs_exit
  s_lshl_b32 s25, s24, 2
  v_mov_b32_e32 v8, s25
  ds_load_b32 v9, v8 offset:256
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v9, v9, v2
  global_store_b32 v8, v9, s[8:9]
  s_add_u32 s24, s24, 1
  s_branch .Lmxs_normlp

.Lmxs_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 7. inkling_mix_apply_f32: fused TRANSPOSE + CONT + MUL_MAT(scores, states_T)
;    dst[q, d, t] = sum_{k=0..K_tot-1} probs[k, q, t] * states[d, k, t]
;    grid = { ceil(D/64), T, 1 }, wg = { 64, 1, 1 }, 0 LDS, 100% coalesced!
; =============================================================================
.kernel inkling_mix_apply_f32
  .workgroup_id x y
  .vgprs 10
  .sgprs 36
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x00      ; states_va[4:5], query_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; probs_va[8:9], dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; D(12), K_tot(13), n_q(14), st_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; st_nb2(16), q_nb1(17), p_nb1(18), p_nb2(19)
  s_load_b64  s[20:21], s[0:1], 0x40      ; d_nb1(20), d_nb2(21)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32       s22, s2, 6
  v_add_nc_u32_e32 v1,  s22, v0           ; d = wg_x*64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz  .Lmxa_exit

  ; Advance states, probs, dst by t = wg_y (s3)
  s_mul_i32    s24, s3, s16
  s_mul_hi_u32 s25, s3, s16
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25

  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  v_lshlrev_b32_e32 v2, 2, v1             ; d * 4
  v_mul_lo_u32      v3, v1, s20           ; d * d_nb1

  s_mov_b32 s26, 0                        ; q = 0
.Lmxa_qlp:
  s_cmp_lt_u32 s26, s14
  s_cbranch_scc0 .Lmxa_exit
  ; pq_va = probs + q * p_nb1 -> s[28:29]
  s_mul_i32    s24, s26, s18
  s_mul_hi_u32 s25, s26, s18
  s_add_u32    s28, s8,  s24
  s_addc_u32   s29, s9,  s25

  v_mov_b32_e32 v4, 0                     ; acc
  s_mov_b32 s27, 0                        ; k = 0
  s_mov_b32 s30, s4                       ; st_k_lo
  s_mov_b32 s31, s5                       ; st_k_hi
.Lmxa_klp:
  s_cmp_lt_u32 s27, s13
  s_cbranch_scc0 .Lmxa_qst
  s_lshl_b32 s24, s27, 2
  v_mov_b32_e32 v6, s24
  global_load_b32 v6, v6, s[28:29]        ; prob = probs[k, q, t] (coherent vL0/glc load!)
  global_load_b32 v5, v2, s[30:31]        ; state = states[d, k, t] (coalesced!)
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v6, v5
  s_add_u32  s30, s30, s15
  s_addc_u32 s31, s31, 0
  s_add_u32  s27, s27, 1
  s_branch .Lmxa_klp

.Lmxa_qst:
  s_lshl_b32       s24, s26, 2
  v_add_nc_u32_e32 v6,  s24, v3           ; d * d_nb1 + q * 4
  global_store_b32 v6,  v4,  s[10:11]
  s_add_u32 s26, s26, 1
  s_branch .Lmxa_qlp

.Lmxa_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 8. inkling_ctrl_down_f32: fused CONCAT + RMS_NORM + MUL_MAT(ctrl_down [2*D, R])
;    Uses dot linearity: h[r,t] = inv_rms(cur)*(W0[r]@cur) + inv_rms(msg)*(W1[r]@msg)
;    Optimized: 2x software-pipelined double-buffered b128 loop (slc weights) + 1-barrier DPP reduce (32 B LDS)!
;    grid = { R, T, 1 }, wg = { 64, 1, 1 }, LDS = 32 B
; =============================================================================
.kernel inkling_ctrl_down_f32
  .workgroup_id x y
  .vgprs 48
  .sgprs 40
  .lds 32
  .kernarg_size 72
  .max_workgroup_size 64
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x00      ; w_va[4:5], cur_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; msg_va[8:9], dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; D(12), R(13), w_nb1(14), cur_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; msg_nb0(16), msg_nb1(17), dst_nb1(18), eps(19)
  s_load_b32  s20,      s[0:1], 0x40      ; inv_D(20)
  s_waitcnt lgkmcnt(0)

  ; w0 = w_va + r * w_nb1 -> s[4:5]; w1 = w0 + D * 4 -> s[22:23]
  s_mul_i32    s24, s2, s14
  s_mul_hi_u32 s25, s2, s14
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25
  s_lshl_b32   s24, s12, 2
  s_add_u32    s22, s4,  s24
  s_addc_u32   s23, s5,  0

  ; Advance cur, msg, dst by t = wg_y (s3)
  s_mul_i32    s24, s3, s15
  s_mul_hi_u32 s25, s3, s15
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25

  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mul_i32    s24, s3, s18
  s_mul_hi_u32 s25, s3, s18
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  v_mov_b32_e32 v1, 0                     ; dot0
  v_mov_b32_e32 v2, 0                     ; dot1
  v_mov_b32_e32 v3, 0                     ; ss0
  v_mov_b32_e32 v4, 0                     ; ss1

  ; Fast double-buffered branchless path when (D & 255) == 0 && D >= 256 (always true for D=2304!)
  s_and_b32    s24, s12, 255
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .Licd_chk4
  s_cmp_gt_u32 s12, 0
  s_cbranch_scc0 .Licd_red

  v_lshlrev_b32_e32 v6, 4, v0             ; tid * 16 B
  s_lshr_b32        s26, s12, 8           ; n_iter = D / 256 (>= 1)
  s_cmp_eq_u32      s16, 4
  s_cbranch_scc0    .Licd_db_strided

  ; Contiguous double-buffered b128 loop (slc on w0/w1!)
  global_load_b128 v[8:11],  v6, s[6:7]
  global_load_b128 v[12:15], v6, s[8:9]
  global_load_b128 v[16:19], v6, s[4:5] slc
  global_load_b128 v[20:23], v6, s[22:23] slc
  s_sub_u32        s26, s26, 1
  s_cmp_eq_u32     s26, 0
  s_cbranch_scc1   .Licd_dbc_lastA
  v_add_nc_u32_e32 v6, 1024, v6
.Licd_dbc_lp:
  global_load_b128 v[24:27], v6, s[6:7]
  global_load_b128 v[28:31], v6, s[8:9]
  global_load_b128 v[32:35], v6, s[4:5] slc
  global_load_b128 v[36:39], v6, s[22:23] slc
  s_waitcnt vmcnt(4)
  v_fmac_f32_e32 v1, v16, v8
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v4, v12, v12
  v_fmac_f32_e32 v1, v17, v9
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v4, v13, v13
  v_fmac_f32_e32 v1, v18, v10
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v3, v10, v10
  v_fmac_f32_e32 v4, v14, v14
  v_fmac_f32_e32 v1, v19, v11
  v_fmac_f32_e32 v2, v23, v15
  v_fmac_f32_e32 v3, v11, v11
  v_fmac_f32_e32 v4, v15, v15
  s_sub_u32        s26, s26, 1
  s_cmp_eq_u32     s26, 0
  s_cbranch_scc1   .Licd_dbc_lastB
  v_add_nc_u32_e32 v6, 1024, v6
  global_load_b128 v[8:11],  v6, s[6:7]
  global_load_b128 v[12:15], v6, s[8:9]
  global_load_b128 v[16:19], v6, s[4:5] slc
  global_load_b128 v[20:23], v6, s[22:23] slc
  s_waitcnt vmcnt(4)
  v_fmac_f32_e32 v1, v32, v24
  v_fmac_f32_e32 v2, v36, v28
  v_fmac_f32_e32 v3, v24, v24
  v_fmac_f32_e32 v4, v28, v28
  v_fmac_f32_e32 v1, v33, v25
  v_fmac_f32_e32 v2, v37, v29
  v_fmac_f32_e32 v3, v25, v25
  v_fmac_f32_e32 v4, v29, v29
  v_fmac_f32_e32 v1, v34, v26
  v_fmac_f32_e32 v2, v38, v30
  v_fmac_f32_e32 v3, v26, v26
  v_fmac_f32_e32 v4, v30, v30
  v_fmac_f32_e32 v1, v35, v27
  v_fmac_f32_e32 v2, v39, v31
  v_fmac_f32_e32 v3, v27, v27
  v_fmac_f32_e32 v4, v31, v31
  s_sub_u32        s26, s26, 1
  s_cmp_eq_u32     s26, 0
  s_cbranch_scc1   .Licd_dbc_lastA
  v_add_nc_u32_e32 v6, 1024, v6
  s_branch .Licd_dbc_lp
.Licd_dbc_lastA:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v8
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v4, v12, v12
  v_fmac_f32_e32 v1, v17, v9
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v4, v13, v13
  v_fmac_f32_e32 v1, v18, v10
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v3, v10, v10
  v_fmac_f32_e32 v4, v14, v14
  v_fmac_f32_e32 v1, v19, v11
  v_fmac_f32_e32 v2, v23, v15
  v_fmac_f32_e32 v3, v11, v11
  v_fmac_f32_e32 v4, v15, v15
  s_branch .Licd_red
.Licd_dbc_lastB:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v32, v24
  v_fmac_f32_e32 v2, v36, v28
  v_fmac_f32_e32 v3, v24, v24
  v_fmac_f32_e32 v4, v28, v28
  v_fmac_f32_e32 v1, v33, v25
  v_fmac_f32_e32 v2, v37, v29
  v_fmac_f32_e32 v3, v25, v25
  v_fmac_f32_e32 v4, v29, v29
  v_fmac_f32_e32 v1, v34, v26
  v_fmac_f32_e32 v2, v38, v30
  v_fmac_f32_e32 v3, v26, v26
  v_fmac_f32_e32 v4, v30, v30
  v_fmac_f32_e32 v1, v35, v27
  v_fmac_f32_e32 v2, v39, v31
  v_fmac_f32_e32 v3, v27, v27
  v_fmac_f32_e32 v4, v31, v31
  s_branch .Licd_red

  ; Strided-msg double-buffered loop (D % 256 == 0, slc on w0/w1!)
.Licd_db_strided:
  s_lshl_b32 s28, s16, 1                  ; 2 * msg_nb0
  s_add_u32  s29, s28, s16                ; 3 * msg_nb0
  s_lshl_b32 s31, s16, 8                  ; 256 * msg_nb0
  v_lshlrev_b32_e32 v5, 2, v0             ; d0 = tid * 4
  v_mul_lo_u32      v40, v5, s16
  v_add_nc_u32_e32  v41, s16, v40
  v_add_nc_u32_e32  v42, s28, v40
  v_add_nc_u32_e32  v43, s29, v40
  global_load_b128 v[8:11],  v6,  s[6:7]
  global_load_b32  v12,      v40, s[8:9]
  global_load_b32  v13,      v41, s[8:9]
  global_load_b32  v14,      v42, s[8:9]
  global_load_b32  v15,      v43, s[8:9]
  global_load_b128 v[16:19], v6,  s[4:5] slc
  global_load_b128 v[20:23], v6,  s[22:23] slc
  s_sub_u32        s26, s26, 1
  s_cmp_eq_u32     s26, 0
  s_cbranch_scc1   .Licd_dbc_lastA
.Licd_dbs_lp:
  v_add_nc_u32_e32 v6,  1024, v6
  v_add_nc_u32_e32 v40, s31,  v40
  v_add_nc_u32_e32 v41, s31,  v41
  v_add_nc_u32_e32 v42, s31,  v42
  v_add_nc_u32_e32 v43, s31,  v43
  global_load_b128 v[24:27], v6,  s[6:7]
  global_load_b32  v28,      v40, s[8:9]
  global_load_b32  v29,      v41, s[8:9]
  global_load_b32  v30,      v42, s[8:9]
  global_load_b32  v31,      v43, s[8:9]
  global_load_b128 v[32:35], v6,  s[4:5] slc
  global_load_b128 v[36:39], v6,  s[22:23] slc
  s_waitcnt vmcnt(7)
  v_fmac_f32_e32 v1, v16, v8
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v4, v12, v12
  v_fmac_f32_e32 v1, v17, v9
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v4, v13, v13
  v_fmac_f32_e32 v1, v18, v10
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v3, v10, v10
  v_fmac_f32_e32 v4, v14, v14
  v_fmac_f32_e32 v1, v19, v11
  v_fmac_f32_e32 v2, v23, v15
  v_fmac_f32_e32 v3, v11, v11
  v_fmac_f32_e32 v4, v15, v15
  s_sub_u32        s26, s26, 1
  s_cmp_eq_u32     s26, 0
  s_cbranch_scc1   .Licd_dbc_lastB
  v_add_nc_u32_e32 v6,  1024, v6
  v_add_nc_u32_e32 v40, s31,  v40
  v_add_nc_u32_e32 v41, s31,  v41
  v_add_nc_u32_e32 v42, s31,  v42
  v_add_nc_u32_e32 v43, s31,  v43
  global_load_b128 v[8:11],  v6,  s[6:7]
  global_load_b32  v12,      v40, s[8:9]
  global_load_b32  v13,      v41, s[8:9]
  global_load_b32  v14,      v42, s[8:9]
  global_load_b32  v15,      v43, s[8:9]
  global_load_b128 v[16:19], v6,  s[4:5] slc
  global_load_b128 v[20:23], v6,  s[22:23] slc
  s_waitcnt vmcnt(7)
  v_fmac_f32_e32 v1, v32, v24
  v_fmac_f32_e32 v2, v36, v28
  v_fmac_f32_e32 v3, v24, v24
  v_fmac_f32_e32 v4, v28, v28
  v_fmac_f32_e32 v1, v33, v25
  v_fmac_f32_e32 v2, v37, v29
  v_fmac_f32_e32 v3, v25, v25
  v_fmac_f32_e32 v4, v29, v29
  v_fmac_f32_e32 v1, v34, v26
  v_fmac_f32_e32 v2, v38, v30
  v_fmac_f32_e32 v3, v26, v26
  v_fmac_f32_e32 v4, v30, v30
  v_fmac_f32_e32 v1, v35, v27
  v_fmac_f32_e32 v2, v39, v31
  v_fmac_f32_e32 v3, v27, v27
  v_fmac_f32_e32 v4, v31, v31
  s_sub_u32        s26, s26, 1
  s_cmp_eq_u32     s26, 0
  s_cbranch_scc1   .Licd_dbc_lastA
  s_branch .Licd_dbs_lp

.Licd_chk4:
  s_and_b32 s24, s12, 3
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc0 .Licd_scalar

  v_lshlrev_b32_e32 v5, 2, v0             ; d0 = tid * 4
  s_mov_b32 s26, 0
  s_cmp_eq_u32 s16, 4
  s_cbranch_scc0 .Licd_v4_strided

.Licd_v4_lp:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Licd_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licd_v4_nx
  v_lshlrev_b32_e32 v6, 2, v5
  global_load_b128 v[8:11],  v6, s[6:7]
  global_load_b128 v[12:15], v6, s[8:9]
  global_load_b128 v[16:19], v6, s[4:5] slc
  global_load_b128 v[20:23], v6, s[22:23] slc
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v8
  v_fmac_f32_e32 v1, v17, v9
  v_fmac_f32_e32 v1, v18, v10
  v_fmac_f32_e32 v1, v19, v11
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v2, v23, v15
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v3, v10, v10
  v_fmac_f32_e32 v3, v11, v11
  v_fmac_f32_e32 v4, v12, v12
  v_fmac_f32_e32 v4, v13, v13
  v_fmac_f32_e32 v4, v14, v14
  v_fmac_f32_e32 v4, v15, v15
.Licd_v4_nx:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v5, 256, v5
  s_add_u32 s26, s26, 256
  s_branch .Licd_v4_lp

.Licd_v4_strided:
  s_lshl_b32 s28, s16, 1
  s_add_u32  s29, s28, s16
.Licd_v4s_lp:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Licd_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licd_v4s_nx
  v_lshlrev_b32_e32 v6, 2, v5
  v_mul_lo_u32      v7, v5, s16
  v_add_nc_u32_e32  v24, s16, v7
  v_add_nc_u32_e32  v25, s28, v7
  v_add_nc_u32_e32  v26, s29, v7
  global_load_b128 v[8:11],  v6,  s[6:7]
  global_load_b32  v12,      v7,  s[8:9]
  global_load_b32  v13,      v24, s[8:9]
  global_load_b32  v14,      v25, s[8:9]
  global_load_b32  v15,      v26, s[8:9]
  global_load_b128 v[16:19], v6,  s[4:5] slc
  global_load_b128 v[20:23], v6,  s[22:23] slc
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v8
  v_fmac_f32_e32 v1, v17, v9
  v_fmac_f32_e32 v1, v18, v10
  v_fmac_f32_e32 v1, v19, v11
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v2, v23, v15
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v3, v10, v10
  v_fmac_f32_e32 v3, v11, v11
  v_fmac_f32_e32 v4, v12, v12
  v_fmac_f32_e32 v4, v13, v13
  v_fmac_f32_e32 v4, v14, v14
  v_fmac_f32_e32 v4, v15, v15
.Licd_v4s_nx:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v5, 256, v5
  s_add_u32 s26, s26, 256
  s_branch .Licd_v4s_lp

.Licd_scalar:
  v_mov_b32_e32 v5, v0
  s_mov_b32 s26, 0
.Licd_lp:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Licd_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licd_nx
  v_lshlrev_b32_e32 v6, 2, v5
  v_mul_lo_u32      v7, v5, s16
  global_load_b32 v8,  v6, s[6:7]
  global_load_b32 v9,  v7, s[8:9]
  global_load_b32 v10, v6, s[4:5] slc
  global_load_b32 v11, v6, s[22:23] slc
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v10, v8
  v_fmac_f32_e32 v2, v11, v9
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v4, v9,  v9
.Licd_nx:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v5, 64, v5
  s_add_u32 s26, s26, 64
  s_branch .Licd_lp

.Licd_red:
  ; 1-barrier DPP Wave32 reduction (replaces 3 barriers & 36 LDS ops with 1 barrier & 32 B LDS!)
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v8,  v1 offset:0x401f
  ds_swizzle_b32 v9,  v2 offset:0x401f
  ds_swizzle_b32 v10, v3 offset:0x401f
  ds_swizzle_b32 v11, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v2, v2, v9
  v_add_f32_e32 v3, v3, v10
  v_add_f32_e32 v4, v4, v11

  v_and_b32_e32     v6, 31, v0
  v_lshrrev_b32_e32 v7, 5,  v0            ; wave (0 or 1)
  v_cmp_eq_u32_e32  vcc_lo, 0, v6
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licd_wst_dn
  v_lshlrev_b32_e32 v7, 4, v7             ; wave * 16 B
  ds_store_b128     v7, v[1:4]
.Licd_wst_dn:
  s_mov_b32 exec_lo, s30
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licd_exit
  v_mov_b32_e32 v6, 0
  ds_load_b128  v[8:11], v6 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8                ; dot0
  v_add_f32_e32 v2, v2, v9                ; dot1
  v_add_f32_e32 v3, v3, v10               ; ss0
  v_add_f32_e32 v4, v4, v11               ; ss1
  v_mul_f32_e32 v3, s20, v3
  v_mul_f32_e32 v4, s20, v4
  v_add_f32_e32 v3, s19, v3
  v_add_f32_e32 v4, s19, v4
  v_rsq_f32_e32 v3, v3
  v_rsq_f32_e32 v4, v4
  v_mul_f32_e32  v1, v1, v3
  v_fmac_f32_e32 v1, v2, v4
  s_lshl_b32    s24, s2, 2
  v_mov_b32_e32 v6,  s24
  global_store_b32 v6, v1, s[10:11]

.Licd_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 9. inkling_ctrl_apply_f32: fused gain/forget GEMMs (R=64) + 2x TANH + (1-f)*cur + g*msg
;    Optimized: 1 SINGLE vmcnt(0) batch (h + all 8 slc weights + cur/msg!), 1-cycle DPP
;    Wave32 reduce, 1 barrier (down from 2), 64 B LDS (down from 2,304 B), interleaved tanh!
;    grid = { ceil(D/4), T, 1 }, wg = { 64, 1, 1 }
; =============================================================================
.kernel inkling_ctrl_apply_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 44
  .lds 64
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x00      ; h_va[4:5], wg_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wf_va[8:9], cur_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; msg_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; D(16), h_nb1(17), wg_nb1(18), wf_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; cur_nb1(20), msg_nb0(21), msg_nb1(22), dst_nb1(23)
  s_waitcnt lgkmcnt(0)

  ; Advance h, cur, msg, dst by t = wg_y (s3)
  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25

  s_mul_i32    s24, s3, s20
  s_mul_hi_u32 s25, s3, s20
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_mul_i32    s24, s3, s23
  s_mul_hi_u32 s25, s3, s23
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25

  v_lshlrev_b32_e32 v1, 2, v0             ; tid * 4
  s_lshl_b32        s26, s2, 2            ; d0 = wg_x * 4
  s_sub_u32         s27, s16, 1           ; D - 1 (clamp max for tail)

  ; Compute clamped row indices d0..d3 -> issue ALL 8 weights + h + cur/msg in 1 SINGLE vmcnt(0) batch!
  global_load_b32 v2, v1, s[4:5]          ; h[tid]

  s_min_u32    s28, s26, s27
  s_mul_i32    s24, s28, s18
  s_mul_hi_u32 s25, s28, s18
  s_add_u32    s30, s6,  s24
  s_addc_u32   s31, s7,  s25
  s_mul_i32    s24, s28, s19
  s_mul_hi_u32 s25, s28, s19
  s_add_u32    s32, s8,  s24
  s_addc_u32   s33, s9,  s25
  global_load_b32 v3, v1, s[30:31] slc    ; wg[0]
  global_load_b32 v7, v1, s[32:33] slc    ; wf[0]

  s_add_u32    s28, s26, 1
  s_min_u32    s28, s28, s27
  s_mul_i32    s24, s28, s18
  s_mul_hi_u32 s25, s28, s18
  s_add_u32    s30, s6,  s24
  s_addc_u32   s31, s7,  s25
  s_mul_i32    s24, s28, s19
  s_mul_hi_u32 s25, s28, s19
  s_add_u32    s32, s8,  s24
  s_addc_u32   s33, s9,  s25
  global_load_b32 v4, v1, s[30:31] slc    ; wg[1]
  global_load_b32 v8, v1, s[32:33] slc    ; wf[1]

  s_add_u32    s28, s26, 2
  s_min_u32    s28, s28, s27
  s_mul_i32    s24, s28, s18
  s_mul_hi_u32 s25, s28, s18
  s_add_u32    s30, s6,  s24
  s_addc_u32   s31, s7,  s25
  s_mul_i32    s24, s28, s19
  s_mul_hi_u32 s25, s28, s19
  s_add_u32    s32, s8,  s24
  s_addc_u32   s33, s9,  s25
  global_load_b32 v5, v1, s[30:31] slc    ; wg[2]
  global_load_b32 v9, v1, s[32:33] slc    ; wf[2]

  s_add_u32    s28, s26, 3
  s_min_u32    s28, s28, s27
  s_mul_i32    s24, s28, s18
  s_mul_hi_u32 s25, s28, s18
  s_add_u32    s30, s6,  s24
  s_addc_u32   s31, s7,  s25
  s_mul_i32    s24, s28, s19
  s_mul_hi_u32 s25, s28, s19
  s_add_u32    s32, s8,  s24
  s_addc_u32   s33, s9,  s25
  global_load_b32 v6,  v1, s[30:31] slc   ; wg[3]
  global_load_b32 v10, v1, s[32:33] slc   ; wf[3]

  ; Preload cur[d0+lane] & msg[d0+lane] on lanes 0..3 IN THE SAME BATCH!
  v_add_nc_u32_e32 v14, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_mov_b32        s36, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s16, v14
  s_and_b32        s36, s36, vcc_lo
  s_and_saveexec_b32 s38, s36
  s_cbranch_execz .Lica_cm_sk
  v_lshlrev_b32_e32 v15, 2, v14
  v_mul_lo_u32      v16, v14, s21
  global_load_b32 v12, v15, s[10:11]      ; cur[d]
  global_load_b32 v13, v16, s[12:13]      ; msg[d]
.Lica_cm_sk:
  s_mov_b32 exec_lo, s38

  s_waitcnt vmcnt(0)

  v_mul_f32_e32 v3,  v3,  v2
  v_mul_f32_e32 v4,  v4,  v2
  v_mul_f32_e32 v5,  v5,  v2
  v_mul_f32_e32 v6,  v6,  v2
  v_mul_f32_e32 v7,  v7,  v2
  v_mul_f32_e32 v8,  v8,  v2
  v_mul_f32_e32 v9,  v9,  v2
  v_mul_f32_e32 v10, v10, v2

  ; 1-cycle DPP Wave32 reduction for all 8 dot products (v[3:10])
  v_add_f32_dpp v3,  v3,  v3  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4,  v4,  v4  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5,  v5,  v5  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6,  v6,  v6  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7,  v7,  v7  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8,  v8,  v8  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9,  v9,  v9  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf

  v_add_f32_dpp v3,  v3,  v3  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4,  v4,  v4  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5,  v5,  v5  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6,  v6,  v6  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7,  v7,  v7  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8,  v8,  v8  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9,  v9,  v9  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

  v_add_f32_dpp v3,  v3,  v3  row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4,  v4,  v4  row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5,  v5,  v5  row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6,  v6,  v6  row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7,  v7,  v7  row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8,  v8,  v8  row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9,  v9,  v9  row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 row_half_mirror row_mask:0xf bank_mask:0xf

  v_add_f32_dpp v3,  v3,  v3  row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4,  v4,  v4  row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v5,  v5,  v5  row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6,  v6,  v6  row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7,  v7,  v7  row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v8,  v8,  v8  row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v9,  v9,  v9  row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 row_mirror row_mask:0xf bank_mask:0xf

  ds_swizzle_b32 v16, v3  offset:0x401f
  ds_swizzle_b32 v17, v4  offset:0x401f
  ds_swizzle_b32 v18, v5  offset:0x401f
  ds_swizzle_b32 v19, v6  offset:0x401f
  ds_swizzle_b32 v20, v7  offset:0x401f
  ds_swizzle_b32 v21, v8  offset:0x401f
  ds_swizzle_b32 v22, v9  offset:0x401f
  ds_swizzle_b32 v23, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v3,  v16
  v_add_f32_e32 v17, v4,  v17
  v_add_f32_e32 v18, v5,  v18
  v_add_f32_e32 v19, v6,  v19
  v_add_f32_e32 v20, v7,  v20
  v_add_f32_e32 v21, v8,  v21
  v_add_f32_e32 v22, v9,  v22
  v_add_f32_e32 v23, v10, v23

  ; Wave 0 lane 0 -> LDS[0..31], Wave 1 lane 0 -> LDS[32..63], 1 SINGLE s_barrier!
  v_and_b32_e32     v11, 31, v0
  v_lshrrev_b32_e32 v24, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v11
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lica_wst_dn
  v_lshlrev_b32_e32 v24, 5, v24           ; wave * 32 B
  ds_store_b128     v24, v[16:19] offset:0
  ds_store_b128     v24, v[20:23] offset:16
.Lica_wst_dn:
  s_mov_b32 exec_lo, s38
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Active lanes 0..3 (s36 = (tid < 4 && d < D)): combine wave0+wave1, interleaved tanh, blend, store!
  s_and_saveexec_b32 s38, s36
  s_cbranch_execz .Lica_exit
  ds_load_b32 v3, v1 offset:0             ; g_w0[r]
  ds_load_b32 v4, v1 offset:32            ; g_w1[r]
  ds_load_b32 v5, v1 offset:16            ; f_w0[r]
  ds_load_b32 v8, v1 offset:48            ; f_w1[r]
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v3, v4                ; g_dot
  v_add_f32_e32 v7, v5, v8                ; f_dot

  ; Interleaved tanh(g_dot) & tanh(f_dot) -> 0 s_nop stalls!
  v_add_f32_e32 v6, v6, v6
  v_add_f32_e32 v7, v7, v7
  v_max_f32_e32 v6, 0xc1a00000, v6
  v_max_f32_e32 v7, 0xc1a00000, v7
  v_min_f32_e32 v6, 0x41a00000, v6
  v_min_f32_e32 v7, 0x41a00000, v7
  v_mul_f32_e32 v6, 0x3fb8aa3b, v6
  v_mul_f32_e32 v7, 0x3fb8aa3b, v7
  v_exp_f32_e32 v6, v6
  v_exp_f32_e32 v7, v7
  v_add_f32_e32 v6, 0x3f800000, v6
  v_add_f32_e32 v7, 0x3f800000, v7
  v_rcp_f32_e32 v6, v6
  v_rcp_f32_e32 v7, v7
  v_mul_f32_e32 v6, 0xc0000000, v6
  v_mul_f32_e32 v7, 0xc0000000, v7
  v_add_f32_e32 v6, 0x3f800000, v6        ; g
  v_add_f32_e32 v7, 0x3f800000, v7        ; f

  ; out = (cur - f*cur) + g*msg (v12 = cur, v13 = msg already loaded in batch 1!)
  v_mul_f32_e32  v8, v7,  v12
  v_sub_f32_e32  v8, v12, v8
  v_fmac_f32_e32 v8, v6,  v13
  global_store_b32 v15, v8, s[14:15]

.Lica_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 9b. inkling_ctrl_down_q8_0: 4-wide b128+b32+v_bfe_i32 fused CONCAT + RMS_NORM + MUL_MAT(ctrl_down Q8_0 [2*D, R])
;     block_q8_0: { fp16 d (2B), int8 qs[32] (32B) } = 34 B. 8 lanes/block -> 8 blocks (256 elems)/iter!
;     grid = { R, T, 1 }, wg = { 64, 1, 1 }, LDS = 1280 B
; =============================================================================
.kernel inkling_ctrl_down_q8_0
  .workgroup_id x y
  .vgprs 28
  .sgprs 36
  .lds 1280
  .kernarg_size 72
  .max_workgroup_size 64
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x00      ; w_va[4:5], cur_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; msg_va[8:9], dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; D(12), R(13), w_nb1(14), cur_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; msg_nb0(16), msg_nb1(17), dst_nb1(18), eps(19)
  s_load_b32  s20,      s[0:1], 0x40      ; inv_D(20)
  s_waitcnt lgkmcnt(0)

  ; w0 = w_va + r * w_nb1 -> s[4:5]; w1 = w0 + (D / 32) * 34 -> s[22:23]
  s_mul_i32    s24, s2, s14
  s_mul_hi_u32 s25, s2, s14
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25
  s_lshr_b32   s24, s12, 5
  s_mul_i32    s24, s24, 34
  s_add_u32    s22, s4,  s24
  s_addc_u32   s23, s5,  0

  ; Advance cur, msg, dst by t = wg_y (s3)
  s_mul_i32    s24, s3, s15
  s_mul_hi_u32 s25, s3, s15
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25

  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mul_i32    s24, s3, s18
  s_mul_hi_u32 s25, s3, s18
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  v_mov_b32_e32 v1, 0                     ; dot0
  v_mov_b32_e32 v2, 0                     ; dot1
  v_mov_b32_e32 v3, 0                     ; ss0
  v_mov_b32_e32 v4, 0                     ; ss1

  ; 8 lanes per Q8_0 block (4 elems/lane): 64 lanes = 256 elems = 8 blocks/iter
  v_lshlrev_b32_e32 v5,  2, v0            ; d0 = tid * 4
  v_lshlrev_b32_e32 v6,  2, v5            ; cur_off = d0 * 4
  s_mov_b32         s24, 34
  v_lshrrev_b32_e32 v24, 3, v0            ; blk_idx = tid >> 3 (0..7)
  v_and_b32_e32     v25, 7, v0            ; sub = tid & 7 (0..7)
  v_mul_lo_u32      v24, s24, v24         ; blk_off = blk_idx * 34
  v_lshlrev_b32_e32 v25, 2, v25           ; sub * 4
  v_add_nc_u32_e32  v25, 2, v25
  v_add_nc_u32_e32  v25, v24, v25         ; q4_off = blk_off + 2 + sub * 4

  s_mov_b32  s26, 0                       ; d_base = 0
  s_mov_b32  s27, 272                     ; 8 * 34 B
  s_mov_b32  s32, 1024                    ; 256 * 4 B
  s_mov_b32  s34, 256                     ; 256 elems/iter

  s_cmp_eq_u32 s16, 4
  s_cbranch_scc0 .Licdq8_strided

.Licdq8_v4_lp:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Licdq8_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licdq8_v4_nx
  global_load_b128 v[8:11],  v6,  s[6:7]  ; cur[d0..d0+3]
  global_load_b128 v[12:15], v6,  s[8:9]  ; msg[d0..d0+3]
  global_load_u16  v16,      v24, s[4:5]  ; w0.d
  global_load_b32  v17,      v25, s[4:5]  ; w0.qs[4]
  global_load_u16  v18,      v24, s[22:23]; w1.d
  global_load_b32  v19,      v25, s[22:23]; w1.qs[4]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  v_bfe_i32         v20, v17, 0,  8
  v_bfe_i32         v21, v17, 8,  8
  v_bfe_i32         v22, v17, 16, 8
  v_bfe_i32         v23, v17, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v26, v20, v8
  v_fmac_f32_e32    v26, v21, v9
  v_fmac_f32_e32    v26, v22, v10
  v_fmac_f32_e32    v26, v23, v11
  v_fmac_f32_e32    v1,  v16, v26
  v_cvt_f32_f16_e32 v18, v18
  v_bfe_i32         v20, v19, 0,  8
  v_bfe_i32         v21, v19, 8,  8
  v_bfe_i32         v22, v19, 16, 8
  v_bfe_i32         v23, v19, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v27, v20, v12
  v_fmac_f32_e32    v27, v21, v13
  v_fmac_f32_e32    v27, v22, v14
  v_fmac_f32_e32    v27, v23, v15
  v_fmac_f32_e32    v2,  v18, v27
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v3, v10, v10
  v_fmac_f32_e32 v3, v11, v11
  v_fmac_f32_e32 v4, v12, v12
  v_fmac_f32_e32 v4, v13, v13
  v_fmac_f32_e32 v4, v14, v14
  v_fmac_f32_e32 v4, v15, v15
.Licdq8_v4_nx:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v5,  s34, v5
  v_add_nc_u32_e32 v6,  s32, v6
  v_add_nc_u32_e32 v24, s27, v24
  v_add_nc_u32_e32 v25, s27, v25
  s_add_u32 s26, s26, 256
  s_branch .Licdq8_v4_lp

.Licdq8_strided:
  v_mul_lo_u32 v7,  v5, s16               ; msg_off = d0 * msg_nb0
  s_lshl_b32   s28, s16, 1                ; 2 * msg_nb0
  s_add_u32    s29, s28, s16              ; 3 * msg_nb0
  s_lshl_b32   s33, s16, 8                ; 256 * msg_nb0
.Licdq8_v4s_lp:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Licdq8_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v5
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licdq8_v4s_nx
  v_add_nc_u32_e32 v20, s16, v7
  v_add_nc_u32_e32 v21, s28, v7
  v_add_nc_u32_e32 v22, s29, v7
  global_load_b128 v[8:11],  v6,  s[6:7]  ; cur[d0..d0+3]
  global_load_b32  v12,      v7,  s[8:9]
  global_load_b32  v13,      v20, s[8:9]
  global_load_b32  v14,      v21, s[8:9]
  global_load_b32  v15,      v22, s[8:9]
  global_load_u16  v16,      v24, s[4:5]
  global_load_b32  v17,      v25, s[4:5]
  global_load_u16  v18,      v24, s[22:23]
  global_load_b32  v19,      v25, s[22:23]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  v_bfe_i32         v20, v17, 0,  8
  v_bfe_i32         v21, v17, 8,  8
  v_bfe_i32         v22, v17, 16, 8
  v_bfe_i32         v23, v17, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v26, v20, v8
  v_fmac_f32_e32    v26, v21, v9
  v_fmac_f32_e32    v26, v22, v10
  v_fmac_f32_e32    v26, v23, v11
  v_fmac_f32_e32    v1,  v16, v26
  v_cvt_f32_f16_e32 v18, v18
  v_bfe_i32         v20, v19, 0,  8
  v_bfe_i32         v21, v19, 8,  8
  v_bfe_i32         v22, v19, 16, 8
  v_bfe_i32         v23, v19, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v27, v20, v12
  v_fmac_f32_e32    v27, v21, v13
  v_fmac_f32_e32    v27, v22, v14
  v_fmac_f32_e32    v27, v23, v15
  v_fmac_f32_e32    v2,  v18, v27
  v_fmac_f32_e32 v3, v8,  v8
  v_fmac_f32_e32 v3, v9,  v9
  v_fmac_f32_e32 v3, v10, v10
  v_fmac_f32_e32 v3, v11, v11
  v_fmac_f32_e32 v4, v12, v12
  v_fmac_f32_e32 v4, v13, v13
  v_fmac_f32_e32 v4, v14, v14
  v_fmac_f32_e32 v4, v15, v15
.Licdq8_v4s_nx:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v5,  s34, v5
  v_add_nc_u32_e32 v6,  s32, v6
  v_add_nc_u32_e32 v7,  s33, v7
  v_add_nc_u32_e32 v24, s27, v24
  v_add_nc_u32_e32 v25, s27, v25
  s_add_u32 s26, s26, 256
  s_branch .Licdq8_v4s_lp

.Licdq8_red:
  v_lshlrev_b32_e32 v6, 2, v0
  ds_store_b32 v6, v1 offset:0
  ds_store_b32 v6, v2 offset:256
  ds_store_b32 v6, v3 offset:512
  ds_store_b32 v6, v4 offset:768
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_lshrrev_b32_e32 v7, 4,  v0
  v_and_b32_e32     v8, 15, v0
  v_lshlrev_b32_e32 v7, 8,  v7
  v_lshlrev_b32_e32 v8, 4,  v8
  v_add_nc_u32_e32  v7, v7, v8
  ds_load_b32 v9,  v7 offset:0
  ds_load_b32 v10, v7 offset:4
  ds_load_b32 v11, v7 offset:8
  ds_load_b32 v12, v7 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v9,  v9,  v10
  v_add_f32_e32 v11, v11, v12
  v_add_f32_e32 v9,  v9,  v11
  ds_store_b32 v6, v9 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licdq8_fin
  v_lshrrev_b32_e32 v7, 2, v0
  v_and_b32_e32     v8, 3, v0
  v_lshlrev_b32_e32 v7, 6, v7
  v_lshlrev_b32_e32 v8, 4, v8
  v_add_nc_u32_e32  v7, v7, v8
  ds_load_b32 v9,  v7 offset:1024
  ds_load_b32 v10, v7 offset:1028
  ds_load_b32 v11, v7 offset:1032
  ds_load_b32 v12, v7 offset:1036
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v9,  v9,  v10
  v_add_f32_e32 v11, v11, v12
  v_add_f32_e32 v9,  v9,  v11
  ds_store_b32 v6, v9 offset:256
  s_waitcnt lgkmcnt(0)
.Licdq8_fin:
  s_mov_b32 exec_lo, s30
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licdq8_exit
  v_mov_b32_e32 v6, 0
  ds_load_b32 v1,  v6 offset:256
  ds_load_b32 v8,  v6 offset:260
  ds_load_b32 v9,  v6 offset:264
  ds_load_b32 v10, v6 offset:268
  ds_load_b32 v2,  v6 offset:272
  ds_load_b32 v11, v6 offset:276
  ds_load_b32 v12, v6 offset:280
  ds_load_b32 v13, v6 offset:284
  ds_load_b32 v3,  v6 offset:288
  ds_load_b32 v14, v6 offset:292
  ds_load_b32 v15, v6 offset:296
  ds_load_b32 v16, v6 offset:300
  ds_load_b32 v4,  v6 offset:304
  ds_load_b32 v17, v6 offset:308
  ds_load_b32 v18, v6 offset:312
  ds_load_b32 v19, v6 offset:316
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1,  v1,  v8
  v_add_f32_e32 v9,  v9,  v10
  v_add_f32_e32 v1,  v1,  v9
  v_add_f32_e32 v2,  v2,  v11
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v2,  v2,  v12
  v_add_f32_e32 v3,  v3,  v14
  v_add_f32_e32 v15, v15, v16
  v_add_f32_e32 v3,  v3,  v15
  v_add_f32_e32 v4,  v4,  v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v4,  v4,  v18

  v_mul_f32_e32 v3, s20, v3
  v_add_f32_e32 v3, s19, v3
  v_rsq_f32_e32 v3, v3
  s_nop 0
  v_mul_f32_e32 v4, s20, v4
  v_add_f32_e32 v4, s19, v4
  v_rsq_f32_e32 v4, v4
  s_nop 0
  v_mul_f32_e32  v1, v1, v3
  v_fmac_f32_e32 v1, v2, v4
  s_lshl_b32    s24, s2, 2
  v_mov_b32_e32 v6,  s24
  global_store_b32 v6, v1, s[10:11]

.Licdq8_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 9c. inkling_ctrl_apply_q8_0: Wave32 ZERO-barrier 4-wide b128+b32 Q8_0 (R=64, 8 rows/WG!)
;     Lanes 0..15 process row d0+2*p, lanes 16..31 process row d0+2*p+1 (p=0..3).
;     grid = { ceil(D/8), T, 1 }, wg = { 32, 1, 1 }, LDS = 256 B (ZERO s_barrier!)
; =============================================================================
.kernel inkling_ctrl_apply_q8_0
  .workgroup_id x y
  .vgprs 26
  .sgprs 40
  .lds 256
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x00      ; h_va[4:5], wg_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wf_va[8:9], cur_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; msg_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; D(16), h_nb1(17), wg_nb1(18), wf_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; cur_nb1(20), msg_nb0(21), msg_nb1(22), dst_nb1(23)
  s_waitcnt lgkmcnt(0)

  ; Advance h, cur, msg, dst by t = wg_y (s3)
  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25

  s_mul_i32    s24, s3, s20
  s_mul_hi_u32 s25, s3, s20
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_mul_i32    s24, s3, s23
  s_mul_hi_u32 s25, s3, s23
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25

  ; Half-wave setup: half = tid >> 4 (0 or 1), sl = tid & 15 (0..15)
  v_lshrrev_b32_e32 v22, 4,  v0           ; half (0 or 1)
  v_and_b32_e32     v23, 15, v0           ; sl (0..15)
  v_lshlrev_b32_e32 v1,  4,  v23          ; sl * 16 (4 floats = 16 B)
  global_load_b128  v[2:5], v1, s[4:5]    ; h[sl*4 .. sl*4+3]

  ; Q8_0 offsets within 68-byte row (R=64 = 2 blocks)
  s_mov_b32         s29, 34
  v_lshrrev_b32_e32 v14, 3,  v23          ; blk_idx = sl >> 3 (0 or 1)
  v_and_b32_e32     v15, 7,  v23          ; sub = sl & 7 (0..7)
  v_mul_lo_u32      v14, s29, v14         ; blk_off (0 or 34)
  v_lshlrev_b32_e32 v15, 2,  v15          ; sub * 4
  v_add_nc_u32_e32  v15, 2,  v15
  v_add_nc_u32_e32  v15, v14, v15         ; q4_off = blk_off + 2 + sub * 4
  v_lshlrev_b32_e32 v24, 2,  v0           ; tid * 4 (LDS byte offset)
  s_waitcnt vmcnt(0)

  ; d0 = wg_x * 8 -> s26; loop p = 0, 2, 4, 6 (4 pairs = 8 rows!)
  s_lshl_b32 s26, s2, 3
  s_mov_b32  s27, 0
.Licaq8_plp:
  s_cmp_lt_u32 s27, 8
  s_cbranch_scc0 .Licaq8_exit
  s_add_u32        s28, s26, s27          ; d_pair = d0 + p
  v_add_nc_u32_e32 v6,  s28, v22          ; d = d_pair + half
  v_cmp_gt_u32_e32 vcc_lo, s16, v6        ; d < D
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Licaq8_pnx

  v_mul_lo_u32     v7,  v6, s18           ; d * wg_nb1
  v_mul_lo_u32     v8,  v6, s19           ; d * wf_nb1
  v_add_nc_u32_e32 v18, v7, v14           ; wg_d_off
  v_add_nc_u32_e32 v19, v7, v15           ; wg_q_off
  v_add_nc_u32_e32 v20, v8, v14           ; wf_d_off
  v_add_nc_u32_e32 v21, v8, v15           ; wf_q_off
  global_load_u16  v9,  v18, s[6:7]       ; wg.d
  global_load_b32  v10, v19, s[6:7]       ; wg.qs[4]
  global_load_u16  v11, v20, s[8:9]       ; wf.d
  global_load_b32  v12, v21, s[8:9]       ; wf.qs[4]
  s_waitcnt vmcnt(0)

  v_cvt_f32_f16_e32 v9,  v9
  v_bfe_i32         v18, v10, 0,  8
  v_bfe_i32         v19, v10, 8,  8
  v_bfe_i32         v20, v10, 16, 8
  v_bfe_i32         v21, v10, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_cvt_f32_i32_e32 v19, v19
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_mul_f32_e32     v16, v18, v2
  v_fmac_f32_e32    v16, v19, v3
  v_fmac_f32_e32    v16, v20, v4
  v_fmac_f32_e32    v16, v21, v5
  v_mul_f32_e32     v16, v16, v9          ; g_part

  v_cvt_f32_f16_e32 v11, v11
  v_bfe_i32         v18, v12, 0,  8
  v_bfe_i32         v19, v12, 8,  8
  v_bfe_i32         v20, v12, 16, 8
  v_bfe_i32         v21, v12, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_cvt_f32_i32_e32 v19, v19
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_mul_f32_e32     v17, v18, v2
  v_fmac_f32_e32    v17, v19, v3
  v_fmac_f32_e32    v17, v20, v4
  v_fmac_f32_e32    v17, v21, v5
  v_mul_f32_e32     v17, v17, v11         ; f_part

  ; 16-lane lockstep Wave32 reduction in LDS (ZERO s_barrier!)
  ds_store_b32 v24, v16 offset:0
  ds_store_b32 v24, v17 offset:128
  s_waitcnt lgkmcnt(0)

  ; sl < 8: add +8 (32 bytes)
  v_cmp_gt_u32_e32 vcc_lo, 8, v23
  s_and_saveexec_b32 s38, vcc_lo
  ds_load_b32 v18, v24 offset:32
  ds_load_b32 v19, v24 offset:160
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v18
  v_add_f32_e32 v17, v17, v19
  ds_store_b32 v24, v16 offset:0
  ds_store_b32 v24, v17 offset:128
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s38

  ; sl < 4: add +4 (16 bytes)
  v_cmp_gt_u32_e32 vcc_lo, 4, v23
  s_and_saveexec_b32 s38, vcc_lo
  ds_load_b32 v18, v24 offset:16
  ds_load_b32 v19, v24 offset:144
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v18
  v_add_f32_e32 v17, v17, v19
  ds_store_b32 v24, v16 offset:0
  ds_store_b32 v24, v17 offset:128
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s38

  ; sl < 2: add +2 (8 bytes)
  v_cmp_gt_u32_e32 vcc_lo, 2, v23
  s_and_saveexec_b32 s38, vcc_lo
  ds_load_b32 v18, v24 offset:8
  ds_load_b32 v19, v24 offset:136
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v18
  v_add_f32_e32 v17, v17, v19
  ds_store_b32 v24, v16 offset:0
  ds_store_b32 v24, v17 offset:128
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s38

  ; sl == 0 (lanes 0 and 16): final +1 (4 bytes), load cur & msg, tanh, blend, store!
  v_cmp_eq_u32_e32 vcc_lo, 0, v23
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Licaq8_s0done
  ds_load_b32 v18, v24 offset:4
  ds_load_b32 v19, v24 offset:132
  v_lshlrev_b32_e32 v20, 2, v6
  v_mul_lo_u32      v21, v6, s21
  global_load_b32   v10, v20, s[10:11]    ; cur[d]
  global_load_b32   v11, v21, s[12:13]    ; msg[d]
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v18             ; g_dot
  v_add_f32_e32 v17, v17, v19             ; f_dot

  ; g = tanh(g_dot)
  v_add_f32_e32 v16, v16, v16
  v_max_f32_e32 v16, 0xc1a00000, v16
  v_min_f32_e32 v16, 0x41a00000, v16
  v_mul_f32_e32 v16, 0x3fb8aa3b, v16
  v_exp_f32_e32 v16, v16
  s_nop 0
  v_add_f32_e32 v16, 0x3f800000, v16
  v_rcp_f32_e32 v16, v16
  s_nop 0
  v_mul_f32_e32 v16, 0xc0000000, v16
  v_add_f32_e32 v16, 0x3f800000, v16

  ; f = tanh(f_dot)
  v_add_f32_e32 v17, v17, v17
  v_max_f32_e32 v17, 0xc1a00000, v17
  v_min_f32_e32 v17, 0x41a00000, v17
  v_mul_f32_e32 v17, 0x3fb8aa3b, v17
  v_exp_f32_e32 v17, v17
  s_nop 0
  v_add_f32_e32 v17, 0x3f800000, v17
  v_rcp_f32_e32 v17, v17
  s_nop 0
  v_mul_f32_e32 v17, 0xc0000000, v17
  v_add_f32_e32 v17, 0x3f800000, v17

  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v12, v17, v10
  v_sub_f32_e32  v12, v10, v12
  v_fmac_f32_e32 v12, v16, v11
  global_store_b32 v20, v12, s[14:15]
.Licaq8_s0done:
  s_mov_b32 exec_lo, s38
.Licaq8_pnx:
  s_mov_b32 exec_lo, s36
  s_add_u32 s27, s27, 2
  s_branch .Licaq8_plp

.Licaq8_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 10. inkling_moe_route_sig_f32: Wave32 GFX11 Sigmoid+[Bias]+TopK+Norm+Scale MoE router
;     100% REGISTER-RESIDENT, ZERO LDS, ZERO s_barrier, 1 SINGLE vmcnt(0) batch load!
;     1 Wave32 (32 threads) per token, E <= 256 (8 slots/lane in v[16:23]/v[24:31]), K <= 16
;     grid = { T, 1, 1 }, wg = { 32, 1, 1 }, LDS = 0 B
; =============================================================================
.kernel inkling_moe_route_sig_f32
  .workgroup_id x
  .vgprs 64
  .sgprs 36
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x00      ; logits_va[4:5], ids_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; weights_va[8:9], bias_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; E(12), K(13), ids_nb1(14), logits_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; eps(16), scale(17), flags(18), clamp_max(19)
  s_waitcnt lgkmcnt(0)

  ; Advance pointers for tok = wg_x (s2)
  s_mul_i32    s20, s2, s15
  s_mul_hi_u32 s21, s2, s15
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21

  s_and_b32    s25, s18, 16
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Limr_nob_adv
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21
.Limr_nob_adv:

  s_mul_i32    s20, s2, s14
  s_mul_hi_u32 s21, s2, s14
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21

  s_lshl_b32   s22, s13, 2
  s_mul_i32    s20, s2, s22
  s_mul_hi_u32 s21, s2, s22
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21

  ; Initialize scores v[16:31] = NaN, probs v[32:47] = 0, bias v[48:63] = 0 (up to E=512!)
  s_and_b32    s29, s18, 20               ; has_bias | scores_override
  v_lshlrev_b32_e32 v14, 2, v0            ; lane * 4
)ASM";
    for (int c = 0; c < 16; ++c) {
        char cb[640];
        std::snprintf(cb, sizeof(cb),
            "  v_mov_b32_e32 v%d, 0xffc00000\n"
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0\n"
            "  s_cmp_gt_u32  s12, %d\n"
            "  s_cbranch_scc0 .Limr_ld_dn\n"
            "  v_add_nc_u32_e32 v1, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s12, v1\n"
            "  s_and_saveexec_b32 s28, vcc_lo\n"
            "  s_cbranch_execz .Limr_ldc_%d\n"
            "  global_load_b32 v%d, v14, s[4:5] offset:%d\n"
            "  s_cmp_eq_u32 s29, 0\n"
            "  s_cbranch_scc1 .Limr_ldc_%d\n"
            "  global_load_b32 v%d, v14, s[10:11] offset:%d\n"
            ".Limr_ldc_%d:\n"
            "  s_mov_b32 exec_lo, s28\n",
            16 + c, 32 + c, 48 + c, c * 32, c * 32, c,
            16 + c, c * 128, c, 48 + c, c * 128, c);
        s += cb;
    }
    s += R"ASM(.Limr_ld_dn:
  s_waitcnt vmcnt(0)

  ; Compute probs v[32:47] (sigmoid unless bit5=32) & scores v[16:31] in registers!
  s_and_b32    s30, s18, 32               ; bit5: probs_precomputed
  s_and_b32    s31, s18, 16               ; bit4: scores_override
  s_and_b32    s32, s18, 8                ; bit3: bias_on_logits
)ASM";
    for (int c = 0; c < 16; ++c) {
        char cb[1024];
        std::snprintf(cb, sizeof(cb),
            "  s_cmp_gt_u32 s12, %d\n"
            "  s_cbranch_scc0 .Limr_tk\n"
            "  v_add_nc_u32_e32 v1, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s12, v1\n"
            "  s_and_saveexec_b32 s28, vcc_lo\n"
            "  s_cbranch_execz .Limr_sc_%d\n"
            "  s_cmp_eq_u32 s30, 0\n"
            "  s_cbranch_scc1 .Limr_sig_%d\n"
            "  v_mov_b32_e32 v%d, v%d\n"
            "  s_branch .Limr_sc0_%d\n"
            ".Limr_sig_%d:\n"
            "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v%d, v%d\n"
            "  v_add_f32_e32 v%d, 0x3f800000, v%d\n"
            "  v_rcp_f32_e32 v%d, v%d\n"
            ".Limr_sc0_%d:\n"
            "  s_cmp_eq_u32 s31, 0\n"
            "  s_cbranch_scc1 .Limr_nsov_%d\n"
            "  v_mov_b32_e32 v%d, v%d\n"
            "  s_branch .Limr_sc_%d\n"
            ".Limr_nsov_%d:\n"
            "  s_cmp_eq_u32 s32, 0\n"
            "  s_cbranch_scc1 .Limr_bonp_%d\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  s_branch .Limr_sc_%d\n"
            ".Limr_bonp_%d:\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            ".Limr_sc_%d:\n"
            "  s_mov_b32 exec_lo, s28\n",
            c * 32, c * 32, c, c,
            32 + c, 16 + c, c, c,
            32 + c, 16 + c, 32 + c, 32 + c, 32 + c, 32 + c, 32 + c, 32 + c,
            c, c, 16 + c, 48 + c, c, c, c, 16 + c, 16 + c, 48 + c, c, c, 16 + c, 32 + c, 48 + c, c);
        s += cb;
    }
    s += R"ASM(.Limr_tk:
  v_mov_b32_e32 v13, 0                    ; selected_w[lane] (for lane < K)
  v_mov_b32_e32 v15, 0                    ; sum_w (uniform across all lanes)
  s_mov_b32 s23, 0                        ; k = 0
.Limr_klp:
  s_cmp_lt_u32 s23, s13
  s_cbranch_scc0 .Limr_norm

  ; Register-resident local argmax across v[16:31] (0 LDS loads, 0 lgkmcnt stalls!)
  v_mov_b32_e32 v4, 0xff800000
  v_mov_b32_e32 v5, 0xffffffff
)ASM";
    for (int c = 0; c < 16; ++c) {
        char cb[640];
        std::snprintf(cb, sizeof(cb),
            "  s_cmp_gt_u32 s12, %d\n"
            "  s_cbranch_scc0 .Limr_lred\n"
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_eq_f32_e32  vcc_lo, v%d, v%d\n"
            "  s_mov_b32         s26, vcc_lo\n"
            "  v_cmp_gt_f32_e32  vcc_lo, v%d, v4\n"
            "  s_mov_b32         s27, vcc_lo\n"
            "  v_cmp_eq_u32_e32  vcc_lo, 0xffffffff, v5\n"
            "  s_or_b32          s27, s27, vcc_lo\n"
            "  s_and_b32         vcc_lo, s26, s27\n"
            "  v_cndmask_b32_e32 v4, v4, v%d, vcc_lo\n"
            "  v_cndmask_b32_e32 v5, v5, v1,  vcc_lo\n",
            c * 32, c * 32, 16 + c, 16 + c, 16 + c, 16 + c);
        s += cb;
    }
    s += ".Limr_lred:\n";
    emit_w32_argmax_bfly(s, 25, 26, 27);
    s += "  ; Mask winner v5 out of v[16:31] & extract its prob from v[32:47] -> v11!\n"
         "  v_mov_b32_e32 v3, 0xffc00000\n"
         "  v_mov_b32_e32 v11, 0\n";
    for (int c = 0; c < 16; ++c) {
        char cb[384];
        std::snprintf(cb, sizeof(cb),
            "  s_cmp_gt_u32 s12, %d\n"
            "  s_cbranch_scc0 .Limr_mdn\n"
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_eq_u32_e32  vcc_lo, v5, v1\n"
            "  v_cndmask_b32_e32 v%d, v%d, v3,  vcc_lo\n"
            "  v_cndmask_b32_e32 v11, v11, v%d, vcc_lo\n",
            c * 32, c * 32, 16 + c, 16 + c, 32 + c);
        s += cb;
    }
    s += R"ASM(.Limr_mdn:
  v_readfirstlane_b32 s26, v5             ; best_e
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32        s27, s26, 31           ; winner lane (best_e & 31)
  v_readlane_b32   s25, v11, s27          ; true prob[best_e]
  s_waitcnt_depctr depctr_va_sdst(0)
  v_mov_b32_e32    v11, s25
  v_add_f32_e32    v15, v15, v11          ; sum_w += prob[best_e]
  ; Stash prob[best_e] into lane k of v13 (0 LDS!) and store ids[k] from lane 0
  v_cmp_eq_u32_e32 vcc_lo, s23, v0
  v_cndmask_b32_e32 v13, v13, v11, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_lshl_b32       s26, s23, 2
  v_mov_b32_e32    v8,  s26
  global_store_b32 v8,  v5, s[6:7]
  s_mov_b32        exec_lo, s28
  s_add_u32 s23, s23, 1
  s_branch .Limr_klp

.Limr_norm:
  ; All active lanes 0..K-1 compute inv_sum*scale and store ALL K weights in 1 coalesced store!
  v_mov_b32_e32 v12, s17
  s_and_b32 s25, s18, 1
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Limr_st
  s_and_b32 s25, s18, 2
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc0 .Limr_uclamp
  v_add_f32_e32 v15, s16, v15
  s_branch .Limr_inv
.Limr_uclamp:
  v_max_f32_e32 v15, s16, v15
  v_min_f32_e32 v15, s19, v15
.Limr_inv:
  v_rcp_f32_e32 v15, v15
  v_mul_f32_e32 v12, v12, v15
.Limr_st:
  v_cmp_gt_u32_e32 vcc_lo, s13, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limr_exit
  v_mul_f32_e32    v13, v13, v12
  global_store_b32 v14, v13, s[8:9]

.Limr_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 10b. inkling_moe_route_sig_spec_f32: Single-Wave32 Fused MoE-Spec Router!
;      Collapses SIGMOID + [ADD(bias)] + MOE_SPEC_MASK(B, P, K) + ARGSORT + TOPK + NORM + SCALE
;      into ONE 32-thread Wave32 kernel with ZERO s_barrier instructions!
;      grid = { 1, 1, 1 }, wg = { 32, 1, 1 }, LDS = 4416 B:
;        +0    .. 1023 : agg[256]      (sum of scores across T tokens)
;        +1024 .. 2047 : scores[256]   (working scores, NaN = already picked)
;        +2048 .. 3071 : probs[256]    (sigmoid probs for current token)
;        +3072 .. 4095 : flag[256]     (prot[e] in P1, keep[e] in P2/P3)
;        +4096 .. 4223 : red_val[32]
;        +4224 .. 4351 : red_idx[32]
;        +4352 .. 4415 : sel_w[16]
; =============================================================================
.kernel inkling_moe_route_sig_spec_f32
  .workgroup_id x
  .vgprs 20
  .sgprs 48
  .lds 4416
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x00      ; logits_va[4:5], ids_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; weights_va[8:9], bias_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; E(12), K(13), T(14), budget(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; n_protected(16), ids_nb1(17), logits_nb1(18), eps(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; scale(20), flags(21), clamp_max(22), pad(23)
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v14, 2, v0            ; lane * 4
  s_min_u32         s24, s16, s14         ; P_eff = min(n_protected, T)
  s_min_u32         s25, s13, s12         ; K_eff = min(K, E)

  ; Pass-through if budget == 0 || budget >= E || T <= 1: set flag[0..E-1]=1 and jump to Phase 3!
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .Limrs_pass_all
  s_cmp_ge_u32 s15, s12
  s_cbranch_scc1 .Limrs_pass_all
  s_cmp_le_u32 s14, 1
  s_cbranch_scc1 .Limrs_pass_all

  ; Zero agg[0..E-1] and flag[0..E-1]
  s_mov_b32 s26, 0
.Limrs_zlp:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p1_init
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_znx
  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32 v3, 0
  ds_store_b32 v2, v3 offset:0
  ds_store_b32 v2, v3 offset:3072
.Limrs_znx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_zlp

  ; Phase 1: Loop t = 0..T-1, accumulate agg[e] += score[e,t]; for t < P_eff mark top-K in flag[e]
.Limrs_p1_init:
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s30, 0                        ; t = 0
.Limrs_p1_tlp:
  s_cmp_lt_u32 s30, s14
  s_cbranch_scc0 .Limrs_p2_init

  s_mul_i32    s38, s30, s18
  s_mul_hi_u32 s39, s30, s18
  s_add_u32    s32, s4,  s38
  s_addc_u32   s33, s5,  s39              ; cur_logits = logits_va + t * logits_nb1

  s_mov_b32 s26, 0
.Limrs_p1_ld:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p1_ld_done
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p1_ldn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[32:33]        ; logit
  s_and_b32 s27, s21, 4
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Limrs_p1_nob
  global_load_b32 v4, v2, s[10:11]        ; bias
  s_branch .Limrs_p1_ldw
.Limrs_p1_nob:
  v_mov_b32_e32 v4, 0
.Limrs_p1_ldw:
  ds_load_b32 v6, v2 offset:0             ; agg[e]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  s_and_b32 s27, s21, 8
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Limrs_p1_sig
  v_add_f32_e32 v3, v3, v4                ; score = logit + bias
  s_branch .Limrs_p1_acc
.Limrs_p1_sig:
  v_mul_f32_e32 v5, 0xbfb8aa3b, v3
  v_exp_f32_e32 v5, v5
  s_nop 0
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  s_nop 0
  v_add_f32_e32 v3, v5, v4                ; score = p + bias
.Limrs_p1_acc:
  v_add_f32_e32 v6, v6, v3
  ds_store_b32 v2, v6 offset:0            ; agg[e] += score
  s_cmp_lt_u32 s30, s24                   ; t < P_eff?
  s_cbranch_scc0 .Limrs_p1_ldn
  ds_store_b32 v2, v3 offset:1024         ; scores[e] = score
.Limrs_p1_ldn:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_p1_ld

.Limrs_p1_ld_done:
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s30, s24                   ; t < P_eff?
  s_cbranch_scc0 .Limrs_p1_tnx

  ; Mark top K_eff experts for protected token t
  s_mov_b32 s31, 0                        ; k = 0
.Limrs_p1_klp:
  s_cmp_lt_u32 s31, s25
  s_cbranch_scc0 .Limrs_p1_tnx

  v_mov_b32_e32 v4, 0xff800000            ; best_val = -inf
  v_mov_b32_e32 v5, 0xffffffff            ; best_idx = invalid
  s_mov_b32 s26, 0
.Limrs_p1_scan:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p1_red
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p1_scn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32 v3, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32  vcc_lo, v3, v3        ; !isnan(v3)
  s_mov_b32         s27, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v3, v4        ; v3 > v4
  s_mov_b32         s29, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0xffffffff, v5
  s_or_b32          s29, s29, vcc_lo
  s_and_b32         vcc_lo, s27, s29
  v_cndmask_b32_e32 v4, v4, v3, vcc_lo
  v_cndmask_b32_e32 v5, v5, v1, vcc_lo
.Limrs_p1_scn:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_p1_scan

.Limrs_p1_red:
)ASM";
    emit_w32_argmax_bfly(s, 27, 29, 39);
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p1_knx
  v_lshlrev_b32_e32 v8, 2, v5
  v_mov_b32_e32     v9, 0xffc00000        ; NaN (picked)
  v_mov_b32_e32     v10, 1
  ds_store_b32      v8, v9  offset:1024   ; scores[best_e] = NaN
  ds_store_b32      v8, v10 offset:3072   ; prot[best_e] = 1
  s_waitcnt lgkmcnt(0)
.Limrs_p1_knx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s31, s31, 1
  s_branch .Limrs_p1_klp

.Limrs_p1_tnx:
  s_add_u32 s30, s30, 1
  s_branch .Limrs_p1_tlp

  ; Phase 2: scores[e] = agg[e] + (prot[e] ? 1e6f : 0), reset flag[e] = 0, select top-budget into flag[e]
.Limrs_p2_init:
  s_mov_b32 s26, 0
.Limrs_p2_prep:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p2_sel
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p2_prn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32 v3, v2 offset:0             ; agg[e]
  ds_load_b32 v4, v2 offset:3072          ; prot[e]
  s_waitcnt lgkmcnt(0)
  v_cmp_ne_u32_e32  vcc_lo, 0, v4
  v_add_f32_e32     v5, 0x49742400, v3    ; agg[e] + 1.0e6f
  v_cndmask_b32_e32 v3, v3, v5, vcc_lo
  v_mov_b32_e32     v6, 0
  ds_store_b32 v2, v3 offset:1024         ; scores[e]
  ds_store_b32 v2, v6 offset:3072         ; keep[e] = 0
.Limrs_p2_prn:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_p2_prep

.Limrs_p2_sel:
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s31, 0                        ; b = 0
.Limrs_p2_blp:
  s_cmp_lt_u32 s31, s15                   ; b < budget
  s_cbranch_scc0 .Limrs_p3_init

  v_mov_b32_e32 v4, 0xff800000
  v_mov_b32_e32 v5, 0xffffffff
  s_mov_b32 s26, 0
.Limrs_p2_scan:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p2_red
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p2_scn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32 v3, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32  vcc_lo, v3, v3
  s_mov_b32         s27, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v3, v4
  s_mov_b32         s29, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0xffffffff, v5
  s_or_b32          s29, s29, vcc_lo
  s_and_b32         vcc_lo, s27, s29
  v_cndmask_b32_e32 v4, v4, v3, vcc_lo
  v_cndmask_b32_e32 v5, v5, v1, vcc_lo
.Limrs_p2_scn:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_p2_scan

.Limrs_p2_red:
)ASM";
    emit_w32_argmax_bfly(s, 27, 29, 39);
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p2_bnx
  v_lshlrev_b32_e32 v8, 2, v5
  v_mov_b32_e32     v9, 0xffc00000
  v_mov_b32_e32     v10, 1
  ds_store_b32      v8, v9  offset:1024
  ds_store_b32      v8, v10 offset:3072   ; keep[best_e] = 1
  s_waitcnt lgkmcnt(0)
.Limrs_p2_bnx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s31, s31, 1
  s_branch .Limrs_p2_blp

.Limrs_pass_all:
  s_mov_b32 s26, 0
.Limrs_palp:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p3_init
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_panx
  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32 v3, 1
  ds_store_b32 v2, v3 offset:3072
.Limrs_panx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_palp

  ; Phase 3: Loop t = 0..T-1, emit masked top-K ids and normalized+scaled weights
.Limrs_p3_init:
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s40, s13, 2                  ; w_nb1 = K * 4
  s_mov_b32  s30, 0                       ; t = 0
.Limrs_p3_tlp:
  s_cmp_lt_u32 s30, s14
  s_cbranch_scc0 .Limrs_exit

  s_mul_i32    s38, s30, s18
  s_mul_hi_u32 s39, s30, s18
  s_add_u32    s32, s4,  s38
  s_addc_u32   s33, s5,  s39              ; cur_logits
  s_mul_i32    s38, s30, s17
  s_mul_hi_u32 s39, s30, s17
  s_add_u32    s34, s6,  s38
  s_addc_u32   s35, s7,  s39              ; cur_ids
  s_mul_i32    s38, s30, s40
  s_mul_hi_u32 s39, s30, s40
  s_add_u32    s36, s8,  s38
  s_addc_u32   s37, s9,  s39              ; cur_weights

  s_mov_b32 s26, 0
.Limrs_p3_ld:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p3_tk
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p3_ldn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[32:33]
  s_and_b32 s27, s21, 4
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Limrs_p3_nob
  global_load_b32 v4, v2, s[10:11]
  s_branch .Limrs_p3_ldw
.Limrs_p3_nob:
  v_mov_b32_e32 v4, 0
.Limrs_p3_ldw:
  ds_load_b32 v6, v2 offset:3072          ; keep[e]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32_e32 v5, 0xbfb8aa3b, v3
  v_exp_f32_e32 v5, v5
  s_nop 0
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5                    ; p = sigmoid(logit)
  s_nop 0
  ds_store_b32 v2, v5 offset:2048         ; probs[e]
  s_and_b32 s27, s21, 8
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Limrs_p3_bonp
  v_add_f32_e32 v3, v3, v4
  s_branch .Limrs_p3_msk
.Limrs_p3_bonp:
  v_add_f32_e32 v3, v5, v4
.Limrs_p3_msk:
  v_cmp_ne_u32_e32  vcc_lo, 0, v6
  v_mov_b32_e32     v7, 0xff800000        ; -inf if !keep[e]
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  ds_store_b32 v2, v3 offset:1024         ; masked scores[e]
.Limrs_p3_ldn:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_p3_ld

.Limrs_p3_tk:
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v15, 0                    ; sum_w (lane 0)
  s_mov_b32 s31, 0                        ; k = 0
.Limrs_p3_klp:
  s_cmp_lt_u32 s31, s13
  s_cbranch_scc0 .Limrs_p3_norm

  v_mov_b32_e32 v4, 0xff800000
  v_mov_b32_e32 v5, 0xffffffff
  s_mov_b32 s26, 0
.Limrs_p3_scan:
  s_cmp_lt_u32 s26, s12
  s_cbranch_scc0 .Limrs_p3_red
  v_add_nc_u32_e32 v1, s26, v0
  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p3_scn
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32 v3, v2 offset:1024
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_f32_e32  vcc_lo, v3, v3
  s_mov_b32         s27, vcc_lo
  v_cmp_gt_f32_e32  vcc_lo, v3, v4
  s_mov_b32         s29, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0xffffffff, v5
  s_or_b32          s29, s29, vcc_lo
  s_and_b32         vcc_lo, s27, s29
  v_cndmask_b32_e32 v4, v4, v3, vcc_lo
  v_cndmask_b32_e32 v5, v5, v1, vcc_lo
.Limrs_p3_scn:
  s_mov_b32 exec_lo, s28
  s_add_u32 s26, s26, 32
  s_branch .Limrs_p3_scan

.Limrs_p3_red:
)ASM";
    emit_w32_argmax_bfly(s, 27, 29, 39);
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p3_knx
  v_lshlrev_b32_e32 v8, 2, v5
  ds_load_b32       v11, v8 offset:2048   ; true prob[best_e]
  v_mov_b32_e32     v9,  0xffc00000
  ds_store_b32      v8,  v9 offset:1024   ; scores[best_e] = NaN
  s_waitcnt lgkmcnt(0)
  s_lshl_b32        s38, s31, 2
  v_mov_b32_e32     v8,  s38
  global_store_b32  v8,  v5,  s[34:35]    ; ids[k, t] = best_e
  ds_store_b32      v8,  v11  offset:4352 ; sel_w[k] = prob[best_e]
  v_add_f32_e32     v15, v15, v11
  s_waitcnt lgkmcnt(0)
.Limrs_p3_knx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s31, s31, 1
  s_branch .Limrs_p3_klp

.Limrs_p3_norm:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Limrs_p3_tnx
  v_mov_b32_e32 v12, s20                  ; scale
  s_and_b32 s27, s21, 1
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Limrs_p3_wlp_init
  s_and_b32 s27, s21, 2
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Limrs_p3_uclamp
  v_add_f32_e32 v15, s19, v15
  s_branch .Limrs_p3_inv
.Limrs_p3_uclamp:
  v_max_f32_e32 v15, s19, v15
  v_min_f32_e32 v15, s22, v15
.Limrs_p3_inv:
  v_rcp_f32_e32 v15, v15
  s_nop 0
  v_mul_f32_e32 v12, v12, v15
.Limrs_p3_wlp_init:
  s_mov_b32 s31, 0
.Limrs_p3_wlp:
  s_cmp_lt_u32 s31, s13
  s_cbranch_scc0 .Limrs_p3_tnx
  s_lshl_b32 s38, s31, 2
  v_mov_b32_e32 v8, s38
  ds_load_b32 v11, v8 offset:4352
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v11, v11, v12
  global_store_b32 v8, v11, s[36:37]
  s_add_u32 s31, s31, 1
  s_branch .Limrs_p3_wlp

.Limrs_p3_tnx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 1
  s_branch .Limrs_p3_tlp

.Limrs_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 10c. inkling_moe_route_sig_spec_e128_f32: 4-Wave32 Register-Resident MoE-Spec Router (E <= 128)!
;      ZERO LDS scans inside argmax passes, 4-wave parallel Phase 1 & Phase 3, only 2 s_barriers!
;      grid = { 1, 1, 1 }, wg = { 128, 1, 1 }, LDS = 2816 B:
;        +0    .. 2047 : agg_w[4][128]
;        +2048 .. 2559 : mask_w[4][32] (keep_mask broadcast at +2048..2175)
;        +2560 .. 2815 : sel_w[4][16]
; =============================================================================
.kernel inkling_moe_route_sig_spec_e128_f32
  .workgroup_id x
  .vgprs 40
  .sgprs 48
  .lds 2816
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x00      ; logits_va[4:5], ids_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; weights_va[8:9], bias_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; E(12), K(13), T(14), budget(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; n_protected(16), ids_nb1(17), logits_nb1(18), eps(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; scale(20), flags(21), clamp_max(22), pad(23)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave = tid >> 5 (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane = tid & 31
  v_readfirstlane_b32 s41, v1             ; s41 = wave (0..3)
  s_waitcnt lgkmcnt(0)

  s_min_u32 s24, s16, s14                 ; P_eff = min(n_protected, T)
  s_min_u32 s25, s13, s12                 ; K_eff = min(K, E)

  ; Load bias[e0..e3] ONCE into v29..v32 (0 if !(flags & 4) or e_c >= E)
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_mov_b32_e32 v32, 0
  s_and_b32 s27, s21, 4
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lise_bias_done
)ASM";
    for (int c = 0; c < 4; ++c) {
        char bb[256];
        std::snprintf(bb, sizeof(bb),
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s12, v1\n"
            "  s_and_saveexec_b32 s28, vcc_lo\n"
            "  v_lshlrev_b32_e32 v2, 2, v1\n"
            "  global_load_b32   v%d, v2, s[10:11]\n"
            "  s_mov_b32 exec_lo, s28\n",
            c * 32, 29 + c);
        s += bb;
    }
    s += R"ASM(
  s_waitcnt vmcnt(0)
.Lise_bias_done:

  ; Pass-through if budget == 0 || budget >= E || T <= 1
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .Lise_pass_all
  s_cmp_ge_u32 s15, s12
  s_cbranch_scc1 .Lise_pass_all
  s_cmp_le_u32 s14, 1
  s_cbranch_scc1 .Lise_pass_all

  ; Phase 1: Parallel across 4 waves, t = wave, wave+4, ... < T
  v_mov_b32_e32 v24, 0                    ; agg[0..3]
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0                    ; prot_mask (bits 0..3)
  s_mov_b32     s30, s41                  ; t = wave
.Lise_p1_tlp:
  s_cmp_lt_u32 s30, s14
  s_cbranch_scc0 .Lise_p1_reduce

  s_mul_i32    s38, s30, s18
  s_mul_hi_u32 s39, s30, s18
  s_add_u32    s32, s4,  s38
  s_addc_u32   s33, s5,  s39              ; cur_logits

  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
)ASM";
    for (int c = 0; c < 4; ++c) {
        char lb[256];
        std::snprintf(lb, sizeof(lb),
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s12, v1\n"
            "  s_and_saveexec_b32 s28, vcc_lo\n"
            "  v_lshlrev_b32_e32 v2, 2, v1\n"
            "  global_load_b32   v%d, v2, s[32:33]\n"
            "  s_mov_b32 exec_lo, s28\n",
            c * 32, 16 + c);
        s += lb;
    }
    s += R"ASM(
  s_waitcnt vmcnt(0)
  s_and_b32 s27, s21, 8
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lise_p1_sig
  v_add_f32_e32 v16, v16, v29
  v_add_f32_e32 v17, v17, v30
  v_add_f32_e32 v18, v18, v31
  v_add_f32_e32 v19, v19, v32
  s_branch .Lise_p1_acc
.Lise_p1_sig:
  v_mul_f32_e32 v20, 0xbfb8aa3b, v16
  v_mul_f32_e32 v21, 0xbfb8aa3b, v17
  v_mul_f32_e32 v22, 0xbfb8aa3b, v18
  v_mul_f32_e32 v23, 0xbfb8aa3b, v19
  v_exp_f32_e32 v20, v20
  v_exp_f32_e32 v21, v21
  v_exp_f32_e32 v22, v22
  v_exp_f32_e32 v23, v23
  s_nop 0
  v_add_f32_e32 v20, 0x3f800000, v20
  v_add_f32_e32 v21, 0x3f800000, v21
  v_add_f32_e32 v22, 0x3f800000, v22
  v_add_f32_e32 v23, 0x3f800000, v23
  v_rcp_f32_e32 v20, v20
  v_rcp_f32_e32 v21, v21
  v_rcp_f32_e32 v22, v22
  v_rcp_f32_e32 v23, v23
  s_nop 0
  v_add_f32_e32 v16, v20, v29
  v_add_f32_e32 v17, v21, v30
  v_add_f32_e32 v18, v22, v31
  v_add_f32_e32 v19, v23, v32
.Lise_p1_acc:
  v_add_f32_e32 v24, v24, v16
  v_add_f32_e32 v25, v25, v17
  v_add_f32_e32 v26, v26, v18
  v_add_f32_e32 v27, v27, v19

  s_cmp_lt_u32 s30, s24                   ; t < P_eff?
  s_cbranch_scc0 .Lise_p1_tnx

  ; Mask out-of-range e_c >= E to NaN
  v_mov_b32_e32 v3, 0xffc00000
)ASM";
    for (int c = 0; c < 4; ++c) {
        char mb[192];
        std::snprintf(mb, sizeof(mb),
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_le_u32_e32  vcc_lo, s12, v1\n"
            "  v_cndmask_b32_e32 v%d, v%d, v3, vcc_lo\n",
            c * 32, 16 + c, 16 + c);
        s += mb;
    }
    s += R"ASM(
  s_mov_b32 s31, 0                        ; k = 0
.Lise_p1_klp:
  s_cmp_lt_u32 s31, s25
  s_cbranch_scc0 .Lise_p1_tnx
)ASM";
    emit_reg4_local_max(s, 27, 29);
    emit_w32_argmax_bfly(s, 27, 29, 39);
    emit_reg4_mask_winner(s, true, false);
    s += R"ASM(
  s_add_u32 s31, s31, 1
  s_branch .Lise_p1_klp

.Lise_p1_tnx:
  s_add_u32 s30, s30, 4
  s_branch .Lise_p1_tlp

  ; Cross-wave reduction of agg[0..3] and prot_mask into Wave 0 (1 barrier!)
.Lise_p1_reduce:
  s_lshl_b32        s38, s41, 9           ; wave * 512 bytes
  v_lshlrev_b32_e32 v2,  2, v0            ; lane * 4
  v_add_nc_u32_e32  v3,  s38, v2
  ds_store_b32 v3, v24 offset:0
  ds_store_b32 v3, v25 offset:128
  ds_store_b32 v3, v26 offset:256
  ds_store_b32 v3, v27 offset:384
  s_lshl_b32       s38, s41, 7            ; wave * 128 bytes
  v_add_nc_u32_e32 v3,  s38, v2
  ds_store_b32 v3, v28 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Phase 2: Wave 0 reduces across 4 waves and picks top-budget into keep_mask (v28)
  s_cmp_eq_u32 s41, 0
  s_cbranch_scc0 .Lise_p2_wait

  ds_load_b32 v16, v2 offset:512
  ds_load_b32 v17, v2 offset:640
  ds_load_b32 v18, v2 offset:768
  ds_load_b32 v19, v2 offset:896
  ds_load_b32 v33, v2 offset:2176
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v16
  v_add_f32_e32 v25, v25, v17
  v_add_f32_e32 v26, v26, v18
  v_add_f32_e32 v27, v27, v19
  v_or_b32_e32  v28, v28, v33

  ds_load_b32 v16, v2 offset:1024
  ds_load_b32 v17, v2 offset:1152
  ds_load_b32 v18, v2 offset:1280
  ds_load_b32 v19, v2 offset:1408
  ds_load_b32 v33, v2 offset:2304
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v16
  v_add_f32_e32 v25, v25, v17
  v_add_f32_e32 v26, v26, v18
  v_add_f32_e32 v27, v27, v19
  v_or_b32_e32  v28, v28, v33

  ds_load_b32 v16, v2 offset:1536
  ds_load_b32 v17, v2 offset:1664
  ds_load_b32 v18, v2 offset:1792
  ds_load_b32 v19, v2 offset:1920
  ds_load_b32 v33, v2 offset:2432
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v16
  v_add_f32_e32 v25, v25, v17
  v_add_f32_e32 v26, v26, v18
  v_add_f32_e32 v27, v27, v19
  v_or_b32_e32  v28, v28, v33

  ; scores[c] = agg[c] + (prot_bit_c ? 1e6f : 0), NaN if e_c >= E
  v_mov_b32_e32 v3, 0xffc00000
)ASM";
    for (int c = 0; c < 4; ++c) {
        char pb[256];
        std::snprintf(pb, sizeof(pb),
            "  v_and_b32_e32     v1, %d, v28\n"
            "  v_cmp_ne_u32_e32  vcc_lo, 0, v1\n"
            "  v_add_f32_e32     v2, 0x49742400, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v2, vcc_lo\n"
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_le_u32_e32  vcc_lo, s12, v1\n"
            "  v_cndmask_b32_e32 v%d, v%d, v3, vcc_lo\n",
            1 << c, 24 + c, 16 + c, 24 + c, c * 32, 16 + c, 16 + c);
        s += pb;
    }
    s += R"ASM(
  v_mov_b32_e32 v28, 0                    ; keep_mask = 0
  s_mov_b32     s31, 0                    ; b = 0
.Lise_p2_blp:
  s_cmp_lt_u32 s31, s15
  s_cbranch_scc0 .Lise_p2_bcast
)ASM";
    emit_reg4_local_max(s, 27, 29);
    emit_w32_argmax_bfly(s, 27, 29, 39);
    emit_reg4_mask_winner(s, true, false);
    s += R"ASM(
  s_add_u32 s31, s31, 1
  s_branch .Lise_p2_blp

.Lise_p2_bcast:
  v_lshlrev_b32_e32 v2, 2, v0
  ds_store_b32 v2, v28 offset:2048
  s_waitcnt lgkmcnt(0)
.Lise_p2_wait:
  s_barrier
  v_lshlrev_b32_e32 v2, 2, v0
  ds_load_b32 v28, v2 offset:2048         ; all 4 waves get keep_mask!
  s_waitcnt lgkmcnt(0)
  s_branch .Lise_p3_init

.Lise_pass_all:
  v_mov_b32_e32 v28, 15                   ; all 4 bits set

  ; Phase 3: ALL 4 WAVES IN PARALLEL over t = wave, wave+4, ... < T
.Lise_p3_init:
  s_lshl_b32 s40, s13, 2                  ; w_nb1 = K * 4
  s_lshl_b32 s42, s41, 6                  ; wave * 64 B (sel_w offset)
  s_mov_b32  s30, s41                     ; t = wave
.Lise_p3_tlp:
  s_cmp_lt_u32 s30, s14
  s_cbranch_scc0 .Lise_exit

  s_mul_i32    s38, s30, s18
  s_mul_hi_u32 s39, s30, s18
  s_add_u32    s32, s4,  s38
  s_addc_u32   s33, s5,  s39              ; cur_logits
  s_mul_i32    s38, s30, s17
  s_mul_hi_u32 s39, s30, s17
  s_add_u32    s34, s6,  s38
  s_addc_u32   s35, s7,  s39              ; cur_ids
  s_mul_i32    s38, s30, s40
  s_mul_hi_u32 s39, s30, s40
  s_add_u32    s36, s8,  s38
  s_addc_u32   s37, s9,  s39              ; cur_weights

  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
)ASM";
    for (int c = 0; c < 4; ++c) {
        char lb[256];
        std::snprintf(lb, sizeof(lb),
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s12, v1\n"
            "  s_and_saveexec_b32 s28, vcc_lo\n"
            "  v_lshlrev_b32_e32 v2, 2, v1\n"
            "  global_load_b32   v%d, v2, s[32:33]\n"
            "  s_mov_b32 exec_lo, s28\n",
            c * 32, 16 + c);
        s += lb;
    }
    s += R"ASM(
  s_waitcnt vmcnt(0)
  ; Compute probs[0..3] -> v20..v23
  v_mul_f32_e32 v20, 0xbfb8aa3b, v16
  v_mul_f32_e32 v21, 0xbfb8aa3b, v17
  v_mul_f32_e32 v22, 0xbfb8aa3b, v18
  v_mul_f32_e32 v23, 0xbfb8aa3b, v19
  v_exp_f32_e32 v20, v20
  v_exp_f32_e32 v21, v21
  v_exp_f32_e32 v22, v22
  v_exp_f32_e32 v23, v23
  s_nop 0
  v_add_f32_e32 v20, 0x3f800000, v20
  v_add_f32_e32 v21, 0x3f800000, v21
  v_add_f32_e32 v22, 0x3f800000, v22
  v_add_f32_e32 v23, 0x3f800000, v23
  v_rcp_f32_e32 v20, v20
  v_rcp_f32_e32 v21, v21
  v_rcp_f32_e32 v22, v22
  v_rcp_f32_e32 v23, v23
  s_nop 0
  s_and_b32 s27, s21, 8
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lise_p3_bonp
  v_add_f32_e32 v16, v16, v29
  v_add_f32_e32 v17, v17, v30
  v_add_f32_e32 v18, v18, v31
  v_add_f32_e32 v19, v19, v32
  s_branch .Lise_p3_msk
.Lise_p3_bonp:
  v_add_f32_e32 v16, v20, v29
  v_add_f32_e32 v17, v21, v30
  v_add_f32_e32 v18, v22, v31
  v_add_f32_e32 v19, v23, v32
.Lise_p3_msk:
  v_mov_b32_e32 v3, 0xff800000            ; -inf if !keep
  v_mov_b32_e32 v6, 0xffc00000            ; NaN if e_c >= E
)ASM";
    for (int c = 0; c < 4; ++c) {
        char kb[256];
        std::snprintf(kb, sizeof(kb),
            "  v_and_b32_e32     v1, %d, v28\n"
            "  v_cmp_ne_u32_e32  vcc_lo, 0, v1\n"
            "  v_cndmask_b32_e32 v%d, v3, v%d, vcc_lo\n"
            "  v_add_nc_u32_e32  v1, %d, v0\n"
            "  v_cmp_le_u32_e32  vcc_lo, s12, v1\n"
            "  v_cndmask_b32_e32 v%d, v%d, v6, vcc_lo\n",
            1 << c, 16 + c, 16 + c, c * 32, 16 + c, 16 + c);
        s += kb;
    }
    s += R"ASM(
  v_mov_b32_e32 v15, 0                    ; sum_w (lane 0)
  s_mov_b32     s31, 0                    ; k = 0
.Lise_p3_klp:
  s_cmp_lt_u32 s31, s13
  s_cbranch_scc0 .Lise_p3_norm
)ASM";
    emit_reg4_local_max(s, 27, 29);
    emit_w32_argmax_bfly(s, 27, 29, 39);
    emit_reg4_mask_winner(s, false, true);
    s += R"ASM(
  ; Winner lane (v12 == 1) stores true prob (v11) to sel_w[wave][k]
  s_lshl_b32       s38, s31, 2
  s_add_u32        s39, s42, s38          ; wave*64 + k*4
  v_cmp_ne_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s28, vcc_lo
  v_mov_b32_e32    v8, s39
  ds_store_b32     v8, v11 offset:2560
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  ; Lane 0 writes ids[k, t] = v5 and accumulates sum_w
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  v_mov_b32_e32    v8, s38
  global_store_b32 v8, v5, s[34:35]
  v_mov_b32_e32    v8, s39
  ds_load_b32      v11, v8 offset:2560
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32    v15, v15, v11
  s_mov_b32 exec_lo, s28
  s_add_u32 s31, s31, 1
  s_branch .Lise_p3_klp

.Lise_p3_norm:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lise_p3_tnx
  v_mov_b32_e32 v12, s20                  ; scale
  s_and_b32 s27, s21, 1
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lise_p3_wlp_init
  s_and_b32 s27, s21, 2
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc0 .Lise_p3_uclamp
  v_add_f32_e32 v15, s19, v15
  s_branch .Lise_p3_inv
.Lise_p3_uclamp:
  v_max_f32_e32 v15, s19, v15
  v_min_f32_e32 v15, s22, v15
.Lise_p3_inv:
  v_rcp_f32_e32 v15, v15
  s_nop 0
  v_mul_f32_e32 v12, v12, v15
.Lise_p3_wlp_init:
  s_mov_b32 s31, 0
.Lise_p3_wlp:
  s_cmp_lt_u32 s31, s13
  s_cbranch_scc0 .Lise_p3_tnx
  s_lshl_b32 s38, s31, 2
  s_add_u32  s39, s42, s38
  v_mov_b32_e32 v8, s39
  ds_load_b32   v11, v8 offset:2560
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v11, v11, v12
  v_mov_b32_e32 v8, s38
  global_store_b32 v8, v11, s[36:37]
  s_add_u32 s31, s31, 1
  s_branch .Lise_p3_wlp

.Lise_p3_tnx:
  s_mov_b32 exec_lo, s28
  s_add_u32 s30, s30, 4
  s_branch .Lise_p3_tlp

.Lise_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 11. inkling_ctrl_combine_f32: pp512 control() tail after MFMA fg_mm & gn_mm
;     out = cur - tanh(fg)*cur + tanh(gn)*msg (with strided msg read!)
;     Optimized: slc on streaming fg/gn/msg/dst, interleaved tanh(fg)&tanh(gn) (0 s_nop!),
;     branchless full-WG fast path when wg_x*64+64 <= D!
;     grid = { ceil(D/64), T, 1 }, wg = { 64, 1, 1 }, 0 LDS!
; =============================================================================
.kernel inkling_ctrl_combine_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 36
  .lds 0
  .kernarg_size 72
  .max_workgroup_size 64
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x00      ; cur_va[4:5], msg_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; fg_va[8:9], gn_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va[12:13], D(14), cur_nb1(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; msg_nb0(16), msg_nb1(17), fg_nb1(18), gn_nb1(19)
  s_load_b32  s20,      s[0:1], 0x40      ; dst_nb1(20)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32       s24, s2, 6
  v_add_nc_u32_e32 v1,  s24, v0           ; d = wg_x*64 + tid
  s_add_u32        s25, s24, 64
  s_cmp_le_u32     s25, s14
  s_cbranch_scc1   .Licc_ib
  v_cmp_gt_u32_e32 vcc_lo, s14, v1        ; tail WG: d < D
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz  .Licc_exit
.Licc_ib:

  ; Advance base pointers by t = wg_y (s3)
  s_mul_i32    s26, s3, s15
  s_mul_hi_u32 s27, s3, s15
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27
  s_mul_i32    s26, s3, s17
  s_mul_hi_u32 s27, s3, s17
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27
  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27
  s_mul_i32    s26, s3, s19
  s_mul_hi_u32 s27, s3, s19
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_mul_i32    s26, s3, s20
  s_mul_hi_u32 s27, s3, s20
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27

  v_lshlrev_b32_e32 v2, 2, v1             ; d * 4
  v_mul_lo_u32      v3, v1, s16           ; d * msg_nb0
  global_load_b32 v4, v2, s[4:5]          ; cur
  global_load_b32 v5, v3, s[6:7] slc      ; msg (strided -> slc!)
  global_load_b32 v6, v2, s[8:9] slc      ; fg (single-use -> slc!)
  global_load_b32 v7, v2, s[10:11] slc    ; gn (single-use -> slc!)
  s_mov_b32 s28, 0xc038aa3b               ; -2.0f * log2(e)
  s_mov_b32 s29, 0x80000000
  s_mov_b32 s30, 0x7fffffff
  s_waitcnt vmcnt(0)

  ; Interleaved tanh(fg) and tanh(gn) -> hides exp & rcp latencies, 0 s_nop stalls!
  v_and_b32_e32 v8,  s29, v6              ; sign(fg)
  v_and_b32_e32 v12, s29, v7              ; sign(gn)
  v_and_b32_e32 v9,  s30, v6              ; |fg|
  v_and_b32_e32 v13, s30, v7              ; |gn|
  v_mul_f32_e32 v9,  s28, v9
  v_mul_f32_e32 v13, s28, v13
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v13, v13
  v_sub_f32_e32 v10, 1.0, v9
  v_add_f32_e32 v11, 1.0, v9
  v_sub_f32_e32 v14, 1.0, v13
  v_add_f32_e32 v15, 1.0, v13
  v_rcp_f32_e32 v11, v11
  v_rcp_f32_e32 v15, v15
  v_mul_f32_e32 v10, v10, v11
  v_mul_f32_e32 v14, v14, v15
  v_or_b32_e32  v6,  v10, v8              ; tanh(fg)
  v_or_b32_e32  v7,  v14, v12             ; tanh(gn)

  v_sub_f32_e32    v6, 1.0, v6
  v_mul_f32_e32    v4, v6,  v4
  v_fmac_f32_e32   v4, v7,  v5
  global_store_b32 v2, v4,  s[12:13] slc

.Licc_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 12. inkling_dsconv_f32: fused dynamic full-attn ShortConv (ANY T >= 1, in-place & tiled!)
;     Caches prev[0..d_conv-1] in v[20:23] (zero prev_va==dst_state_va aliasing!).
;     flags&2=rev_inplace (grid_y=1); else tiled grid_y=ceil(T/16) (pp512!).
;     grid = { ceil(C/64), grid_y, 1 }, wg = { 64, 1, 1 }, 0 LDS!
; =============================================================================
.kernel inkling_dsconv_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 52
  .lds 0
  .kernarg_size 104
  .max_workgroup_size 64
  .arg by_value 0 104

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], prev_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va[8:9], dyn_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_state_va[12:13], dst_out_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), T(17), d_conv(18), hd_shift(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; x_nb1(20), w_nb1(21), dyn_nb1(22), dyn_nb2(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; dst_nb1(24), scale(25), flags(26), n_slots(27)
  s_load_b32  s40,      s[0:1], 0x60      ; slot_stride(40)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32       s28, s2, 6
  v_add_nc_u32_e32 v1,  s28, v0           ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s16, v1        ; c < C
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz  .Lidsc_exit

  ; Base offsets per channel c
  v_mul_lo_u32      v2, v1, s18
  v_lshlrev_b32_e32 v2, 2,  v2            ; prev_off = c * d_conv * 4
  v_lshlrev_b32_e32 v4, 2,  v1            ; c_off    = c * 4
  v_lshrrev_b32_e32 v5, s19, v1           ; h = c >> hd_shift
  v_mul_lo_u32      v5, v5, s22           ; h_dyn_off = h * dyn_nb1

  ; Cache prev[0..d_conv-1] in v[20:23] ONCE before any state write!
  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 0
  v_mov_b32_e32 v23, 0
  s_cmp_ge_u32 s18, 1
  s_cbranch_scc0 .Lidsc_pr_dn
  global_load_b32 v20, v2, s[6:7] offset:0
  s_cmp_ge_u32 s18, 2
  s_cbranch_scc0 .Lidsc_pr_dn
  global_load_b32 v21, v2, s[6:7] offset:4
  s_cmp_ge_u32 s18, 3
  s_cbranch_scc0 .Lidsc_pr_dn
  global_load_b32 v22, v2, s[6:7] offset:8
  s_cmp_ge_u32 s18, 4
  s_cbranch_scc0 .Lidsc_pr_dn
  global_load_b32 v23, v2, s[6:7] offset:12
.Lidsc_pr_dn:
  s_waitcnt vmcnt(0)

  ; Preload static weights by lag (0..d_conv) into v[8:12]:
  ;   standard (flags==0): w_s[lag] = w[d_conv - lag, c] at c*w_nb1 + (d_conv-lag)*4
  ;   legacy   (flags&1):  w_s[lag] = w[c, lag]          at lag*w_nb1 + c*4
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  s_and_b32 s30, s26, 1
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc0 .Lidsc_wleg

  ; Standard layout: load w[k, c] then map to lag = d_conv - k
  v_mul_lo_u32 v3, v1, s21                ; c * w_nb1
  s_mov_b32 s34, 0                        ; lag = 0..d_conv
.Lidsc_wstd_lp:
  s_cmp_le_u32 s34, s18
  s_cbranch_scc0 .Lidsc_w_dn
  s_sub_u32 s35, s18, s34                 ; k = d_conv - lag
  s_lshl_b32 s35, s35, 2
  v_add_nc_u32_e32 v6, s35, v3
  global_load_b32 v7, v6, s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc0 .Lidsc_ws1
  v_mov_b32_e32 v8, v7
  s_branch .Lidsc_wsn
.Lidsc_ws1:
  s_cmp_eq_u32 s34, 1
  s_cbranch_scc0 .Lidsc_ws2
  v_mov_b32_e32 v9, v7
  s_branch .Lidsc_wsn
.Lidsc_ws2:
  s_cmp_eq_u32 s34, 2
  s_cbranch_scc0 .Lidsc_ws3
  v_mov_b32_e32 v10, v7
  s_branch .Lidsc_wsn
.Lidsc_ws3:
  s_cmp_eq_u32 s34, 3
  s_cbranch_scc0 .Lidsc_ws4
  v_mov_b32_e32 v11, v7
  s_branch .Lidsc_wsn
.Lidsc_ws4:
  v_mov_b32_e32 v12, v7
.Lidsc_wsn:
  s_add_u32 s34, s34, 1
  s_branch .Lidsc_wstd_lp

.Lidsc_wleg:
  s_mov_b32 s34, 0
.Lidsc_wleg_lp:
  s_cmp_le_u32 s34, s18
  s_cbranch_scc0 .Lidsc_w_dn
  s_mul_i32 s35, s34, s21                 ; lag * w_nb1
  v_add_nc_u32_e32 v6, s35, v4            ; + c*4
  global_load_b32 v7, v6, s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc0 .Lidsc_wl1
  v_mov_b32_e32 v8, v7
  s_branch .Lidsc_wln
.Lidsc_wl1:
  s_cmp_eq_u32 s34, 1
  s_cbranch_scc0 .Lidsc_wl2
  v_mov_b32_e32 v9, v7
  s_branch .Lidsc_wln
.Lidsc_wl2:
  s_cmp_eq_u32 s34, 2
  s_cbranch_scc0 .Lidsc_wl3
  v_mov_b32_e32 v10, v7
  s_branch .Lidsc_wln
.Lidsc_wl3:
  s_cmp_eq_u32 s34, 3
  s_cbranch_scc0 .Lidsc_wl4
  v_mov_b32_e32 v11, v7
  s_branch .Lidsc_wln
.Lidsc_wl4:
  v_mov_b32_e32 v12, v7
.Lidsc_wln:
  s_add_u32 s34, s34, 1
  s_branch .Lidsc_wleg_lp

.Lidsc_w_dn:
  ; Check flags & 2: rev_inplace (grid_y = 1) vs forward tiled (grid_y = ceil(T/16))
  s_and_b32 s30, s26, 2
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lidsc_fwd_init

  ; rev_inplace: save n_slots rollback states FIRST (reading prev from v[20:23]!) BEFORE overwriting x!
  s_mov_b32 s41, 0
.Lidsc_slot_lp:
  s_cmp_lt_u32 s41, s27
  s_cbranch_scc0 .Lidsc_tinit
  s_mul_i32    s30, s41, s40
  s_mul_hi_u32 s31, s41, s40
  s_add_u32    s42, s12, s30
  s_addc_u32   s43, s13, s31
  s_sub_u32    s37, s17, s41              ; pos_base = T - r
  s_mov_b32    s34, 0
.Lidsc_slp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lidsc_slot_nx
  s_add_u32 s35, s37, s34
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lidsc_sx
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lidsc_sp1
  v_mov_b32_e32 v18, v20
  s_branch .Lidsc_sw2
.Lidsc_sp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lidsc_sp2
  v_mov_b32_e32 v18, v21
  s_branch .Lidsc_sw2
.Lidsc_sp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lidsc_sp3
  v_mov_b32_e32 v18, v22
  s_branch .Lidsc_sw2
.Lidsc_sp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lidsc_sw2
.Lidsc_sx:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s20
  s_mul_hi_u32 s31, s36, s20
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lidsc_sw2:
  s_lshl_b32       s36, s34, 2
  v_add_nc_u32_e32 v17, s36, v2
  global_store_b32 v17, v18, s[42:43]
  s_add_u32 s34, s34, 1
  s_branch .Lidsc_slp
.Lidsc_slot_nx:
  s_add_u32 s41, s41, 1
  s_branch .Lidsc_slot_lp

.Lidsc_tinit:
  s_mov_b32 s47, 0                        ; sentinel (skip trailing state write)
  s_sub_u32 s28, s17, 1                   ; t = T - 1 down to 0
  s_branch .Lidsc_tlp

.Lidsc_fwd_init:
  s_lshl_b32 s46, s3, 4                   ; t0 = wg_y * 16
  s_add_u32  s47, s46, 16
  s_min_u32  s47, s47, s17                ; t_end = min(t0 + 16, T)
  s_mov_b32  s28, s46

.Lidsc_tlp:
  s_and_b32 s30, s26, 2
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc0 .Lidsc_rev_chk
  s_cmp_lt_u32 s28, s47
  s_cbranch_scc0 .Lidsc_fwd_state
  s_branch .Lidsc_tbody
.Lidsc_rev_chk:
  s_cmp_lt_u32 s28, s17
  s_cbranch_scc0 .Lidsc_exit
.Lidsc_tbody:

  ; Base pointer for dyn[:, :, t]: s[38:39] = dyn_va + t * dyn_nb2
  s_mul_i32    s30, s28, s23
  s_mul_hi_u32 s31, s28, s23
  s_add_u32    s38, s10, s30
  s_addc_u32   s39, s11, s31

  ; Load x_cur = x[c, t] -> v15
  s_mul_i32    s30, s28, s20
  s_mul_hi_u32 s31, s28, s20
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v15, v4, s[32:33]
  s_waitcnt vmcnt(0)

  ; Accumulate lag = 0 .. d_conv
  v_mov_b32_e32 v16, 0                    ; acc
  s_mov_b32 s34, 0                        ; lag = 0
.Lidsc_llp:
  s_cmp_le_u32 s34, s18
  s_cbranch_scc0 .Lidsc_out
  ; Load dyn[lag, h, t] -> v19
  s_lshl_b32       s36, s34, 2
  v_add_nc_u32_e32 v17, s36, v5
  global_load_b32  v19, v17, s[38:39]
  ; Load val = x_buf[t + d_conv - lag] -> v18
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc0 .Lidsc_l_nz
  v_mov_b32_e32 v18, v15
  s_waitcnt vmcnt(0)
  v_add_f32_e32  v19, v19, v8
  v_fmac_f32_e32 v16, v18, v19
  s_add_u32 s34, s34, 1
  s_branch .Lidsc_llp
.Lidsc_l_nz:
  s_add_u32 s35, s28, s18
  s_sub_u32 s35, s35, s34                 ; pos = t + d_conv - lag
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lidsc_lx
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lidsc_lp1
  v_mov_b32_e32 v18, v20
  s_branch .Lidsc_lw
.Lidsc_lp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lidsc_lp2
  v_mov_b32_e32 v18, v21
  s_branch .Lidsc_lw
.Lidsc_lp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lidsc_lp3
  v_mov_b32_e32 v18, v22
  s_branch .Lidsc_lw
.Lidsc_lp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lidsc_lw
.Lidsc_lx:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s20
  s_mul_hi_u32 s31, s36, s20
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
.Lidsc_lw:
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s34, 1
  s_cbranch_scc0 .Lidsc_lw2
  v_add_f32_e32 v19, v19, v9
  s_branch .Lidsc_lma
.Lidsc_lw2:
  s_cmp_eq_u32 s34, 2
  s_cbranch_scc0 .Lidsc_lw3
  v_add_f32_e32 v19, v19, v10
  s_branch .Lidsc_lma
.Lidsc_lw3:
  s_cmp_eq_u32 s34, 3
  s_cbranch_scc0 .Lidsc_lw4
  v_add_f32_e32 v19, v19, v11
  s_branch .Lidsc_lma
.Lidsc_lw4:
  v_add_f32_e32 v19, v19, v12
.Lidsc_lma:
  v_fmac_f32_e32 v16, v18, v19
  s_add_u32 s34, s34, 1
  s_branch .Lidsc_llp

.Lidsc_out:
  v_add_f32_e32 v16, v16, v15
  v_mul_f32_e32 v16, s25, v16
  s_mul_i32    s30, s28, s24
  s_mul_hi_u32 s31, s28, s24
  s_add_u32    s32, s14, s30
  s_addc_u32   s33, s15, s31
  global_store_b32 v4, v16, s[32:33]

  s_and_b32 s30, s26, 2
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lidsc_tinc
  s_sub_u32 s28, s28, 1
  s_branch .Lidsc_tlp
.Lidsc_tinc:
  s_add_u32 s28, s28, 1
  s_branch .Lidsc_tlp

.Lidsc_fwd_state:
  ; Only the last tile (t_end == T) writes n_slots rollback states (reading prev from v[20:23]!)
  s_cmp_eq_u32 s47, s17
  s_cbranch_scc0 .Lidsc_exit
  s_mov_b32 s41, 0
.Lidsc_fslot_lp:
  s_cmp_lt_u32 s41, s27
  s_cbranch_scc0 .Lidsc_exit
  s_mul_i32    s30, s41, s40
  s_mul_hi_u32 s31, s41, s40
  s_add_u32    s42, s12, s30
  s_addc_u32   s43, s13, s31
  s_sub_u32    s37, s17, s41
  s_mov_b32    s34, 0
.Lidsc_fslp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lidsc_fslot_nx
  s_add_u32 s35, s37, s34
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lidsc_fsx
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lidsc_fsp1
  v_mov_b32_e32 v18, v20
  s_branch .Lidsc_fsw2
.Lidsc_fsp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lidsc_fsp2
  v_mov_b32_e32 v18, v21
  s_branch .Lidsc_fsw2
.Lidsc_fsp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lidsc_fsp3
  v_mov_b32_e32 v18, v22
  s_branch .Lidsc_fsw2
.Lidsc_fsp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lidsc_fsw2
.Lidsc_fsx:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s20
  s_mul_hi_u32 s31, s36, s20
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lidsc_fsw2:
  s_lshl_b32       s36, s34, 2
  v_add_nc_u32_e32 v17, s36, v2
  global_store_b32 v17, v18, s[42:43]
  s_add_u32 s34, s34, 1
  s_branch .Lidsc_fslp
.Lidsc_fslot_nx:
  s_add_u32 s41, s41, 1
  s_branch .Lidsc_fslot_lp

.Lidsc_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 13. inkling_mix_1k_f32: 1-kernel fused mix() for T <= 8 (256 threads = 1024 floats/iter!)
;     Fuses: [RMS_NORM(cur)] + [CONCAT(blocks, norm_cur, 1)] + [REPEAT(q)] +
;            MM(states, q) + SOFT_MAX + TRANSPOSE + [CONT] + MM(probs, states^T)
;            [+ RESHAPE + RMS_NORM(out) * norm_w when n_q==1 & flags&1]
;     grid = { n_q, T, 1 }, wg = { 256, 1, 1 }, LDS = 16704 B
; =============================================================================
.kernel inkling_mix_1k_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 52
  .lds 16704
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x00      ; blocks_va[4:5], cur_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; query_va[8:9], norm_w_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va[12:13], D(14), n_b(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; n_q(16), flags(17), b_nb1(18), b_nb2(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; c_nb1(20), q_nb1(21), d_nb1(22), d_nb2(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; scale(24), eps_cur(25), eps_out(26), inv_D(27)
  s_waitcnt lgkmcnt(0)

  ; q = wg_x (s2), t = wg_y (s3)
  ; LDS layout (16704 B, 256 lanes):
  ;   [0..16383]     : 16 rows x 256 lanes partial dots (row s at s*1024 + tid*4)
  ;   [16384..16447] : 16 scores / probs (4 bytes each)
  ;   [16448..16703] : scratch (64 floats)
  s_mul_i32    s28, s3, s19
  s_mul_hi_u32 s29, s3, s19
  s_add_u32    s4,  s4, s28
  s_addc_u32   s5,  s5, s29

  s_mul_i32    s28, s3, s20
  s_mul_hi_u32 s29, s3, s20
  s_add_u32    s6,  s6, s28
  s_addc_u32   s7,  s7, s29

  s_mul_i32    s28, s2, s21
  s_mul_hi_u32 s29, s2, s21
  s_add_u32    s8,  s8, s28
  s_addc_u32   s9,  s9, s29

  s_mul_i32    s28, s3, s23
  s_mul_hi_u32 s29, s3, s23
  s_add_u32    s12, s12, s28
  s_addc_u32   s13, s13, s29
  s_lshl_b32   s28, s2, 2
  s_add_u32    s12, s12, s28
  s_addc_u32   s13, s13, 0

  v_lshlrev_b32_e32 v1, 2, v0             ; tid * 4
  s_mov_b32 s44, 0x3f800000               ; inv_rms_cur = 1.0f (used directly if flags & 4!)

  ; --- Step 1: If flags & 6 (bit1=norm_cur_inline OR bit2=cur_already_normed), dot(cur, q) [+ ss_cur] ---
  s_and_b32 s30, s17, 6
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lim1_blks_init

  v_mov_b32_e32 v2, 0                     ; ss_cur
  v_mov_b32_e32 v3, 0                     ; dot_cur
  v_lshlrev_b32_e32 v4, 2, v0
  s_mov_b32 s31, 0
.Lim1_clp:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lim1_cstore
  v_cmp_gt_u32_e32 vcc_lo, s14, v4
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_cnxt
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b128 v[8:11],  v5, s[6:7]
  global_load_b128 v[12:15], v5, s[8:9]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v2, v8,  v8
  v_fmac_f32_e32 v2, v9,  v9
  v_fmac_f32_e32 v2, v10, v10
  v_fmac_f32_e32 v2, v11, v11
  v_fmac_f32_e32 v3, v8,  v12
  v_fmac_f32_e32 v3, v9,  v13
  v_fmac_f32_e32 v3, v10, v14
  v_fmac_f32_e32 v3, v11, v15
.Lim1_cnxt:
  s_mov_b32 exec_lo, s32
  v_add_nc_u32_e32 v4, 1024, v4
  s_add_u32 s31, s31, 1024
  s_branch .Lim1_clp

.Lim1_cstore:
  ; Store dot_cur partial at row n_b (n_b*1024 + tid*4) and ss_cur partial at row 15 (15360 + tid*4)
  s_lshl_b32 s34, s15, 10
  v_add_nc_u32_e32 v6, s34, v1
  ds_store_b32 v6, v3 offset:0
  ds_store_b32 v1, v2 offset:15360

.Lim1_blks_init:
  ; --- Step 2: Score each block s = 0 .. n_b - 1, store partials to LDS[s*1024 + tid*4] ---
  s_mov_b32 s35, 0
.Lim1_slp:
  s_cmp_lt_u32 s35, s15
  s_cbranch_scc0 .Lim1_reduce_all
  s_mul_i32    s28, s35, s18
  s_mul_hi_u32 s29, s35, s18
  s_add_u32    s36, s4,  s28
  s_addc_u32   s37, s5,  s29

  v_mov_b32_e32 v3, 0
  v_lshlrev_b32_e32 v4, 2, v0
  s_mov_b32 s31, 0
.Lim1_bdlp:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lim1_bst
  v_cmp_gt_u32_e32 vcc_lo, s14, v4
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_bdnx
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b128 v[8:11],  v5, s[36:37]
  global_load_b128 v[12:15], v5, s[8:9]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v3, v8,  v12
  v_fmac_f32_e32 v3, v9,  v13
  v_fmac_f32_e32 v3, v10, v14
  v_fmac_f32_e32 v3, v11, v15
.Lim1_bdnx:
  s_mov_b32 exec_lo, s32
  v_add_nc_u32_e32 v4, 1024, v4
  s_add_u32 s31, s31, 1024
  s_branch .Lim1_bdlp

.Lim1_bst:
  s_lshl_b32 s34, s35, 10
  v_add_nc_u32_e32 v6, s34, v1
  ds_store_b32 v6, v3 offset:0
  s_add_u32 s35, s35, 1
  s_branch .Lim1_slp

.Lim1_reduce_all:
  ; BARRIER #1: all 16 rows x 256 partial sums are in LDS[0..16383]!
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; K_tot = n_b + ((flags & 6) ? 1 : 0)
  s_and_b32  s30, s17, 6
  s_cmp_lg_u32 s30, 0
  s_cselect_b32 s30, 1, 0
  s_add_u32  s45, s15, s30                ; K_tot (1..15)

  ; Stage 1: Lanes 0..63 reduce 16 rows x 4 quarters (64 floats each) -> LDS[16448 + tid*4]
  v_cmp_gt_u32_e32 vcc_lo, 64, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_r1_dn
  v_lshlrev_b32_e32 v6, 8, v0             ; tid * 256 (row*1024 + q*256)
  v_mov_b32_e32 v7, 0
  s_mov_b32 s31, 0
.Lim1_rlp:
  s_cmp_lt_u32 s31, 256
  s_cbranch_scc0 .Lim1_r1st
  ds_load_b32 v8,  v6 offset:0
  ds_load_b32 v9,  v6 offset:4
  ds_load_b32 v10, v6 offset:8
  ds_load_b32 v11, v6 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v7, v7, v8
  v_add_f32_e32 v7, v7, v9
  v_add_f32_e32 v7, v7, v10
  v_add_f32_e32 v7, v7, v11
  v_add_nc_u32_e32 v6, 16, v6
  s_add_u32 s31, s31, 16
  s_branch .Lim1_rlp
.Lim1_r1st:
  ds_store_b32 v1, v7 offset:16448
  s_waitcnt lgkmcnt(0)
.Lim1_r1_dn:
  s_mov_b32 exec_lo, s32
  s_barrier

  ; Stage 2: Lanes 0..15 sum 4 quarters -> LDS[16384 + tid*4]
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_r_dn
  v_lshlrev_b32_e32 v6, 4, v0             ; tid * 16
  ds_load_b32 v8,  v6 offset:16448
  ds_load_b32 v9,  v6 offset:16452
  ds_load_b32 v10, v6 offset:16456
  ds_load_b32 v11, v6 offset:16460
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v7,  v8,  v10
  ds_store_b32 v1, v7 offset:16384        ; LDS[16384 + tid*4] = row sum!
  s_waitcnt lgkmcnt(0)
.Lim1_r_dn:
  s_mov_b32 exec_lo, s32
  s_barrier

  ; If flags & 2, compute inv_rms_cur from LDS[16384 + 60] -> s44
  s_and_b32 s30, s17, 2
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lim1_smax
  v_mov_b32_e32 v6, 60
  ds_load_b32 v7, v6 offset:16384
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v7, s27, v7
  v_add_f32_e32 v7, s25, v7
  v_rsq_f32_e32 v7, v7
  s_nop 1
  v_readfirstlane_b32 s44, v7

.Lim1_smax:
  ; --- Step 3: Softmax over K_tot sums at LDS+16384 (multiply by scale, and n_b by inv_rms_cur) ---
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_smax_dn
  v_mov_b32_e32 v20, 0xff800000
  s_mov_b32 s35, 0
.Lim1_mxlp:
  s_cmp_lt_u32 s35, s45
  s_cbranch_scc0 .Lim1_exlp_init
  s_lshl_b32 s34, s35, 2
  v_mov_b32_e32 v6, s34
  ds_load_b32 v7, v6 offset:16384
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v7, s24, v7
  s_cmp_eq_u32 s35, s15
  s_cbranch_scc0 .Lim1_mx_nocur
  v_mul_f32_e32 v7, s44, v7
.Lim1_mx_nocur:
  ds_store_b32  v6, v7 offset:16384
  v_max_f32_e32 v20, v20, v7
  s_waitcnt lgkmcnt(0)
  s_add_u32 s35, s35, 1
  s_branch .Lim1_mxlp

.Lim1_exlp_init:
  s_mov_b32 s46, 0x3fb8aa3b
  v_mov_b32_e32 v21, 0
  s_mov_b32 s35, 0
.Lim1_exlp:
  s_cmp_lt_u32 s35, s45
  s_cbranch_scc0 .Lim1_nrm_init
  s_lshl_b32 s34, s35, 2
  v_mov_b32_e32 v6, s34
  ds_load_b32 v7, v6 offset:16384
  s_waitcnt lgkmcnt(0)
  v_sub_f32_e32 v7, v7, v20
  v_mul_f32_e32 v7, s46, v7
  v_exp_f32_e32 v7, v7
  s_nop 0
  v_add_f32_e32 v21, v21, v7
  ds_store_b32  v6, v7 offset:16384
  s_waitcnt lgkmcnt(0)
  s_add_u32 s35, s35, 1
  s_branch .Lim1_exlp

.Lim1_nrm_init:
  v_rcp_f32_e32 v21, v21
  s_nop 0
  s_mov_b32 s35, 0
.Lim1_nrmlp:
  s_cmp_lt_u32 s35, s45
  s_cbranch_scc0 .Lim1_smax_dn
  s_lshl_b32 s34, s35, 2
  v_mov_b32_e32 v6, s34
  ds_load_b32 v7, v6 offset:16384
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v7, v7, v21
  ds_store_b32  v6, v7 offset:16384
  s_waitcnt lgkmcnt(0)
  s_add_u32 s35, s35, 1
  s_branch .Lim1_nrmlp

.Lim1_smax_dn:
  s_mov_b32 exec_lo, s32
  ; BARRIER: probs ready at LDS+16384!
  s_barrier

  ; --- Step 4: Weighted sum over K_tot states (+ optional ss_out for trailing RMS norm!) ---
  v_mov_b32_e32 v2, 0
  v_lshlrev_b32_e32 v4, 2, v0
  s_mov_b32 s31, 0
.Lim1_wlp:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lim1_out_nrm
  v_cmp_gt_u32_e32 vcc_lo, s14, v4
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_wnxt

  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  v_lshlrev_b32_e32 v5, 2, v4

  s_and_b32 s30, s17, 6
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lim1_wblk_init
  s_lshl_b32 s34, s15, 2
  v_mov_b32_e32 v6, s34
  ds_load_b32 v7, v6 offset:16384
  global_load_b128 v[8:11], v5, s[6:7]
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v7, s44, v7
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v16, v7, v8
  v_fmac_f32_e32 v17, v7, v9
  v_fmac_f32_e32 v18, v7, v10
  v_fmac_f32_e32 v19, v7, v11

.Lim1_wblk_init:
  s_mov_b32 s35, 0
.Lim1_wblk_lp:
  s_cmp_lt_u32 s35, s15
  s_cbranch_scc0 .Lim1_wst
  s_lshl_b32 s34, s35, 2
  v_mov_b32_e32 v6, s34
  ds_load_b32 v7, v6 offset:16384
  s_mul_i32    s28, s35, s18
  s_mul_hi_u32 s29, s35, s18
  s_add_u32    s36, s4,  s28
  s_addc_u32   s37, s5,  s29
  global_load_b128 v[8:11], v5, s[36:37]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32 v16, v7, v8
  v_fmac_f32_e32 v17, v7, v9
  v_fmac_f32_e32 v18, v7, v10
  v_fmac_f32_e32 v19, v7, v11
  s_add_u32 s35, s35, 1
  s_branch .Lim1_wblk_lp

.Lim1_wst:
  s_cmp_eq_u32 s16, 1
  s_cbranch_scc0 .Lim1_wst_strided
  global_store_b128 v5, v[16:19], s[12:13]
  s_and_b32 s30, s17, 1
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lim1_wnxt
  v_fmac_f32_e32 v2, v16, v16
  v_fmac_f32_e32 v2, v17, v17
  v_fmac_f32_e32 v2, v18, v18
  v_fmac_f32_e32 v2, v19, v19
  s_branch .Lim1_wnxt

.Lim1_wst_strided:
  v_mul_lo_u32 v6, v4, s22
  global_store_b32 v6, v16, s[12:13]
  v_add_nc_u32_e32 v6, s22, v6
  global_store_b32 v6, v17, s[12:13]
  v_add_nc_u32_e32 v6, s22, v6
  global_store_b32 v6, v18, s[12:13]
  v_add_nc_u32_e32 v6, s22, v6
  global_store_b32 v6, v19, s[12:13]

.Lim1_wnxt:
  s_mov_b32 exec_lo, s32
  v_add_nc_u32_e32 v4, 1024, v4
  s_add_u32 s31, s31, 1024
  s_branch .Lim1_wlp

.Lim1_out_nrm:
  s_and_b32 s30, s17, 1
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lim1_exit

  ds_store_b32 v1, v2 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  ; Lanes 0..15 sum 16 floats each -> LDS[1024 + tid*4]
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_or1_dn
  v_lshlrev_b32_e32 v6, 6, v0             ; tid * 64
  v_mov_b32_e32 v7, 0
  s_mov_b32 s31, 0
.Lim1_or1lp:
  s_cmp_lt_u32 s31, 64
  s_cbranch_scc0 .Lim1_or1st
  ds_load_b32 v8,  v6 offset:0
  ds_load_b32 v9,  v6 offset:4
  ds_load_b32 v10, v6 offset:8
  ds_load_b32 v11, v6 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v7, v7, v8
  v_add_f32_e32 v7, v7, v9
  v_add_f32_e32 v7, v7, v10
  v_add_f32_e32 v7, v7, v11
  v_add_nc_u32_e32 v6, 16, v6
  s_add_u32 s31, s31, 16
  s_branch .Lim1_or1lp
.Lim1_or1st:
  ds_store_b32 v1, v7 offset:1024
  s_waitcnt lgkmcnt(0)
.Lim1_or1_dn:
  s_mov_b32 exec_lo, s32
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_or_dn
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  s_mov_b32 s31, 0
.Lim1_orlp:
  s_cmp_lt_u32 s31, 64
  s_cbranch_scc0 .Lim1_orst
  ds_load_b32 v8,  v6 offset:1024
  ds_load_b32 v9,  v6 offset:1028
  ds_load_b32 v10, v6 offset:1032
  ds_load_b32 v11, v6 offset:1036
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v7, v7, v8
  v_add_f32_e32 v7, v7, v9
  v_add_f32_e32 v7, v7, v10
  v_add_f32_e32 v7, v7, v11
  v_add_nc_u32_e32 v6, 16, v6
  s_add_u32 s31, s31, 16
  s_branch .Lim1_orlp
.Lim1_orst:
  v_mul_f32_e32 v7, s27, v7
  v_add_f32_e32 v7, s26, v7
  v_rsq_f32_e32 v7, v7
  s_nop 0
  v_mov_b32_e32 v6, 0
  ds_store_b32 v6, v7 offset:0
  s_waitcnt lgkmcnt(0)
.Lim1_or_dn:
  s_mov_b32 exec_lo, s32
  s_barrier
  v_mov_b32_e32 v6, 0
  ds_load_b32 v7, v6 offset:0
  s_waitcnt lgkmcnt(0)
  s_nop 1
  v_readfirstlane_b32 s47, v7

  v_lshlrev_b32_e32 v4, 2, v0
  s_mov_b32 s31, 0
.Lim1_onlp:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lim1_exit
  v_cmp_gt_u32_e32 vcc_lo, s14, v4
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lim1_onnx
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b128 v[8:11],  v5, s[12:13]
  global_load_b128 v[12:15], v5, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v8,  s47, v8
  v_mul_f32_e32 v9,  s47, v9
  v_mul_f32_e32 v10, s47, v10
  v_mul_f32_e32 v11, s47, v11
  v_mul_f32_e32 v8,  v8,  v12
  v_mul_f32_e32 v9,  v9,  v13
  v_mul_f32_e32 v10, v10, v14
  v_mul_f32_e32 v11, v11, v15
  global_store_b128 v5, v[8:11], s[12:13]
.Lim1_onnx:
  s_mov_b32 exec_lo, s32
  v_add_nc_u32_e32 v4, 1024, v4
  s_add_u32 s31, s31, 1024
  s_branch .Lim1_onlp

.Lim1_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 14. inkling_wsum_sconv_bs1_f32: fused DSV4_MOE_WSUM + ShortConv(T=1..8) + rollback + res_add
;     Uses 3072 B bank-conflict-free per-thread LDS (12 floats x 64 lanes, 0 s_barriers!)
;     grid = { ceil(C/64), 1, 1 }, wg = { 64, 1, 1 }
; =============================================================================
.kernel inkling_wsum_sconv_bs1_f32
  .workgroup_id x
  .vgprs 24
  .sgprs 56
  .lds 3072
  .kernarg_size 112
  .max_workgroup_size 64
  .arg by_value 0 112

  s_load_b128 s[4:7],   s[0:1], 0x00      ; exps_va[4:5], ew_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; prev_va[8:9], cw_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_state_va[12:13], dst_out_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x30      ; res_va[16:17], C(18), n_used(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; d_conv(20), T(21), e_nb1(22), e_nb2(23)
  s_load_b128 s[24:27], s[0:1], 0x50      ; ew_nb1(24), cw_nb1(25), dst_nb1(26), res_nb1(27)
  s_load_b128 s[28:31], s[0:1], 0x60      ; scale(28), flags(29), n_slots(30), slot_stride(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32       s32, s2, 6
  v_add_nc_u32_e32 v1,  s32, v0           ; c = wg_x*64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s18, v1        ; c < C
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz  .Liws_exit

  ; Base offsets per channel c
  v_mul_lo_u32      v2, v1, s20
  v_lshlrev_b32_e32 v2, 2,  v2            ; prev_off = c * d_conv * 4
  v_mul_lo_u32      v3, v1, s25           ; cw_off   = c * cw_nb1
  v_lshlrev_b32_e32 v4, 2,  v1            ; c_off    = c * 4
  v_lshlrev_b32_e32 v7, 2,  v0            ; lds_base = tid * 4

  ; Load prev[0..d_conv-1, c] into per-thread LDS[0..d_conv-1] (stride 256 B)
  ; and load cw[0..d_conv, c] into v[8:12] ONCE for all T tokens!
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  global_load_b32 v8, v3, s[10:11] offset:0
  global_load_b32 v9, v3, s[10:11] offset:4
  s_cmp_ge_u32 s20, 2
  s_cbranch_scc0 .Liws_cw_w
  global_load_b32 v10, v3, s[10:11] offset:8
  s_cmp_ge_u32 s20, 3
  s_cbranch_scc0 .Liws_cw_w
  global_load_b32 v11, v3, s[10:11] offset:12
  s_cmp_ge_u32 s20, 4
  s_cbranch_scc0 .Liws_cw_w
  global_load_b32 v12, v3, s[10:11] offset:16
.Liws_cw_w:
  s_mov_b32 s32, 0                        ; j = 0..d_conv-1
.Liws_plp:
  s_cmp_lt_u32 s32, s20
  s_cbranch_scc0 .Liws_p_done
  s_lshl_b32       s33, s32, 2
  v_add_nc_u32_e32 v5,  s33, v2
  global_load_b32  v17, v5,  s[8:9]
  s_waitcnt vmcnt(0)
  s_lshl_b32       s33, s32, 8            ; j * 256
  v_add_nc_u32_e32 v6,  s33, v7
  ds_store_b32     v6,  v17
  s_add_u32 s32, s32, 1
  s_branch .Liws_plp
.Liws_p_done:
  s_waitcnt vmcnt(0) lgkmcnt(0)

  ; Loop t = 0..T-1: compute MoE wsum x_t, store in LDS[d_conv + t], compute ShortConv + res_add -> dst_out[c, t]
  s_mov_b32 s34, 0                        ; t = 0
.Liws_tlp:
  s_cmp_lt_u32 s34, s21
  s_cbranch_scc0 .Liws_state

  ; Base pointers for token t: exps_t -> s[36:37], ew_t -> s[38:39]
  s_mul_i32    s40, s34, s23
  s_mul_hi_u32 s41, s34, s23
  s_add_u32    s36, s4,  s40
  s_addc_u32   s37, s5,  s41
  s_mul_i32    s40, s34, s24
  s_mul_hi_u32 s41, s34, s24
  s_add_u32    s38, s6,  s40
  s_addc_u32   s39, s7,  s41

  ; Step 1: x_t = sum_{k=0..n_used-1} ew[k, t] * exps[c, k, t] -> v15
  v_mov_b32_e32 v15, 0
  s_mov_b32 s32, 0
.Liws_wlp:
  s_cmp_lt_u32 s32, s19
  s_cbranch_scc0 .Liws_w_done
  s_lshl_b32 s33, s32, 2
  v_mov_b32_e32 v17, s33
  global_load_b32 v17, v17, s[38:39]      ; ew[k, t] (coherent vL0/glc load!)
  s_mul_i32    s44, s32, s22
  s_mul_hi_u32 s45, s32, s22
  s_add_u32    s46, s36, s44
  s_addc_u32   s47, s37, s45
  global_load_b32 v16, v4, s[46:47]       ; exps[c, k, t]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v15, v17, v16
  s_add_u32 s32, s32, 1
  s_branch .Liws_wlp

.Liws_w_done:
  ; Store x_t into per-thread LDS[(d_conv + t) * 256 + tid * 4]
  s_add_u32        s33, s20, s34
  s_lshl_b32       s33, s33, 8
  v_add_nc_u32_e32 v6,  s33, v7
  ds_store_b32     v6,  v15

  ; Step 2: acc = sum_{j=0..d_conv-1} lds[t + j] * cw[j] + x_t * cw[d_conv]
  s_lshl_b32       s33, s34, 8            ; t * 256
  v_add_nc_u32_e32 v6,  s33, v7
  ds_load_b32 v17, v6 offset:0
  s_cmp_eq_u32 s20, 1
  s_cbranch_scc1 .Liws_c1
  ds_load_b32 v18, v6 offset:256
  s_cmp_eq_u32 s20, 2
  s_cbranch_scc1 .Liws_c2
  ds_load_b32 v19, v6 offset:512
  s_cmp_eq_u32 s20, 3
  s_cbranch_scc1 .Liws_c3
  ; d_conv == 4
  ds_load_b32 v20, v6 offset:768
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v16, v17, v8
  v_fmac_f32_e32 v16, v18, v9
  v_fmac_f32_e32 v16, v19, v10
  v_fmac_f32_e32 v16, v20, v11
  v_fmac_f32_e32 v16, v15, v12
  s_branch .Liws_c_fin
.Liws_c1:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v16, v17, v8
  v_fmac_f32_e32 v16, v15, v9
  s_branch .Liws_c_fin
.Liws_c2:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v16, v17, v8
  v_fmac_f32_e32 v16, v18, v9
  v_fmac_f32_e32 v16, v15, v10
  s_branch .Liws_c_fin
.Liws_c3:
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v16, v17, v8
  v_fmac_f32_e32 v16, v18, v9
  v_fmac_f32_e32 v16, v19, v10
  v_fmac_f32_e32 v16, v15, v11
.Liws_c_fin:
  v_add_f32_e32  v16, v16, v15
  v_mul_f32_e32  v16, s28, v16            ; (acc + x_t) * scale

  s_and_b32 s33, s29, 1
  s_cmp_eq_u32 s33, 0
  s_cbranch_scc1 .Liws_st
  s_mul_i32    s40, s34, s27
  s_mul_hi_u32 s41, s34, s27
  s_add_u32    s46, s16, s40
  s_addc_u32   s47, s17, s41
  global_load_b32 v19, v4, s[46:47]       ; res[c, t]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v16, v16, v19
.Liws_st:
  s_mul_i32    s40, s34, s26
  s_mul_hi_u32 s41, s34, s26
  s_add_u32    s46, s14, s40
  s_addc_u32   s47, s15, s41
  global_store_b32 v4, v16, s[46:47]      ; dst_out[c, t]

  s_add_u32 s34, s34, 1
  s_branch .Liws_tlp

.Liws_state:
  ; Step 3: Write updated state for rollback slots r = 0..n_slots-1
  ; slot r stores lds[(T - r) .. (T - r + d_conv - 1)] -> dst_state_va + r*slot_stride + (c*d_conv + j)*4
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s34, 0                        ; r = 0
.Liws_rlp:
  s_cmp_lt_u32 s34, s30
  s_cbranch_scc0 .Liws_exit
  s_mul_i32    s40, s34, s31
  s_mul_hi_u32 s41, s34, s31
  s_add_u32    s46, s12, s40
  s_addc_u32   s47, s13, s41
  s_sub_u32    s35, s21, s34              ; pos_base = T - r
  s_mov_b32    s32, 0                     ; j = 0..d_conv-1
.Liws_jlp:
  s_cmp_lt_u32 s32, s20
  s_cbranch_scc0 .Liws_rnx
  s_add_u32        s33, s35, s32
  s_lshl_b32       s33, s33, 8
  v_add_nc_u32_e32 v6,  s33, v7
  ds_load_b32      v17, v6
  s_waitcnt lgkmcnt(0)
  s_lshl_b32       s33, s32, 2
  v_add_nc_u32_e32 v5,  s33, v2
  global_store_b32 v5,  v17, s[46:47]
  s_add_u32 s32, s32, 1
  s_branch .Liws_jlp
.Liws_rnx:
  s_add_u32 s34, s34, 1
  s_branch .Liws_rlp

.Liws_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 15. dspark_argmax_maxprob_f32: fused ARGMAX + SOFT_MAX + GET_ROWS + CAST + CONCAT + PAD
;     Computes prev[b] = argmax(logits[:, b]), packed[0, b] = float(argmax),
;     packed[1, b] = softmax(logits[:, b])[argmax], packed[2..D-1, b] = 0.0f.
;     grid = { B, 1, 1 }, wg = { 64, 1, 1 }, LDS = 512 B!
; =============================================================================
.kernel dspark_argmax_maxprob_f32
  .workgroup_id x
  .vgprs 24
  .sgprs 36
  .lds 512
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x00       ; logits_va[4:5], prev_va[6:7]
  s_load_b128 s[8:11], s[0:1], 0x10       ; packed_va[8:9], V(10), D(11)
  s_load_b64  s[12:13], s[0:1], 0x20      ; l_nb1(12), p_nb1(13)
  s_waitcnt lgkmcnt(0)

  ; Advance pointers by b = wg_x (s2)
  s_mul_i32    s14, s2, s12
  s_mul_hi_u32 s15, s2, s12
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  s_lshl_b32   s14, s2, 2
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, 0

  s_mul_i32    s14, s2, s13
  s_mul_hi_u32 s15, s2, s13
  s_add_u32    s8,  s8, s14
  s_addc_u32   s9,  s9, s15

  ; Pass 1: Find per-thread (max_val -> v2, best_idx -> v3) using 4-wide b128 + scalar tail
  v_mov_b32_e32 v2, 0xff800000            ; -inf
  v_mov_b32_e32 v3, 0
  s_and_b32     s16, s10, 0xfffffffc      ; V_vec4 = V & ~3
  v_lshlrev_b32_e32 v4, 2, v0             ; idx = tid * 4
  s_mov_b32 s17, 0
.Ldap_p1v:
  s_cmp_lt_u32 s17, s16
  s_cbranch_scc0 .Ldap_p1t
  v_cmp_gt_u32_e32 vcc_lo, s16, v4
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldap_p1vn
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b128 v[8:11], v5, s[4:5]
  s_waitcnt vmcnt(0)
  ; Check all 4 lanes (strict > so ties keep lowest index, matching ggml_argmax)
  v_cmp_gt_f32_e32  vcc_lo, v8, v2
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v3, v3, v4, vcc_lo
  v_add_nc_u32_e32  v6, 1, v4
  v_cmp_gt_f32_e32  vcc_lo, v9, v2
  v_cndmask_b32_e32 v2, v2, v9, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
  v_add_nc_u32_e32  v6, 2, v4
  v_cmp_gt_f32_e32  vcc_lo, v10, v2
  v_cndmask_b32_e32 v2, v2, v10, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
  v_add_nc_u32_e32  v6, 3, v4
  v_cmp_gt_f32_e32  vcc_lo, v11, v2
  v_cndmask_b32_e32 v2, v2, v11, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
.Ldap_p1vn:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v4, 256, v4
  s_add_u32 s17, s17, 256
  s_branch .Ldap_p1v

.Ldap_p1t:
  ; Scalar tail [V_vec4 .. V-1] on thread 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldap_p1red
  s_mov_b32 s17, s16
.Ldap_p1tlp:
  s_cmp_lt_u32 s17, s10
  s_cbranch_scc0 .Ldap_p1red
  s_lshl_b32 s19, s17, 2
  v_mov_b32_e32 v5, s19
  global_load_b32 v8, v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v6, s17
  v_cmp_gt_f32_e32  vcc_lo, v8, v2
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
  s_add_u32 s17, s17, 1
  s_branch .Ldap_p1tlp

.Ldap_p1red:
  s_mov_b32 exec_lo, s28
  v_lshlrev_b32_e32 v1, 2, v0
  ds_store_b32 v1, v2 offset:0
  ds_store_b32 v1, v3 offset:256
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldap_p1bc
  s_mov_b32 s17, 4
.Ldap_p1rlp:
  s_cmp_lt_u32 s17, 256
  s_cbranch_scc0 .Ldap_p1rst
  v_mov_b32_e32 v5, s17
  ds_load_b32 v8, v5 offset:0
  ds_load_b32 v9, v5 offset:256
  s_waitcnt lgkmcnt(0)
  ; Update if v8 > v2 OR (v8 == v2 && v9 < v3)
  v_cmp_gt_f32_e32  vcc_lo, v8, v2
  v_cndmask_b32_e32 v10, v2, v8, vcc_lo
  v_cndmask_b32_e32 v11, v3, v9, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v8, v2
  v_min_u32_e32     v12, v3, v9
  v_cndmask_b32_e32 v3, v11, v12, vcc_lo
  v_mov_b32_e32     v2, v10
  s_add_u32 s17, s17, 4
  s_branch .Ldap_p1rlp
.Ldap_p1rst:
  v_mov_b32_e32 v5, 0
  ds_store_b32 v5, v2 offset:0            ; gmax
  ds_store_b32 v5, v3 offset:256          ; gidx
  s_waitcnt lgkmcnt(0)
.Ldap_p1bc:
  s_mov_b32 exec_lo, s28
  s_barrier

  v_mov_b32_e32 v5, 0
  ds_load_b32 v2, v5 offset:0
  ds_load_b32 v3, v5 offset:256
  s_waitcnt lgkmcnt(0)
  s_nop 1
  v_readfirstlane_b32 s24, v2             ; gmax
  v_readfirstlane_b32 s25, v3             ; gidx

  ; Pass 2: sum_exp = sum_v exp2((logits[v] - gmax) * log2e)
  s_mov_b32 s26, 0x3fb8aa3b               ; log2(e)
  v_mov_b32_e32 v2, 0                     ; sum_exp
  v_lshlrev_b32_e32 v4, 2, v0
  s_mov_b32 s17, 0
.Ldap_p2v:
  s_cmp_lt_u32 s17, s16
  s_cbranch_scc0 .Ldap_p2t
  v_cmp_gt_u32_e32 vcc_lo, s16, v4
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldap_p2vn
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b128 v[8:11], v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_subrev_f32_e32 v8,  s24, v8
  v_subrev_f32_e32 v9,  s24, v9
  v_subrev_f32_e32 v10, s24, v10
  v_subrev_f32_e32 v11, s24, v11
  v_mul_f32_e32 v8,  s26, v8
  v_mul_f32_e32 v9,  s26, v9
  v_mul_f32_e32 v10, s26, v10
  v_mul_f32_e32 v11, s26, v11
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  s_nop 0
  v_add_f32_e32 v2, v2, v8
  v_add_f32_e32 v2, v2, v9
  v_add_f32_e32 v2, v2, v10
  v_add_f32_e32 v2, v2, v11
.Ldap_p2vn:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v4, 256, v4
  s_add_u32 s17, s17, 256
  s_branch .Ldap_p2v

.Ldap_p2t:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldap_p2red
  s_mov_b32 s17, s16
.Ldap_p2tlp:
  s_cmp_lt_u32 s17, s10
  s_cbranch_scc0 .Ldap_p2red
  s_lshl_b32 s19, s17, 2
  v_mov_b32_e32 v5, s19
  global_load_b32 v8, v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_subrev_f32_e32 v8, s24, v8
  v_mul_f32_e32    v8, s26, v8
  v_exp_f32_e32    v8, v8
  s_nop 0
  v_add_f32_e32    v2, v2, v8
  s_add_u32 s17, s17, 1
  s_branch .Ldap_p2tlp

.Ldap_p2red:
  s_mov_b32 exec_lo, s28
  ds_store_b32 v1, v2 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldap_zero
  v_mov_b32_e32 v2, 0
  s_mov_b32 s17, 0
.Ldap_p2rlp:
  s_cmp_lt_u32 s17, 256
  s_cbranch_scc0 .Ldap_st_hd
  v_mov_b32_e32 v5, s17
  ds_load_b32 v8, v5 offset:0
  ds_load_b32 v9, v5 offset:4
  ds_load_b32 v10, v5 offset:8
  ds_load_b32 v11, v5 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v2, v2, v8
  v_add_f32_e32 v2, v2, v9
  v_add_f32_e32 v2, v2, v10
  v_add_f32_e32 v2, v2, v11
  s_add_u32 s17, s17, 16
  s_branch .Ldap_p2rlp

.Ldap_st_hd:
  v_rcp_f32_e32 v2, v2                    ; pmax = 1.0f / sum_exp
  s_nop 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, s25                   ; gidx (i32)
  global_store_b32 v5, v6, s[6:7]         ; prev[b] = gidx
  v_cvt_f32_i32_e32 v6, v6                ; float(gidx)
  global_store_b32 v5, v6, s[8:9] offset:0 ; packed[0, b] = float(gidx)
  global_store_b32 v5, v2, s[8:9] offset:4 ; packed[1, b] = pmax
.Ldap_zero:
  s_mov_b32 exec_lo, s28
  ; Zero packed[2..D-1, b] across all 64 threads
  v_add_nc_u32_e32 v4, 2, v0
  v_mov_b32_e32    v7, 0
  s_mov_b32 s17, 2
.Ldap_zlp:
  s_cmp_lt_u32 s17, s11
  s_cbranch_scc0 .Ldap_exit
  v_cmp_gt_u32_e32 vcc_lo, s11, v4
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldap_znx
  v_lshlrev_b32_e32 v5, 2, v4
  global_store_b32 v5, v7, s[8:9]
.Ldap_znx:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v4, 64, v4
  s_add_u32 s17, s17, 64
  s_branch .Ldap_zlp

.Ldap_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 16. argmax_f32_p1: parallel multi-WG argmax stage 1 (64 WGs x 64 threads = 4096 threads!)
;     grid = { n_tiles, nrows, 1 }, wg = { 64, 1, 1 }, LDS = 512 B!
; =============================================================================
.kernel argmax_f32_p1
  .workgroup_id x y
  .vgprs 20
  .sgprs 32
  .lds 512
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x00       ; src_va[4:5], part_val_va[6:7]
  s_load_b128 s[8:11], s[0:1], 0x10       ; part_idx_va[8:9], ne0(10), src_nb1(11)
  s_load_b64  s[12:13], s[0:1], 0x20      ; n_tiles(12), chunk(13)
  s_waitcnt lgkmcnt(0)

  ; row = wg_y (s3), tile = wg_x (s2)
  s_mul_i32    s14, s3, s11
  s_mul_hi_u32 s15, s3, s11
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  s_mul_i32 s16, s2, s13                  ; t_beg = tile * chunk (aligned to 4)
  s_add_u32 s17, s16, s13
  s_min_u32 s17, s17, s10                 ; t_end = min(t_beg + chunk, ne0)
  s_and_b32 s18, s17, 0xfffffffc          ; t_vec4 = t_end & ~3

  v_mov_b32_e32 v2, 0xff800000            ; best_val = -inf
  v_mov_b32_e32 v3, s16                   ; best_idx = t_beg
  v_lshlrev_b32_e32 v4, 2, v0
  v_add_nc_u32_e32  v4, s16, v4           ; idx = t_beg + tid*4
  s_mov_b32 s19, s16
.Lam1_vlp:
  s_cmp_lt_u32 s19, s18
  s_cbranch_scc0 .Lam1_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v4
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lam1_vnx
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b128 v[8:11], v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v8, v2
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v3, v3, v4, vcc_lo
  v_add_nc_u32_e32  v6, 1, v4
  v_cmp_gt_f32_e32  vcc_lo, v9, v2
  v_cndmask_b32_e32 v2, v2, v9, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
  v_add_nc_u32_e32  v6, 2, v4
  v_cmp_gt_f32_e32  vcc_lo, v10, v2
  v_cndmask_b32_e32 v2, v2, v10, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
  v_add_nc_u32_e32  v6, 3, v4
  v_cmp_gt_f32_e32  vcc_lo, v11, v2
  v_cndmask_b32_e32 v2, v2, v11, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
.Lam1_vnx:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v4, 256, v4
  s_add_u32 s19, s19, 256
  s_branch .Lam1_vlp

.Lam1_tail:
  ; Scalar tail [max(t_beg, t_vec4) .. t_end - 1] on lane 0
  s_max_u32 s19, s16, s18
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lam1_red
.Lam1_tlp:
  s_cmp_lt_u32 s19, s17
  s_cbranch_scc0 .Lam1_red
  s_lshl_b32 s21, s19, 2
  v_mov_b32_e32 v5, s21
  global_load_b32 v8, v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v6, s19
  v_cmp_gt_f32_e32  vcc_lo, v8, v2
  v_cndmask_b32_e32 v2, v2, v8, vcc_lo
  v_cndmask_b32_e32 v3, v3, v6, vcc_lo
  s_add_u32 s19, s19, 1
  s_branch .Lam1_tlp

.Lam1_red:
  s_mov_b32 exec_lo, s28
  v_lshlrev_b32_e32 v1, 2, v0
  ds_store_b32 v1, v2 offset:0
  ds_store_b32 v1, v3 offset:256
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lam1_exit
  s_mov_b32 s19, 4
.Lam1_rlp:
  s_cmp_lt_u32 s19, 256
  s_cbranch_scc0 .Lam1_st
  v_mov_b32_e32 v5, s19
  ds_load_b32 v8, v5 offset:0
  ds_load_b32 v9, v5 offset:256
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v8, v2
  v_cndmask_b32_e32 v10, v2, v8, vcc_lo
  v_cndmask_b32_e32 v11, v3, v9, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v8, v2
  v_min_u32_e32     v12, v3, v9
  v_cndmask_b32_e32 v3, v11, v12, vcc_lo
  v_mov_b32_e32     v2, v10
  s_add_u32 s19, s19, 4
  s_branch .Lam1_rlp

.Lam1_st:
  ; out_off = (row * n_tiles + tile) * 4
  s_mul_i32  s22, s3, s12
  s_add_u32  s22, s22, s2
  s_lshl_b32 s22, s22, 2
  v_mov_b32_e32 v5, s22
  global_store_b32 v5, v3, s[8:9]
  s_or_b32 s23, s6, s7
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lam1_exit
  global_store_b32 v5, v2, s[6:7]

.Lam1_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 17. argmax_f32_p2: reduce n_tiles (<= 64) partials -> dst_idx[row] (+ optional dst_max[row])
;     grid = { nrows, 1, 1 }, wg = { 64, 1, 1 }, LDS = 512 B!
; =============================================================================
.kernel argmax_f32_p2
  .workgroup_id x
  .vgprs 16
  .sgprs 28
  .lds 512
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x00       ; part_val_va[4:5], part_idx_va[6:7]
  s_load_b128 s[8:11], s[0:1], 0x10       ; dst_idx_va[8:9], dst_max_va[10:11]
  s_load_b64  s[12:13], s[0:1], 0x20      ; n_tiles(12), flags(13)
  s_waitcnt lgkmcnt(0)

  ; row = wg_x (s2)
  s_mul_i32    s14, s2, s12
  s_lshl_b32   s14, s14, 2
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, 0
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, 0

  v_mov_b32_e32 v2, 0xff800000
  v_mov_b32_e32 v3, 0xffffffff
  v_cmp_gt_u32_e32 vcc_lo, s12, v0
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lam2_red
  v_lshlrev_b32_e32 v1, 2, v0
  global_load_b32 v2, v1, s[4:5]
  global_load_b32 v3, v1, s[6:7]
  s_waitcnt vmcnt(0)
.Lam2_red:
  s_mov_b32 exec_lo, s22
  v_lshlrev_b32_e32 v1, 2, v0
  ds_store_b32 v1, v2 offset:0
  ds_store_b32 v1, v3 offset:256
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lam2_exit
  s_lshl_b32 s18, s12, 2
  s_mov_b32  s17, 4
.Lam2_rlp:
  s_cmp_lt_u32 s17, s18
  s_cbranch_scc0 .Lam2_st
  v_mov_b32_e32 v5, s17
  ds_load_b32 v8, v5 offset:0
  ds_load_b32 v9, v5 offset:256
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v8, v2
  v_cndmask_b32_e32 v10, v2, v8, vcc_lo
  v_cndmask_b32_e32 v11, v3, v9, vcc_lo
  v_cmp_eq_f32_e32  vcc_lo, v8, v2
  v_min_u32_e32     v12, v3, v9
  v_cndmask_b32_e32 v3, v11, v12, vcc_lo
  v_mov_b32_e32     v2, v10
  s_add_u32 s17, s17, 4
  s_branch .Lam2_rlp

.Lam2_st:
  s_lshl_b32 s19, s2, 2
  v_mov_b32_e32 v5, s19
  global_store_b32 v5, v3, s[8:9]
  s_and_b32 s20, s13, 1
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lam2_exit
  global_store_b32 v5, v2, s[10:11]

.Lam2_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 18. dspark_sumexp_p1: parallel 64-WG sum_v exp2((logits[v] - gmax) * log2e)
;     grid = { n_tiles, nrows, 1 }, wg = { 64, 1, 1 }, LDS = 256 B!
; =============================================================================
.kernel dspark_sumexp_p1
  .workgroup_id x y
  .vgprs 16
  .sgprs 32
  .lds 256
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x00       ; src_va[4:5], gmax_va[6:7]
  s_load_b128 s[8:11], s[0:1], 0x10       ; part_sum_va[8:9], ne0(10), src_nb1(11)
  s_load_b64  s[12:13], s[0:1], 0x20      ; n_tiles(12), chunk(13)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32 s14, s3, 2
  v_mov_b32_e32 v5, s14
  global_load_b32 v5, v5, s[6:7]          ; gmax[row] (coherent vL0/glc load!)
  s_mul_i32    s14, s3, s11
  s_mul_hi_u32 s15, s3, s11
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15
  s_waitcnt vmcnt(0)
  s_nop 1
  v_readfirstlane_b32 s24, v5

  s_mul_i32 s16, s2, s13                  ; t_beg
  s_add_u32 s17, s16, s13
  s_min_u32 s17, s17, s10                 ; t_end
  s_and_b32 s18, s17, 0xfffffffc          ; t_vec4
  s_mov_b32 s25, 0x3fb8aa3b               ; log2(e)

  v_mov_b32_e32 v2, 0
  v_lshlrev_b32_e32 v4, 2, v0
  v_add_nc_u32_e32  v4, s16, v4
  s_mov_b32 s19, s16
.Ldse1_vlp:
  s_cmp_lt_u32 s19, s18
  s_cbranch_scc0 .Ldse1_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v4
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldse1_vnx
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b128 v[8:11], v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_subrev_f32_e32 v8,  s24, v8
  v_subrev_f32_e32 v9,  s24, v9
  v_subrev_f32_e32 v10, s24, v10
  v_subrev_f32_e32 v11, s24, v11
  v_mul_f32_e32 v8,  s25, v8
  v_mul_f32_e32 v9,  s25, v9
  v_mul_f32_e32 v10, s25, v10
  v_mul_f32_e32 v11, s25, v11
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  s_nop 0
  v_add_f32_e32 v2, v2, v8
  v_add_f32_e32 v2, v2, v9
  v_add_f32_e32 v2, v2, v10
  v_add_f32_e32 v2, v2, v11
.Ldse1_vnx:
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v4, 256, v4
  s_add_u32 s19, s19, 256
  s_branch .Ldse1_vlp

.Ldse1_tail:
  s_max_u32 s19, s16, s18
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldse1_red
.Ldse1_tlp:
  s_cmp_lt_u32 s19, s17
  s_cbranch_scc0 .Ldse1_red
  s_lshl_b32 s21, s19, 2
  v_mov_b32_e32 v5, s21
  global_load_b32 v8, v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_subrev_f32_e32 v8, s24, v8
  v_mul_f32_e32    v8, s25, v8
  v_exp_f32_e32    v8, v8
  s_nop 0
  v_add_f32_e32    v2, v2, v8
  s_add_u32 s19, s19, 1
  s_branch .Ldse1_tlp

.Ldse1_red:
  s_mov_b32 exec_lo, s28
  v_lshlrev_b32_e32 v1, 2, v0
  ds_store_b32 v1, v2 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ldse1_exit
  v_mov_b32_e32 v2, 0
  s_mov_b32 s19, 0
.Ldse1_rlp:
  s_cmp_lt_u32 s19, 256
  s_cbranch_scc0 .Ldse1_st
  v_mov_b32_e32 v5, s19
  ds_load_b32 v8, v5 offset:0
  ds_load_b32 v9, v5 offset:4
  ds_load_b32 v10, v5 offset:8
  ds_load_b32 v11, v5 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v2, v2, v8
  v_add_f32_e32 v2, v2, v9
  v_add_f32_e32 v2, v2, v10
  v_add_f32_e32 v2, v2, v11
  s_add_u32 s19, s19, 16
  s_branch .Ldse1_rlp

.Ldse1_st:
  s_mul_i32  s22, s3, s12
  s_add_u32  s22, s22, s2
  s_lshl_b32 s22, s22, 2
  v_mov_b32_e32 v5, s22
  global_store_b32 v5, v2, s[8:9]

.Ldse1_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 19. dspark_sumexp_p2: finalize packed[0]=float(gidx), packed[1]=1/sum_exp, packed[2..D-1]=0
;     grid = { nrows, 1, 1 }, wg = { 64, 1, 1 }, LDS = 256 B!
; =============================================================================
.kernel dspark_sumexp_p2
  .workgroup_id x
  .vgprs 12
  .sgprs 28
  .lds 256
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x00       ; part_sum_va[4:5], dst_idx_va[6:7]
  s_load_b128 s[8:11], s[0:1], 0x10       ; packed_va[8:9], n_tiles(10), D(11)
  s_load_b32  s12,     s[0:1], 0x20       ; p_nb1(12)
  s_waitcnt lgkmcnt(0)

  ; row = wg_x (s2)
  s_mul_i32    s14, s2, s10
  s_lshl_b32   s14, s14, 2
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, 0

  s_mul_i32    s14, s2, s12
  s_mul_hi_u32 s15, s2, s12
  s_add_u32    s8,  s8, s14
  s_addc_u32   s9,  s9, s15

  v_mov_b32_e32 v2, 0
  v_cmp_gt_u32_e32 vcc_lo, s10, v0
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Ldse2_red
  v_lshlrev_b32_e32 v1, 2, v0
  global_load_b32 v2, v1, s[4:5]
  s_waitcnt vmcnt(0)
.Ldse2_red:
  s_mov_b32 exec_lo, s22
  v_lshlrev_b32_e32 v1, 2, v0
  ds_store_b32 v1, v2 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Ldse2_zero
  v_mov_b32_e32 v2, 0
  s_lshl_b32 s18, s10, 2
  s_mov_b32  s17, 0
.Ldse2_rlp:
  s_cmp_lt_u32 s17, s18
  s_cbranch_scc0 .Ldse2_st
  v_mov_b32_e32 v5, s17
  ds_load_b32 v6, v5 offset:0
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v2, v2, v6
  s_add_u32 s17, s17, 4
  s_branch .Ldse2_rlp

.Ldse2_st:
  v_rcp_f32_e32 v2, v2                    ; pmax = 1.0f / sum_exp
  s_lshl_b32 s19, s2, 2
  v_mov_b32_e32 v6, s19
  global_load_b32 v6, v6, s[6:7]          ; gidx (coherent vL0/glc load!)
  s_waitcnt vmcnt(0)
  v_cvt_f32_i32_e32 v6, v6
  v_mov_b32_e32 v5, 0
  global_store_b32 v5, v6, s[8:9] offset:0
  global_store_b32 v5, v2, s[8:9] offset:4

.Ldse2_zero:
  s_mov_b32 exec_lo, s22
  v_add_nc_u32_e32 v4, 2, v0
  v_mov_b32_e32    v7, 0
  s_mov_b32 s17, 2
.Ldse2_zlp:
  s_cmp_lt_u32 s17, s11
  s_cbranch_scc0 .Ldse2_exit
  v_cmp_gt_u32_e32 vcc_lo, s11, v4
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Ldse2_znx
  v_lshlrev_b32_e32 v5, 2, v4
  global_store_b32 v5, v7, s[8:9]
.Ldse2_znx:
  s_mov_b32 exec_lo, s22
  v_add_nc_u32_e32 v4, 64, v4
  s_add_u32 s17, s17, 64
  s_branch .Ldse2_zlp

.Ldse2_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 18. inkling_ctrl_prep_f32: pp512 control() RMS_NORM(cur) & RMS_NORM(strided msg) -> [D, 2, T]
;     Optimized: 1-PASS register-cached fast path for D <= 3072 && (D & 3) == 0
;     (50% less DRAM traffic, 1 batched vmcnt(0), 1-barrier DPP reduce, b128 stores, 32 B LDS!)
;     grid = { 2, T, 1 }, wg = { 256, 1, 1 }, LDS = 32 B
; =============================================================================
.kernel inkling_ctrl_prep_f32
  .workgroup_id x y
  .vgprs 32
  .sgprs 36
  .lds 32
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x00      ; cur_va[4:5], msg_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va[8:9], D(10), cur_nb1(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; msg_nb0(12), msg_nb1(13), dst_nb1(14), dst_nb2(15)
  s_load_b64  s[16:17], s[0:1], 0x30      ; eps(16), inv_D(17)
  s_waitcnt lgkmcnt(0)

  ; dst_row = dst_va + wg_y * dst_nb2 + wg_x * dst_nb1 -> s[8:9]
  s_mul_i32    s20, s3, s15
  s_mul_hi_u32 s21, s3, s15
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
  s_cmp_eq_u32 s2, 0
  s_cbranch_scc1 .Licp_src_cur

  s_add_u32    s8,  s8, s14
  s_addc_u32   s9,  s9, 0
  s_mul_i32    s20, s3, s13
  s_mul_hi_u32 s21, s3, s13
  s_add_u32    s4,  s6, s20
  s_addc_u32   s5,  s7, s21
  s_mov_b32    s18, s12                   ; elem_stride = msg_nb0
  s_branch .Licp_p1_init

.Licp_src_cur:
  s_mul_i32    s20, s3, s11
  s_mul_hi_u32 s21, s3, s11
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21
  s_mov_b32    s18, 4                     ; elem_stride = 4

.Licp_p1_init:
  v_mov_b32_e32 v1, 0                     ; ss
  ; Check 1-pass register-cached fast path: D <= 3072 && (D & 3) == 0 (100% of Inkling D=2304!)
  s_cmp_le_u32 s10, 3072
  s_cbranch_scc0 .Licp_gen
  s_and_b32    s22, s10, 3
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Licp_gen

  ; Zero v[4:15] so OOB chunks contribute 0 to ss!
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
  v_lshlrev_b32_e32 v2,  2, v0            ; d0 = tid * 4
  v_lshlrev_b32_e32 v16, 4, v0            ; dst_off0 = tid * 16 B
  s_cmp_eq_u32 s18, 4
  s_cbranch_scc0 .Licp_f_str

  ; Fast 1-pass contiguous batched loads (up to 3x global_load_b128 slc in flight!)
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fc0_dn
  global_load_b128 v[4:7], v16, s[4:5] offset:0 slc
.Licp_fc0_dn:
  s_mov_b32 exec_lo, s30
  s_cmp_gt_u32 s10, 1024
  s_cbranch_scc0 .Licp_f_ss
  v_add_nc_u32_e32 v3, 1024, v2
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fc1_dn
  v_add_nc_u32_e32 v17, 4096, v16
  global_load_b128 v[8:11], v17, s[4:5] offset:0 slc
.Licp_fc1_dn:
  s_mov_b32 exec_lo, s30
  s_cmp_gt_u32 s10, 2048
  s_cbranch_scc0 .Licp_f_ss
  v_add_nc_u32_e32 v3, 2048, v2
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fc2_dn
  v_add_nc_u32_e32 v17, 8192, v16
  global_load_b128 v[12:15], v17, s[4:5] offset:0 slc
.Licp_fc2_dn:
  s_mov_b32 exec_lo, s30
  s_branch .Licp_f_ss

  ; Fast 1-pass strided batched loads (up to 12x global_load_b32 slc in ONE batch!)
.Licp_f_str:
  s_lshl_b32 s25, s18, 1                  ; 2 * elem_stride
  s_add_u32  s26, s25, s18                ; 3 * elem_stride
  s_lshl_b32 s27, s18, 10                 ; 1024 * elem_stride
  v_mul_lo_u32      v20, v2,  s18         ; d0 * elem_stride
  v_add_nc_u32_e32  v21, s18, v20
  v_add_nc_u32_e32  v22, s25, v20
  v_add_nc_u32_e32  v23, s26, v20
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fs0_dn
  global_load_b32 v4, v20, s[4:5] slc
  global_load_b32 v5, v21, s[4:5] slc
  global_load_b32 v6, v22, s[4:5] slc
  global_load_b32 v7, v23, s[4:5] slc
.Licp_fs0_dn:
  s_mov_b32 exec_lo, s30
  s_cmp_gt_u32 s10, 1024
  s_cbranch_scc0 .Licp_f_ss
  v_add_nc_u32_e32 v3,  1024, v2
  v_add_nc_u32_e32 v20, s27,  v20
  v_add_nc_u32_e32 v21, s27,  v21
  v_add_nc_u32_e32 v22, s27,  v22
  v_add_nc_u32_e32 v23, s27,  v23
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fs1_dn
  global_load_b32 v8,  v20, s[4:5] slc
  global_load_b32 v9,  v21, s[4:5] slc
  global_load_b32 v10, v22, s[4:5] slc
  global_load_b32 v11, v23, s[4:5] slc
.Licp_fs1_dn:
  s_mov_b32 exec_lo, s30
  s_cmp_gt_u32 s10, 2048
  s_cbranch_scc0 .Licp_f_ss
  v_add_nc_u32_e32 v3,  2048, v2
  v_add_nc_u32_e32 v20, s27,  v20
  v_add_nc_u32_e32 v21, s27,  v21
  v_add_nc_u32_e32 v22, s27,  v22
  v_add_nc_u32_e32 v23, s27,  v23
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fs2_dn
  global_load_b32 v12, v20, s[4:5] slc
  global_load_b32 v13, v21, s[4:5] slc
  global_load_b32 v14, v22, s[4:5] slc
  global_load_b32 v15, v23, s[4:5] slc
.Licp_fs2_dn:
  s_mov_b32 exec_lo, s30

.Licp_f_ss:
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4,  v4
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

  ; 1-barrier DPP Wave32 reduction (replaces 3 barriers & 1024 B LDS!)
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  v_and_b32_e32     v18, 31, v0
  v_lshrrev_b32_e32 v19, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v18
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fws_dn
  v_lshlrev_b32_e32 v19, 2, v19
  ds_store_b32      v19, v1
.Licp_fws_dn:
  s_mov_b32 exec_lo, s30
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v18, 0
  ds_load_b128  v[20:23], v18 offset:0
  ds_load_b128  v[24:27], v18 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v20, v20, v22
  v_add_f32_e32 v24, v24, v26
  v_add_f32_e32 v20, v20, v24
  v_mul_f32_e32 v20, s17, v20             ; ss / D
  v_add_f32_e32 v20, s16, v20             ; + eps
  v_rsq_f32_e32 v20, v20                  ; inv_rms

  ; Scale register-cached values & emit coalesced global_store_b128 (0 second DRAM read!)
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fst0_dn
  v_mul_f32_e32 v4, v4, v20
  v_mul_f32_e32 v5, v5, v20
  v_mul_f32_e32 v6, v6, v20
  v_mul_f32_e32 v7, v7, v20
  global_store_b128 v16, v[4:7], s[8:9]
.Licp_fst0_dn:
  s_mov_b32 exec_lo, s30
  s_cmp_gt_u32 s10, 1024
  s_cbranch_scc0 .Licp_exit
  v_add_nc_u32_e32 v3, 1024, v2
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_fst1_dn
  v_mul_f32_e32 v8,  v8,  v20
  v_mul_f32_e32 v9,  v9,  v20
  v_mul_f32_e32 v10, v10, v20
  v_mul_f32_e32 v11, v11, v20
  v_add_nc_u32_e32 v17, 4096, v16
  global_store_b128 v17, v[8:11], s[8:9]
.Licp_fst1_dn:
  s_mov_b32 exec_lo, s30
  s_cmp_gt_u32 s10, 2048
  s_cbranch_scc0 .Licp_exit
  v_add_nc_u32_e32 v3, 2048, v2
  v_cmp_gt_u32_e32 vcc_lo, s10, v3
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_exit
  v_mul_f32_e32 v12, v12, v20
  v_mul_f32_e32 v13, v13, v20
  v_mul_f32_e32 v14, v14, v20
  v_mul_f32_e32 v15, v15, v20
  v_add_nc_u32_e32 v17, 8192, v16
  global_store_b128 v17, v[12:15], s[8:9]
  s_branch .Licp_exit

  ; General fallback for D > 3072 or (D & 3) != 0
.Licp_gen:
  s_cmp_eq_u32 s18, 4
  s_cbranch_scc0 .Licp_p1_str
  s_and_b32    s22, s10, 3
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Licp_p1_str
  v_lshlrev_b32_e32 v2, 2, v0
  s_mov_b32 s22, 0
.Licp_p1_c:
  s_cmp_lt_u32 s22, s10
  s_cbranch_scc0 .Licp_red
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_p1_cn
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
.Licp_p1_cn:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v2, 1024, v2
  s_add_u32 s22, s22, 1024
  s_branch .Licp_p1_c

.Licp_p1_str:
  v_mov_b32_e32 v2, v0
  s_mov_b32 s22, 0
.Licp_p1_s:
  s_cmp_lt_u32 s22, s10
  s_cbranch_scc0 .Licp_red
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_p1_sn
  v_mul_lo_u32 v3, v2, s18
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
.Licp_p1_sn:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s22, s22, 256
  s_branch .Licp_p1_s

.Licp_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  v_and_b32_e32     v18, 31, v0
  v_lshrrev_b32_e32 v19, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v18
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_gws_dn
  v_lshlrev_b32_e32 v19, 2, v19
  ds_store_b32      v19, v1
.Licp_gws_dn:
  s_mov_b32 exec_lo, s30
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v18, 0
  ds_load_b128  v[20:23], v18 offset:0
  ds_load_b128  v[24:27], v18 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v20, v20, v22
  v_add_f32_e32 v24, v24, v26
  v_add_f32_e32 v20, v20, v24
  v_mul_f32_e32 v20, s17, v20
  v_add_f32_e32 v20, s16, v20
  v_rsq_f32_e32 v20, v20                  ; inv_rms

  s_cmp_eq_u32 s18, 4
  s_cbranch_scc0 .Licp_p2_str
  s_and_b32    s22, s10, 3
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Licp_p2_str
  v_lshlrev_b32_e32 v2, 2, v0
  s_mov_b32 s22, 0
.Licp_p2_c:
  s_cmp_lt_u32 s22, s10
  s_cbranch_scc0 .Licp_exit
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_p2_cn
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v20, v4
  v_mul_f32_e32 v5, v20, v5
  v_mul_f32_e32 v6, v20, v6
  v_mul_f32_e32 v7, v20, v7
  global_store_b128 v3, v[4:7], s[8:9]
.Licp_p2_cn:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v2, 1024, v2
  s_add_u32 s22, s22, 1024
  s_branch .Licp_p2_c

.Licp_p2_str:
  v_mov_b32_e32 v2, v0
  s_mov_b32 s22, 0
.Licp_p2_s:
  s_cmp_lt_u32 s22, s10
  s_cbranch_scc0 .Licp_exit
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Licp_p2_sn
  v_mul_lo_u32 v3, v2, s18
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v20, v4
  v_lshlrev_b32_e32 v5, 2, v2
  global_store_b32 v5, v4, s[8:9]
.Licp_p2_sn:
  s_mov_b32 exec_lo, s30
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s22, s22, 256
  s_branch .Licp_p2_s

.Licp_exit:
  s_endpgm
.end_kernel

; =============================================================================
; 19. inkling_sconv_norm_f32: fused ShortConv + K_clip (flags&4) OR V_rms_norm (flags&8)
;     Head dim = 128 exact (1 WG of 128 threads = 1 head!), caches prev[0..d_conv-1] in v[20:23].
;     Reuses ka_inkling_sconv_m_t (res_nb1 holds float thresh for clip OR eps for rms_norm!).
;     grid = { C/128, rev_inplace ? 1 : ceil(T/16), 1 }, wg = { 128, 1, 1 }, LDS = 512 B
; =============================================================================
.kernel inkling_sconv_norm_f32
  .workgroup_id x y
  .vgprs 24
  .sgprs 52
  .lds 512
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x00      ; x_va[4:5], prev_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w_va[8:9], dst_state_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_out_va[12:13], res_va[14:15] (unused)
  s_load_b128 s[16:19], s[0:1], 0x30      ; C(16), T(17), d_conv(18), x_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; w_nb1(20), dst_nb1(21), norm_param(22: thresh or eps), scale(23)
  s_load_b32  s24,      s[0:1], 0x50      ; flags(24): bit1=rev_inplace, bit2=K_clip, bit3=V_rms_norm
  s_load_b32  s37,      s[0:1], 0x54      ; n_slots(37)
  s_load_b32  s38,      s[0:1], 0x58      ; slot_stride(38)
  s_waitcnt lgkmcnt(0)

  ; c = wg_x * 128 + tid (all 128 threads always in bounds since C % 128 == 0!)
  s_lshl_b32       s25, s2, 7
  v_add_nc_u32_e32 v1,  s25, v0
  v_mul_lo_u32      v2, v1, s18
  v_lshlrev_b32_e32 v2, 2,  v2            ; prev_off = c * d_conv * 4
  v_mul_lo_u32      v3, v1, s20           ; w_off    = c * w_nb1
  v_lshlrev_b32_e32 v4, 2,  v1            ; c_off    = c * 4
  v_lshlrev_b32_e32 v7, 2,  v0            ; lds_off  = tid * 4

  ; Cache w[0..d_conv] -> v[8:12] AND prev[0..d_conv-1] -> v[20:23] ONCE!
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 0
  v_mov_b32_e32 v23, 0
  global_load_b32 v8, v3, s[8:9] offset:0
  s_cmp_ge_u32 s18, 1
  s_cbranch_scc0 .Lscn_w_dn
  global_load_b32 v9,  v3, s[8:9] offset:4
  global_load_b32 v20, v2, s[6:7] offset:0
  s_cmp_ge_u32 s18, 2
  s_cbranch_scc0 .Lscn_w_dn
  global_load_b32 v10, v3, s[8:9] offset:8
  global_load_b32 v21, v2, s[6:7] offset:4
  s_cmp_ge_u32 s18, 3
  s_cbranch_scc0 .Lscn_w_dn
  global_load_b32 v11, v3, s[8:9] offset:12
  global_load_b32 v22, v2, s[6:7] offset:8
  s_cmp_ge_u32 s18, 4
  s_cbranch_scc0 .Lscn_w_dn
  global_load_b32 v12, v3, s[8:9] offset:16
  global_load_b32 v23, v2, s[6:7] offset:12
.Lscn_w_dn:
  s_waitcnt vmcnt(0)

  s_and_b32 s35, s24, 2
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lscn_fwd_init

  ; rev_inplace: save n_slots rollback states FIRST (reading prev from v[20:23]!)
  s_mov_b32 s39, 0
.Lscn_rslot_lp:
  s_cmp_lt_u32 s39, s37
  s_cbranch_scc0 .Lscn_rev_init
  s_mul_i32    s30, s39, s38
  s_mul_hi_u32 s31, s39, s38
  s_add_u32    s42, s10, s30
  s_addc_u32   s43, s11, s31
  s_sub_u32    s40, s17, s39
  s_mov_b32    s34, 0
.Lscn_rslp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lscn_rslot_nx
  s_add_u32 s35, s40, s34
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lscn_rsx
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscn_rsp1
  v_mov_b32_e32 v18, v20
  s_branch .Lscn_rsw
.Lscn_rsp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lscn_rsp2
  v_mov_b32_e32 v18, v21
  s_branch .Lscn_rsw
.Lscn_rsp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lscn_rsp3
  v_mov_b32_e32 v18, v22
  s_branch .Lscn_rsw
.Lscn_rsp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lscn_rsw
.Lscn_rsx:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s19
  s_mul_hi_u32 s31, s36, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lscn_rsw:
  s_lshl_b32       s36, s34, 2
  v_add_nc_u32_e32 v17, s36, v2
  global_store_b32 v17, v18, s[42:43]
  s_add_u32 s34, s34, 1
  s_branch .Lscn_rslp
.Lscn_rslot_nx:
  s_add_u32 s39, s39, 1
  s_branch .Lscn_rslot_lp

.Lscn_rev_init:
  s_mov_b32 s27, 0
  s_mov_b32 s28, 0
  s_sub_u32 s29, s17, 1
  s_branch .Lscn_tlp

.Lscn_fwd_init:
  s_lshl_b32 s27, s3, 4
  s_add_u32  s28, s27, 16
  s_min_u32  s28, s28, s17
  s_mov_b32  s29, s27

.Lscn_tlp:
  s_and_b32 s35, s24, 2
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscn_rev_chk
  s_cmp_lt_u32 s29, s28
  s_cbranch_scc0 .Lscn_state
  s_branch .Lscn_body
.Lscn_rev_chk:
  s_cmp_lt_u32 s29, s17
  s_cbranch_scc0 .Lscn_exit
.Lscn_body:
  s_mul_i32    s30, s29, s19
  s_mul_hi_u32 s31, s29, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v15, v4, s[32:33]
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v16, 0
  s_mov_b32 s34, 0
.Lscn_klp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lscn_k_last
  s_add_u32 s35, s29, s34
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lscn_from_x
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscn_kp1
  v_mov_b32_e32 v18, v20
  s_branch .Lscn_k_rdy
.Lscn_kp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lscn_kp2
  v_mov_b32_e32 v18, v21
  s_branch .Lscn_k_rdy
.Lscn_kp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lscn_kp3
  v_mov_b32_e32 v18, v22
  s_branch .Lscn_k_rdy
.Lscn_kp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lscn_k_rdy
.Lscn_from_x:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s19
  s_mul_hi_u32 s31, s36, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lscn_k_rdy:
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc0 .Lscn_kw1
  v_fmac_f32_e32 v16, v18, v8
  s_branch .Lscn_knx
.Lscn_kw1:
  s_cmp_eq_u32 s34, 1
  s_cbranch_scc0 .Lscn_kw2
  v_fmac_f32_e32 v16, v18, v9
  s_branch .Lscn_knx
.Lscn_kw2:
  s_cmp_eq_u32 s34, 2
  s_cbranch_scc0 .Lscn_kw3
  v_fmac_f32_e32 v16, v18, v10
  s_branch .Lscn_knx
.Lscn_kw3:
  v_fmac_f32_e32 v16, v18, v11
.Lscn_knx:
  s_add_u32 s34, s34, 1
  s_branch .Lscn_klp

.Lscn_k_last:
  s_cmp_eq_u32 s18, 1
  s_cbranch_scc0 .Lscn_wl2
  v_fmac_f32_e32 v16, v15, v9
  s_branch .Lscn_norm
.Lscn_wl2:
  s_cmp_eq_u32 s18, 2
  s_cbranch_scc0 .Lscn_wl3
  v_fmac_f32_e32 v16, v15, v10
  s_branch .Lscn_norm
.Lscn_wl3:
  s_cmp_eq_u32 s18, 3
  s_cbranch_scc0 .Lscn_wl4
  v_fmac_f32_e32 v16, v15, v11
  s_branch .Lscn_norm
.Lscn_wl4:
  v_fmac_f32_e32 v16, v15, v12

.Lscn_norm:
  ; v16 = (conv + x_cur) * scale
  v_add_f32_e32 v16, v16, v15
  v_mul_f32_e32 v16, s23, v16
  ; Reduce sum(v16^2) across all 128 threads in LDS (128 -> 32 -> 1)
  v_mul_f32_e32 v17, v16, v16
  ds_store_b32  v7,  v17 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s46, vcc_lo
  s_cbranch_execz .Lscn_r32
  v_lshlrev_b32_e32 v5, 4, v0             ; tid * 16
  ds_load_b32 v17, v5 offset:0
  ds_load_b32 v18, v5 offset:4
  ds_load_b32 v19, v5 offset:8
  ds_load_b32 v6,  v5 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v17, v17, v18
  v_add_f32_e32 v19, v19, v6
  v_add_f32_e32 v17, v17, v19
  ds_store_b32  v7,  v17 offset:0
  s_waitcnt lgkmcnt(0)
.Lscn_r32:
  s_mov_b32 exec_lo, s46
  s_barrier
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s46, vcc_lo
  s_cbranch_execz .Lscn_r0
  v_mov_b32_e32 v17, 0
  s_mov_b32 s34, 0
.Lscn_r0lp:
  s_cmp_lt_u32 s34, 128
  s_cbranch_scc0 .Lscn_r0fn
  v_mov_b32_e32 v5, s34
  ds_load_b32 v18, v5 offset:0
  ds_load_b32 v19, v5 offset:4
  ds_load_b32 v6,  v5 offset:8
  ds_load_b32 v14, v5 offset:12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v6,  v6,  v14
  v_add_f32_e32 v17, v17, v18
  v_add_f32_e32 v17, v17, v6
  s_add_u32 s34, s34, 16
  s_branch .Lscn_r0lp
.Lscn_r0fn:
  s_and_b32 s35, s24, 4
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lscn_rms
  ; K_clip: factor = thresh / max(sqrt(ss), thresh)
  v_sqrt_f32_e32 v17, v17
  s_nop 0
  v_max_f32_e32  v17, s22, v17
  v_rcp_f32_e32  v17, v17
  s_nop 0
  v_mul_f32_e32  v17, s22, v17
  s_branch .Lscn_r0st
.Lscn_rms:
  ; V_rms_norm: factor = rsq(ss * (1/128.0f) + eps)
  v_mul_f32_e32 v17, 0x3c000000, v17      ; ss / 128.0f
  v_add_f32_e32 v17, s22, v17             ; + eps
  v_rsq_f32_e32 v17, v17
  s_nop 0
.Lscn_r0st:
  v_mov_b32_e32 v5, 0
  ds_store_b32  v5, v17 offset:0
  s_waitcnt lgkmcnt(0)
.Lscn_r0:
  s_mov_b32 exec_lo, s46
  s_barrier
  v_mov_b32_e32 v5, 0
  ds_load_b32   v17, v5 offset:0
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v16, v16, v17

  s_mul_i32    s30, s29, s21
  s_mul_hi_u32 s31, s29, s21
  s_add_u32    s32, s12, s30
  s_addc_u32   s33, s13, s31
  global_store_b32 v4, v16, s[32:33]

  s_and_b32 s35, s24, 2
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lscn_tinc
  s_sub_u32 s29, s29, 1
  s_branch .Lscn_tlp
.Lscn_tinc:
  s_add_u32 s29, s29, 1
  s_branch .Lscn_tlp

.Lscn_state:
  s_cmp_eq_u32 s28, s17
  s_cbranch_scc0 .Lscn_exit
  s_mov_b32 s39, 0
.Lscn_slot_lp:
  s_cmp_lt_u32 s39, s37
  s_cbranch_scc0 .Lscn_exit
  s_mul_i32    s30, s39, s38
  s_mul_hi_u32 s31, s39, s38
  s_add_u32    s42, s10, s30
  s_addc_u32   s43, s11, s31
  s_sub_u32    s40, s17, s39
  s_mov_b32    s34, 0
.Lscn_slp:
  s_cmp_lt_u32 s34, s18
  s_cbranch_scc0 .Lscn_slot_nx
  s_add_u32 s35, s40, s34
  s_cmp_lt_u32 s35, s18
  s_cbranch_scc0 .Lscn_sx
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lscn_sp1
  v_mov_b32_e32 v18, v20
  s_branch .Lscn_sw
.Lscn_sp1:
  s_cmp_eq_u32 s35, 1
  s_cbranch_scc0 .Lscn_sp2
  v_mov_b32_e32 v18, v21
  s_branch .Lscn_sw
.Lscn_sp2:
  s_cmp_eq_u32 s35, 2
  s_cbranch_scc0 .Lscn_sp3
  v_mov_b32_e32 v18, v22
  s_branch .Lscn_sw
.Lscn_sp3:
  v_mov_b32_e32 v18, v23
  s_branch .Lscn_sw
.Lscn_sx:
  s_sub_u32    s36, s35, s18
  s_mul_i32    s30, s36, s19
  s_mul_hi_u32 s31, s36, s19
  s_add_u32    s32, s4,  s30
  s_addc_u32   s33, s5,  s31
  global_load_b32 v18, v4, s[32:33]
  s_waitcnt vmcnt(0)
.Lscn_sw:
  s_lshl_b32       s36, s34, 2
  v_add_nc_u32_e32 v17, s36, v2
  global_store_b32 v17, v18, s[42:43]
  s_add_u32 s34, s34, 1
  s_branch .Lscn_slp
.Lscn_slot_nx:
  s_add_u32 s39, s39, 1
  s_branch .Lscn_slot_lp

.Lscn_exit:
  s_endpgm
.end_kernel
)ASM";
}

} // namespace ggml_kiln
