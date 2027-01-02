#pragma once

// Split-killer GFX11 AMDGCN kernels for ggml-kiln:
// - rope_f32:         Norm (0) & NeoX (2) RoPE with YaRN ramp/mscale and optional freq_factors
// - diag_mask_inf_f32: causal -inf upper-triangular mask
// - l2_norm_f32:      per-row L2 normalization (64-thread workgroup/row)
// - sum_rows_f32:     per-row sum reduction (64-thread workgroup/row)
// - clamp_f32:        elementwise [min, max] clamp
// - ssm_conv_f32:     1D causal depthwise convolution (Gated DeltaNet / Mamba)
// - concat_2d_f32:    2D/4D tensor concatenation along dim 0..3
// - repeat_2d_f32:    2D/4D tile/broadcast repeat
// - pad_2d_f32:       zero-pad along dim 0..3
// - add_id_f32:       MoE per-expert bias add

#include <cstdint>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_rope_t {
    uint64_t src_va;           // 0:  F32 input [ne0, ne1, ne2]
    uint64_t pos_va;           // 8:  I32 positions [ne2]
    uint64_t ff_va;            // 16: optional F32 freq_factors [n_dims/2] (0 if none)
    uint64_t dst_va;           // 24: F32 output [ne0, ne1, ne2]
    uint32_t ne0;              // 32: head_dim (even)
    uint32_t n_dims;           // 36: rotated dims (even, <= ne0)
    uint32_t nb01;             // 40: src head stride bytes
    uint32_t nb02;             // 44: src token stride bytes
    uint32_t nb1;              // 48: dst head stride bytes
    uint32_t nb2;              // 52: dst token stride bytes
    uint32_t mode;             // 56: 0=NORM, 2=NEOX, 8=MROPE, 40=IMROPE
    uint32_t has_ff;           // 60: 0 or 1
    float    log2_theta_scale; // 64: log2(pow(freq_base, -2.0f / n_dims))
    float    freq_scale;       // 68
    float    ext_factor;       // 72
    float    mscale;           // 76: attn_factor * (ext_factor != 0 ? (1 + 0.1*log(1/freq_scale)) : 1)
    float    corr_low;         // 80: corr_dims[0]
    float    corr_inv_span;    // 84: 1.0f / max(0.001f, corr_dims[1] - corr_dims[0])
    uint32_t ne2;              // 88: seq_len (pos stride for MROPE/IMROPE)
    uint32_t sec0;             // 92: sections[0]
    uint32_t sec1;             // 96: sections[1]
    uint32_t sec2;             // 100: sections[2]
    uint32_t sec3;             // 104: sections[3]
    uint32_t pad0;             // 108: bit 0 = is_back (ROPE_BACK), bits [31:1] = n_offs (even)
    uint64_t row_ids_va;       // 112: optional I32/I64 row_ids for fused ROPE+SET_ROWS (0 = normal)
    uint32_t row_ids_nb0;      // 120: stride of row_ids (4 for I32, 8 for I64)
    uint32_t dst_type;         // 124: 0=F32, 1=F16, 2=BF16 (used with fused SET_ROWS)
};
static_assert(sizeof(ka_rope_t) == 128, "ka_rope_t size");

struct alignas(8) ka_gdn_gate_t {
    uint64_t alpha_va;  // 0:  F32 [ne0, ne1, ne2]
    uint64_t dt_va;     // 8:  F32 [ne0] (broadcast over ne1, ne2)
    uint64_t a_va;      // 16: F32 [ne0] (broadcast over ne1, ne2)
    uint64_t dst_va;    // 24: F32 [ne0, dst_ne1, ne2]
    uint32_t ne0;       // 32
    uint32_t a_nb1;     // 36
    uint32_t a_nb2;     // 40
    uint32_t d_nb1;     // 44
    uint32_t d_nb2;     // 48
    uint32_t flags;     // 52: bit0=has_clamp, bit1=has_pad_rp1
    float    clamp_min; // 56
    float    clamp_max; // 60
    uint32_t dst_ne1;   // 64: total dim1 slices when has_pad_rp1
    uint32_t pad2;      // 68
};
static_assert(sizeof(ka_gdn_gate_t) == 72, "ka_gdn_gate_t size");

struct alignas(8) ka_relu_sqr_t {
    uint64_t src_va;           // 0
    uint64_t dst_va;           // 8
    uint32_t n;                // 16
    float    neg2_l2e_inv_lim; // 20: -2 * log2(e) / limit (0.0f if no tanh clamp)
    float    limit;            // 24: > 0.0f enables relu(limit * tanh(x / limit))^2
    uint32_t pad;              // 28
};
static_assert(sizeof(ka_relu_sqr_t) == 32, "ka_relu_sqr_t size");

struct alignas(8) ka_repeat_bcast_ne0_t {
    uint64_t src_va;    // 0:  F32 [1, n_rows]
    uint64_t dst_va;    // 8:  F32 [n_rep, n_rows]
    uint32_t n_rows;    // 16
    uint32_t n_rep;     // 20
    uint32_t pad0;      // 24
    uint32_t pad1;      // 28
};
static_assert(sizeof(ka_repeat_bcast_ne0_t) == 32, "ka_repeat_bcast_ne0_t size");

struct alignas(8) ka_nc_hc_read_t {
    uint64_t streams_va; // 0:  F32 [3, n_embd * n_tok]
    uint64_t w_va;       // 8:  F32 [3]
    uint64_t norm_va;    // 16: F32 [n_embd]
    uint64_t dst_va;     // 24: F32 [n_embd, n_tok]
    uint32_t n_embd;     // 32
    uint32_t n_stream;   // 36: must be 3
    float    eps;        // 40
    uint32_t pad;        // 44
};
static_assert(sizeof(ka_nc_hc_read_t) == 48, "ka_nc_hc_read_t size");

struct alignas(8) ka_nc_hc_write_t {
    uint64_t streams_va; // 0:  F32 [3, n_elem]
    uint64_t update_va;  // 8:  F32 [n_elem]
    uint64_t mix_va;     // 16: F32 [3, 3]
    uint64_t w_va;       // 24: F32 [3]
    uint64_t dst_va;     // 32: F32 [3, n_elem]
    uint32_t n_elem;     // 40
    uint32_t pad;        // 44
};
static_assert(sizeof(ka_nc_hc_write_t) == 48, "ka_nc_hc_write_t size");

struct alignas(8) ka_nc_gdn_l2_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16: <= 128
    uint32_t ne1;       // 20: heads
    uint32_t dst_ne2;   // 24: steps (with lp2)
    uint32_t lp2;       // 28: left pad along dim 2
    uint32_t nb01;      // 32
    uint32_t nb02;      // 36
    uint32_t nb03;      // 40
    float    eps;       // 44
    float    scale;     // 48
    uint32_t pad;       // 52
};
static_assert(sizeof(ka_nc_gdn_l2_t) == 56, "ka_nc_gdn_l2_t size");

struct alignas(8) ka_nc_gdn_post_t {
    uint64_t out_va;    // 0:  F32 strided view [v_dim, h_dim, n_tok]
    uint64_t wg_va;     // 8:  F32 [v_dim * h_dim, n_tok]
    uint64_t norm_va;   // 16: F32 [v_dim * h_dim]
    uint64_t dst_va;    // 24: F32 [v_dim * h_dim, n_tok]
    uint32_t v_dim;     // 32: <= 128
    uint32_t h_dim;     // 36
    uint32_t out_nb1;   // 40
    uint32_t out_nb2;   // 44
    uint32_t wg_nb1;    // 48
    float    eps;       // 52
};
static_assert(sizeof(ka_nc_gdn_post_t) == 56, "ka_nc_gdn_post_t size");

struct alignas(8) ka_nc_moe_router_t {
    uint64_t logits_va;  // 0:  F32 [n_experts, n_tok]
    uint64_t bias_va;    // 8:  F32 [n_experts] (0 if none)
    uint64_t ids_va;     // 16: I32 [top_k, n_tok]
    uint64_t weights_va; // 24: F32 [top_k, n_tok]
    uint32_t n_experts;  // 32: <= 512
    uint32_t top_k;      // 36: <= 16
    uint32_t ids_nb1;    // 40
    uint32_t flags;      // 44: bit0=norm_w, bit1=has_bias
    float    clamp_min;  // 48
    float    clamp_max;  // 52
    float    scale;      // 56
    uint32_t pad;        // 60
};
static_assert(sizeof(ka_nc_moe_router_t) == 64, "ka_nc_moe_router_t size");

struct alignas(8) ka_diag_mask_t {
    uint64_t src_va;   // 0
    uint64_t dst_va;   // 8
    uint32_t ne0;      // 16
    uint32_t nb01;     // 20
    uint32_t nb02;     // 24
    uint32_t nb1;      // 28
    uint32_t nb2;      // 32
    int32_t  n_past;   // 36
};
static_assert(sizeof(ka_diag_mask_t) == 40, "ka_diag_mask_t size");

struct alignas(8) ka_l2_norm_t {
    uint64_t src_va;   // 0
    uint64_t dst_va;   // 8
    uint32_t ne0;      // 16
    uint32_t nb01;     // 20
    uint32_t nb1;      // 24
    float    eps;      // 28
    uint32_t nb02;     // 32
    uint32_t nb2;      // 36
};
static_assert(sizeof(ka_l2_norm_t) == 40, "ka_l2_norm_t size");

struct alignas(8) ka_sum_rows_t {
    uint64_t src_va;   // 0
    uint64_t dst_va;   // 8
    uint32_t ne0;      // 16
    uint32_t nb01;     // 20
    uint32_t nb1;      // 24
    uint32_t pad;      // 28
    uint32_t nb02;     // 32
    uint32_t nb2;      // 36
};
static_assert(sizeof(ka_sum_rows_t) == 40, "ka_sum_rows_t size");

struct alignas(8) ka_clamp_t {
    uint64_t src_va;   // 0
    uint64_t dst_va;   // 8
    uint32_t n;        // 16
    float    min_val;  // 20
    float    max_val;  // 24
    uint32_t pad;      // 28
};
static_assert(sizeof(ka_clamp_t) == 32, "ka_clamp_t size");

struct alignas(8) ka_ssm_conv_t {
    uint64_t src0_va;  // 0:  [d_conv-1+n_t, d_inner, n_s]
    uint64_t src1_va;  // 8:  [d_conv, d_inner]
    uint64_t dst_va;   // 16: [d_inner, n_t, n_s]
    uint32_t nc;       // 24: d_conv (src1->ne[0])
    uint32_t nr;       // 28: d_inner (src0->ne[1])
    uint32_t nb01;     // 32
    uint32_t nb02;     // 36
    uint32_t nb11;     // 40
    uint32_t dst_nb1;  // 44
    uint32_t dst_nb2;  // 48
    uint32_t pad;      // 52
};
static_assert(sizeof(ka_ssm_conv_t) == 56, "ka_ssm_conv_t size");

struct alignas(8) ka_repeat_2d_t {
    uint64_t src_va;   // 0
    uint64_t dst_va;   // 8
    uint32_t dst_ne0;  // 16
    uint32_t src_ne0;  // 20
    uint32_t src_ne1;  // 24
    uint32_t nb00;     // 28
    uint32_t nb01;     // 32
    uint32_t nb0;      // 36
    uint32_t nb1;      // 40
    uint32_t elem_sz;  // 44: 4 for F32/I32, 2 for F16/BF16
    uint32_t src_ne2;  // 48: 1 if broadcast/2D
    uint32_t nb02;     // 52
    uint32_t nb2;      // 56
    uint32_t dst_ne2;  // 60: if != 0, wg_z = i3 * dst_ne2 + i2 (4D)
    uint32_t src_ne3;  // 64: 1 if broadcast
    uint32_t nb03;     // 68
    uint32_t nb3;      // 72
    uint32_t pad1;     // 76
};
static_assert(sizeof(ka_repeat_2d_t) == 80, "ka_repeat_2d_t size");

struct alignas(8) ka_pad_2d_t {
    uint64_t src_va;   // 0
    uint64_t dst_va;   // 8
    uint32_t dst_ne0;  // 16
    uint32_t src_ne0;  // 20
    uint32_t src_ne1;  // 24
    uint32_t lp0;      // 28: left pad dim 0
    uint32_t lp1;      // 32: left pad dim 1
    uint32_t nb01;     // 36
    uint32_t nb1;      // 40
    uint32_t ne2;      // 44: if != 0, wg_z = i3 * ne2 + i2 (4D)
    uint32_t nb02;     // 48
    uint32_t nb03;     // 52
    uint32_t nb2;      // 56
    uint32_t nb3;      // 60
    uint32_t src_ne2;  // 64
    uint32_t lp2;      // 68: left pad dim 2
    uint32_t src_ne3;  // 72
    uint32_t lp3;      // 76: left pad dim 3
};
static_assert(sizeof(ka_pad_2d_t) == 80, "ka_pad_2d_t size");

struct alignas(8) ka_add_id_t {
    uint64_t src0_va;  // 0: [ne0, ne1, ne2]
    uint64_t src1_va;  // 8: [ne0, n_expert]
    uint64_t ids_va;   // 16: int32 [ne1, ne2]
    uint64_t dst_va;   // 24: [ne0, ne1, ne2]
    uint32_t ne0;      // 32
    uint32_t nb01;     // 36
    uint32_t nb02;     // 40
    uint32_t nb11;     // 44
    uint32_t ids_nb0;  // 48
    uint32_t ids_nb1;  // 52
    uint32_t dst_nb1;  // 56
    uint32_t dst_nb2;  // 60
};
static_assert(sizeof(ka_add_id_t) == 64, "ka_add_id_t size");

struct alignas(8) ka_dsv4_moe_wsum_t {
    uint64_t x_va;     // 0:  F32 [ne, n_used, T]
    uint64_t w_va;     // 8:  F32 [n_used, T]
    uint64_t dst_va;   // 16: F32 [ne, T]
    uint32_t ne;       // 24
    uint32_t n_used;   // 28
    uint32_t x_nb1;    // 32: ne * 4
    uint32_t x_nb2;    // 36: ne * n_used * 4
    uint32_t w_nb1;    // 40: n_used * 4
    uint32_t dst_nb1;  // 44: ne * 4
};
static_assert(sizeof(ka_dsv4_moe_wsum_t) == 48, "ka_dsv4_moe_wsum_t size");

struct alignas(8) ka_fill_t {
    uint64_t dst_va;   // 0
    uint32_t n;        // 8
    float    val;      // 12
};
static_assert(sizeof(ka_fill_t) == 16, "ka_fill_t size");

struct alignas(8) ka_arange_t {
    uint64_t dst_va;   // 0
    uint32_t n;        // 8
    float    start;    // 12
    float    step;     // 16
    uint32_t pad0;     // 20
};
static_assert(sizeof(ka_arange_t) == 24, "ka_arange_t size");

struct alignas(8) ka_cumsum_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16
    uint32_t nb01;      // 20
    uint32_t nb1;       // 24
    uint32_t pad;       // 28
    uint32_t nb02;      // 32
    uint32_t nb03;      // 36
    uint32_t nb2;       // 40
    uint32_t nb3;       // 44
};
static_assert(sizeof(ka_cumsum_t) == 48, "ka_cumsum_t size");

struct alignas(8) ka_tri_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16
    uint32_t nb01;      // 20
    uint32_t nb1;       // 24
    uint32_t ttype;     // 28: 0=UPPER_DIAG, 1=UPPER, 2=LOWER_DIAG, 3=LOWER
    uint32_t ne2;       // 32: if != 0, wg_z = i3 * ne2 + i2
    uint32_t nb02;      // 36
    uint32_t nb03;      // 40
    uint32_t nb2;       // 44
    uint32_t nb3;       // 48
    uint32_t pad;       // 52
};
static_assert(sizeof(ka_tri_t) == 56, "ka_tri_t size");

struct alignas(8) ka_diag_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16
    uint32_t nb1;       // 20
    uint32_t ne2;       // 24: if != 0, wg_z = i3 * ne2 + i2
    uint32_t nb02;      // 28
    uint32_t nb03;      // 32
    uint32_t nb2;       // 36
    uint32_t nb3;       // 40
    uint32_t pad;       // 44
};
static_assert(sizeof(ka_diag_t) == 48, "ka_diag_t size");

struct alignas(8) ka_solve_tri_t {
    uint64_t a_va;      // 0:  A [n, n, ne2, ne3]
    uint64_t b_va;      // 8:  B [k, n, ne2, ne3]
    uint64_t x_va;      // 16: X [k, n, ne2, ne3]
    uint32_t n;         // 24: matrix size
    uint32_t k;         // 28: RHS columns
    uint32_t a_nb1;     // 32
    uint32_t a_nb2;     // 36
    uint32_t b_nb1;     // 40
    uint32_t b_nb2;     // 44
    uint32_t x_nb1;     // 48
    uint32_t x_nb2;     // 52
    uint32_t lower;     // 56: 1=lower, 0=upper
    uint32_t pad;       // 60
    uint32_t a_nb3;     // 64
    uint32_t b_nb3;     // 68
    uint32_t x_nb3;     // 72
    uint32_t pad2;      // 76
};
static_assert(sizeof(ka_solve_tri_t) == 80, "ka_solve_tri_t size");

struct alignas(8) ka_gdn_beta_gate_t {
    uint64_t alpha_va;    // 0
    uint64_t dt_va;       // 8
    uint64_t a_va;        // 16
    uint64_t dst_va;      // 24
    uint64_t beta_in_va;  // 32
    uint64_t beta_out_va; // 40
    uint32_t ne0;         // 48
    uint32_t a_nb1;       // 52
    uint32_t a_nb2;       // 56
    uint32_t d_nb1;       // 60
    uint32_t d_nb2;       // 64
    uint32_t bi_nb1;      // 68
    uint32_t bi_nb2;      // 72
    uint32_t bo_nb1;      // 76
    uint32_t bo_nb2;      // 80
    uint32_t pad;         // 84
};
static_assert(sizeof(ka_gdn_beta_gate_t) == 88, "ka_gdn_beta_gate_t size");


struct alignas(8) ka_tp_allreduce_t {
    uint64_t src_va;    // 0:  F32 input partial
    uint64_t dst_va;    // 8:  F32 output reduced (or 4-float ticket in mode 4)
    uint64_t hdr_va;    // 16: coherent GTT header (192 B)
    uint64_t pay_va;    // 24: coherent GTT payload (4 * cap_bytes)
    uint32_t n;         // 32: number of F32 elements (multiple of 4)
    uint32_t cap_bytes; // 36: capacity per buffer in bytes (multiple of 16)
    uint32_t cap;       // 40: spin cap iterations
    uint32_t site;      // 44: call-site id
    uint32_t slot;      // 48: staging slot (0 or 1)
    uint32_t mode;      // 52: 0=fused, 1=copy src->stage, 2=pub+wait, 3=copy res->dst, 4=publish, 5=wait
};
static_assert(sizeof(ka_tp_allreduce_t) == 56, "ka_tp_allreduce_t size");


struct alignas(8) ka_fwht128_t {
    uint64_t src_va;   // 0: F32 [K, M, ne2]
    uint64_t dst_va;   // 8: F32 [K, M, ne2]
    uint32_t n_blk;    // 16: K / 128
    uint32_t M;        // 20
    uint32_t src_nb1;  // 24
    uint32_t src_nb2;  // 28
    uint32_t dst_nb1;  // 32
    uint32_t dst_nb2;  // 36
};
static_assert(sizeof(ka_fwht128_t) == 40, "ka_fwht128_t size");


struct alignas(8) ka_hc3_read_rms_t {
    uint64_t streams_va; // 0: F32 [3, D*T]
    uint64_t w_va;       // 8: F32 [3]
    uint64_t norm_va;    // 16: F32 [D]
    uint64_t dst_va;     // 24: F32 [D, T]
    uint32_t D;          // 32
    uint32_t T;          // 36
    float    eps;        // 40
    uint32_t pad;        // 44
};
static_assert(sizeof(ka_hc3_read_rms_t) == 48, "ka_hc3_read_rms_t size");

struct alignas(8) ka_hc3_read_rms_q8_t {
    uint64_t streams_va; // 0: F32 [3, D*T]
    uint64_t w_va;       // 8: F32 [3]
    uint64_t norm_va;    // 16: F32 [D]
    uint64_t dst_va;     // 24: F32 [D, T]
    uint64_t q8_va;      // 32: Q8_PQ128/R [T, q8_stride]
    uint32_t D;          // 40
    uint32_t T;          // 44
    float    eps;        // 48
    uint32_t q8_stride;  // 52
};
static_assert(sizeof(ka_hc3_read_rms_q8_t) == 56, "ka_hc3_read_rms_q8_t size");

struct alignas(8) ka_nemochonk_gdn_qkv_prep_t {
    uint64_t mixed_va;   // 0x00: F32 [channels, T]
    uint64_t q_dst_va;   // 0x08: F32 [128, h, r, T] (slots 0..r-2 zeroed, slot r-1 = l2_norm(q))
    uint64_t k_dst_va;   // 0x10: F32 [128, h, r, T] (l2_norm(k))
    uint64_t v_dst_va;   // 0x18: F32 [128, h, r, T] (first 64 = v, last 64 = 0)
    uint32_t h;          // 0x20: number of heads (24)
    uint32_t r;          // 0x24: Householder steps (3)
    uint32_t T;          // 0x28: n_tokens
    uint32_t mixed_nb1;  // 0x2C: bytes per token in mixed
    uint32_t q_nb3;      // 0x30: bytes per token in q_dst (128*h*r*4)
    uint32_t k_nb3;      // 0x34: bytes per token in k_dst
    uint32_t v_nb3;      // 0x38: bytes per token in v_dst
    float    eps;        // 0x3C: l2 norm eps (1e-6f; rms_norm uses eps/128, scale 1/sqrt(128) => rsqrt(ss + eps))
};
static_assert(sizeof(ka_nemochonk_gdn_qkv_prep_t) == 64, "ka_nemochonk_gdn_qkv_prep_t size");

struct alignas(8) ka_concat3_b32_t {
    uint64_t a_va;     // 0x00: [na, nrows]
    uint64_t b_va;     // 0x08: [nb, nrows]
    uint64_t c_va;     // 0x10: [nc, nrows]
    uint64_t dst_va;   // 0x18: [na+nb+nc, nrows]
    uint32_t na;       // 0x20 (elements, multiple of 4)
    uint32_t nb;       // 0x24 (elements, multiple of 4)
    uint32_t nc;       // 0x28 (elements, multiple of 4)
    uint32_t nrows;    // 0x2C
};
static_assert(sizeof(ka_concat3_b32_t) == 48, "ka_concat3_b32_t size");


struct alignas(8) ka_hc3_write_t {
    uint64_t streams_va; // 0: F32 [3, N]
    uint64_t upd_va;     // 8: F32 [N]
    uint64_t mix_va;     // 16: F32 [3, 3]
    uint64_t w_va;       // 24: F32 [3]
    uint64_t dst_va;     // 32: F32 [3, N]
    uint32_t N;          // 40: D * T
    uint32_t pad;        // 44
};
static_assert(sizeof(ka_hc3_write_t) == 48, "ka_hc3_write_t size");


inline void append_extra_op_kernels(std::string & s, bool is_gfx12 = false) {
    // =========================================================================
    // rope_f32: grid = { ceil((ne0/2)/64), ne1, ne2 }, wg = { 64, 1, 1 }
    //   s2 = wg_x (pair tile), s3 = i1 (head), s4 = i2 (token)
    // =========================================================================
    s += R"ASM(
.kernel rope_f32
  .workgroup_id x y z
  .vgprs 20
  .sgprs 60
  .kernarg_size 128
  .max_workgroup_size 64
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src, pos
  s_load_b128 s[12:15], s[0:1], 0x10      ; ff, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; ne0, n_dims, nb01, nb02
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb1, nb2, mode, has_ff
  s_load_b128 s[24:27], s[0:1], 0x40      ; log2_theta_scale, freq_scale, ext_factor, mscale
  s_load_b128 s[28:31], s[0:1], 0x50      ; corr_low, corr_inv_span, ne2, sec0
  s_load_b128 s[36:39], s[0:1], 0x60      ; sec1, sec2, sec3, pad0
  s_load_b128 s[52:55], s[0:1], 0x70      ; row_ids_va[52:53], row_ids_nb0(54), dst_type(55)
  v_lshl_add_u32 v1, s2, 6, v0            ; pair = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v2, 1, v1             ; i0 = pair * 2
  v_cmp_gt_u32_e32 vcc_lo, s16, v2        ; i0 < ne0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lrope_done

  ; src_row = src + i1*nb01 + i2*nb02 -> s[8:9]
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
  s_mul_i32    s32, s4, s19
  s_mul_hi_u32 s33, s4, s19
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; dst_row = dst + i1*nb1 + dst_row_idx*nb2 -> s[14:15]
  ; If row_ids_va != 0 (fused ROPE+SET_ROWS): dst_row_idx = *(uint32*)(row_ids_va + i2*row_ids_nb0)
  s_mov_b32    s50, s4
  s_or_b32     s32, s52, s53
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Lrope_dst_idx_ok
  s_mul_i32    s32, s4, s54
  s_load_b32   s50, s[52:53], s32
  s_waitcnt lgkmcnt(0)
.Lrope_dst_idx_ok:
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mul_i32    s32, s50, s21
  s_mul_hi_u32 s33, s50, s21
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33

  ; Load scalar p_t = *(int32*)(pos + i2*4) -> s41
  s_lshl_b32   s32, s4, 2
  s_load_b32   s41, s[10:11], s32
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v3, s41                   ; default pos_val = p_t

  ; Check MROPE / IMROPE (mode & 8)
  s_and_b32    s33, s22, 8
  s_cmp_eq_u32 s33, 0
  s_cbranch_scc1 .Lrope_pos_ready

  ; Load p_h, p_w, p_e into s42, s43, s44
  s_lshl_b32   s33, s30, 2                ; ne2 * 4
  s_add_u32    s32, s32, s33
  s_load_b32   s42, s[10:11], s32         ; p_h
  s_add_u32    s32, s32, s33
  s_load_b32   s43, s[10:11], s32         ; p_w
  s_add_u32    s32, s32, s33
  s_load_b32   s44, s[10:11], s32         ; p_e
  s_waitcnt lgkmcnt(0)

  ; sect_dims = sec0 + sec1 + sec2 + sec3 -> s45
  s_add_u32    s45, s31, s36
  s_add_u32    s45, s45, s37
  s_add_u32    s45, s45, s38
  ; sector = (pair - (n_offs >> 1)) % sect_dims -> v15 (clamped at 0 for pass-through lanes)
  s_lshr_b32          s56, s39, 2         ; pair_offs = n_offs >> 1
  v_max_u32_e32       v15, s56, v1
  v_subrev_nc_u32_e32 v15, s56, v15
.Lrope_smod:
  v_cmp_le_u32_e32 vcc_lo, s45, v15
  s_and_saveexec_b32 s46, vcc_lo
  s_cbranch_execz .Lrope_smod_done
  v_subrev_nc_u32_e32 v15, s45, v15
  s_mov_b32 exec_lo, s46
  s_branch .Lrope_smod
.Lrope_smod_done:
  s_mov_b32 exec_lo, s46

  s_cmp_eq_u32 s22, 40                    ; GGML_ROPE_TYPE_IMROPE?
  s_cbranch_scc1 .Lrope_imrope

  ; Standard MROPE (mode == 8):
  ; [0, sec0) -> p_t, [sec0, sec0+sec1) -> p_h, [sec0+sec1, sec0+sec1+sec2) -> p_w, else p_e
  s_add_u32    s46, s31, s36              ; sec_w = sec0 + sec1
  s_add_u32    s47, s46, s37              ; sec_e = sec0 + sec1 + sec2
  v_mov_b32_e32 v16, s42                  ; p_h
  v_cmp_le_u32_e32 vcc_lo, s31, v15       ; sector >= sec0
  v_cndmask_b32_e32 v3, v3, v16, vcc_lo
  v_mov_b32_e32 v16, s43                  ; p_w
  v_cmp_le_u32_e32 vcc_lo, s46, v15       ; sector >= sec_w
  v_cndmask_b32_e32 v3, v3, v16, vcc_lo
  v_mov_b32_e32 v16, s44                  ; p_e
  v_cmp_le_u32_e32 vcc_lo, s47, v15       ; sector >= sec_e
  v_cndmask_b32_e32 v3, v3, v16, vcc_lo
  s_branch .Lrope_pos_ready

.Lrope_imrope:
  ; Interleaved MROPE (mode == 40):
  ; m = sector % 3
  v_cvt_f32_u32_e32 v16, v15
  v_mul_f32_e32     v16, 0x3eaaaaab, v16  ; * (1/3)
  v_cvt_u32_f32_e32 v16, v16              ; q approx
  v_mul_lo_u32      v17, v16, 3
  v_sub_nc_u32_e32  v18, v15, v17
  v_cmp_lt_u32_e32  vcc_lo, v15, v17
  v_add_nc_u32_e32  v19, 3, v18
  v_cndmask_b32_e32 v18, v18, v19, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, 3, v18
  v_subrev_nc_u32_e32 v19, 3, v18
  v_cndmask_b32_e32 v18, v18, v19, vcc_lo ; v18 = sector % 3

  s_mul_i32    s46, s31, 3                ; 3 * sec0
  s_mul_i32    s47, s36, 3                ; 3 * sec1
  s_mul_i32    s48, s37, 3                ; 3 * sec2

  ; Default = p_e; override if (m==0 && sector<3*sec0) -> p_t, (m==1 && sector<3*sec1) -> p_h, (m==2 && sector<3*sec2) -> p_w
  v_mov_b32_e32 v3, s44                   ; p_e

  v_cmp_eq_u32_e32 vcc_lo, 0, v18
  s_mov_b32 s49, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s46, v15
  s_and_b32 vcc_lo, s49, vcc_lo
  v_mov_b32_e32 v16, s41                  ; p_t
  v_cndmask_b32_e32 v3, v3, v16, vcc_lo

  v_cmp_eq_u32_e32 vcc_lo, 1, v18
  s_mov_b32 s49, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s47, v15
  s_and_b32 vcc_lo, s49, vcc_lo
  v_mov_b32_e32 v16, s42                  ; p_h
  v_cndmask_b32_e32 v3, v3, v16, vcc_lo

  v_cmp_eq_u32_e32 vcc_lo, 2, v18
  s_mov_b32 s49, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s48, v15
  s_and_b32 vcc_lo, s49, vcc_lo
  v_mov_b32_e32 v16, s43                  ; p_w
  v_cndmask_b32_e32 v3, v3, v16, vcc_lo

.Lrope_pos_ready:
  ; Split pass-through (i0 < n_offs || i0 >= n_offs + n_dims) vs rotated (n_offs <= i0 < n_offs + n_dims)
  s_lshr_b32       s56, s39, 1            ; n_offs
  s_add_u32        s57, s56, s17          ; n_offs + n_dims
  v_cmp_le_u32_e32 vcc_lo, s56, v2        ; i0 >= n_offs
  s_mov_b32        s32, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s57, v2        ; i0 < n_offs + n_dims
  s_and_b32        vcc_lo, s32, vcc_lo
  s_and_saveexec_b32 s34, vcc_lo
  s_cbranch_execz .Lrope_pass

  ; Shift pair index relative to n_offs: pair_rel = pair - (n_offs >> 1)
  s_lshr_b32        s32, s56, 1
  v_subrev_nc_u32_e32 v1, s32, v1         ; v1 = pair_rel (0 .. n_dims/2 - 1)

  ; Compute theta_extrap = (float)pos_val * exp2(pair * log2_theta_scale) / freq_factor
  v_cvt_f32_i32_e32 v3, v3                ; (float)pos_val
  v_cvt_f32_u32_e32 v4, v1                ; (float)pair
  v_mul_f32_e32     v5, s24, v4           ; pair * log2_theta_scale
  v_exp_f32_e32     v5, v5                ; pow(theta_scale, pair)
  v_mul_f32_e32     v5, v3, v5            ; theta_base

  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lrope_noff
  v_lshlrev_b32_e32 v6, 2, v1
  global_load_b32   v7, v6, s[12:13]
  s_waitcnt vmcnt(0)
  v_rcp_f32_e32     v7, v7
  v_mul_f32_e32     v5, v5, v7            ; theta_extrap = theta_base / ff[pair]
.Lrope_noff:

  ; YaRN interpolation: theta_interp = freq_scale * theta_extrap
  v_mul_f32_e32     v6, s25, v5           ; theta = theta_interp
  s_cmp_eq_u32      s26, 0                ; ext_factor == 0.0f? (IEEE +0.0 == 0)
  s_cbranch_scc1 .Lrope_noyarn
  ; y = (pair - corr_low) * corr_inv_span; ramp = 1 - clamp(y, 0, 1); mix = ramp * ext_factor
  v_subrev_f32_e32  v7, s28, v4           ; pair - corr_low
  v_mul_f32_e32     v7, s29, v7
  v_max_f32_e32     v7, 0, v7
  v_min_f32_e32     v7, 0x3f800000, v7
  v_sub_f32_e32     v7, 0x3f800000, v7    ; ramp = 1 - clamp(y, 0, 1)
  v_mul_f32_e32     v7, s26, v7           ; ramp_mix = ramp * ext_factor
  v_sub_f32_e32     v8, 0x3f800000, v7    ; 1 - ramp_mix
  v_mul_f32_e32     v6, v6, v8            ; theta_interp * (1 - ramp_mix)
  v_fmac_f32_e32    v6, v5, v7            ; + theta_extrap * ramp_mix
.Lrope_noyarn:

  ; Range-reduced cos/sin: turns = fract(theta * (1 / (2*pi)))
  v_mul_f32_e32     v6, 0x3e22f983, v6    ; 1 / (2*pi) = 0.15915494f
  v_fract_f32_e32   v6, v6
  v_cos_f32_e32     v7, v6                ; cos(theta)
  v_sin_f32_e32     v8, v6                ; sin(theta)
  v_mul_f32_e32     v7, s27, v7           ; cos_theta = cos * mscale
  v_mul_f32_e32     v8, s27, v8           ; sin_theta = sin * mscale
  s_and_b32         s32, s39, 1           ; bit 0 != 0 => ROPE_BACK (negate sin)
  s_cmp_eq_u32      s32, 0
  s_cbranch_scc1    .Lrope_fwd_sin
  v_xor_b32_e32     v8, 0x80000000, v8
.Lrope_fwd_sin:

  ; Index pair offsets according to mode (shifted by n_offs):
  ;   mode == 0 (NORM): off0 = i0 * 4,                  off1 = (i0 + 1) * 4
  ;   mode == 2 (NEOX): off0 = (n_offs + pair_rel) * 4, off1 = off0 + (n_dims/2) * 4
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Lrope_norm
  ; NEOX
  v_add_nc_u32_e32  v9, s56, v1           ; n_offs + pair_rel
  v_lshlrev_b32_e32 v9, 2, v9             ; off0 = (n_offs + pair_rel) * 4
  s_lshl_b32        s35, s17, 1           ; (n_dims / 2) * 4 = n_dims * 2
  v_add_nc_u32_e32  v10, s35, v9          ; off1 = off0 + (n_dims/2)*4
  s_branch .Lrope_apply
.Lrope_norm:
  v_lshlrev_b32_e32 v9, 2, v2             ; off0 = i0 * 4
  v_add_nc_u32_e32  v10, 4, v9            ; off1 = off0 + 4

.Lrope_apply:
  global_load_b32   v11, v9,  s[8:9]      ; x0
  global_load_b32   v12, v10, s[8:9]      ; x1
  s_waitcnt vmcnt(0)
  ; d0 = x0*cos - x1*sin; d1 = x0*sin + x1*cos
  v_mul_f32_e32     v13, v11, v7
  v_mul_f32_e32     v14, v12, v8
  v_sub_f32_e32     v13, v13, v14
  v_mul_f32_e32     v14, v11, v8
  v_fmac_f32_e32    v14, v12, v7
  s_cmp_eq_u32 s55, 0
  s_cbranch_scc0 .Lrope_st16_a
  global_store_b32  v9,  v13, s[14:15]
  global_store_b32  v10, v14, s[14:15]
  s_branch .Lrope_pass
.Lrope_st16_a:
  v_lshrrev_b32_e32 v9,  1, v9
  v_lshrrev_b32_e32 v10, 1, v10
  s_cmp_eq_u32 s55, 1
  s_cbranch_scc0 .Lrope_stbf_a
  v_cvt_f16_f32_e32 v13, v13
  v_cvt_f16_f32_e32 v14, v14
  global_store_b16  v9,  v13, s[14:15]
  global_store_b16  v10, v14, s[14:15]
  s_branch .Lrope_pass
.Lrope_stbf_a:
  v_lshrrev_b32_e32 v15, 16, v13
  v_and_b32_e32     v15, 1,  v15
  v_add_nc_u32_e32  v15, 0x7fff, v15
  v_add_nc_u32_e32  v13, v13, v15
  v_lshrrev_b32_e32 v13, 16, v13
  v_lshrrev_b32_e32 v15, 16, v14
  v_and_b32_e32     v15, 1,  v15
  v_add_nc_u32_e32  v15, 0x7fff, v15
  v_add_nc_u32_e32  v14, v14, v15
  v_lshrrev_b32_e32 v14, 16, v14
  global_store_b16  v9,  v13, s[14:15]
  global_store_b16  v10, v14, s[14:15]

.Lrope_pass:
  ; Invert exec within active lanes to copy pass-through dims (i0 >= n_dims)
  s_xor_b32 exec_lo, s34, exec_lo
  s_cbranch_execz .Lrope_done
  v_lshlrev_b32_e32 v9, 2, v2             ; i0 * 4
  v_add_nc_u32_e32  v10, 4, v9            ; (i0 + 1) * 4
  global_load_b32   v11, v9,  s[8:9]
  global_load_b32   v12, v10, s[8:9]
  s_waitcnt vmcnt(0)
  s_cmp_eq_u32 s55, 0
  s_cbranch_scc0 .Lrope_st16_p
  global_store_b32  v9,  v11, s[14:15]
  global_store_b32  v10, v12, s[14:15]
  s_branch .Lrope_done
.Lrope_st16_p:
  v_lshrrev_b32_e32 v9,  1, v9
  v_lshrrev_b32_e32 v10, 1, v10
  s_cmp_eq_u32 s55, 1
  s_cbranch_scc0 .Lrope_stbf_p
  v_cvt_f16_f32_e32 v11, v11
  v_cvt_f16_f32_e32 v12, v12
  global_store_b16  v9,  v11, s[14:15]
  global_store_b16  v10, v12, s[14:15]
  s_branch .Lrope_done
.Lrope_stbf_p:
  v_lshrrev_b32_e32 v15, 16, v11
  v_and_b32_e32     v15, 1,  v15
  v_add_nc_u32_e32  v15, 0x7fff, v15
  v_add_nc_u32_e32  v11, v11, v15
  v_lshrrev_b32_e32 v11, 16, v11
  v_lshrrev_b32_e32 v15, 16, v12
  v_and_b32_e32     v15, 1,  v15
  v_add_nc_u32_e32  v15, 0x7fff, v15
  v_add_nc_u32_e32  v12, v12, v15
  v_lshrrev_b32_e32 v12, 16, v12
  global_store_b16  v9,  v11, s[14:15]
  global_store_b16  v10, v12, s[14:15]

.Lrope_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; gdn_gate_f32: fused ADD(alpha, dt) -> SOFTPLUS -> MUL(a) [+ CLAMP] [+ PAD(rp1)]
    ;   grid = { ceil(ne0/64), ne1, ne2 }, wg = { 64, 1, 1 }
    ; =========================================================================
.kernel gdn_gate_f32
  .workgroup_id x y z
  .vgprs 10
  .sgprs 32
  .kernarg_size 72
  .max_workgroup_size 64
  .arg by_value 0 72

  s_mov_b32   s20, s4                     ; i2
  s_load_b128 s[4:7],   s[0:1], 0x0       ; alpha_va, dt_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; a_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; ne0, a_nb1, a_nb2, d_nb1
  s_load_b128 s[16:19], s[0:1], 0x30      ; d_nb2, flags, clamp_min, clamp_max
  s_load_b32  s24,      s[0:1], 0x40      ; dst_ne1
  v_lshl_add_u32 v1, s2, 6, v0            ; i0
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lgdng_done

  ; alpha_row = alpha + s3*a_nb1 + s20*a_nb2
  s_mul_i32    s22, s3, s13
  s_mul_hi_u32 s23, s3, s13
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23
  s_mul_i32    s22, s20, s14
  s_mul_hi_u32 s23, s20, s14
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23

  ; dst_row = dst + s3*d_nb1 + s20*d_nb2
  s_mul_i32    s22, s3, s15
  s_mul_hi_u32 s23, s3, s15
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23
  s_mul_i32    s22, s20, s16
  s_mul_hi_u32 s23, s20, s16
  s_add_u32    s10, s10, s22
  s_addc_u32   s11, s11, s23

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[4:5]          ; alpha
  global_load_b32 v4, v2, s[6:7]          ; dt
  global_load_b32 v5, v2, s[8:9]          ; a
  s_waitcnt vmcnt(0)

  v_add_f32_e32 v3, v3, v4                ; x = alpha + dt
  v_cmp_lt_f32_e32 vcc_lo, 0x41a00000, v3 ; 20.0f < x
  v_mul_f32_e32 v6, 0x3fb8aa3b, v3
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_log_f32_e32 v6, v6
  v_mul_f32_e32 v6, 0x3f317218, v6
  v_cndmask_b32_e32 v3, v6, v3, vcc_lo    ; softplus(x)
  v_mul_f32_e32 v3, v3, v5                ; * a

  ; Optional clamp (flags & 1)
  s_and_b32    s25, s17, 1
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Lgdng_st
  v_max_f32_e32 v3, s18, v3
  v_min_f32_e32 v3, s19, v3

.Lgdng_st:
  global_store_b32 v2, v3, s[10:11]

  ; Optional right zero-pad along dim 1 (flags & 2): write 0.0f to slices 1..dst_ne1-1
  s_and_b32    s25, s17, 2
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Lgdng_done
  v_mov_b32_e32 v7, 0
  s_mov_b32     s26, 1
.Lgdng_pad_lp:
  s_cmp_lt_u32 s26, s24
  s_cbranch_scc0 .Lgdng_done
  s_add_u32    s10, s10, s15
  s_addc_u32   s11, s11, 0
  global_store_b32 v2, v7, s[10:11]
  s_add_u32    s26, s26, 1
  s_branch .Lgdng_pad_lp
.Lgdng_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // diag_mask_inf_f32: grid = { ceil(ne0/64), ne1, ne2 }, wg = { 64, 1, 1 }
    //   if (i0 > n_past + i1) dst = -inf else dst = src
    // =========================================================================
    s += R"ASM(
.kernel diag_mask_inf_f32
  .workgroup_id x y z
  .vgprs 8
  .sgprs 28
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 4
  .arg by_value 20 4
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src, dst
  s_load_b128 s[12:15], s[0:1], 0x10      ; ne0, nb01, nb02, nb1
  s_load_b64  s[16:17], s[0:1], 0x20      ; nb2, n_past
  v_lshl_add_u32 v1, s2, 6, v0            ; i0
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Ldmi_done

  s_mul_i32    s20, s3, s13
  s_mul_hi_u32 s21, s3, s13
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
  s_mul_i32    s20, s4, s14
  s_mul_hi_u32 s21, s4, s14
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21

  s_mul_i32    s20, s3, s15
  s_mul_hi_u32 s21, s3, s15
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21
  s_mul_i32    s20, s4, s16
  s_mul_hi_u32 s21, s4, s16
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[8:9]
  s_add_i32         s19, s17, s3          ; limit = n_past + i1 (signed)
  s_waitcnt vmcnt(0)

  ; mask if (int32)i0 > limit  <=>  limit < (int32)i0
  v_cmp_lt_i32_e32  vcc_lo, s19, v1
  v_mov_b32_e32     v4, 0xff800000        ; -inf
  v_cndmask_b32_e32 v3, v3, v4, vcc_lo
  global_store_b32  v2, v3, s[10:11]
.Ldmi_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // l2_norm_f32: one 64-thread workgroup per row (wg_x = row)
    //   dst[r, c] = src[r, c] / max(sqrt(sum(src[r, :]^2)), eps)
    // =========================================================================
    s += R"ASM(
.kernel l2_norm_f32
  .workgroup_id x y
  .vgprs 14
  .sgprs 24
  .lds 256
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b128 s[8:11], s[0:1], 0x10       ; ne0, nb01, nb1, eps
  s_load_b64  s[16:17], s[0:1], 0x20      ; nb02, nb2
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s12, s3, s16
  s_mul_hi_u32 s13, s3, s16
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s2, s9
  s_mul_hi_u32 s13, s2, s9
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13

  s_mul_i32    s12, s3, s17
  s_mul_hi_u32 s13, s3, s17
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s2, s10
  s_mul_hi_u32 s13, s2, s10
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Ll2_p1:
  s_cmp_lt_u32  s14, s8
  s_cbranch_scc0 .Ll2_red
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_p1_next
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
.Ll2_p1_next:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Ll2_p1

.Ll2_red:
  v_lshlrev_b32_e32 v5, 2, v0
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_b32
  v_add_nc_u32_e32 v6, 128, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Ll2_b32:
  s_mov_b32 exec_lo, s15
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_b16
  v_add_nc_u32_e32 v6, 64, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Ll2_b16:
  s_mov_b32 exec_lo, s15

  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_b8
  v_add_nc_u32_e32 v6, 32, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Ll2_b8:
  s_mov_b32 exec_lo, s15

  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_b4
  v_add_nc_u32_e32 v6, 16, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Ll2_b4:
  s_mov_b32 exec_lo, s15

  v_cmp_gt_u32_e32 vcc_lo, 2, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_b2
  v_add_nc_u32_e32 v6, 8, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Ll2_b2:
  s_mov_b32 exec_lo, s15

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_b1
  v_mov_b32_e32 v6, 4
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7                ; sum_sq
  v_sqrt_f32_e32 v1, v1                   ; norm = sqrt(sum_sq)
  v_max_f32_e32  v1, s11, v1              ; max(norm, eps)
  v_rcp_f32_e32  v1, v1                   ; scale = 1 / max(norm, eps)
  v_mov_b32_e32 v6, 0
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
.Ll2_b1:
  s_mov_b32 exec_lo, s15
  s_barrier

  v_mov_b32_e32 v6, 0
  ds_load_b32 v9, v6
  s_waitcnt lgkmcnt(0)

  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Ll2_p2:
  s_cmp_lt_u32  s14, s8
  s_cbranch_scc0 .Ll2_done
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Ll2_p2_next
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v9
  global_store_b32 v3, v4, s[6:7]
.Ll2_p2_next:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Ll2_p2
.Ll2_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // sum_rows_f32: one 64-thread workgroup per row (wg_x = row)
    // =========================================================================
    s += R"ASM(
.kernel sum_rows_f32
  .workgroup_id x y
  .vgprs 12
  .sgprs 24
  .lds 256
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b128 s[8:11], s[0:1], 0x10       ; ne0, nb01, nb1, pad
  s_load_b64  s[16:17], s[0:1], 0x20      ; nb02, nb2
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s12, s3, s16
  s_mul_hi_u32 s13, s3, s16
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s2, s9
  s_mul_hi_u32 s13, s2, s9
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13

  s_mul_i32    s12, s3, s17
  s_mul_hi_u32 s13, s3, s17
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s2, s10
  s_mul_hi_u32 s13, s2, s10
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Lsr_p1:
  s_cmp_lt_u32  s14, s8
  s_cbranch_scc0 .Lsr_red
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_p1_next
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v4
.Lsr_p1_next:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Lsr_p1

.Lsr_red:
  v_lshlrev_b32_e32 v5, 2, v0
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 32, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_b32
  v_add_nc_u32_e32 v6, 128, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Lsr_b32:
  s_mov_b32 exec_lo, s15
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_b16
  v_add_nc_u32_e32 v6, 64, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Lsr_b16:
  s_mov_b32 exec_lo, s15

  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_b8
  v_add_nc_u32_e32 v6, 32, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Lsr_b8:
  s_mov_b32 exec_lo, s15

  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_b4
  v_add_nc_u32_e32 v6, 16, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Lsr_b4:
  s_mov_b32 exec_lo, s15

  v_cmp_gt_u32_e32 vcc_lo, 2, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_b2
  v_add_nc_u32_e32 v6, 8, v5
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  ds_store_b32 v5, v1
  s_waitcnt lgkmcnt(0)
.Lsr_b2:
  s_mov_b32 exec_lo, s15

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_exit
  v_mov_b32_e32 v6, 4
  ds_load_b32 v7, v6
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v7
  s_cmp_eq_u32  s11, 0                    ; is_mean?
  s_cbranch_scc1 .Lsr_store
  v_cvt_f32_u32_e32 v7, s8
  v_rcp_f32_e32     v7, v7
  v_mul_f32_e32     v1, v1, v7
.Lsr_store:
  v_mov_b32_e32 v8, 0
  global_store_b32 v8, v1, s[6:7]
.Lsr_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // clamp_f32: dst[i] = min(max(src[i], min_val), max_val)
    // =========================================================================
    s += R"ASM(
.kernel clamp_f32
  .workgroup_id x
  .vgprs 8
  .sgprs 16
  .kernarg_size 32
  .max_workgroup_size 64
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 4
  .arg by_value 20 4
  .arg by_value 24 4
  .arg by_value 28 4

  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b128 s[8:11], s[0:1], 0x10       ; n, min_val, max_val, pad
  v_lshl_add_u32 v1, s2, 6, v0
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s12, vcc_lo
  s_cbranch_execz .Lcl_done

  v_mov_b32_e32 v2, 0
  v_lshlrev_b64 v[1:2], 2, v[1:2]
  v_add_co_u32 v3, vcc_lo, s4, v1
  v_add_co_ci_u32_e32 v4, vcc_lo, s5, v2, vcc_lo
  global_load_b32 v5, v[3:4], off
  s_waitcnt vmcnt(0)
  v_max_f32_e32 v5, s9, v5
  v_min_f32_e32 v5, s10, v5
  v_add_co_u32 v3, vcc_lo, s6, v1
  v_add_co_ci_u32_e32 v4, vcc_lo, s7, v2, vcc_lo
  global_store_b32 v[3:4], v5, off
.Lcl_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // ssm_conv_f32: grid = { ceil(nr/64), n_t, n_s }, wg = { 64, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel ssm_conv_f32
  .workgroup_id x y z
  .vgprs 14
  .sgprs 28
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4
  .arg by_value 40 4
  .arg by_value 44 4
  .arg by_value 48 4
  .arg by_value 52 4

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b64  s[12:13], s[0:1], 0x10      ; dst
  s_load_b64  s[14:15], s[0:1], 0x18      ; nc, nr
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb02, nb11, dst_nb1
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_nb2, pad
  v_lshl_add_u32 v1, s2, 6, v0            ; i1 = channel (0..nr-1)
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lssmc_done

  ; src0_slice = src0 + i3*nb02 + i2*4
  s_mul_i32    s24, s4, s17
  s_mul_hi_u32 s25, s4, s17
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_lshl_b32   s24, s3, 2
  s_lshr_b32   s25, s3, 30
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  ; dst_slice = dst + i3*dst_nb2 + i2*dst_nb1
  s_mul_i32    s24, s4, s20
  s_mul_hi_u32 s25, s4, s20
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  v_mul_lo_u32 v2, v1, s16                ; i1 * nb01
  v_mul_lo_u32 v3, v1, s18                ; i1 * nb11
  v_mov_b32_e32 v4, 0                     ; sum = 0
  s_and_b32    s27, s21, 1                ; w_is_f16
  s_mov_b32    s26, 0                     ; i0 = 0
.Lssmc_loop:
  s_cmp_lt_u32 s26, s14
  s_cbranch_scc0 .Lssmc_store
  global_load_b32 v5, v2, s[8:9]
  s_cmp_eq_u32 s27, 0                     ; w_is_f16?
  s_cbranch_scc1 .Lssmc_wf32
  global_load_u16 v6, v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v6, v6
  v_add_nc_u32_e32 v3, 2, v3
  s_branch .Lssmc_mac
.Lssmc_wf32:
  global_load_b32 v6, v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_add_nc_u32_e32 v3, 4, v3
.Lssmc_mac:
  v_fmac_f32_e32 v4, v5, v6
  v_add_nc_u32_e32 v2, 4, v2
  s_add_u32 s26, s26, 1
  s_branch .Lssmc_loop

.Lssmc_store:
  s_and_b32    s27, s21, 2                ; fuse_silu?
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lssmc_nosilu
  v_mul_f32_e32 v6, 0xbfb8aa3b, v4        ; -x * log2(e)
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v4, v4, v6
.Lssmc_nosilu:
  v_lshlrev_b32_e32 v7, 2, v1
  global_store_b32 v7, v4, s[12:13]
.Lssmc_done:
  s_endpgm
.end_kernel

; =========================================================================
; ssm_conv_tile16_f32: 16x16 coalesced LDS-transposed SSM conv (for n_t >= 4)
;   Reads src0[s, ch, t+i0] coalesced along t (lx=tid&15), writes dst[s, t, ch]
;   coalesced along ch (lx=tid&15). pad field packs (n_t << 1) | w_is_f16.
;   grid = { ceil(nr/16), ceil(n_t/16), n_s }, wg = { 256, 1, 1 }, lds = 1088
; =========================================================================
.kernel ssm_conv_tile16_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 32
  .lds 1088
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b64  s[12:13], s[0:1], 0x10      ; dst
  s_load_b64  s[14:15], s[0:1], 0x18      ; nc, nr
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb02, nb11, dst_nb1
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_nb2, packed_nt_wf16
  s_waitcnt lgkmcnt(0)

  s_and_b32   s22, s21, 1                 ; w_is_f16
  s_lshr_b32  s23, s21, 1                 ; n_t

  ; Advance src0 & dst by seq s4
  s_mul_i32    s24, s4, s17
  s_mul_hi_u32 s25, s4, s17
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s4, s20
  s_mul_hi_u32 s25, s4, s20
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  v_and_b32_e32     v1, 15, v0            ; lx (0..15)
  v_lshrrev_b32_e32 v2, 4,  v0            ; ly (0..15)
  s_lshl_b32        s26, s2, 4            ; ch_base = wg_x * 16
  s_lshl_b32        s27, s3, 4            ; t_base  = wg_y * 16
  v_add_nc_u32_e32  v3, s26, v2           ; ch = ch_base + ly
  v_add_nc_u32_e32  v4, s27, v1           ; t  = t_base  + lx

  v_cmp_gt_u32_e32  vcc_lo, s15, v3       ; ch < nr
  v_cmp_gt_u32_e64  s28, s23, v4          ; t < n_t
  s_and_b32         s28, s28, vcc_lo
  s_and_saveexec_b32 s29, s28
  s_cbranch_execz .Lssmt_rd_done

  ; src0_ptr = src0 + ch*nb01 + t*4 -> v[6:7] (64-bit!)
  v_mul_lo_u32      v6, v3, s16
  v_mul_hi_u32      v7, v3, s16
  v_lshlrev_b32_e32 v5, 2,  v4
  v_add_co_u32      v6, vcc_lo, v6, v5
  v_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo
  v_add_co_u32      v6, vcc_lo, s8, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s9, v7, vcc_lo

  ; src1_off = ch * nb11 -> v8
  v_mul_lo_u32      v8, v3, s18
  v_mov_b32_e32     v9, 0                 ; sum = 0
  s_mov_b32         s30, 0                ; i0 = 0
.Lssmt_loop:
  s_cmp_lt_u32 s30, s14
  s_cbranch_scc0 .Lssmt_lds_wr
  global_load_b32 v10, v[6:7], off
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Lssmt_wf32
  global_load_u16 v11, v8, s[10:11]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v11, v11
  v_add_nc_u32_e32 v8, 2, v8
  s_branch .Lssmt_mac
.Lssmt_wf32:
  global_load_b32 v11, v8, s[10:11]
  s_waitcnt vmcnt(0)
  v_add_nc_u32_e32 v8, 4, v8
.Lssmt_mac:
  v_fmac_f32_e32 v9, v10, v11
  v_add_co_u32   v6, vcc_lo, 4, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo
  s_add_u32 s30, s30, 1
  s_branch .Lssmt_loop

.Lssmt_lds_wr:
  ; Store sum into LDS[(lx * 17 + ly) * 4]
  v_mul_lo_u32      v12, v1, 17
  v_add_nc_u32_e32  v12, v12, v2
  v_lshlrev_b32_e32 v12, 2, v12
  ds_store_b32      v12, v9
.Lssmt_rd_done:
  s_mov_b32 exec_lo, s29
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Coalesced write: ch_w = ch_base + lx, t_w = t_base + ly
  v_add_nc_u32_e32  v3, s26, v1           ; ch_w
  v_add_nc_u32_e32  v4, s27, v2           ; t_w
  v_cmp_gt_u32_e32  vcc_lo, s15, v3       ; ch_w < nr
  v_cmp_gt_u32_e64  s28, s23, v4          ; t_w < n_t
  s_and_b32         s28, s28, vcc_lo
  s_and_saveexec_b32 s29, s28
  s_cbranch_execz .Lssmt_done
  v_mul_lo_u32      v12, v2, 17
  v_add_nc_u32_e32  v12, v12, v1
  v_lshlrev_b32_e32 v12, 2, v12
  ds_load_b32       v9, v12
  v_mul_lo_u32      v6, v4, s19           ; t_w * dst_nb1
  v_mul_hi_u32      v7, v4, s19
  v_lshlrev_b32_e32 v5, 2,  v3            ; ch_w * 4
  v_add_co_u32      v6, vcc_lo, v6, v5
  v_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo
  v_add_co_u32      v6, vcc_lo, s12, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s13, v7, vcc_lo
  s_waitcnt lgkmcnt(0)
  global_store_b32  v[6:7], v9, off
.Lssmt_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // repeat_2d: grid = { ceil(dst_ne0/64), dst_ne1, 1 }, wg = { 64, 1, 1 }
    //   Computes src_c = col % src_ne0, src_r = wg_y % src_ne1 (via repeated sub)
    // =========================================================================
    s += R"ASM(
.kernel repeat_2d
  .workgroup_id x y z
  .vgprs 10
  .sgprs 36
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_mov_b32   s26, s4                     ; save wg_z (i2 or i3*dst_ne2+i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_ne0, src_ne0, src_ne1, nb00
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb01, nb0, nb1, elem_sz
  s_load_b128 s[20:23], s[0:1], 0x30      ; src_ne2(20), nb02(21), nb2(22), dst_ne2(23)
  s_load_b128 s[28:31], s[0:1], 0x40      ; src_ne3(28), nb03(29), nb3(30), pad1(31)
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s32, 0                     ; i3 = 0
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lrep_z4d_done
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lrep_z4d_done
  v_cvt_f32_u32_e32 v1, s26
  v_cvt_f32_u32_e32 v2, s23
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32         s24, s32, s23
  s_cmp_gt_u32      s24, s26
  s_cbranch_scc0    .Lrep_z4d_lo
  s_sub_u32         s32, s32, 1
  s_sub_u32         s24, s24, s23
.Lrep_z4d_lo:
  s_sub_u32         s26, s26, s24         ; i2 = wg_z - i3*dst_ne2
  s_cmp_ge_u32      s26, s23
  s_cbranch_scc0    .Lrep_z4d_done
  s_add_u32         s32, s32, 1
  s_sub_u32         s26, s26, s23
.Lrep_z4d_done:

  v_lshl_add_u32 v1, s2, 6, v0            ; dst_c
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lrep_done

  ; Advance src & dst by i2 (s26) and i3 (s32)
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lrep_i2_done
  s_mul_i32    s24, s26, s22
  s_mul_hi_u32 s25, s26, s22
  s_add_u32    s6,  s6,  s24
  s_addc_u32   s7,  s7,  s25
  s_cmp_le_u32 s20, 1
  s_cbranch_scc1 .Lrep_i2_done
  s_mov_b32    s27, s26
.Lrep_zmod:
  s_cmp_ge_u32 s27, s20
  s_cbranch_scc0 .Lrep_zmod_done
  s_sub_u32    s27, s27, s20
  s_branch .Lrep_zmod
.Lrep_zmod_done:
  s_mul_i32    s24, s27, s21
  s_mul_hi_u32 s25, s27, s21
  s_add_u32    s4,  s4,  s24
  s_addc_u32   s5,  s5,  s25
.Lrep_i2_done:
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Lrep_z_done
  s_mul_i32    s24, s32, s30
  s_mul_hi_u32 s25, s32, s30
  s_add_u32    s6,  s6,  s24
  s_addc_u32   s7,  s7,  s25
  s_cmp_le_u32 s28, 1
  s_cbranch_scc1 .Lrep_z_done
  s_mov_b32    s27, s32
.Lrep_z3mod:
  s_cmp_ge_u32 s27, s28
  s_cbranch_scc0 .Lrep_z3mod_done
  s_sub_u32    s27, s27, s28
  s_branch .Lrep_z3mod
.Lrep_z3mod_done:
  s_mul_i32    s24, s27, s29
  s_mul_hi_u32 s25, s27, s29
  s_add_u32    s4,  s4,  s24
  s_addc_u32   s5,  s5,  s25
.Lrep_z_done:

  ; scalar src_r = wg_y % src_ne1
  s_mov_b32 s18, s3
.Lrep_rmod:
  s_cmp_ge_u32 s18, s10
  s_cbranch_scc0 .Lrep_rmod_done
  s_sub_u32 s18, s18, s10
  s_branch .Lrep_rmod
.Lrep_rmod_done:

  ; vector src_c = dst_c % src_ne0 (using float rcp approx + exact correction)
  v_cvt_f32_u32_e32 v2, v1
  v_cvt_f32_u32_e32 v3, s9
  v_rcp_f32_e32     v3, v3
  v_mul_f32_e32     v2, v2, v3
  v_cvt_u32_f32_e32 v2, v2                ; q approx
  v_mul_lo_u32      v3, v2, s9
  v_sub_nc_u32_e32  v4, v1, v3            ; rem (may underflow if q too big, or >= src_ne0 if q too small)
  v_cmp_lt_u32_e32  vcc_lo, v1, v3        ; if v3 > v1 -> rem += src_ne0
  v_add_nc_u32_e32  v5, s9, v4
  v_cndmask_b32_e32 v4, v4, v5, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, s9, v4        ; if rem >= src_ne0 -> rem -= src_ne0
  v_subrev_nc_u32_e32 v5, s9, v4
  v_cndmask_b32_e32 v4, v4, v5, vcc_lo    ; v4 = exact dst_c % src_ne0!

  ; src_row = src + src_r * nb01
  s_mul_i32    s20, s18, s12
  s_mul_hi_u32 s21, s18, s12
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21

  ; dst_row = dst + wg_y * nb1
  s_mul_i32    s20, s3, s14
  s_mul_hi_u32 s21, s3, s14
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21

  v_mul_lo_u32 v6, v4, s11                ; src_c * nb00
  v_mul_lo_u32 v7, v1, s13                ; dst_c * nb0

  s_cmp_eq_u32 s15, 2
  s_cbranch_scc1 .Lrep_b16
  global_load_b32  v8, v6, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v7, v8, s[6:7]
  s_branch .Lrep_done
.Lrep_b16:
  global_load_u16  v8, v6, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b16 v7, v8, s[6:7]
.Lrep_done:
  s_endpgm
.end_kernel

; =========================================================================
; repeat_dim1_bcast_f32: Fast 256-thread dim-1 broadcast for F32
;   src = [ne0, 1, ne2, 1] -> dst = [ne0, dne1, ne2, 1] (16B aligned, ne0%4==0)
;   grid = { ne2, ceil((ne0/4)/512), 1 }, wg = { 256, 1, 1 }
;   Uses ka_repeat_2d_t: dst_ne0 = ne0/4, src_ne1 = dne1, nb02 = src.nb[2],
;                        nb1 = dst.nb[1], nb2 = dst.nb[2]
; =========================================================================
.kernel repeat_dim1_bcast_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 32
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va[4:5], dst_va[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_ne0(8=ne0/4), src_ne0(9), dne1(10), nb00(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb01(12), nb0(13), nb1(14), elem_sz(15)
  s_load_b128 s[20:23], s[0:1], 0x30      ; src_ne2(20), nb02(21), nb2(22), dst_ne2(23)
  s_waitcnt lgkmcnt(0)

  ; Advance src & dst by wg_x (i2) — grid = { ne2, ceil((ne0/4)/512), 1 }
  s_mul_i32    s24, s2, s21
  s_mul_hi_u32 s25, s2, s21
  s_add_u32    s4,  s4, s24
  s_addc_u32   s5,  s5, s25
  s_mul_i32    s24, s2, s22
  s_mul_hi_u32 s25, s2, s22
  s_add_u32    s6,  s6, s24
  s_addc_u32   s7,  s7, s25

  v_lshl_add_u32 v1, s3, 9, v0            ; c0 = wg_y*512 + tid
  v_add_nc_u32_e32 v2, 256, v1            ; c1 = c0 + 256
  v_lshlrev_b32_e32 v3, 4, v1             ; off0 = c0 * 16
  v_lshlrev_b32_e32 v4, 4, v2             ; off1 = c1 * 16
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_mov_b32 s16, vcc_lo                   ; m0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_mov_b32 s17, vcc_lo                   ; m1

  s_and_saveexec_b32 s18, s16             ; s18 = initial_exec, exec = initial_exec & m0
  s_cbranch_execz .Lrd1_done
  global_load_b128 v[8:11], v3, s[4:5]    ; under exec = m0
  s_and_saveexec_b32 s19, s17             ; s19 = m0, exec = m0 & m1
  s_cbranch_execz .Lrd1_ld1sk
  global_load_b128 v[12:15], v4, s[4:5]   ; under exec = m0 & m1
.Lrd1_ld1sk:
  s_mov_b32 exec_lo, s19                  ; restore exec = m0 (NOT initial_exec)
  s_waitcnt vmcnt(0)

  s_mov_b32 s26, 0
.Lrd1_lp:
  global_store_b128 v3, v[8:11], s[6:7]   ; under exec = m0
  s_and_saveexec_b32 s19, s17             ; s19 = m0, exec = m0 & m1
  s_cbranch_execz .Lrd1_st1sk
  global_store_b128 v4, v[12:15], s[6:7]  ; under exec = m0 & m1
.Lrd1_st1sk:
  s_mov_b32 exec_lo, s19                  ; restore exec = m0
  s_add_u32 s6, s6, s14
  s_addc_u32 s7, s7, 0
  s_add_u32 s26, s26, 1
  s_cmp_lt_u32 s26, s10
  s_cbranch_scc1 .Lrd1_lp
.Lrd1_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // pad_2d_f32: grid = { ceil(dst_ne0/64), dst_ne1, ne2 ? ne2*ne3 : 1 }, wg = { 64, 1, 1 }
    //   Zero-pad F32 tensor with left padding (lp0, lp1, lp2, lp3); out-of-range
    //   src rows/planes store 0.0f.
    // =========================================================================
    s += R"ASM(
.kernel pad_2d_f32
  .workgroup_id x y z
  .vgprs 8
  .sgprs 36
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_mov_b32   s22, s4                     ; save wg_z (i2 or i3*ne2+i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_ne0, src_ne0, src_ne1, lp0
  s_load_b128 s[12:15], s[0:1], 0x20      ; lp1, nb01, nb1, ne2
  s_load_b128 s[24:27], s[0:1], 0x30      ; nb02, nb03, nb2, nb3
  s_load_b128 s[28:31], s[0:1], 0x40      ; src_ne2, lp2, src_ne3, lp3
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s23, 0                     ; i3 = 0
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .Lpad_z4d_done
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Lpad_z4d_done
  v_cvt_f32_u32_e32 v1, s22
  v_cvt_f32_u32_e32 v2, s15
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s23, v1
  s_mul_i32         s18, s23, s15
  s_cmp_gt_u32      s18, s22
  s_cbranch_scc0    .Lpad_z4d_lo
  s_sub_u32         s23, s23, 1
  s_sub_u32         s18, s18, s15
.Lpad_z4d_lo:
  s_sub_u32         s22, s22, s18
  s_cmp_ge_u32      s22, s15
  s_cbranch_scc0    .Lpad_z4d_done
  s_add_u32         s23, s23, 1
  s_sub_u32         s22, s22, s15
.Lpad_z4d_done:

  v_lshl_add_u32 v1, s2, 6, v0            ; dc
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lpad_done

  ; Advance dst by i2 (s22), i3 (s23), and wg_y (s3)
  s_mul_i32    s18, s22, s26
  s_mul_hi_u32 s19, s22, s26
  s_add_u32    s6,  s6,  s18
  s_addc_u32   s7,  s7,  s19
  s_mul_i32    s18, s23, s27
  s_mul_hi_u32 s19, s23, s27
  s_add_u32    s6,  s6,  s18
  s_addc_u32   s7,  s7,  s19
  s_mul_i32    s18, s3, s14
  s_mul_hi_u32 s19, s3, s14
  s_add_u32    s6,  s6, s18
  s_addc_u32   s7,  s7, s19

  v_lshlrev_b32_e32 v2, 2, v1             ; dst byte off
  v_mov_b32_e32     v3, 0                 ; default = 0.0f

  ; Check dim2 & dim3 bounds: si2 = i2 - lp2 < src_ne2, si3 = i3 - lp3 < src_ne3
  s_sub_u32    s22, s22, s29
  s_cmp_lt_u32 s22, s28
  s_cbranch_scc0 .Lpad_store
  s_sub_u32    s23, s23, s31
  s_cmp_lt_u32 s23, s30
  s_cbranch_scc0 .Lpad_store

  ; Check row in bounds: sr = wg_y - lp1, 0 <= sr < src_ne1 (unsigned sr < src_ne1!)
  s_sub_u32    s20, s3, s12               ; sr = wg_y - lp1
  s_cmp_lt_u32 s20, s10                   ; sr < src_ne1
  s_cbranch_scc0 .Lpad_store

  ; Advance src by si2 (s22), si3 (s23), and sr (s20)
  s_mul_i32    s18, s22, s24
  s_mul_hi_u32 s19, s22, s24
  s_add_u32    s4,  s4,  s18
  s_addc_u32   s5,  s5,  s19
  s_mul_i32    s18, s23, s25
  s_mul_hi_u32 s19, s23, s25
  s_add_u32    s4,  s4,  s18
  s_addc_u32   s5,  s5,  s19
  s_mul_i32    s18, s20, s13
  s_mul_hi_u32 s19, s20, s13
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19

  ; sc = dc - lp0; valid if (unsigned)sc < src_ne0
  v_subrev_nc_u32_e32 v4, s11, v1
  v_cmp_gt_u32_e32 vcc_lo, s9, v4
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lpad_restore
  v_lshlrev_b32_e32 v5, 2, v4
  global_load_b32   v3, v5, s[4:5]
  s_waitcnt vmcnt(0)
.Lpad_restore:
  s_mov_b32 exec_lo, s21

.Lpad_store:
  global_store_b32 v2, v3, s[6:7]
.Lpad_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // add_id_f32: grid = { ceil(ne0/256), ne1, ne2 }, wg = { 64, 1, 1 }
    //   Vectorized b128 (4 floats/thread, 256 floats/WG) + scalar tail.
    //   dst[i2, i1, i0] = src0[i2, i1, i0] + (id >= 0 ? src1[id, i0] : 0)
    // =========================================================================
    s += R"ASM(
.kernel add_id_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; ne0, nb01, nb02, nb11
  s_load_b128 s[20:23], s[0:1], 0x30      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  v_lshl_add_u32 v1, s2, 6, v0
  v_lshlrev_b32_e32 v1, 2, v1             ; col = (wg_x*64 + tid) * 4
  s_waitcnt lgkmcnt(0)

  ; Load expert id = *(int32*)(ids + i1*ids_nb0 + i2*ids_nb1) -> s25
  s_mul_i32    s26, s3, s20
  s_mul_i32    s27, s4, s21
  s_add_u32    s26, s26, s27
  s_load_b32   s25, s[12:13], s26
  s_waitcnt lgkmcnt(0)

  ; src0_row = src0 + i1*nb01 + i2*nb02
  s_mul_i32    s26, s3, s17
  s_mul_hi_u32 s27, s3, s17
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27
  s_mul_i32    s26, s4, s18
  s_mul_hi_u32 s27, s4, s18
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27

  ; dst_row = dst + i1*dst_nb1 + i2*dst_nb2
  s_mul_i32    s26, s3, s22
  s_mul_hi_u32 s27, s3, s22
  s_add_u32    s14, s14, s26
  s_addc_u32   s15, s15, s27
  s_mul_i32    s26, s4, s23
  s_mul_hi_u32 s27, s4, s23
  s_add_u32    s14, s14, s26
  s_addc_u32   s15, s15, s27

  ; src1_row = src1 + id*nb11 (when id >= 0)
  s_cmp_lt_i32 s25, 0
  s_cbranch_scc1 .Laid_no_bptr
  s_mul_i32    s26, s25, s19
  s_mul_hi_u32 s27, s25, s19
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
.Laid_no_bptr:

  ; Fast b128 path: col + 4 <= ne0
  v_add_nc_u32_e32 v12, 4, v1
  v_cmp_ge_u32_e32 vcc_lo, s16, v12
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Laid_tail_chk

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b128  v[4:7], v2, s[8:9]
  s_cmp_lt_i32      s25, 0
  s_cbranch_scc1    .Laid_store4_only
  global_load_b128  v[8:11], v2, s[10:11]
  s_waitcnt vmcnt(0)
  v_add_f32_e32     v4, v4, v8
  v_add_f32_e32     v5, v5, v9
  v_add_f32_e32     v6, v6, v10
  v_add_f32_e32     v7, v7, v11
  s_branch          .Laid_store4
.Laid_store4_only:
  s_waitcnt vmcnt(0)
.Laid_store4:
  global_store_b128 v2, v[4:7], s[14:15]
.Laid_tail_chk:
  s_mov_b32 exec_lo, s24
  v_cmp_gt_u32_e32 vcc_lo, s16, v1        ; col < ne0
  v_cmp_lt_u32_e64 s28, s16, v12          ; ne0 < col + 4
  s_and_b32        s28, s28, vcc_lo
  s_and_saveexec_b32 s24, s28
  s_cbranch_execz  .Laid_done
.Laid_tail_lp:
  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz  .Laid_done
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[8:9]
  s_cmp_lt_i32      s25, 0
  s_cbranch_scc1    .Laid_tstore_only
  global_load_b32   v4, v2, s[10:11]
  s_waitcnt vmcnt(0)
  v_add_f32_e32     v3, v3, v4
  s_branch          .Laid_tstore
.Laid_tstore_only:
  s_waitcnt vmcnt(0)
.Laid_tstore:
  global_store_b32  v2, v3, s[14:15]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32_e32  v1, 1, v1
  s_branch          .Laid_tail_lp
.Laid_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // dsv4_moe_wsum_f32: grid = { ceil(ne/256), T, 1 }, wg = { 64, 1, 1 }
    //   Vectorized b128 (4 floats/thread, 256 floats/WG) + scalar tail.
    //   dst[t, e] = sum_{i=0..n_used-1} x[t, i, e] * w[t, i]
    // =========================================================================
    s += R"ASM(
.kernel dsv4_moe_wsum_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 28
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; x, w
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; ne, n_used
  s_load_b128 s[12:15], s[0:1], 0x20      ; x_nb1, x_nb2, w_nb1, dst_nb1
  v_lshl_add_u32 v1, s2, 6, v0            ; e4_idx = wg_x*64 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; e = e4_idx * 4
  s_waitcnt lgkmcnt(0)

  ; x_t = x + t * x_nb2
  s_mul_i32    s18, s3, s13
  s_mul_hi_u32 s19, s3, s13
  s_add_u32    s4,  s4, s18
  s_addc_u32   s5,  s5, s19

  ; w_t = w + t * w_nb1
  s_mul_i32    s18, s3, s14
  s_mul_hi_u32 s19, s3, s14
  s_add_u32    s6,  s6, s18
  s_addc_u32   s7,  s7, s19

  ; dst_t = dst + t * dst_nb1
  s_mul_i32    s18, s3, s15
  s_mul_hi_u32 s19, s3, s15
  s_add_u32    s8,  s8, s18
  s_addc_u32   s9,  s9, s19

  ; Fast b128 path: e + 4 <= ne
  v_add_nc_u32_e32 v12, 4, v1
  v_cmp_ge_u32_e32 vcc_lo, s10, v12
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lwsum_tail_chk

  v_lshlrev_b32_e32 v2, 2, v1             ; e * 4
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  s_mov_b32 s24, s4
  s_mov_b32 s25, s5
  s_mov_b32 s20, 0
.Lwsum_loop4:
  s_cmp_lt_u32 s20, s11
  s_cbranch_scc0 .Lwsum_store4
  s_lshl_b32 s21, s20, 2
  s_load_b32 s22, s[6:7], s21
  global_load_b128 v[4:7], v2, s[24:25]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v8,  s22, v4
  v_fmac_f32_e32 v9,  s22, v5
  v_fmac_f32_e32 v10, s22, v6
  v_fmac_f32_e32 v11, s22, v7
  s_add_u32  s24, s24, s12
  s_addc_u32 s25, s25, 0
  s_add_u32  s20, s20, 1
  s_branch .Lwsum_loop4
.Lwsum_store4:
  global_store_b128 v2, v[8:11], s[8:9]
.Lwsum_tail_chk:
  s_mov_b32 exec_lo, s16
  ; Tail path: e < ne && e + 4 > ne (at most 1 lane in the last WG)
  v_cmp_gt_u32_e32 vcc_lo, s10, v1        ; e < ne
  v_cmp_lt_u32_e64 s17, s10, v12          ; ne < e + 4
  s_and_b32 s17, s17, vcc_lo
  s_and_saveexec_b32 s16, s17
  s_cbranch_execz .Lwsum_done
.Lwsum_tail_el:
  v_cmp_gt_u32_e32 vcc_lo, s10, v1
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lwsum_done
  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32 v3, 0
  s_mov_b32 s24, s4
  s_mov_b32 s25, s5
  s_mov_b32 s20, 0
.Lwsum_loop1:
  s_cmp_lt_u32 s20, s11
  s_cbranch_scc0 .Lwsum_store1
  s_lshl_b32 s21, s20, 2
  s_load_b32 s22, s[6:7], s21
  global_load_b32 v4, v2, s[24:25]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v3, s22, v4
  s_add_u32  s24, s24, s12
  s_addc_u32 s25, s25, 0
  s_add_u32  s20, s20, 1
  s_branch .Lwsum_loop1
.Lwsum_store1:
  global_store_b32 v2, v3, s[8:9]
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32 v1, 1, v1
  s_branch .Lwsum_tail_el
.Lwsum_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // arange_f32: grid = { ceil(n/64), 1, 1 }, wg = { 64, 1, 1 }
    //   dst[i] = start + step * (float)i
    // =========================================================================
    s += R"ASM(
.kernel arange_f32
  .workgroup_id x
  .vgprs 8
  .sgprs 16
  .kernarg_size 24
  .max_workgroup_size 64
  .arg by_value 0 24

  s_load_b128 s[4:7], s[0:1], 0x0         ; dst[4:5], n(6), start(7)
  s_load_b64  s[8:9], s[0:1], 0x10        ; step(8), pad0(9)
  v_lshl_add_u32 v1, s2, 6, v0            ; idx = wg_x*64 + v0
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s6, v1         ; idx < n
  s_and_saveexec_b32 s10, vcc_lo
  s_cbranch_execz .Lar_done

  v_cvt_f32_u32_e32 v4, v1                ; (float)idx
  v_mov_b32_e32 v5, s7                    ; start
  v_fma_f32 v4, v4, s8, v5                ; start + step * (float)idx
  v_mov_b32_e32 v2, v1
  v_mov_b32_e32 v3, 0
  v_lshlrev_b64 v[2:3], 2, v[2:3]         ; byte offset = idx * 4
  v_add_co_u32 v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo
  global_store_b32 v[2:3], v4, off
.Lar_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // fill_f32: grid = { ceil(n/1024), 1, 1 }, wg = { 256, 1, 1 }
    //   Vectorized b128 (4 floats/thread = 1024 floats/WG) + scalar tail.
    // =========================================================================
    s += R"ASM(
.kernel fill_f32
  .workgroup_id x
  .vgprs 12
  .sgprs 16
  .kernarg_size 16
  .max_workgroup_size 256
  .arg by_value 0 16

  s_load_b128 s[4:7], s[0:1], 0x0         ; dst, n, val
  v_lshl_add_u32 v1, s2, 8, v0            ; tid = wg_x*256 + v0
  v_lshlrev_b32_e32 v1, 2, v1             ; idx = tid * 4
  s_waitcnt lgkmcnt(0)

  v_mov_b32_e32 v4, s7
  v_mov_b32_e32 v5, s7
  v_mov_b32_e32 v6, s7
  v_mov_b32_e32 v7, s7

  v_add_nc_u32_e32 v8, 4, v1              ; idx + 4
  v_cmp_ge_u32_e32 vcc_lo, s6, v8         ; idx + 4 <= n
  s_and_saveexec_b32 s8, vcc_lo
  s_cbranch_execz .Lfill_tail_chk

  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v2, v1
  v_lshlrev_b64 v[2:3], 2, v[2:3]
  v_add_co_u32 v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo
  global_store_b128 v[2:3], v[4:7], off
.Lfill_tail_chk:
  s_mov_b32 exec_lo, s8
  v_cmp_gt_u32_e32 vcc_lo, s6, v1         ; idx < n
  v_cmp_lt_u32_e64 s9, s6, v8             ; n < idx + 4
  s_and_b32 s9, s9, vcc_lo
  s_and_saveexec_b32 s8, s9
  s_cbranch_execz .Lfill_done
.Lfill_tail_loop:
  v_cmp_gt_u32_e32 vcc_lo, s6, v1
  s_and_saveexec_b32 s9, vcc_lo
  s_cbranch_execz .Lfill_done
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v2, v1
  v_lshlrev_b64 v[2:3], 2, v[2:3]
  v_add_co_u32 v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo
  global_store_b32 v[2:3], v4, off
  s_mov_b32 exec_lo, s9
  v_add_nc_u32_e32 v1, 1, v1
  s_branch .Lfill_tail_loop
.Lfill_done:
  s_endpgm
.end_kernel

.kernel fill_b16
  .workgroup_id x
  .vgprs 8
  .sgprs 16
  .kernarg_size 16
  .max_workgroup_size 256
  .arg by_value 0 16

  s_load_b128 s[4:7], s[0:1], 0x0         ; dst, n, val_u16 (in low 16 bits of s7)
  v_lshl_add_u32 v1, s2, 8, v0            ; idx = wg_x*256 + v0
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s6, v1         ; idx < n
  s_and_saveexec_b32 s8, vcc_lo
  s_cbranch_execz .Lfill16_done

  v_mov_b32_e32 v4, s7
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v2, v1
  v_lshlrev_b64 v[2:3], 1, v[2:3]
  v_add_co_u32 v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo
  global_store_b16 v[2:3], v4, off
.Lfill16_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // cumsum_f32: grid = { ne1, ne2, ne3 }, wg = { 64, 1, 1 }
    //   Inclusive prefix sum along ne0 using 64-wide Hillis-Steele LDS scan.
    // =========================================================================
    s += R"ASM(
.kernel cumsum_f32
  .workgroup_id x y z
  .vgprs 10
  .sgprs 28
  .lds 256
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_mov_b32   s20, s3                     ; i2 = wg_y
  s_mov_b32   s21, s4                     ; i3 = wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0, nb01, nb1, pad
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb02, nb03, nb2, nb3
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s12, s2,  s9
  s_mul_hi_u32 s13, s2,  s9
  s_add_u32    s4,  s4,  s12
  s_addc_u32   s5,  s5,  s13
  s_mul_i32    s12, s20, s16
  s_mul_hi_u32 s13, s20, s16
  s_add_u32    s4,  s4,  s12
  s_addc_u32   s5,  s5,  s13
  s_mul_i32    s12, s21, s17
  s_mul_hi_u32 s13, s21, s17
  s_add_u32    s4,  s4,  s12
  s_addc_u32   s5,  s5,  s13

  s_mul_i32    s12, s2,  s10
  s_mul_hi_u32 s13, s2,  s10
  s_add_u32    s6,  s6,  s12
  s_addc_u32   s7,  s7,  s13
  s_mul_i32    s12, s20, s18
  s_mul_hi_u32 s13, s20, s18
  s_add_u32    s6,  s6,  s12
  s_addc_u32   s7,  s7,  s13
  s_mul_i32    s12, s21, s19
  s_mul_hi_u32 s13, s21, s19
  s_add_u32    s6,  s6,  s12
  s_addc_u32   s7,  s7,  s13

  v_lshlrev_b32_e32 v8, 2, v0             ; lds_off = tid * 4
  v_mov_b32_e32     v9, 0                 ; carry = 0.0f
  s_mov_b32         s14, 0                ; base = 0
.Lcs_loop:
  s_cmp_lt_u32 s14, s8
  s_cbranch_scc0 .Lcs_done

  v_add_nc_u32_e32 v1, s14, v0            ; idx = base + tid
  v_mov_b32_e32    v2, 0                  ; val = 0.0f
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s15, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  global_load_b32  v2, v3, s[4:5]
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s15

  ds_store_b32 v8, v2
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int step = 1; step < 64; step <<= 1) {
        char sbuf[384];
        std::snprintf(sbuf, sizeof(sbuf),
            "  v_cmp_le_u32_e32 vcc_lo, %d, v0\n"
            "  s_and_saveexec_b32 s15, vcc_lo\n"
            "  v_subrev_nc_u32_e32 v4, %d, v8\n"
            "  ds_load_b32 v5, v4\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v2, v2, v5\n"
            "  s_mov_b32 exec_lo, s15\n"
            "  s_barrier\n"
            "  ds_store_b32 v8, v2\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n",
            step, step * 4);
        s += sbuf;
    }
    s += R"ASM(
  v_add_f32_e32 v2, v2, v9                ; add carry from previous chunks
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s15, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v1
  global_store_b32 v3, v2, s[6:7]
  s_mov_b32 exec_lo, s15

  v_mov_b32_e32 v4, 252
  ds_load_b32   v5, v4                    ; lds[63] = chunk sum
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v9, v9, v5
  s_barrier
  s_add_u32 s14, s14, 64
  s_branch .Lcs_loop
.Lcs_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // tri_f32: grid = { ceil(ne0/64), ne1, ne2*ne3 }, wg = { 64, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel tri_f32
  .workgroup_id x y z
  .vgprs 6
  .sgprs 28
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 56

  s_mov_b32   s22, s4                     ; wg_z (i2 or i3*ne2+i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0, nb01, nb1, ttype
  s_load_b128 s[16:19], s[0:1], 0x20      ; ne2, nb02, nb03, nb2
  s_load_b64  s[20:21], s[0:1], 0x30      ; nb3, pad
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s23, 0                     ; i3 = 0
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc1 .Ltri_z4d_done
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Ltri_z4d_done
  v_cvt_f32_u32_e32 v1, s22
  v_cvt_f32_u32_e32 v2, s16
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s23, v1
  s_mul_i32         s14, s23, s16
  s_cmp_gt_u32      s14, s22
  s_cbranch_scc0    .Ltri_z4d_lo
  s_sub_u32         s23, s23, 1
  s_sub_u32         s14, s14, s16
.Ltri_z4d_lo:
  s_sub_u32         s22, s22, s14
  s_cmp_ge_u32      s22, s16
  s_cbranch_scc0    .Ltri_z4d_done
  s_add_u32         s23, s23, 1
  s_sub_u32         s22, s22, s16
.Ltri_z4d_done:

  v_lshl_add_u32 v1, s2, 6, v0            ; c
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s12, vcc_lo
  s_cbranch_execz .Ltri_done

  s_mul_i32    s14, s22, s17
  s_mul_hi_u32 s15, s22, s17
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15
  s_mul_i32    s14, s23, s18
  s_mul_hi_u32 s15, s23, s18
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15
  s_mul_i32    s14, s3, s9
  s_mul_hi_u32 s15, s3, s9
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  s_mul_i32    s14, s22, s19
  s_mul_hi_u32 s15, s22, s19
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15
  s_mul_i32    s14, s23, s20
  s_mul_hi_u32 s15, s23, s20
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15
  s_mul_i32    s14, s3, s10
  s_mul_hi_u32 s15, s3, s10
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[4:5]
  s_waitcnt vmcnt(0)

  ; GGML_TRI_TYPE: 0=UPPER_DIAG(c>=r), 1=UPPER(c>r), 2=LOWER_DIAG(c<=r), 3=LOWER(c<r)
  s_cmp_eq_u32 s11, 0
  s_cbranch_scc1 .Ltri_upd
  s_cmp_eq_u32 s11, 1
  s_cbranch_scc1 .Ltri_up
  s_cmp_eq_u32 s11, 2
  s_cbranch_scc1 .Ltri_lod
  ; 3 = LOWER: c < r  <=>  r > c
  v_cmp_gt_u32_e32 vcc_lo, s3, v1
  s_branch .Ltri_sel
.Ltri_upd:
  ; 0 = UPPER_DIAG: c >= r  <=>  r <= c
  v_cmp_le_u32_e32 vcc_lo, s3, v1
  s_branch .Ltri_sel
.Ltri_up:
  ; 1 = UPPER: c > r  <=>  r < c
  v_cmp_lt_u32_e32 vcc_lo, s3, v1
  s_branch .Ltri_sel
.Ltri_lod:
  ; 2 = LOWER_DIAG: c <= r  <=>  r >= c
  v_cmp_ge_u32_e32 vcc_lo, s3, v1
.Ltri_sel:
  v_mov_b32_e32 v4, 0
  v_cndmask_b32_e32 v3, v4, v3, vcc_lo
  global_store_b32 v2, v3, s[6:7]
.Ltri_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // diag_f32: grid = { ceil(ne0/64), ne0, ne2*ne3 }, wg = { 64, 1, 1 }
    //   dst[r, c] = (c == r) ? src[r] : 0.0f
    // =========================================================================
    s += R"ASM(
.kernel diag_f32
  .workgroup_id x y z
  .vgprs 6
  .sgprs 28
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_mov_b32   s18, s4                     ; wg_z (i2 or i3*ne2+i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b64  s[8:9],   s[0:1], 0x10      ; ne0, nb1
  s_load_b64  s[16:17], s[0:1], 0x18      ; ne2, nb02
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb03, nb2, nb3, pad
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s19, 0                     ; i3 = 0
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc1 .Ldiag_z4d_done
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Ldiag_z4d_done
  v_cvt_f32_u32_e32 v1, s18
  v_cvt_f32_u32_e32 v2, s16
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s19, v1
  s_mul_i32         s12, s19, s16
  s_cmp_gt_u32      s12, s18
  s_cbranch_scc0    .Ldiag_z4d_lo
  s_sub_u32         s19, s19, 1
  s_sub_u32         s12, s12, s16
.Ldiag_z4d_lo:
  s_sub_u32         s18, s18, s12
  s_cmp_ge_u32      s18, s16
  s_cbranch_scc0    .Ldiag_z4d_done
  s_add_u32         s19, s19, 1
  s_sub_u32         s18, s18, s16
.Ldiag_z4d_done:

  v_lshl_add_u32 v1, s2, 6, v0            ; c
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s10, vcc_lo
  s_cbranch_execz .Ldiag_done

  s_mul_i32    s12, s18, s17
  s_mul_hi_u32 s13, s18, s17
  s_add_u32    s4,  s4, s12
  s_addc_u32   s5,  s5, s13
  s_mul_i32    s12, s19, s20
  s_mul_hi_u32 s13, s19, s20
  s_add_u32    s4,  s4, s12
  s_addc_u32   s5,  s5, s13

  s_mul_i32    s12, s18, s21
  s_mul_hi_u32 s13, s18, s21
  s_add_u32    s6,  s6, s12
  s_addc_u32   s7,  s7, s13
  s_mul_i32    s12, s19, s22
  s_mul_hi_u32 s13, s19, s22
  s_add_u32    s6,  s6, s12
  s_addc_u32   s7,  s7, s13
  s_mul_i32    s12, s3, s9
  s_mul_hi_u32 s13, s3, s9
  s_add_u32    s6,  s6, s12
  s_addc_u32   s7,  s7, s13

  s_lshl_b32   s14, s3, 2
  s_load_b32   s15, s[4:5], s14           ; src[r]
  s_waitcnt lgkmcnt(0)

  v_cmp_eq_u32_e32 vcc_lo, s3, v1         ; c == r
  v_mov_b32_e32    v3, 0
  v_mov_b32_e32    v4, s15
  v_cndmask_b32_e32 v3, v3, v4, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v1
  global_store_b32 v2, v3, s[6:7]
.Ldiag_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // solve_tri_f32: grid = { ceil(k/64), ne2, ne3 }, wg = { 64, 1, 1 }
    //   Solves A * X = B for lower (lower!=0) or upper (lower==0) triangular A.
    //   For n <= 64 (DeltaNet chunk_size=64): caches X[0..n-1, col] in 16KB LDS
    //   with 4x-unrolled s_load_b128(A) + ds_load_b32(X) (zero bank conflicts!).
    //   For n > 64: falls back to global_load_b32 ... glc.
    // =========================================================================
    s += R"ASM(
.kernel solve_tri_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 44
  .lds 16384
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  s_mov_b32   s21, s4                     ; i3 = wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; a_va, b_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; x_va, n, k
  s_load_b128 s[12:15], s[0:1], 0x20      ; a_nb1, a_nb2, b_nb1, b_nb2
  s_load_b128 s[16:19], s[0:1], 0x30      ; x_nb1, x_nb2, lower, pad
  s_load_b128 s[32:35], s[0:1], 0x40      ; a_nb3, b_nb3, x_nb3, pad2
  v_lshl_add_u32 v1, s2, 6, v0            ; col (0..k-1)
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s11, v1
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lst_done

  ; Advance a, b, x by i2*nb2 + i3*nb3
  s_mul_i32    s22, s3,  s13
  s_mul_hi_u32 s23, s3,  s13
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23
  s_mul_i32    s22, s21, s32
  s_mul_hi_u32 s23, s21, s32
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23

  s_mul_i32    s22, s3,  s15
  s_mul_hi_u32 s23, s3,  s15
  s_add_u32    s6,  s6,  s22
  s_addc_u32   s7,  s7,  s23
  s_mul_i32    s22, s21, s33
  s_mul_hi_u32 s23, s21, s33
  s_add_u32    s6,  s6,  s22
  s_addc_u32   s7,  s7,  s23

  s_mul_i32    s22, s3,  s17
  s_mul_hi_u32 s23, s3,  s17
  s_add_u32    s8,  s8,  s22
  s_addc_u32   s9,  s9,  s23
  s_mul_i32    s22, s21, s34
  s_mul_hi_u32 s23, s21, s34
  s_add_u32    s8,  s8,  s22
  s_addc_u32   s9,  s9,  s23

  v_lshlrev_b32_e32 v2, 2, v1             ; col * 4
  v_lshlrev_b32_e32 v7, 2, v0             ; lds_col = tid * 4 (0..252)

  s_cmp_le_u32 s10, 64
  s_cbranch_scc0 .Lst_global_path

  ; === Fast LDS-cached path (n <= 64): X[t, col] stored at LDS[(t<<8) + tid*4] ===
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lst_lds_upper

  ; --- Lower triangular (LDS): i = 0 .. n-1 ---
  s_mov_b32 s24, 0
.Lst_lds_lo_i:
  s_cmp_lt_u32 s24, s10
  s_cbranch_scc0 .Lst_done
  s_mul_i32 s26, s24, s12                 ; i * a_nb1
  v_mov_b32_e32 v3, 0
  s_mov_b32 s25, 0                        ; t = 0
  s_and_b32 s36, s24, 0xfffffffc          ; i4 = i & ~3
.Lst_lds_lo_t4:
  s_cmp_lt_u32 s25, s36
  s_cbranch_scc0 .Lst_lds_lo_t1
  s_lshl_b32 s27, s25, 2
  s_add_u32  s27, s26, s27
  s_load_b128 s[28:31], s[4:5], s27
  s_lshl_b32 s37, s25, 8
  v_add_nc_u32_e32 v12, s37, v7
  ds_load_b32 v8,  v12 offset:0
  ds_load_b32 v9,  v12 offset:256
  ds_load_b32 v10, v12 offset:512
  ds_load_b32 v11, v12 offset:768
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v3, s28, v8
  v_fmac_f32_e32 v3, s29, v9
  v_fmac_f32_e32 v3, s30, v10
  v_fmac_f32_e32 v3, s31, v11
  s_add_u32 s25, s25, 4
  s_branch .Lst_lds_lo_t4
.Lst_lds_lo_t1:
  s_cmp_lt_u32 s25, s24
  s_cbranch_scc0 .Lst_lds_lo_store
  s_lshl_b32 s27, s25, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27
  s_lshl_b32 s37, s25, 8
  v_add_nc_u32_e32 v12, s37, v7
  ds_load_b32 v8, v12
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v3, s28, v8
  s_add_u32 s25, s25, 1
  s_branch .Lst_lds_lo_t1
.Lst_lds_lo_store:
  s_lshl_b32 s27, s24, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27             ; A[i, i]
  s_mul_i32  s29, s24, s14
  v_add_nc_u32_e32 v4, s29, v2
  global_load_b32 v5, v4, s[6:7]          ; B[i, col]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v5, v5, v3
  v_mov_b32_e32 v6, s28
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v5, v6
  s_lshl_b32 s37, s24, 8
  v_add_nc_u32_e32 v12, s37, v7
  ds_store_b32 v12, v5
  s_mul_i32  s29, s24, s16
  v_add_nc_u32_e32 v4, s29, v2
  global_store_b32 v4, v5, s[8:9]
  s_add_u32 s24, s24, 1
  s_branch .Lst_lds_lo_i

  ; --- Upper triangular (LDS): i = n-1 .. 0 ---
.Lst_lds_upper:
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc1 .Lst_done
  s_sub_u32 s24, s10, 1
.Lst_lds_up_i:
  s_mul_i32 s26, s24, s12
  v_mov_b32_e32 v3, 0
  s_add_u32 s25, s24, 1                   ; t = i + 1
  s_sub_u32 s36, s10, 3                   ; limit for t+4 <= n -> t < n-3 (guard if n < 4)
  s_cmp_lt_u32 s10, 4
  s_cbranch_scc1 .Lst_lds_up_t1
.Lst_lds_up_t4:
  s_cmp_lt_u32 s25, s36
  s_cbranch_scc0 .Lst_lds_up_t1
  s_lshl_b32 s27, s25, 2
  s_add_u32  s27, s26, s27
  s_load_b128 s[28:31], s[4:5], s27
  s_lshl_b32 s37, s25, 8
  v_add_nc_u32_e32 v12, s37, v7
  ds_load_b32 v8,  v12 offset:0
  ds_load_b32 v9,  v12 offset:256
  ds_load_b32 v10, v12 offset:512
  ds_load_b32 v11, v12 offset:768
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v3, s28, v8
  v_fmac_f32_e32 v3, s29, v9
  v_fmac_f32_e32 v3, s30, v10
  v_fmac_f32_e32 v3, s31, v11
  s_add_u32 s25, s25, 4
  s_branch .Lst_lds_up_t4
.Lst_lds_up_t1:
  s_cmp_lt_u32 s25, s10
  s_cbranch_scc0 .Lst_lds_up_store
  s_lshl_b32 s27, s25, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27
  s_lshl_b32 s37, s25, 8
  v_add_nc_u32_e32 v12, s37, v7
  ds_load_b32 v8, v12
  s_waitcnt lgkmcnt(0)
  v_fmac_f32_e32 v3, s28, v8
  s_add_u32 s25, s25, 1
  s_branch .Lst_lds_up_t1
.Lst_lds_up_store:
  s_lshl_b32 s27, s24, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27
  s_mul_i32  s29, s24, s14
  v_add_nc_u32_e32 v4, s29, v2
  global_load_b32 v5, v4, s[6:7]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v5, v5, v3
  v_mov_b32_e32 v6, s28
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v5, v6
  s_lshl_b32 s37, s24, 8
  v_add_nc_u32_e32 v12, s37, v7
  ds_store_b32 v12, v5
  s_mul_i32  s29, s24, s16
  v_add_nc_u32_e32 v4, s29, v2
  global_store_b32 v4, v5, s[8:9]
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lst_done
  s_sub_u32 s24, s24, 1
  s_branch .Lst_lds_up_i

  ; === Fallback global path (n > 64): explicit glc on X read-after-write ===
.Lst_global_path:
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lst_upper

  ; --- Lower triangular: i = 0 .. n-1 ---
  s_mov_b32 s24, 0
.Lst_lo_i:
  s_cmp_lt_u32 s24, s10
  s_cbranch_scc0 .Lst_done
  s_mul_i32 s26, s24, s12
  v_mov_b32_e32 v3, 0
  s_mov_b32 s25, 0
.Lst_lo_t:
  s_cmp_lt_u32 s25, s24
  s_cbranch_scc0 .Lst_lo_store
  s_lshl_b32 s27, s25, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27
  s_mul_i32  s29, s25, s16
  v_add_nc_u32_e32 v4, s29, v2
  global_load_b32 v5, v4, s[8:9] glc
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v3, s28, v5
  s_add_u32 s25, s25, 1
  s_branch .Lst_lo_t
.Lst_lo_store:
  s_lshl_b32 s27, s24, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27
  s_mul_i32  s29, s24, s14
  v_add_nc_u32_e32 v4, s29, v2
  global_load_b32 v5, v4, s[6:7]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v5, v5, v3
  v_mov_b32_e32 v6, s28
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v5, v6
  s_mul_i32  s29, s24, s16
  v_add_nc_u32_e32 v4, s29, v2
  global_store_b32 v4, v5, s[8:9]
  s_waitcnt_vscnt null, 0
  s_add_u32 s24, s24, 1
  s_branch .Lst_lo_i

  ; --- Upper triangular: i = n-1 .. 0 ---
.Lst_upper:
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc1 .Lst_done
  s_sub_u32 s24, s10, 1
.Lst_up_i:
  s_mul_i32 s26, s24, s12
  v_mov_b32_e32 v3, 0
  s_add_u32 s25, s24, 1
.Lst_up_t:
  s_cmp_lt_u32 s25, s10
  s_cbranch_scc0 .Lst_up_store
  s_lshl_b32 s27, s25, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27
  s_mul_i32  s29, s25, s16
  v_add_nc_u32_e32 v4, s29, v2
  global_load_b32 v5, v4, s[8:9] glc
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v3, s28, v5
  s_add_u32 s25, s25, 1
  s_branch .Lst_up_t
.Lst_up_store:
  s_lshl_b32 s27, s24, 2
  s_add_u32  s27, s26, s27
  s_load_b32 s28, s[4:5], s27
  s_mul_i32  s29, s24, s14
  v_add_nc_u32_e32 v4, s29, v2
  global_load_b32 v5, v4, s[6:7]
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v5, v5, v3
  v_mov_b32_e32 v6, s28
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v5, v6
  s_mul_i32  s29, s24, s16
  v_add_nc_u32_e32 v4, s29, v2
  global_store_b32 v4, v5, s[8:9]
  s_waitcnt_vscnt null, 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lst_done
  s_sub_u32 s24, s24, 1
  s_branch .Lst_up_i

.Lst_done:
  s_endpgm
.end_kernel

; =========================================================================
; argmax_f32: row-wise argmax along ne0 (F32 [ne0, ne1] -> I32 [ne1])
;   Reuses ka_sum_rows_t (40 B). Exact first-index tie-breaking matching CPU.
;   grid = { ne1, 1, 1 }, wg = { 256, 1, 1 }, lds = 64
; =========================================================================
.kernel argmax_f32
  .workgroup_id x
  .vgprs 14
  .sgprs 24
  .lds 64
  .kernarg_size 40
  .max_workgroup_size 256
  .arg by_value 0 40

  s_load_b128 s[4:7],  s[0:1], 0x0        ; src_va, dst_va
  s_load_b128 s[8:11], s[0:1], 0x10       ; ne0, nb01, nb1, pad
  s_waitcnt lgkmcnt(0)

  ; src_row = src_va + wg_x * nb01 -> s[4:5]
  s_mul_i32    s12, s2, s9
  s_mul_hi_u32 s13, s2, s9
  s_add_u32    s4,  s4, s12
  s_addc_u32   s5,  s5, s13

  v_mov_b32_e32 v1, 0xff800000            ; best_val = -inf
  v_mov_b32_e32 v2, 0                     ; best_idx = 0
  v_mov_b32_e32 v3, v0                    ; i = tid

  ; Fast vectorized b128 loop (1024 floats / step = 4 KB / step)
  s_and_b32     s14, s8, 0xfffffc00       ; ne0 & ~1023
  s_mov_b32     s15, 0
  v_lshlrev_b32_e32 v4, 2, v0             ; base_i = tid * 4
  v_lshlrev_b32_e32 v5, 4, v0             ; byte_off = tid * 16
.Lamx_v4lp:
  s_cmp_lt_u32 s15, s14
  s_cbranch_scc0 .Lamx_tail
  global_load_b128 v[6:9], v5, s[4:5]
  s_waitcnt vmcnt(0)

  v_cmp_gt_f32_e32  vcc_lo, v6, v1
  v_cndmask_b32_e32 v1, v1, v6, vcc_lo
  v_cndmask_b32_e32 v2, v2, v4, vcc_lo

  v_add_nc_u32_e32  v10, 1, v4
  v_cmp_gt_f32_e32  vcc_lo, v7, v1
  v_cndmask_b32_e32 v1, v1, v7, vcc_lo
  v_cndmask_b32_e32 v2, v2, v10, vcc_lo

  v_add_nc_u32_e32  v10, 2, v4
  v_cmp_gt_f32_e32  vcc_lo, v8, v1
  v_cndmask_b32_e32 v1, v1, v8, vcc_lo
  v_cndmask_b32_e32 v2, v2, v10, vcc_lo

  v_add_nc_u32_e32  v10, 3, v4
  v_cmp_gt_f32_e32  vcc_lo, v9, v1
  v_cndmask_b32_e32 v1, v1, v9, vcc_lo
  v_cndmask_b32_e32 v2, v2, v10, vcc_lo

  v_add_nc_u32_e32  v4, 1024, v4
  v_add_nc_u32_e32  v5, 4096, v5
  s_add_u32         s15, s15, 1024
  s_branch .Lamx_v4lp

.Lamx_tail:
  v_add_nc_u32_e32  v3, s14, v0           ; i = (ne0 & ~1023) + tid
.Lamx_tlp:
  v_cmp_gt_u32_e32  vcc_lo, s8, v3
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lamx_tdn
  v_lshlrev_b32_e32 v5, 2, v3
  global_load_b32   v6, v5, s[4:5]
  s_waitcnt vmcnt(0)
  v_cmp_gt_f32_e32  vcc_lo, v6, v1
  v_cndmask_b32_e32 v1, v1, v6, vcc_lo
  v_cndmask_b32_e32 v2, v2, v3, vcc_lo
  s_mov_b32 exec_lo, s16
  v_add_nc_u32_e32  v3, 256, v3
  s_branch .Lamx_tlp
.Lamx_tdn:
  s_mov_b32 exec_lo, s16

  ; Wave32 reduction with exact tie-breaking: (ov > v) || (ov == v && oi < i)
)ASM";
    static const char * kAmxSw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v6, v1 offset:%s\n"
            "  ds_swizzle_b32 v7, v2 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_gt_f32_e64 s17, v6, v1\n"
            "  v_cmp_eq_f32_e64 s18, v6, v1\n"
            "  v_cmp_lt_u32_e64 s19, v7, v2\n"
            "  s_and_b32 s18, s18, s19\n"
            "  s_or_b32  vcc_lo, s17, s18\n"
            "  v_cndmask_b32_e32 v1, v1, v6, vcc_lo\n"
            "  v_cndmask_b32_e32 v2, v2, v7, vcc_lo\n",
            kAmxSw[st], kAmxSw[st]);
        s += buf;
    }
    s += R"ASM(
  ; 8 waves store {v1, v2} to LDS[wave_id * 8]
  v_and_b32_e32     v4, 31, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v4
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lamx_wsk
  v_lshrrev_b32_e32 v5, 5, v0
  v_lshlrev_b32_e32 v5, 3, v5
  ds_store_b32      v5, v1 offset:0
  ds_store_b32      v5, v2 offset:4
.Lamx_wsk:
  s_mov_b32 exec_lo, s16
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Thread 0 reduces 8 waves and stores int32 argmax to dst[wg_x]
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lamx_exit
  v_mov_b32_e32 v5, 8
  s_mov_b32 s15, 1
.Lamx_flp:
  s_cmp_lt_u32 s15, 8
  s_cbranch_scc0 .Lamx_st
  ds_load_b32 v6, v5 offset:0
  ds_load_b32 v7, v5 offset:4
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e64 s17, v6, v1
  v_cmp_eq_f32_e64 s18, v6, v1
  v_cmp_lt_u32_e64 s19, v7, v2
  s_and_b32 s18, s18, s19
  s_or_b32  vcc_lo, s17, s18
  v_cndmask_b32_e32 v1, v1, v6, vcc_lo
  v_cndmask_b32_e32 v2, v2, v7, vcc_lo
  v_add_nc_u32_e32 v5, 8, v5
  s_add_u32 s15, s15, 1
  s_branch .Lamx_flp
.Lamx_st:
  s_lshl_b32    s20, s2, 2
  v_mov_b32_e32 v8, s20
  global_store_b32 v8, v2, s[6:7]
.Lamx_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; repeat_bcast_ne0_f32: fast 1D broadcast F32 [1, n_rows] -> [n_rep, n_rows]
    ;   grid = { ceil(n_rows/256), 1, 1 }, wg = { 256, 1, 1 }
    ; =========================================================================
.kernel repeat_bcast_ne0_f32
  .workgroup_id x
  .vgprs 10
  .sgprs 16
  .kernarg_size 32
  .max_workgroup_size 256
  .arg by_value 0 32

  s_load_b128 s[4:7], s[0:1], 0x0         ; src_va, dst_va
  s_load_b64  s[8:9], s[0:1], 0x10        ; n_rows, n_rep
  v_lshl_add_u32 v1, s2, 8, v0            ; row = wg_x * 256 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s10, vcc_lo
  s_cbranch_execz .Lrbn_done

  v_lshlrev_b32_e32 v2, 2, v1
  v_lshrrev_b32_e32 v3, 30, v1
  v_add_co_u32      v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo
  global_load_b32   v4, v[2:3], off

  ; dst_ptr = dst_va + row * (n_rep * 4)
  s_lshl_b32        s11, s9, 2
  v_mul_lo_u32      v5, v1, s11
  v_mul_hi_u32      v6, v1, s11
  v_add_co_u32      v5, vcc_lo, s6, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, s7, v6, vcc_lo
  s_waitcnt vmcnt(0)

  s_mov_b32 s12, 0
.Lrbn_lp:
  s_cmp_lt_u32 s12, s9
  s_cbranch_scc0 .Lrbn_done
  global_store_b32  v[5:6], v4, off
  v_add_co_u32      v5, vcc_lo, 4, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  s_add_u32         s12, s12, 1
  s_branch .Lrbn_lp
.Lrbn_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; nemochonk_hc_read_rms_norm_f32: fused HC read (S=3) + RMS_NORM + MUL(norm)
    ;   Single-pass VGPR cache for n_embd <= 4096 (up to 16 floats/thread).
    ;   grid = { n_tok, 1, 1 }, wg = { 256, 1, 1 }, lds = 32
    ; =========================================================================
.kernel nemochonk_hc_read_rms_norm_f32
  .workgroup_id x
  .vgprs 32
  .sgprs 36
  .lds 32
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; streams_va, w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; norm_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_embd, n_stream(3), eps, pad
  s_waitcnt lgkmcnt(0)

  ; Load 3 stream read weights into s[16:18]
  s_load_b64  s[16:17], s[6:7], 0x0
  s_load_b32  s18,      s[6:7], 0x8
  s_waitcnt lgkmcnt(0)

  ; Advance streams_va by tok * n_embd * 12 and dst_va by tok * n_embd * 4
  s_mul_i32    s20, s2, s12
  s_mul_i32    s21, s20, 12
  s_mul_hi_u32 s22, s20, 12
  s_add_u32    s4,  s4, s21
  s_addc_u32   s5,  s5, s22
  s_lshl_b32   s21, s20, 2
  s_lshr_b32   s22, s20, 30
  s_add_u32    s10, s10, s21
  s_addc_u32   s11, s11, s22

  v_mov_b32_e32 v1, 0                     ; sum_sq
)ASM";
    for (int j = 0; j < 16; ++j) {
        char buf[640];
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_lt_u32 %d, s12\n"
            "  s_cbranch_scc0 .Lnchr_red\n"
            "  v_add_nc_u32_e32 v2, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s12, v2\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_cbranch_execz .Lnchr_r%d\n"
            "  v_mul_lo_u32     v3, v2, 12\n"
            "  global_load_b32  v4, v3, s[4:5]\n"
            "  global_load_b32  v5, v3, s[4:5] offset:4\n"
            "  global_load_b32  v6, v3, s[4:5] offset:8\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_mul_f32_e32    v%d, s16, v4\n"
            "  v_fmac_f32_e32   v%d, s17, v5\n"
            "  v_fmac_f32_e32   v%d, s18, v6\n"
            "  v_fmac_f32_e32   v1,  v%d, v%d\n"
            ".Lnchr_r%d:\n"
            "  s_mov_b32 exec_lo, s24\n",
            j * 256, j * 256, j, 16 + j, 16 + j, 16 + j, 16 + j, 16 + j, j);
        s += buf;
    }
    s += R"ASM(.Lnchr_red:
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

  v_and_b32_e32     v3, 31, v0
  v_lshrrev_b32_e32 v4, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v3
  s_and_saveexec_b32 s24, vcc_lo
  v_lshlrev_b32_e32 v5, 2, v4
  ds_store_b32      v5, v1
  s_mov_b32 exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v3, 0
  ds_load_b128  v[4:7],  v3
  ds_load_b128  v[8:11], v3 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v1, v4, v8

  v_cvt_f32_u32_e32 v2, s12
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_add_f32_e32     v1, s14, v1           ; mean + eps
  v_rsq_f32_e32     v1, v1                ; inv_rms
)ASM";
    for (int j = 0; j < 16; ++j) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_lt_u32 %d, s12\n"
            "  s_cbranch_scc0 .Lnchr_done\n"
            "  v_add_nc_u32_e32 v2, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s12, v2\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_cbranch_execz .Lnchr_w%d\n"
            "  v_lshlrev_b32_e32 v3, 2, v2\n"
            "  global_load_b32   v4, v3, s[8:9]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_mul_f32_e32     v5, v%d, v1\n"
            "  v_mul_f32_e32     v5, v5,  v4\n"
            "  global_store_b32  v3, v5,  s[10:11]\n"
            ".Lnchr_w%d:\n"
            "  s_mov_b32 exec_lo, s24\n",
            j * 256, j * 256, j, 16 + j, j);
        s += buf;
    }
    s += R"ASM(.Lnchr_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; nemochonk_hc_write_f32: fused dst = mix @ streams + w * update (S=3)
    ;   grid = { ceil(n_elem/256), 1, 1 }, wg = { 256, 1, 1 }
    ; =========================================================================
.kernel nemochonk_hc_write_f32
  .workgroup_id x
  .vgprs 16
  .sgprs 40
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; streams_va, update_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; mix_va, w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, n_elem, pad
  v_lshl_add_u32 v1, s2, 8, v0            ; idx = wg_x * 256 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lnchw_done

  ; Load w[0..2] into s[26:28]; load mix[0..8] into s[16:24] only when pad == 0
  s_load_b64  s[26:27], s[10:11], 0x0
  s_load_b32  s28,      s[10:11], 0x8
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .Lnchw_nomix_ld
  s_load_b128 s[16:19], s[8:9],   0x0
  s_load_b128 s[20:23], s[8:9],   0x10
  s_load_b32  s24,      s[8:9],   0x20
.Lnchw_nomix_ld:

  ; 64-bit byte offsets: streams/dst @ idx * 12, update @ idx * 4
  v_mul_lo_u32      v2, v1, 12
  v_mul_hi_u32      v3, v1, 12
  v_add_co_u32      v4, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v5, vcc_lo, s5, v3, vcc_lo
  global_load_b32   v8,  v[4:5], off
  global_load_b32   v9,  v[4:5], off offset:4
  global_load_b32   v10, v[4:5], off offset:8

  v_lshlrev_b32_e32 v6, 2,  v1
  v_lshrrev_b32_e32 v7, 30, v1
  v_add_co_u32      v6, vcc_lo, s6, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s7, v7, vcc_lo
  global_load_b32   v11, v[6:7], off

  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)

  s_cmp_eq_u32 s15, 0
  s_cbranch_scc0 .Lnchw_add_only
  v_mul_f32_e32     v12, s16, v8
  v_fmac_f32_e32    v12, s17, v9
  v_fmac_f32_e32    v12, s18, v10
  v_fmac_f32_e32    v12, s26, v11

  v_mul_f32_e32     v13, s19, v8
  v_fmac_f32_e32    v13, s20, v9
  v_fmac_f32_e32    v13, s21, v10
  v_fmac_f32_e32    v13, s27, v11

  v_mul_f32_e32     v14, s22, v8
  v_fmac_f32_e32    v14, s23, v9
  v_fmac_f32_e32    v14, s24, v10
  v_fmac_f32_e32    v14, s28, v11
  s_branch .Lnchw_store

.Lnchw_add_only:
  v_mov_b32_e32     v12, v8
  v_fmac_f32_e32    v12, s26, v11
  v_mov_b32_e32     v13, v9
  v_fmac_f32_e32    v13, s27, v11
  v_mov_b32_e32     v14, v10
  v_fmac_f32_e32    v14, s28, v11

.Lnchw_store:
  v_add_co_u32      v4, vcc_lo, s12, v2
  v_add_co_ci_u32_e32 v5, vcc_lo, s13, v3, vcc_lo
  global_store_b32  v[4:5], v12, off
  global_store_b32  v[4:5], v13, off offset:4
  global_store_b32  v[4:5], v14, off offset:8
.Lnchw_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; nemochonk_gdn_l2_norm_pad_f32: fused RMS_NORM(eps) + SCALE [+ PAD_EXT(lp2)]
    ;   Supports ne0 <= 128, strided 4D src, contiguous 4D dst.
    ;   grid = { ne1, dst_ne2, n_tok }, wg = { 128, 1, 1 }, lds = 16
    ; =========================================================================
.kernel nemochonk_gdn_l2_norm_pad_f32
  .workgroup_id x y z
  .vgprs 14
  .sgprs 36
  .lds 16
  .kernarg_size 56
  .max_workgroup_size 128
  .arg by_value 0 56

  s_mov_b32   s20, s4                     ; i3 = tok
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0, ne1, dst_ne2, lp2
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb01, nb02, nb03, eps
  s_load_b64  s[16:17], s[0:1], 0x30      ; scale, pad
  s_waitcnt lgkmcnt(0)

  ; dst_row = dst_va + ((i3 * dst_ne2 + i2) * ne1 + i1) * ne0 * 4
  s_mul_i32    s22, s20, s10
  s_add_u32    s22, s22, s3
  s_mul_i32    s22, s22, s9
  s_add_u32    s22, s22, s2
  s_mul_i32    s23, s22, s8
  s_mul_hi_u32 s24, s22, s8
  s_lshl_b32   s25, s23, 2
  s_lshr_b32   s26, s23, 30
  s_lshl_b32   s24, s24, 2
  s_or_b32     s24, s24, s26
  s_add_u32    s6,  s6,  s25
  s_addc_u32   s7,  s7,  s24

  ; Left-padded dim-2 slice? (i2 < lp2) -> write zeros and exit
  s_cmp_lt_u32 s3, s11
  s_cbranch_scc1 .Lncl2_zero

  ; src_row = src_va + i3*nb03 + (i2 - lp2)*nb02 + i1*nb01
  s_sub_u32    s22, s3, s11
  s_mul_i32    s23, s20, s14
  s_mul_hi_u32 s24, s20, s14
  s_add_u32    s4,  s4,  s23
  s_addc_u32   s5,  s5,  s24
  s_mul_i32    s23, s22, s13
  s_mul_hi_u32 s24, s22, s13
  s_add_u32    s4,  s4,  s23
  s_addc_u32   s5,  s5,  s24
  s_mul_i32    s23, s2,  s12
  s_mul_hi_u32 s24, s2,  s12
  s_add_u32    s4,  s4,  s23
  s_addc_u32   s5,  s5,  s24

  v_mov_b32_e32 v1, 0
  v_cmp_gt_u32_e32 vcc_lo, s8, v0
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32   v1, v2, s[4:5]
  s_mov_b32 exec_lo, s28
  s_waitcnt vmcnt(0)

  v_mul_f32_e32 v3, v1, v1
  ds_swizzle_b32 v4, v3 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4

  v_and_b32_e32     v5, 31, v0
  v_lshrrev_b32_e32 v6, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v5
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v7, 2, v6
  ds_store_b32      v7, v3
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v5, 0
  ds_load_b128  v[8:11], v5
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v8,  v8,  v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v3,  v8,  v10

  v_cvt_f32_u32_e32 v4, s8
  v_rcp_f32_e32     v4, v4
  v_mul_f32_e32     v3, v3, v4
  v_add_f32_e32     v3, s15, v3
  v_rsq_f32_e32     v3, v3
  v_mul_f32_e32     v3, s16, v3           ; scale * inv_rms
  v_mul_f32_e32     v1, v1,  v3

  v_cmp_gt_u32_e32 vcc_lo, s8, v0
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v0
  global_store_b32  v2, v1, s[6:7]
  s_branch .Lncl2_done

.Lncl2_zero:
  v_cmp_gt_u32_e32 vcc_lo, s8, v0
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v0
  v_mov_b32_e32     v1, 0
  global_store_b32  v2, v1, s[6:7]
.Lncl2_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; nemochonk_gdn_post_norm_f32: fused CONT(view) + SILU(wg) + MUL + RMS_NORM + MUL(norm)
    ;   Supports v_dim <= 128.
    ;   grid = { h_dim, n_tok, 1 }, wg = { 128, 1, 1 }, lds = 16
    ; =========================================================================
.kernel nemochonk_gdn_post_norm_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 36
  .lds 16
  .kernarg_size 56
  .max_workgroup_size 128
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0       ; out_va, wg_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; norm_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; v_dim, h_dim, out_nb1, out_nb2
  s_load_b64  s[16:17], s[0:1], 0x30      ; wg_nb1, eps
  s_waitcnt lgkmcnt(0)

  ; s2 = head (0..h_dim-1), s3 = tok (0..n_tok-1)
  ; out_ptr = out_va + tok*out_nb2 + head*out_nb1
  s_mul_i32    s20, s3, s15
  s_mul_hi_u32 s21, s3, s15
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21
  s_mul_i32    s20, s2, s14
  s_mul_hi_u32 s21, s2, s14
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21

  ; flat_head_off = head * v_dim * 4 -> s22
  s_mul_i32    s22, s2, s12
  s_lshl_b32   s22, s22, 2

  ; wg_ptr = wg_va + tok*wg_nb1 + flat_head_off
  s_mul_i32    s20, s3, s16
  s_mul_hi_u32 s21, s3, s16
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_add_u32    s6,  s6, s22
  s_addc_u32   s7,  s7, 0

  ; norm_ptr = norm_va + flat_head_off
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, 0

  ; dst_ptr = dst_va + (tok * h_dim * v_dim + head * v_dim) * 4
  s_mul_i32    s23, s3, s13
  s_add_u32    s23, s23, s2
  s_mul_i32    s24, s23, s12
  s_mul_hi_u32 s25, s23, s12
  s_lshl_b32   s26, s24, 2
  s_lshr_b32   s27, s24, 30
  s_lshl_b32   s25, s25, 2
  s_or_b32     s25, s25, s27
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s25

  v_mov_b32_e32 v1, 0                     ; y = 0 for inactive lanes
  v_mov_b32_e32 v2, 0
  v_cmp_gt_u32_e32 vcc_lo, s12, v0
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v0
  global_load_b32   v1, v3, s[4:5]        ; out
  global_load_b32   v4, v3, s[6:7]        ; wg
  global_load_b32   v2, v3, s[8:9]        ; norm
  s_waitcnt vmcnt(0)
  ; y = out * silu(wg)
  v_mul_f32_e32 v5, 0xbfb8aa3b, v4
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v4, v4, v5
  v_mul_f32_e32 v1, v1, v4
  s_mov_b32 exec_lo, s28

  v_mul_f32_e32 v6, v1, v1
  ds_swizzle_b32 v7, v6 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v6, v7

  v_and_b32_e32     v8, 31, v0
  v_lshrrev_b32_e32 v9, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v8
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v10, 2, v9
  ds_store_b32      v10, v6
  s_mov_b32 exec_lo, s28
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v8, 0
  ds_load_b128  v[12:15], v8
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v6,  v12, v14

  v_cvt_f32_u32_e32 v7, s12
  v_rcp_f32_e32     v7, v7
  v_mul_f32_e32     v6, v6, v7
  v_add_f32_e32     v6, s17, v6
  v_rsq_f32_e32     v6, v6                ; inv_rms
  v_mul_f32_e32     v1, v1, v6
  v_mul_f32_e32     v1, v1, v2

  v_cmp_gt_u32_e32 vcc_lo, s12, v0
  s_and_saveexec_b32 s28, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v0
  global_store_b32  v3, v1, s[10:11]
  s_endpgm
.end_kernel

    ; =========================================================================
    ; nemochonk_moe_router_f32: 2-wave (64 threads) fused 512-expert Sigmoid+Bias TopK
    ;   Replaces SIGMOID + ADD(bias) + ARGSORT + VIEW + GET_ROWS + SUM_ROWS + CLAMP + DIV + SCALE
    ;   Supports n_experts <= 512 (8/thread), top_k <= 16.
    ;   LDS (128 B): [0..15] wave-0/1 (val,idx), [16..79] top_k weights.
    ;   grid = { n_tok, 1, 1 }, wg = { 64, 1, 1 }, lds = 128
    ; =========================================================================
.kernel nemochonk_moe_router_f32
  .workgroup_id x
  .vgprs 32
  .sgprs 36
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; logits_va, bias_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ids_va, weights_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; n_experts, top_k, ids_nb1, flags
  s_load_b128 s[16:19], s[0:1], 0x30      ; clamp_min, clamp_max, scale, pad
  s_waitcnt lgkmcnt(0)

  ; Advance logits_va, ids_va, weights_va by token t = wg_x (s2)
  s_mul_i32    s20, s2, s12
  s_lshl_b32   s21, s20, 2
  s_lshr_b32   s22, s20, 30
  s_add_u32    s4,  s4, s21
  s_addc_u32   s5,  s5, s22

  s_mul_i32    s21, s2, s14
  s_mul_hi_u32 s22, s2, s14
  s_add_u32    s8,  s8, s21
  s_addc_u32   s9,  s9, s22

  s_mul_i32    s20, s2, s13
  s_lshl_b32   s21, s20, 2
  s_lshr_b32   s22, s20, 30
  s_add_u32    s10, s10, s21
  s_addc_u32   s11, s11, s22

  s_and_b32    s23, s15, 2                ; has_bias
  ; Load 8 experts/thread: e = j*64 + tid; v[1:8] = sigmoid(logit), v[9:16] = sel_score
)ASM";
    for (int j = 0; j < 8; ++j) {
        char buf[640];
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0xff800000\n"
            "  v_add_nc_u32_e32 v20, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s12, v20\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_cbranch_execz .Lncmr_ld%d\n"
            "  v_lshlrev_b32_e32 v21, 2, v20\n"
            "  global_load_b32   v22, v21, s[4:5]\n"
            "  v_mov_b32_e32     v23, 0\n"
            "  s_cmp_eq_u32      s23, 0\n"
            "  s_cbranch_scc1    .Lncmr_nb%d\n"
            "  global_load_b32   v23, v21, s[6:7]\n"
            ".Lncmr_nb%d:\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_mul_f32_e32     v24, 0xbfb8aa3b, v22\n"
            "  v_exp_f32_e32     v24, v24\n"
            "  v_add_f32_e32     v24, 0x3f800000, v24\n"
            "  v_rcp_f32_e32     v%d, v24\n"
            "  v_add_f32_e32     v%d, v%d, v23\n"
            ".Lncmr_ld%d:\n"
            "  s_mov_b32 exec_lo, s24\n",
            1 + j, 9 + j, j * 64, j, j, j, 1 + j, 9 + j, 1 + j, j);
        s += buf;
    }
    s += R"ASM(
  v_and_b32_e32     v30, 31, v0           ; lx
  v_lshrrev_b32_e32 v31, 5,  v0           ; wid (0 or 1)
  s_mov_b32         s25, 0                ; k = 0
.Lncmr_kloop:
  s_cmp_lt_u32 s25, s13
  s_cbranch_scc0 .Lncmr_norm

  ; Local thread max over 8 slots v[9:16] -> (v17 = val, v18 = expert_id)
  v_mov_b32_e32 v17, v9
  v_mov_b32_e32 v18, v0
)ASM";
    for (int j = 1; j < 8; ++j) {
        char mbuf[256];
        std::snprintf(mbuf, sizeof(mbuf),
            "  v_cmp_gt_f32_e32  vcc_lo, v%d, v17\n"
            "  v_add_nc_u32_e32  v19, %d, v0\n"
            "  v_cndmask_b32_e32 v17, v17, v%d, vcc_lo\n"
            "  v_cndmask_b32_e32 v18, v18, v19, vcc_lo\n",
            9 + j, j * 64, 9 + j);
        s += mbuf;
    }
    static const char * kSwizR[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char sbuf[512];
        std::snprintf(sbuf, sizeof(sbuf),
            "  ds_swizzle_b32 v20, v17 offset:%s\n"
            "  ds_swizzle_b32 v21, v18 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_gt_f32_e64  s26, v20, v17\n"
            "  v_cmp_eq_f32_e64  s27, v20, v17\n"
            "  v_cmp_lt_u32_e64  s28, v21, v18\n"
            "  s_and_b32         s27, s27, s28\n"
            "  s_or_b32          vcc_lo, s26, s27\n"
            "  v_cndmask_b32_e32 v17, v17, v20, vcc_lo\n"
            "  v_cndmask_b32_e32 v18, v18, v21, vcc_lo\n",
            kSwizR[st], kSwizR[st]);
        s += sbuf;
    }
    s += R"ASM(
  ; Exchange wave 0 and wave 1 winners via LDS [0..15]
  v_cmp_eq_u32_e32  vcc_lo, 0, v30
  s_and_saveexec_b32 s24, vcc_lo
  v_lshlrev_b32_e32 v22, 3, v31
  ds_store_b32      v22, v17 offset:0
  ds_store_b32      v22, v18 offset:4
  s_mov_b32 exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v22, 0
  ds_load_b128  v[20:23], v22             ; v20=w0_val, v21=w0_idx, v22=w1_val, v23=w1_idx
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_f32_e64  s26, v22, v20
  v_cmp_eq_f32_e64  s27, v22, v20
  v_cmp_lt_u32_e64  s28, v23, v21
  s_and_b32         s27, s27, s28
  s_or_b32          vcc_lo, s26, s27
  v_cndmask_b32_e32 v18, v21, v23, vcc_lo ; global best expert id
  v_readfirstlane_b32 s29, v18            ; broadcast best_e

  ; Owning thread writes ids[k] and unbiased prob to sh_w[k], and masks sel[j] = -inf
  s_and_b32 s30, s29, 63                  ; best_tid
  s_lshr_b32 s31, s29, 6                  ; best_j (0..7)
  v_cmp_eq_u32_e32  vcc_lo, s30, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lncmr_mask_dn
  v_mov_b32_e32 v24, 0
)ASM";
    for (int j = 0; j < 8; ++j) {
        char mbuf[256];
        std::snprintf(mbuf, sizeof(mbuf),
            "  s_cmp_eq_u32 s31, %d\n"
            "  s_cbranch_scc0 .Lncmr_mj%d\n"
            "  v_mov_b32_e32 v24, v%d\n"
            "  v_mov_b32_e32 v%d, 0xff800000\n"
            ".Lncmr_mj%d:\n",
            j, j, 1 + j, 9 + j, j);
        s += mbuf;
    }
    s += R"ASM(  s_lshl_b32        s32, s25, 2
  v_mov_b32_e32     v25, s32
  v_mov_b32_e32     v26, s29
  global_store_b32  v25, v26, s[8:9]
  ds_store_b32      v25, v24 offset:16
.Lncmr_mask_dn:
  s_mov_b32 exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_add_u32 s25, s25, 1
  s_branch .Lncmr_kloop

.Lncmr_norm:
  ; Wave 0 lanes 0..top_k-1 normalize, clamp, scale, and store weights[0..top_k-1]
  v_cmp_gt_u32_e32  vcc_lo, 32, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lncmr_exit
  v_mov_b32_e32     v1, 0
  v_cmp_gt_u32_e32  vcc_lo, s13, v0
  s_and_saveexec_b32 s26, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v0
  ds_load_b32       v1, v2 offset:16
  s_mov_b32 exec_lo, s26
  s_waitcnt lgkmcnt(0)

  s_and_b32    s27, s15, 1                ; norm_w?
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lncmr_scale
  v_mov_b32_e32 v3, v1
  ds_swizzle_b32 v4, v3 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v3, v3, v4
  v_max_f32_e32 v3, s16, v3               ; clamp_min
  v_min_f32_e32 v3, s17, v3               ; clamp_max
  v_rcp_f32_e32 v3, v3
  v_mul_f32_e32 v1, v1, v3

.Lncmr_scale:
  v_mul_f32_e32     v1, s18, v1           ; * scale
  v_cmp_gt_u32_e32  vcc_lo, s13, v0
  s_and_saveexec_b32 s26, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v0
  global_store_b32  v2, v1, s[10:11]
.Lncmr_exit:
  s_endpgm
.end_kernel
)ASM";
    s += R"ASM(
.kernel gdn_beta_gate_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 40
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_mov_b32   s32, s4                     ; i2
  s_load_b128 s[4:7],   s[0:1], 0x0       ; alpha_va, dt_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; a_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; beta_in_va, beta_out_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; ne0, a_nb1, a_nb2, d_nb1
  s_load_b128 s[20:23], s[0:1], 0x40      ; d_nb2, bi_nb1, bi_nb2, bo_nb1
  s_load_b32  s24,      s[0:1], 0x50      ; bo_nb2
  v_lshl_add_u32 v1, s2, 6, v0            ; i0
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lgdnbg_done

  ; alpha += s3*a_nb1 + s32*a_nb2
  s_mul_i32    s34, s3, s17
  s_mul_hi_u32 s35, s3, s17
  s_add_u32    s4,  s4, s34
  s_addc_u32   s5,  s5, s35
  s_mul_i32    s34, s32, s18
  s_mul_hi_u32 s35, s32, s18
  s_add_u32    s4,  s4, s34
  s_addc_u32   s5,  s5, s35

  ; dst += s3*d_nb1 + s32*d_nb2
  s_mul_i32    s34, s3, s19
  s_mul_hi_u32 s35, s3, s19
  s_add_u32    s10, s10, s34
  s_addc_u32   s11, s11, s35
  s_mul_i32    s34, s32, s20
  s_mul_hi_u32 s35, s32, s20
  s_add_u32    s10, s10, s34
  s_addc_u32   s11, s11, s35

  ; beta_in += s3*bi_nb1 + s32*bi_nb2
  s_mul_i32    s34, s3, s21
  s_mul_hi_u32 s35, s3, s21
  s_add_u32    s12, s12, s34
  s_addc_u32   s13, s13, s35
  s_mul_i32    s34, s32, s22
  s_mul_hi_u32 s35, s32, s22
  s_add_u32    s12, s12, s34
  s_addc_u32   s13, s13, s35

  ; beta_out += s3*bo_nb1 + s32*bo_nb2
  s_mul_i32    s34, s3, s23
  s_mul_hi_u32 s35, s3, s23
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35
  s_mul_i32    s34, s32, s24
  s_mul_hi_u32 s35, s32, s24
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[4:5]          ; alpha
  global_load_b32 v4, v2, s[6:7]          ; dt
  global_load_b32 v5, v2, s[8:9]          ; a
  global_load_b32 v7, v2, s[12:13]        ; beta_in
  s_waitcnt vmcnt(0)

  ; beta_out = sigmoid(beta_in)
  v_mul_f32_e32 v8, 0xbfb8aa3b, v7
  v_exp_f32_e32 v8, v8
  v_add_f32_e32 v8, 1.0, v8
  v_rcp_f32_e32 v8, v8
  global_store_b32 v2, v8, s[14:15]

  ; gate = softplus(alpha + dt) * a
  v_add_f32_e32 v3, v3, v4
  v_cmp_lt_f32_e32 vcc_lo, 0x41a00000, v3
  v_mul_f32_e32 v6, 0x3fb8aa3b, v3
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_log_f32_e32 v6, v6
  v_mul_f32_e32 v6, 0x3f317218, v6
  v_cndmask_b32_e32 v3, v6, v3, vcc_lo
  v_mul_f32_e32 v3, v3, v5
  global_store_b32 v2, v3, s[10:11]
.Lgdnbg_done:
  s_endpgm
.end_kernel
)ASM";

  s += R"ASM(
.kernel fwht128_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 24
  .lds 512
  .kernarg_size 40
  .max_workgroup_size 128
  .arg by_value 0 40

  s_mov_b32   s18, s4                     ; save wg_z before s_load_b128 s[4:7]!
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, dst_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; n_blk, M, src_nb1, src_nb2
  s_load_b64  s[12:13], s[0:1], 0x20      ; dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Advance src & dst by wg_z * nb2 + wg_y * nb1 + wg_x * 512
  s_mul_i32    s16, s18, s11
  s_mul_hi_u32 s17, s18, s11
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s3, s10
  s_mul_hi_u32 s17, s3, s10
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_lshl_b32   s16, s2, 9
  s_lshr_b32   s17, s2, 23
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17

  s_mul_i32    s16, s18, s13
  s_mul_hi_u32 s17, s18, s13
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17
  s_mul_i32    s16, s3, s12
  s_mul_hi_u32 s17, s3, s12
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17
  s_lshl_b32   s16, s2, 9
  s_lshr_b32   s17, s2, 23
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17

  v_lshlrev_b32_e32 v2, 2, v0             ; tid * 4
  global_load_b32   v1, v2, s[4:5]
  s_waitcnt vmcnt(0)

  ; 5 intra-wave32 butterfly stages: s = 1, 2, 4, 8, 16
)ASM";
  {
      const int    st_bit[5] = { 1, 2, 4, 8, 16 };
      const char * st_swz[5] = { "0x041f", "0x081f", "0x101f", "0x201f", "0x401f" };
      for (int st = 0; st < 5; ++st) {
          char fbuf[320];
          std::snprintf(fbuf, sizeof(fbuf),
              "  ds_swizzle_b32 v3, v1 offset:%s\n"
              "  s_waitcnt lgkmcnt(0)\n"
              "  v_add_f32_e32 v4, v1, v3\n"
              "  v_sub_f32_e32 v5, v3, v1\n"
              "  v_and_b32_e32 v6, %d, v0\n"
              "  v_cmp_ne_u32_e32 vcc_lo, 0, v6\n"
              "  v_cndmask_b32_e32 v1, v4, v5, vcc_lo\n",
              st_swz[st], st_bit[st]);
          s += fbuf;
      }
  }
  s += R"ASM(
  ds_store_b32 v2, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Stage s = 32 (threads 0..63)
  v_cmp_gt_u32_e32 vcc_lo, 64, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lfwht_s32_dn
  v_lshrrev_b32_e32 v3, 5,  v0
  v_lshlrev_b32_e32 v3, 6,  v3
  v_and_b32_e32     v4, 31, v0
  v_or_b32_e32      v3, v3, v4
  v_lshlrev_b32_e32 v3, 2,  v3
  ds_load_b32 v4, v3 offset:0
  ds_load_b32 v5, v3 offset:128
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v4, v5
  v_sub_f32_e32 v7, v4, v5
  ds_store_b32 v3, v6 offset:0
  ds_store_b32 v3, v7 offset:128
.Lfwht_s32_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Stage s = 64 + scale by 1/sqrt(128) (0x3db504f3) + store (threads 0..63)
  v_cmp_gt_u32_e32 vcc_lo, 64, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lfwht_done
  ds_load_b32 v4, v2 offset:0
  ds_load_b32 v5, v2 offset:256
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v6, v4, v5
  v_sub_f32_e32 v7, v4, v5
  v_mul_f32_e32 v6, 0x3db504f3, v6
  v_mul_f32_e32 v7, 0x3db504f3, v7
  global_store_b32 v2, v6, s[6:7] offset:0
  global_store_b32 v2, v7, s[6:7] offset:256
.Lfwht_done:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel hc3_read_rms_f32
  .workgroup_id x
  .vgprs 16
  .sgprs 28
  .lds 32
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; streams_va, w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; norm_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; D, T, eps, pad
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s13
  s_cbranch_scc1 .Lhc3r_done

  ; Load w0, w1, w2 into s16, s17, s18
  s_load_b64 s[16:17], s[6:7], 0x0
  s_load_b32 s18,      s[6:7], 0x8
  s_waitcnt lgkmcnt(0)

  ; Advance streams_va by wg_x * D * 12, dst_va by wg_x * D * 4
  s_mul_i32    s20, s2, s12               ; t * D
  s_mul_i32    s21, s20, 12
  s_mul_hi_u32 s22, s20, 12
  s_add_u32    s4,  s4,  s21
  s_addc_u32   s5,  s5,  s22
  s_lshl_b32   s21, s20, 2
  s_lshr_b32   s22, s20, 30
  s_add_u32    s10, s10, s21
  s_addc_u32   s11, s11, s22

  ; Pass 1: sum of squares over col = tid..D-1 step 256
  v_mov_b32_e32 v1, 0                     ; sum_sq
  v_mov_b32_e32 v2, v0                    ; col
  s_mov_b32     s20, 0
.Lhc3r_p1:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lhc3r_red
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhc3r_p1_nx
  v_mul_lo_u32  v3, v2, 12
  global_load_b64 v[4:5], v3, s[4:5]
  global_load_b32 v6,     v3, s[4:5] offset:8
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v7, s16, v4
  v_fmac_f32_e32 v7, s17, v5
  v_fmac_f32_e32 v7, s18, v6
  v_fmac_f32_e32 v1, v7,  v7
.Lhc3r_p1_nx:
  s_mov_b32 exec_lo, s24
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s20, s20, 256
  s_branch .Lhc3r_p1

.Lhc3r_red:
  ; 256-thread sum_sq reduction (8 wave32s via 32 B LDS)
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v3

  v_and_b32_e32    v3, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v3
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhc3r_lds_sk
  v_lshrrev_b32_e32 v4, 5, v0
  v_lshlrev_b32_e32 v4, 2, v4
  ds_store_b32      v4, v1
.Lhc3r_lds_sk:
  s_mov_b32 exec_lo, s24
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32 v4, 0
  ds_load_b128  v[5:8],  v4 offset:0
  ds_load_b128  v[9:12], v4 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v5, v5, v6
  v_add_f32_e32 v7, v7, v8
  v_add_f32_e32 v9, v9, v10
  v_add_f32_e32 v11, v11, v12
  v_add_f32_e32 v5, v5, v7
  v_add_f32_e32 v9, v9, v11
  v_add_f32_e32 v1, v5, v9
  v_cvt_f32_u32_e32 v3, s12
  v_rcp_f32_e32     v3, v3
  v_mul_f32_e32     v1, v1, v3
  v_add_f32_e32     v1, s14, v1
  v_rsq_f32_e32     v1, v1                ; inv_rms

  ; Pass 2: compute val * inv_rms * norm_w[col] -> dst[col] (streams is L1-hot!)
  v_mov_b32_e32 v2, v0
  s_mov_b32     s20, 0
.Lhc3r_p2:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc0 .Lhc3r_done
  v_cmp_gt_u32_e32 vcc_lo, s12, v2
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lhc3r_p2_nx
  v_mul_lo_u32      v3, v2, 12
  v_lshlrev_b32_e32 v8, 2,  v2
  global_load_b64   v[4:5], v3, s[4:5]
  global_load_b32   v6,     v3, s[4:5] offset:8
  global_load_b32   v9,     v8, s[8:9]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v7, s16, v4
  v_fmac_f32_e32 v7, s17, v5
  v_fmac_f32_e32 v7, s18, v6
  v_mul_f32_e32  v7, v7,  v1
  v_mul_f32_e32  v7, v7,  v9
  global_store_b32 v8, v7, s[10:11]
.Lhc3r_p2_nx:
  s_mov_b32 exec_lo, s24
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s20, s20, 256
  s_branch .Lhc3r_p2

.Lhc3r_done:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel hc3_write_f32
  .workgroup_id x
  .vgprs 16
  .sgprs 32
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; streams_va, upd_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; mix_va, w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, N, flags (bit0=mix_f16, bit1=w_f16)
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 6, v0            ; idx = wg_x * 64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lhc3w_done

  ; Load mix[0..8] -> s[16:24] (F32 or F16)
  s_and_b32 s29, s15, 1
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lhc3w_mix_f32
  s_load_b128 s[16:19], s[8:9], 0x0
  v_mov_b32_e32 v12, 16
  global_load_u16 v12, v12, s[8:9]
  s_waitcnt lgkmcnt(0) vmcnt(0)
  v_cvt_f32_f16_e32 v12, v12
  v_readfirstlane_b32 s24, v12
  s_and_b32 s29, s19, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s19, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s22, v12
  v_readfirstlane_b32 s23, v13
  s_and_b32 s29, s18, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s18, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s20, v12
  v_readfirstlane_b32 s21, v13
  s_and_b32 s29, s17, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s17, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s18, v12
  v_readfirstlane_b32 s19, v13
  s_and_b32 s29, s16, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s16, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s16, v12
  v_readfirstlane_b32 s17, v13
  s_waitcnt_depctr depctr_va_sdst(0)
  s_branch .Lhc3w_mix_dn
.Lhc3w_mix_f32:
  s_load_b128 s[16:19], s[8:9],   0x0
  s_load_b128 s[20:23], s[8:9],   0x10
  s_load_b32  s24,      s[8:9],   0x20
.Lhc3w_mix_dn:
  ; Load w[0..2] -> s26, s27, s25 (F32 or F16)
  s_and_b32 s29, s15, 2
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lhc3w_w_f32
  v_mov_b32_e32 v12, 0
  global_load_b32 v13, v12, s[10:11]
  global_load_u16 v14, v12, s[10:11] offset:4
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v12, 0xffff, v13
  v_lshrrev_b32_e32 v13, 16, v13
  v_cvt_f32_f16_e32 v12, v12
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v14, v14
  v_readfirstlane_b32 s26, v12
  v_readfirstlane_b32 s27, v13
  v_readfirstlane_b32 s25, v14
  s_waitcnt_depctr depctr_va_sdst(0)
  s_branch .Lhc3w_w_dn
.Lhc3w_w_f32:
  s_load_b64  s[26:27], s[10:11], 0x0
  s_load_b32  s25,      s[10:11], 0x8
.Lhc3w_w_dn:

  ; Load streams[idx*3 + 0..2] and upd[idx]
  v_mul_lo_u32      v2, v1, 12
  v_mul_hi_u32      v3, v1, 12
  v_add_co_u32      v4, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v5, vcc_lo, s5, v3, vcc_lo
  global_load_b64   v[8:9], v[4:5], off
  global_load_b32   v10,    v[4:5], off offset:8

  v_lshlrev_b32_e32 v6, 2,  v1
  v_lshrrev_b32_e32 v7, 30, v1
  v_add_co_u32      v6, vcc_lo, s6, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s7, v7, vcc_lo
  global_load_b32   v11,    v[6:7], off

  v_add_co_u32      v4, vcc_lo, s12, v2
  v_add_co_ci_u32_e32 v5, vcc_lo, s13, v3, vcc_lo
  s_waitcnt lgkmcnt(0) vmcnt(0)

  v_mul_f32_e32  v12, s16, v8
  v_fmac_f32_e32 v12, s17, v9
  v_fmac_f32_e32 v12, s18, v10
  v_fmac_f32_e32 v12, s26, v11

  v_mul_f32_e32  v13, s19, v8
  v_fmac_f32_e32 v13, s20, v9
  v_fmac_f32_e32 v13, s21, v10
  v_fmac_f32_e32 v13, s27, v11

  v_mul_f32_e32  v14, s22, v8
  v_fmac_f32_e32 v14, s23, v9
  v_fmac_f32_e32 v14, s24, v10
  v_fmac_f32_e32 v14, s25, v11

  global_store_b64 v[4:5], v[12:13], off
  global_store_b32 v[4:5], v14,      off offset:8
.Lhc3w_done:
  s_endpgm
.end_kernel

  ; hc3_write_vec4_f32: 128-bit coalesced 4-element-per-thread NemoChonk 3-stream HC write!
  ;   ka.N = N / 4 (number of 4-element groups), 16-byte aligned streams_va, upd_va, dst_va.
  ;   3x global_load_b128 + 1x global_load_b128 + 3x global_store_b128, ZERO LDS, ZERO barriers!
.kernel hc3_write_vec4_f32
  .workgroup_id x
  .vgprs 36
  .sgprs 32
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; streams_va, upd_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; mix_va, w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, N_vec4, flags (bit0=mix_f16, bit1=w_f16)
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 6, v0            ; idx4 = wg_x * 64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s14, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Lhc3wv_done

  ; Load mix[0..8] -> s[16:24] (F32 or F16)
  s_and_b32 s29, s15, 1
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lhc3wv_mix_f32
  s_load_b128 s[16:19], s[8:9], 0x0
  v_mov_b32_e32 v12, 16
  global_load_u16 v12, v12, s[8:9]
  s_waitcnt lgkmcnt(0) vmcnt(0)
  v_cvt_f32_f16_e32 v12, v12
  v_readfirstlane_b32 s24, v12
  s_and_b32 s29, s19, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s19, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s22, v12
  v_readfirstlane_b32 s23, v13
  s_and_b32 s29, s18, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s18, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s20, v12
  v_readfirstlane_b32 s21, v13
  s_and_b32 s29, s17, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s17, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s18, v12
  v_readfirstlane_b32 s19, v13
  s_and_b32 s29, s16, 0xffff
  v_cvt_f32_f16_e32 v12, s29
  s_lshr_b32 s29, s16, 16
  v_cvt_f32_f16_e32 v13, s29
  v_readfirstlane_b32 s16, v12
  v_readfirstlane_b32 s17, v13
  s_waitcnt_depctr depctr_va_sdst(0)
  s_branch .Lhc3wv_mix_dn
.Lhc3wv_mix_f32:
  s_load_b128 s[16:19], s[8:9],   0x0
  s_load_b128 s[20:23], s[8:9],   0x10
  s_load_b32  s24,      s[8:9],   0x20
.Lhc3wv_mix_dn:
  ; Load w[0..2] -> s26, s27, s25 (F32 or F16)
  s_and_b32 s29, s15, 2
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lhc3wv_w_f32
  v_mov_b32_e32 v12, 0
  global_load_b32 v13, v12, s[10:11]
  global_load_u16 v14, v12, s[10:11] offset:4
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v12, 0xffff, v13
  v_lshrrev_b32_e32 v13, 16, v13
  v_cvt_f32_f16_e32 v12, v12
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v14, v14
  v_readfirstlane_b32 s26, v12
  v_readfirstlane_b32 s27, v13
  v_readfirstlane_b32 s25, v14
  s_waitcnt_depctr depctr_va_sdst(0)
  s_branch .Lhc3wv_w_dn
.Lhc3wv_w_f32:
  s_load_b64  s[26:27], s[10:11], 0x0
  s_load_b32  s25,      s[10:11], 0x8
.Lhc3wv_w_dn:

  ; Load 4 elems * 3 streams = 48 B and upd[0..3] = 16 B via 128-bit coalesced loads
  v_mul_lo_u32        v2, v1, 48
  v_mul_hi_u32        v3, v1, 48
  v_add_co_u32        v4, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v5, vcc_lo, s5, v3, vcc_lo
  global_load_b128    v[8:11],  v[4:5], off offset:0
  global_load_b128    v[12:15], v[4:5], off offset:16
  global_load_b128    v[16:19], v[4:5], off offset:32

  v_lshlrev_b32_e32   v6, 4,  v1
  v_lshrrev_b32_e32   v7, 28, v1
  v_add_co_u32        v6, vcc_lo, s6, v6
  v_add_co_ci_u32_e32 v7, vcc_lo, s7, v7, vcc_lo
  global_load_b128    v[20:23], v[6:7], off offset:0

  v_add_co_u32        v4, vcc_lo, s12, v2
  v_add_co_ci_u32_e32 v5, vcc_lo, s13, v3, vcc_lo
  s_waitcnt lgkmcnt(0) vmcnt(0)

  ; Elem 0: (v8, v9, v10), upd = v20 -> v24, v25, v26
  v_mul_f32_e32  v24, s16, v8
  v_fmac_f32_e32 v24, s17, v9
  v_fmac_f32_e32 v24, s18, v10
  v_fmac_f32_e32 v24, s26, v20
  v_mul_f32_e32  v25, s19, v8
  v_fmac_f32_e32 v25, s20, v9
  v_fmac_f32_e32 v25, s21, v10
  v_fmac_f32_e32 v25, s27, v20
  v_mul_f32_e32  v26, s22, v8
  v_fmac_f32_e32 v26, s23, v9
  v_fmac_f32_e32 v26, s24, v10
  v_fmac_f32_e32 v26, s25, v20

  ; Elem 1: (v11, v12, v13), upd = v21 -> v27, v28, v29
  v_mul_f32_e32  v27, s16, v11
  v_fmac_f32_e32 v27, s17, v12
  v_fmac_f32_e32 v27, s18, v13
  v_fmac_f32_e32 v27, s26, v21
  v_mul_f32_e32  v28, s19, v11
  v_fmac_f32_e32 v28, s20, v12
  v_fmac_f32_e32 v28, s21, v13
  v_fmac_f32_e32 v28, s27, v21
  v_mul_f32_e32  v29, s22, v11
  v_fmac_f32_e32 v29, s23, v12
  v_fmac_f32_e32 v29, s24, v13
  v_fmac_f32_e32 v29, s25, v21

  ; Elem 2: (v14, v15, v16), upd = v22 -> v30, v31, v32
  v_mul_f32_e32  v30, s16, v14
  v_fmac_f32_e32 v30, s17, v15
  v_fmac_f32_e32 v30, s18, v16
  v_fmac_f32_e32 v30, s26, v22
  v_mul_f32_e32  v31, s19, v14
  v_fmac_f32_e32 v31, s20, v15
  v_fmac_f32_e32 v31, s21, v16
  v_fmac_f32_e32 v31, s27, v22
  v_mul_f32_e32  v32, s22, v14
  v_fmac_f32_e32 v32, s23, v15
  v_fmac_f32_e32 v32, s24, v16
  v_fmac_f32_e32 v32, s25, v22

  ; Elem 3: (v17, v18, v19), upd = v23 -> v33, v34, v35
  v_mul_f32_e32  v33, s16, v17
  v_fmac_f32_e32 v33, s17, v18
  v_fmac_f32_e32 v33, s18, v19
  v_fmac_f32_e32 v33, s26, v23
  v_mul_f32_e32  v34, s19, v17
  v_fmac_f32_e32 v34, s20, v18
  v_fmac_f32_e32 v34, s21, v19
  v_fmac_f32_e32 v34, s27, v23
  v_mul_f32_e32  v35, s22, v17
  v_fmac_f32_e32 v35, s23, v18
  v_fmac_f32_e32 v35, s24, v19
  v_fmac_f32_e32 v35, s25, v23

  global_store_b128 v[4:5], v[24:27], off offset:0
  global_store_b128 v[4:5], v[28:31], off offset:16
  global_store_b128 v[4:5], v[32:35], off offset:32
.Lhc3wv_done:
  s_endpgm
.end_kernel
)ASM";

  // mul_mat_tiny_k_{f32,f16,bf16}: fast M-parallel matmul for tiny K (<=64), tiny N (<=16), large M!
  //   grid = { ceil(M/256), 1, ne2 }, wg = { 256, 1, 1 }, ZERO LDS, ZERO barriers!
  //   Fast K <= 4 path loads x[0..K-1] ONCE before the N loop (3x less DRAM traffic for 3-stream HC!).
  auto append_mul_mat_tiny_k = [&](const char * kname, int w_kind) {
      // w_kind: 0 = F32, 1 = F16, 2 = BF16
      const std::string pfx = std::string(".L") + kname + "_";
      s += "\n.kernel "; s += kname; s += "\n";
      s += R"ASM(  .workgroup_id x y z
  .vgprs 20
  .sgprs 36
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K, N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, M
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 8, v0            ; m = wg_x * 256 + tid
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(done

  ; Advance by wg_z (s4) if non-zero
  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no2
  s_mul_i32    s24, s4, s20
  s_mul_hi_u32 s25, s4, s20
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25
  s_mul_i32    s24, s4, s21
  s_mul_hi_u32 s25, s4, s21
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25
  s_mul_i32    s24, s4, s22
  s_mul_hi_u32 s25, s4, s22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
)ASM" + pfx + R"ASM(no2:

  ; x_ptr = src1 + m * nb11 -> v[2:3], dst_ptr = dst + m * nb1 -> v[4:5]
  v_mul_lo_u32      v6, v1, s17
  v_mul_hi_u32      v7, v1, s17
  v_add_co_u32      v2, vcc_lo, s10, v6
  v_add_co_ci_u32_e32 v3, vcc_lo, s11, v7, vcc_lo
  v_mul_lo_u32      v6, v1, s18
  v_mul_hi_u32      v7, v1, s18
  v_add_co_u32      v4, vcc_lo, s12, v6
  v_add_co_ci_u32_e32 v5, vcc_lo, s13, v7, vcc_lo

  ; Fast K <= 4 path: load x[0..K-1] ONCE into v[8:11] before N loop!
  s_cmp_le_u32 s14, 4
  s_cbranch_scc0 )ASM" + pfx + R"ASM(gen
  global_load_b32 v8, v[2:3], off offset:0
  s_cmp_ge_u32 s14, 2
  s_cbranch_scc0 )ASM" + pfx + R"ASM(xld_done
  global_load_b32 v9, v[2:3], off offset:4
  s_cmp_ge_u32 s14, 3
  s_cbranch_scc0 )ASM" + pfx + R"ASM(xld_done
  global_load_b32 v10, v[2:3], off offset:8
  s_cmp_ge_u32 s14, 4
  s_cbranch_scc0 )ASM" + pfx + R"ASM(xld_done
  global_load_b32 v11, v[2:3], off offset:12
)ASM" + pfx + R"ASM(xld_done:
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v17, 0
  s_mov_b32 s24, 0
)ASM" + pfx + R"ASM(fast_nlp:
  s_cmp_lt_u32 s24, s15
  s_cbranch_scc0 )ASM" + pfx + R"ASM(done
)ASM";
      if (w_kind == 0) {
          s += "  s_load_b32 s28, s[8:9], 0\n"
               "  s_cmp_ge_u32 s14, 2\n  s_cbranch_scc0 " + pfx + "fw_wt\n"
               "  s_load_b32 s29, s[8:9], 4\n"
               "  s_cmp_ge_u32 s14, 3\n  s_cbranch_scc0 " + pfx + "fw_wt\n"
               "  s_load_b32 s30, s[8:9], 8\n"
               "  s_cmp_ge_u32 s14, 4\n  s_cbranch_scc0 " + pfx + "fw_wt\n"
               "  s_load_b32 s31, s[8:9], 12\n"
               + pfx + "fw_wt:\n"
               "  s_waitcnt lgkmcnt(0)\n"
               "  v_mul_f32_e32 v12, s28, v8\n"
               "  s_cmp_ge_u32 s14, 2\n  s_cbranch_scc0 " + pfx + "fast_st\n"
               "  v_fmac_f32_e32 v12, s29, v9\n"
               "  s_cmp_ge_u32 s14, 3\n  s_cbranch_scc0 " + pfx + "fast_st\n"
               "  v_fmac_f32_e32 v12, s30, v10\n"
               "  s_cmp_ge_u32 s14, 4\n  s_cbranch_scc0 " + pfx + "fast_st\n"
               "  v_fmac_f32_e32 v12, s31, v11\n";
      } else {
          // F16/BF16: use global_load_u16 (safe for 2-byte aligned nb01 such as K=3 -> nb01=6!)
          const char * cvt0 = (w_kind == 1) ? "  v_cvt_f32_f16_e32 v13, v13\n" : "  v_lshlrev_b32_e32 v13, 16, v13\n";
          const char * cvt1 = (w_kind == 1) ? "  v_cvt_f32_f16_e32 v14, v14\n" : "  v_lshlrev_b32_e32 v14, 16, v14\n";
          const char * cvt2 = (w_kind == 1) ? "  v_cvt_f32_f16_e32 v15, v15\n" : "  v_lshlrev_b32_e32 v15, 16, v15\n";
          const char * cvt3 = (w_kind == 1) ? "  v_cvt_f32_f16_e32 v16, v16\n" : "  v_lshlrev_b32_e32 v16, 16, v16\n";
          s += "  global_load_u16 v13, v17, s[8:9] offset:0\n"
               "  s_cmp_ge_u32 s14, 2\n  s_cbranch_scc0 " + pfx + "fw_wt\n"
               "  global_load_u16 v14, v17, s[8:9] offset:2\n"
               "  s_cmp_ge_u32 s14, 3\n  s_cbranch_scc0 " + pfx + "fw_wt\n"
               "  global_load_u16 v15, v17, s[8:9] offset:4\n"
               "  s_cmp_ge_u32 s14, 4\n  s_cbranch_scc0 " + pfx + "fw_wt\n"
               "  global_load_u16 v16, v17, s[8:9] offset:6\n"
               + pfx + "fw_wt:\n"
               "  s_waitcnt vmcnt(0)\n"
               + std::string(cvt0) +
               "  v_mul_f32_e32 v12, v13, v8\n"
               "  s_cmp_ge_u32 s14, 2\n  s_cbranch_scc0 " + pfx + "fast_st\n"
               + std::string(cvt1) +
               "  v_fmac_f32_e32 v12, v14, v9\n"
               "  s_cmp_ge_u32 s14, 3\n  s_cbranch_scc0 " + pfx + "fast_st\n"
               + std::string(cvt2) +
               "  v_fmac_f32_e32 v12, v15, v10\n"
               "  s_cmp_ge_u32 s14, 4\n  s_cbranch_scc0 " + pfx + "fast_st\n"
               + std::string(cvt3) +
               "  v_fmac_f32_e32 v12, v16, v11\n";
      }
      s += pfx + R"ASM(fast_st:
  global_store_b32 v[4:5], v12, off
  v_add_co_u32      v4, vcc_lo, 4, v4
  v_add_co_ci_u32_e32 v5, vcc_lo, 0, v5, vcc_lo
  s_add_u32  s8, s8, s16
  s_addc_u32 s9, s9, 0
  s_add_u32  s24, s24, 1
  s_branch )ASM" + pfx + R"ASM(fast_nlp

)ASM" + pfx + R"ASM(gen:
  ; General K (5..64) x N (1..16) loop with 4-wide ILP loads
  s_mov_b32  s24, 0                       ; n = 0
)ASM" + pfx + R"ASM(nlp:
  s_cmp_lt_u32 s24, s15
  s_cbranch_scc0 )ASM" + pfx + R"ASM(done
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v6,  v2
  v_mov_b32_e32 v7,  v3
  s_mov_b32     s25, 0                    ; k = 0
)ASM" + pfx + R"ASM(k4:
  s_add_u32    s26, s25, 4
  s_cmp_le_u32 s26, s14
  s_cbranch_scc0 )ASM" + pfx + R"ASM(k1
)ASM";
      if (w_kind == 0) {
          s += "  s_lshl_b32   s27, s25, 2\n"
               "  s_load_b128  s[28:31], s[8:9], s27\n"
               "  global_load_b32 v8,  v[6:7], off offset:0\n"
               "  global_load_b32 v9,  v[6:7], off offset:4\n"
               "  global_load_b32 v10, v[6:7], off offset:8\n"
               "  global_load_b32 v11, v[6:7], off offset:12\n"
               "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
               "  v_fmac_f32_e32 v12, s28, v8\n"
               "  v_fmac_f32_e32 v12, s29, v9\n"
               "  v_fmac_f32_e32 v12, s30, v10\n"
               "  v_fmac_f32_e32 v12, s31, v11\n";
      } else {
          const char * cvt4 = (w_kind == 1)
              ? "  v_cvt_f32_f16_e32 v13, v13\n  v_cvt_f32_f16_e32 v14, v14\n  v_cvt_f32_f16_e32 v15, v15\n  v_cvt_f32_f16_e32 v16, v16\n"
              : "  v_lshlrev_b32_e32 v13, 16, v13\n  v_lshlrev_b32_e32 v14, 16, v14\n  v_lshlrev_b32_e32 v15, 16, v15\n  v_lshlrev_b32_e32 v16, 16, v16\n";
          s += "  s_lshl_b32   s27, s25, 1\n"
               "  v_mov_b32_e32 v17, s27\n"
               "  global_load_u16 v13, v17, s[8:9] offset:0\n"
               "  global_load_u16 v14, v17, s[8:9] offset:2\n"
               "  global_load_u16 v15, v17, s[8:9] offset:4\n"
               "  global_load_u16 v16, v17, s[8:9] offset:6\n"
               "  global_load_b32 v8,  v[6:7], off offset:0\n"
               "  global_load_b32 v9,  v[6:7], off offset:4\n"
               "  global_load_b32 v10, v[6:7], off offset:8\n"
               "  global_load_b32 v11, v[6:7], off offset:12\n"
               "  s_waitcnt vmcnt(0)\n"
               + std::string(cvt4) +
               "  v_fmac_f32_e32 v12, v13, v8\n"
               "  v_fmac_f32_e32 v12, v14, v9\n"
               "  v_fmac_f32_e32 v12, v15, v10\n"
               "  v_fmac_f32_e32 v12, v16, v11\n";
      }
      s += "  v_add_co_u32      v6, vcc_lo, 16, v6\n"
           "  v_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo\n"
           "  s_mov_b32    s25, s26\n"
           "  s_branch " + pfx + "k4\n"
           + pfx + "k1:\n"
           "  s_cmp_lt_u32 s25, s14\n"
           "  s_cbranch_scc0 " + pfx + "nst\n";
      if (w_kind == 0) {
          s += "  s_lshl_b32   s27, s25, 2\n"
               "  s_load_b32   s28, s[8:9], s27\n"
               "  global_load_b32 v8, v[6:7], off\n"
               "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
               "  v_fmac_f32_e32 v12, s28, v8\n";
      } else {
          const char * cvt1 = (w_kind == 1)
              ? "  v_cvt_f32_f16_e32 v13, v13\n"
              : "  v_lshlrev_b32_e32 v13, 16, v13\n";
          s += "  s_lshl_b32   s27, s25, 1\n"
               "  v_mov_b32_e32 v17, s27\n"
               "  global_load_u16 v13, v17, s[8:9] offset:0\n"
               "  global_load_b32 v8,  v[6:7], off\n"
               "  s_waitcnt vmcnt(0)\n"
               + std::string(cvt1) +
               "  v_fmac_f32_e32 v12, v13, v8\n";
      }
      s += "  v_add_co_u32      v6, vcc_lo, 4, v6\n"
           "  v_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo\n"
           "  s_add_u32    s25, s25, 1\n"
           "  s_branch " + pfx + "k1\n"
           + pfx + "nst:\n"
           "  global_store_b32 v[4:5], v12, off\n"
           "  v_add_co_u32      v4, vcc_lo, 4, v4\n"
           "  v_add_co_ci_u32_e32 v5, vcc_lo, 0, v5, vcc_lo\n"
           "  s_add_u32  s8, s8, s16\n"
           "  s_addc_u32 s9, s9, 0\n"
           "  s_add_u32  s24, s24, 1\n"
           "  s_branch " + pfx + "nlp\n"
           + pfx + "done:\n"
           "  s_endpgm\n.end_kernel\n";
  };
  append_mul_mat_tiny_k("mul_mat_tiny_k_f32",  0);
  append_mul_mat_tiny_k("mul_mat_tiny_k_f16",  1);
  append_mul_mat_tiny_k("mul_mat_tiny_k_bf16", 2);

    s += R"ASM(
.kernel repeat_row_bcast_f32
  .workgroup_id x
  .vgprs 8
  .sgprs 20
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_ne0, src_ne0, src_ne1(==dst_ne1), nb00
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb01, nb0, nb1, unused (dispatch requires 4-byte F32/I32)
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32 v1, s2, 8, v0            ; r = wg_x * 256 + tid
  v_cmp_gt_u32_e32 vcc_lo, s10, v1        ; r < dst_ne1
  s_and_saveexec_b32 s16, vcc_lo
  s_cbranch_execz .Lrbc_done

  v_mul_lo_u32      v2, v1, s12           ; r * nb01
  v_mul_hi_u32      v3, v1, s12
  v_add_co_u32      v2, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo
  global_load_b32   v4, v[2:3], off

  v_mul_lo_u32      v5, v1, s14           ; r * nb1
  v_mul_hi_u32      v6, v1, s14
  v_add_co_u32      v5, vcc_lo, s6, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, s7, v6, vcc_lo
  s_waitcnt vmcnt(0)

  s_mov_b32 s17, 0
.Lrbc_lp:
  s_cmp_lt_u32 s17, s8
  s_cbranch_scc0 .Lrbc_done
  global_store_b32  v[5:6], v4, off
  v_add_co_u32      v5, vcc_lo, 4, v5
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  s_add_u32 s17, s17, 1
  s_branch .Lrbc_lp
.Lrbc_done:
  s_endpgm
.end_kernel
)ASM";

    s += R"ASM(
.kernel tp_allreduce_f32
  .workgroup_id x
  .vgprs 32
  .sgprs 44
  .lds 16
  .kernarg_size 56
  .max_workgroup_size 256
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b64  s[16:17], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)

  ; s18 = n4 = n >> 2
  s_lshr_b32 s18, s12, 2
  ; stage_va = pay_va + (uint64_t)(slot * 2 * cap_bytes) -> s[20:21]
  s_lshl_b32   s19, s16, 1
  s_mul_i32    s24, s19, s13
  s_mul_hi_u32 s25, s19, s13
  s_add_u32    s20, s10, s24
  s_addc_u32   s21, s11, s25
  ; res_va = stage_va + cap_bytes -> s[22:23]
  s_add_u32    s22, s20, s13
  s_addc_u32   s23, s21, 0

  ; Dispatch by mode (s17): 0=fused, 1=copy_in, 2=pub_wait, 3=copy_out, 4=publish, 5=wait, 6=fused_publish, 7=fused_wait, 8=fused_f16
  s_cmp_eq_u32 s17, 1
  s_cbranch_scc1 .Ltpar_mode1
  s_cmp_eq_u32 s17, 3
  s_cbranch_scc1 .Ltpar_mode3
  s_cmp_eq_u32 s17, 4
  s_cbranch_scc1 .Ltpar_mode4
  s_cmp_eq_u32 s17, 5
  s_cbranch_scc1 .Ltpar_mode5
  s_cmp_eq_u32 s17, 6
  s_cbranch_scc1 .Ltpar_mode6
  s_cmp_eq_u32 s17, 7
  s_cbranch_scc1 .Ltpar_mode5
  s_cmp_eq_u32 s17, 8
  s_cbranch_scc1 .Ltpar_mode8

  ; --- Mode 0 (fused) and Mode 2 (pub+wait) ---
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc0 .Ltpar_m02_pub

  ; Mode 0 step 1: copy src -> stage_va (1 WG, stride 256 vec4)
  v_mov_b32_e32 v1, v0
.Ltpar_m0_cin:
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m0_cin_done
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[20:21] glc slc
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m0_cin
.Ltpar_m0_cin_done:
  s_mov_b32 exec_lo, s28

.Ltpar_m02_pub:
  s_waitcnt_vscnt null, 0
  s_barrier

  ; Thread 0 publishes request and spins on hdr.res_seq (+64)
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m02_after_t0

  v_mov_b32_e32 v1, 0
  global_load_b32 v2, v1, s[8:9] glc slc           ; old pub_seq (+0)
  global_load_b32 v3, v1, s[8:9] offset:128 glc slc ; old err (+128)
  s_waitcnt vmcnt(0)
  v_add_nc_u32_e32 v2, 1, v2                        ; v2 = seq
  v_and_b32_e32    v4, 3, v2                        ; seq & 3
  v_mul_lo_u32     v4, v4, 12                       ; 12 * (seq & 3)
  v_add_nc_u32_e32 v4, 16, v4                       ; e_off = 16 + 12 * (seq & 3)
  v_mov_b32_e32    v5, s12                          ; n
  v_mov_b32_e32    v6, s15                          ; site
  s_mov_b32        s26, 0x80000000                  ; fused F32 marker
  s_mov_b32        s27, 0xC0000000                  ; fused F16 marker (mode 8)
  s_cmp_eq_u32     s17, 8
  s_cselect_b32    s26, s27, s26
  v_mov_b32_e32    v7, s26
  global_store_b32 v1, v5, s[8:9] offset:4 glc slc  ; hdr.pub_n
  global_store_b32 v1, v6, s[8:9] offset:8 glc slc  ; hdr.pub_site
  global_store_b32 v4, v5, s[8:9] offset:0 glc slc  ; ring[e].n
  global_store_b32 v4, v6, s[8:9] offset:4 glc slc  ; ring[e].site
  global_store_b32 v4, v7, s[8:9] offset:8 glc slc  ; ring[e].slotw = 0x80000000
  s_waitcnt_vscnt null, 0
  ; Release-publish pub_seq (+0)
  global_store_b32 v1, v2, s[8:9] offset:0 glc slc
  s_waitcnt_vscnt null, 0

  ; Bounded spin on res_seq (+64)
  v_readfirstlane_b32 s29, v2                       ; s29 = seq
  v_readfirstlane_b32 s30, v3                       ; s30 = old_err
  s_mov_b32 s31, 0                                  ; ok = 0
  s_mov_b32 s32, 0                                  ; spins = 0
  s_cmp_lg_u32 s30, 0
  s_cbranch_scc0 .Ltpar_m02_spin
  s_mov_b32 s31, 2                                  ; failed_before -> ok = 2
  s_branch .Ltpar_m02_spin_done

.Ltpar_m02_spin:
  s_cmp_lt_u32 s32, s14
  s_cbranch_scc0 .Ltpar_m02_spin_done
  global_load_b32 v8, v1, s[8:9] offset:64 glc slc  ; hdr.res_seq
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s33, v8
  s_cmp_eq_u32 s33, s29
  s_cbranch_scc1 .Ltpar_m02_hit
  s_cmp_eq_u32 s33, 0xFFFFFFFF
  s_cbranch_scc1 .Ltpar_m02_fail
  s_add_u32 s32, s32, 1
  s_branch .Ltpar_m02_spin
.Ltpar_m02_hit:
  s_mov_b32 s31, 1
  s_branch .Ltpar_m02_spin_done
.Ltpar_m02_fail:
  s_mov_b32 s31, 2
.Ltpar_m02_spin_done:
  ; Update err (+128) only if not previously failed (or timeout on ok == 0)
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc0 .Ltpar_m02_chk2
  s_cmp_lg_u32 s30, 0
  s_cbranch_scc1 .Ltpar_m02_wmeta
  v_mov_b32_e32 v9, 1
  global_store_b32 v1, v9, s[8:9] offset:128 glc slc
  s_branch .Ltpar_m02_wmeta
.Ltpar_m02_chk2:
  s_cmp_eq_u32 s31, 2
  s_cbranch_scc0 .Ltpar_m02_wmeta
  s_cmp_lg_u32 s30, 0
  s_cbranch_scc1 .Ltpar_m02_wmeta
  v_mov_b32_e32 v9, 2
  global_store_b32 v1, v9, s[8:9] offset:128 glc slc
.Ltpar_m02_wmeta:
  v_mov_b32_e32 v9, s31
  v_mov_b32_e32 v10, s32
  global_store_b32 v1, v9,  s[8:9] offset:132 glc slc ; hdr.reserved = ok
  global_store_b32 v1, v10, s[8:9] offset:136 glc slc ; hdr.waits = spins
  ds_store_b32     v1, v9
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0

.Ltpar_m02_after_t0:
  s_mov_b32 exec_lo, s28
  s_barrier

  s_cmp_eq_u32 s17, 2
  s_cbranch_scc1 .Ltpar_done

  ; Mode 0 / Mode 7 step 2: copy res_va (if ok == 1) or src_va (if failed) -> dst_va
.Ltpar_m0_cout_entry:
  v_mov_b32_e32 v1, 0
  ds_load_b32   v2, v1
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s31, v2
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltpar_m0_fb
  s_cmp_eq_u32 s17, 8
  s_cbranch_scc1 .Ltpar_m8_cout

  v_mov_b32_e32 v1, v0
.Ltpar_m0_cout:
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m0_cout_done
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[22:23] glc slc
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[6:7]
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m0_cout
.Ltpar_m0_cout_done:
  s_mov_b32 exec_lo, s28
  s_waitcnt_vscnt null, 0
  s_endpgm

.Ltpar_m0_fb:
  v_mov_b32_e32 v1, v0
.Ltpar_m0_fb_lp:
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m0_fb_done
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[6:7]
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m0_fb_lp
.Ltpar_m0_fb_done:
  s_mov_b32 exec_lo, s28
  s_waitcnt_vscnt null, 0
  s_endpgm

  ; --- Mode 1: multi-WG copy src -> stage_va (1024 vec4 / WG) ---
.Ltpar_mode1:
  s_lshl_b32 s24, s2, 10                            ; base = wg_x * 1024
  s_add_u32  s25, s24, 1024
  s_min_u32  s25, s25, s18                          ; end = min(base + 1024, n4)
  v_add_nc_u32_e32 v1, s24, v0
.Ltpar_m1_lp:
  v_cmp_gt_u32_e32 vcc_lo, s25, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m1_done
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[20:21] glc slc
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m1_lp
.Ltpar_m1_done:
  s_mov_b32 exec_lo, s28
  s_waitcnt_vscnt null, 0
  s_endpgm

  ; --- Mode 3: multi-WG copy res_va (if hdr.reserved == 1) or src_va -> dst_va ---
.Ltpar_mode3:
  v_mov_b32_e32 v1, 0
  global_load_b32 v2, v1, s[8:9] offset:132 glc slc ; hdr.reserved
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s31, v2
  s_lshl_b32 s24, s2, 10
  s_add_u32  s25, s24, 1024
  s_min_u32  s25, s25, s18
  s_cmp_eq_u32 s31, 1
  s_cbranch_scc0 .Ltpar_m3_fb
  v_add_nc_u32_e32 v1, s24, v0
.Ltpar_m3_lp:
  v_cmp_gt_u32_e32 vcc_lo, s25, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m3_done
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[22:23] glc slc
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[6:7]
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m3_lp
.Ltpar_m3_fb:
  v_add_nc_u32_e32 v1, s24, v0
.Ltpar_m3_fblp:
  v_cmp_gt_u32_e32 vcc_lo, s25, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m3_done
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[6:7]
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m3_fblp
.Ltpar_m3_done:
  s_mov_b32 exec_lo, s28
  s_waitcnt_vscnt null, 0
  s_endpgm

  ; --- Mode 6: fused copy_in + split PUBLISH (1 WG) ---
.Ltpar_mode6:
  v_mov_b32_e32 v1, v0
.Ltpar_m6_cin:
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m6_cin_done
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[20:21] glc slc
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m6_cin
.Ltpar_m6_cin_done:
  s_mov_b32 exec_lo, s28
  s_waitcnt_vscnt null, 0
  s_barrier

  ; --- Mode 4: split PUBLISH (1 WG, thread 0 only) ---
.Ltpar_mode4:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_done
  v_mov_b32_e32 v1, 0
  s_lshl_b32 s24, s16, 2
  s_add_u32  s24, s24, 144                          ; pub_cnt[slot] offset
  v_mov_b32_e32 v3, s24
  global_load_b32 v2, v1, s[8:9] glc slc            ; pub_seq
  global_load_b32 v4, v3, s[8:9] glc slc            ; pub_cnt[slot]
  s_waitcnt vmcnt(0)
  v_add_nc_u32_e32 v2, 1, v2
  v_add_nc_u32_e32 v4, 1, v4
  global_store_b32 v3, v4, s[8:9] glc slc
  v_and_b32_e32    v5, 3, v2
  v_mul_lo_u32     v5, v5, 12
  v_add_nc_u32_e32 v5, 16, v5
  v_mov_b32_e32    v6, s12
  v_mov_b32_e32    v7, s15
  v_mov_b32_e32    v8, s16
  global_store_b32 v5, v6, s[8:9] offset:0 glc slc
  global_store_b32 v5, v7, s[8:9] offset:4 glc slc
  global_store_b32 v5, v8, s[8:9] offset:8 glc slc
  global_store_b32 v1, v6, s[8:9] offset:4 glc slc
  global_store_b32 v1, v7, s[8:9] offset:8 glc slc
  s_waitcnt_vscnt null, 0
  global_store_b32 v1, v2, s[8:9] offset:0 glc slc
  v_mov_b32_e32    v9, 0x3f800000
  global_store_b32 v1, v9, s[6:7]                   ; dst[0] = 1.0f ticket
  s_waitcnt_vscnt null, 0
  s_endpgm

  ; --- Mode 5 / Mode 7: split WAIT (1 WG, thread 0 spins; Mode 7 fuses copy_out) ---
.Ltpar_mode5:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m5_after_t0
  v_mov_b32_e32 v1, 0
  s_lshl_b32 s24, s16, 2
  s_add_u32  s25, s24, 144                          ; pub_cnt[slot] offset
  s_add_u32  s26, s24, 80                           ; res_done[slot] offset
  v_mov_b32_e32 v2, s25
  v_mov_b32_e32 v3, s26
  global_load_b32 v4, v2, s[8:9] glc slc            ; target = pub_cnt[slot]
  global_load_b32 v5, v1, s[8:9] offset:128 glc slc ; old_err
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s29, v4
  v_readfirstlane_b32 s30, v5
  s_mov_b32 s31, 0
  s_mov_b32 s32, 0
  s_cmp_lg_u32 s30, 0
  s_cbranch_scc0 .Ltpar_m5_spin
  s_mov_b32 s31, 2
  s_branch .Ltpar_m5_done
.Ltpar_m5_spin:
  s_cmp_lt_u32 s32, s14
  s_cbranch_scc0 .Ltpar_m5_done
  global_load_b32 v6, v3, s[8:9] glc slc            ; res_done[slot]
  global_load_b32 v7, v1, s[8:9] offset:64 glc slc  ; res_seq
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s33, v6
  v_readfirstlane_b32 s34, v7
  s_cmp_eq_u32 s33, s29
  s_cbranch_scc1 .Ltpar_m5_hit
  s_cmp_eq_u32 s34, 0xFFFFFFFF
  s_cbranch_scc1 .Ltpar_m5_fail
  s_add_u32 s32, s32, 1
  s_branch .Ltpar_m5_spin
.Ltpar_m5_hit:
  s_mov_b32 s31, 1
  s_branch .Ltpar_m5_done
.Ltpar_m5_fail:
  s_mov_b32 s31, 2
.Ltpar_m5_done:
  s_cmp_lg_u32 s30, 0
  s_cbranch_scc1 .Ltpar_m5_wmeta
  s_cmp_eq_u32 s31, 0
  s_cbranch_scc0 .Ltpar_m5_chk2
  v_mov_b32_e32 v8, 1
  global_store_b32 v1, v8, s[8:9] offset:128 glc slc
  s_branch .Ltpar_m5_wmeta
.Ltpar_m5_chk2:
  s_cmp_eq_u32 s31, 2
  s_cbranch_scc0 .Ltpar_m5_wmeta
  v_mov_b32_e32 v8, 2
  global_store_b32 v1, v8, s[8:9] offset:128 glc slc
.Ltpar_m5_wmeta:
  v_mov_b32_e32 v8, s31
  v_mov_b32_e32 v9, s32
  global_store_b32 v1, v8, s[8:9] offset:132 glc slc
  global_store_b32 v1, v9, s[8:9] offset:136 glc slc
  ds_store_b32     v1, v8
  s_waitcnt lgkmcnt(0)
  s_waitcnt_vscnt null, 0

.Ltpar_m5_after_t0:
  s_mov_b32 exec_lo, s28
  s_cmp_eq_u32 s17, 7
  s_cbranch_scc0 .Ltpar_done
  s_barrier
  s_branch .Ltpar_m0_cout_entry

  ; --- Mode 8: fused F32->F16 copy_in + pub + wait + F16->F32 copy_out (1 WG, 4x pipelined) ---
.Ltpar_mode8:
  s_and_b32 s24, s18, 0xfffffc00                    ; n4_blk = n4 & ~1023 (4x256 vec4s = 4096 floats/iter)
  s_mov_b32 s25, 0
.Ltpar_m8_cin4:
  s_cmp_lt_u32 s25, s24
  s_cbranch_scc0 .Ltpar_m8_cin_tail_init
  v_add_nc_u32_e32  v1,  s25,  v0
  v_lshlrev_b32_e32 v2,  4,    v1                   ; src off 0
  v_add_nc_u32_e32  v24, 4096, v2                   ; src off 1
  v_add_nc_u32_e32  v25, 8192, v2                   ; src off 2
  v_add_nc_u32_e32  v26, 12288, v2                  ; src off 3
  v_lshlrev_b32_e32 v3,  3,    v1                   ; stage off 0 (+2048 for 1)
  v_add_nc_u32_e32  v27, 4096, v3                   ; stage off 2 (+2048 for 3)
  global_load_b128  v[4:7],   v2,  s[4:5]
  global_load_b128  v[12:15], v24, s[4:5]
  global_load_b128  v[16:19], v25, s[4:5]
  global_load_b128  v[20:23], v26, s[4:5]
  s_waitcnt vmcnt(3)
  v_cvt_pkrtz_f16_f32_e32 v8, v4, v5
  v_cvt_pkrtz_f16_f32_e32 v9, v6, v7
  global_store_b64  v3, v[8:9], s[20:21] glc slc
  s_waitcnt vmcnt(2)
  v_cvt_pkrtz_f16_f32_e32 v8, v12, v13
  v_cvt_pkrtz_f16_f32_e32 v9, v14, v15
  global_store_b64  v3, v[8:9], s[20:21] offset:2048 glc slc
  s_waitcnt vmcnt(1)
  v_cvt_pkrtz_f16_f32_e32 v8, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v9, v18, v19
  global_store_b64  v27, v[8:9], s[20:21] glc slc
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v8, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v9, v22, v23
  global_store_b64  v27, v[8:9], s[20:21] offset:2048 glc slc
  s_add_u32 s25, s25, 1024
  s_branch .Ltpar_m8_cin4
.Ltpar_m8_cin_tail_init:
  v_add_nc_u32_e32 v1, s24, v0
.Ltpar_m8_cin:
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m8_cin_done
  v_lshlrev_b32_e32 v2, 4, v1
  v_lshlrev_b32_e32 v3, 3, v1
  global_load_b128  v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v8, v4, v5
  v_cvt_pkrtz_f16_f32_e32 v9, v6, v7
  global_store_b64  v3, v[8:9], s[20:21] glc slc
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m8_cin
.Ltpar_m8_cin_done:
  s_mov_b32 exec_lo, s28
  s_branch .Ltpar_m02_pub

.Ltpar_m8_cout:
  s_and_b32 s24, s18, 0xfffffc00
  s_mov_b32 s25, 0
.Ltpar_m8_cout4:
  s_cmp_lt_u32 s25, s24
  s_cbranch_scc0 .Ltpar_m8_cout_tail_init
  v_add_nc_u32_e32  v1,  s25,   v0
  v_lshlrev_b32_e32 v3,  3,     v1
  v_add_nc_u32_e32  v27, 4096,  v3
  v_lshlrev_b32_e32 v2,  4,     v1
  v_add_nc_u32_e32  v24, 4096,  v2
  v_add_nc_u32_e32  v25, 8192,  v2
  v_add_nc_u32_e32  v26, 12288, v2
  global_load_b64   v[8:9],   v3,  s[22:23] glc slc
  global_load_b64   v[12:13], v3,  s[22:23] offset:2048 glc slc
  global_load_b64   v[14:15], v27, s[22:23] glc slc
  global_load_b64   v[16:17], v27, s[22:23] offset:2048 glc slc
  s_waitcnt vmcnt(3)
  v_cvt_f32_f16_e32 v4, v8
  v_lshrrev_b32_e32 v10, 16, v8
  v_cvt_f32_f16_e32 v5, v10
  v_cvt_f32_f16_e32 v6, v9
  v_lshrrev_b32_e32 v11, 16, v9
  v_cvt_f32_f16_e32 v7, v11
  global_store_b128 v2, v[4:7], s[6:7]
  s_waitcnt vmcnt(2)
  v_cvt_f32_f16_e32 v4, v12
  v_lshrrev_b32_e32 v10, 16, v12
  v_cvt_f32_f16_e32 v5, v10
  v_cvt_f32_f16_e32 v6, v13
  v_lshrrev_b32_e32 v11, 16, v13
  v_cvt_f32_f16_e32 v7, v11
  global_store_b128 v24, v[4:7], s[6:7]
  s_waitcnt vmcnt(1)
  v_cvt_f32_f16_e32 v4, v14
  v_lshrrev_b32_e32 v10, 16, v14
  v_cvt_f32_f16_e32 v5, v10
  v_cvt_f32_f16_e32 v6, v15
  v_lshrrev_b32_e32 v11, 16, v15
  v_cvt_f32_f16_e32 v7, v11
  global_store_b128 v25, v[4:7], s[6:7]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v16
  v_lshrrev_b32_e32 v10, 16, v16
  v_cvt_f32_f16_e32 v5, v10
  v_cvt_f32_f16_e32 v6, v17
  v_lshrrev_b32_e32 v11, 16, v17
  v_cvt_f32_f16_e32 v7, v11
  global_store_b128 v26, v[4:7], s[6:7]
  s_add_u32 s25, s25, 1024
  s_branch .Ltpar_m8_cout4
.Ltpar_m8_cout_tail_init:
  v_add_nc_u32_e32 v1, s24, v0
.Ltpar_m8_cout_lp:
  v_cmp_gt_u32_e32 vcc_lo, s18, v1
  s_and_saveexec_b32 s28, vcc_lo
  s_cbranch_execz .Ltpar_m8_cout_done
  v_lshlrev_b32_e32 v3, 3, v1
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b64   v[8:9], v3, s[22:23] glc slc
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v8
  v_lshrrev_b32_e32 v10, 16, v8
  v_cvt_f32_f16_e32 v5, v10
  v_cvt_f32_f16_e32 v6, v9
  v_lshrrev_b32_e32 v11, 16, v9
  v_cvt_f32_f16_e32 v7, v11
  global_store_b128 v2, v[4:7], s[6:7]
  s_mov_b32 exec_lo, s28
  v_add_nc_u32_e32 v1, 256, v1
  s_branch .Ltpar_m8_cout_lp
.Ltpar_m8_cout_done:
  s_mov_b32 exec_lo, s28
  s_waitcnt_vscnt null, 0
  s_endpgm

.Ltpar_done:
  s_endpgm
.end_kernel

; =============================================================================
; relu_sqr_f32: Vectorized float4 fused RELU(x)^2 [or RELU(limit*tanh(x/limit))^2]
;   grid = { div_ceil(n, 256), 1, 1 }, wg = { 64, 1, 1 }
; =============================================================================
.kernel relu_sqr_f32
  .workgroup_id x
  .vgprs 12
  .sgprs 20
  .kernarg_size 32
  .max_workgroup_size 64
  .arg by_value 0 32

  s_load_b128 s[4:7],  s[0:1], 0x0        ; src_va, dst_va
  s_load_b128 s[8:11], s[0:1], 0x10       ; n(8), neg2_l2e_inv_lim(9), limit(10), pad(11)
  v_lshl_add_u32 v1, s2, 6, v0            ; vec4_idx = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v2, 2, v1             ; elem0 = vec4_idx * 4
  v_add_nc_u32_e32  v3, 4, v2
  v_cmp_ge_u32_e32  vcc_lo, s8, v3        ; elem0 + 4 <= n (fast b128 path)
  s_and_saveexec_b32 s12, vcc_lo
  s_cbranch_execz .Lrsq_tail
  v_lshlrev_b32_e32 v4, 4, v1             ; byte_off = vec4_idx * 16
  global_load_b128  v[5:8], v4, s[4:5]
  s_waitcnt vmcnt(0)
  v_max_f32_e32 v5, 0, v5
  v_max_f32_e32 v6, 0, v6
  v_max_f32_e32 v7, 0, v7
  v_max_f32_e32 v8, 0, v8
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc1 .Lrsq_vec_sq
  ; Fused tanh clamp for x >= 0: y = limit * (1 - exp(-2*x/lim)) / (1 + exp(-2*x/lim))
  v_mul_f32_e32 v9,  s9, v5
  v_exp_f32_e32 v9,  v9
  v_sub_f32_e32 v10, 0x3f800000, v9
  v_add_f32_e32 v9,  0x3f800000, v9
  v_rcp_f32_e32 v9,  v9
  v_mul_f32_e32 v5,  v10, v9
  v_mul_f32_e32 v5,  s10, v5

  v_mul_f32_e32 v9,  s9, v6
  v_exp_f32_e32 v9,  v9
  v_sub_f32_e32 v10, 0x3f800000, v9
  v_add_f32_e32 v9,  0x3f800000, v9
  v_rcp_f32_e32 v9,  v9
  v_mul_f32_e32 v6,  v10, v9
  v_mul_f32_e32 v6,  s10, v6

  v_mul_f32_e32 v9,  s9, v7
  v_exp_f32_e32 v9,  v9
  v_sub_f32_e32 v10, 0x3f800000, v9
  v_add_f32_e32 v9,  0x3f800000, v9
  v_rcp_f32_e32 v9,  v9
  v_mul_f32_e32 v7,  v10, v9
  v_mul_f32_e32 v7,  s10, v7

  v_mul_f32_e32 v9,  s9, v8
  v_exp_f32_e32 v9,  v9
  v_sub_f32_e32 v10, 0x3f800000, v9
  v_add_f32_e32 v9,  0x3f800000, v9
  v_rcp_f32_e32 v9,  v9
  v_mul_f32_e32 v8,  v10, v9
  v_mul_f32_e32 v8,  s10, v8
.Lrsq_vec_sq:
  v_mul_f32_e32 v5, v5, v5
  v_mul_f32_e32 v6, v6, v6
  v_mul_f32_e32 v7, v7, v7
  v_mul_f32_e32 v8, v8, v8
  global_store_b128 v4, v[5:8], s[6:7]
.Lrsq_tail:
  s_xor_b32 exec_lo, s12, exec_lo
  v_cmp_gt_u32_e32 vcc_lo, s8, v2         ; elem0 < n (tail 1..3 elems)
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Lrsq_done
.Lrsq_tlp:
  v_lshlrev_b32_e32 v4, 2, v2
  global_load_b32 v5, v4, s[4:5]
  s_waitcnt vmcnt(0)
  v_max_f32_e32 v5, 0, v5
  s_cmp_eq_u32 s10, 0
  s_cbranch_scc1 .Lrsq_t_sq
  v_mul_f32_e32 v9,  s9, v5
  v_exp_f32_e32 v9,  v9
  v_sub_f32_e32 v10, 0x3f800000, v9
  v_add_f32_e32 v9,  0x3f800000, v9
  v_rcp_f32_e32 v9,  v9
  v_mul_f32_e32 v5,  v10, v9
  v_mul_f32_e32 v5,  s10, v5
.Lrsq_t_sq:
  v_mul_f32_e32 v5, v5, v5
  global_store_b32 v4, v5, s[6:7]
  v_add_nc_u32_e32 v2, 1, v2
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execnz .Lrsq_tlp
.Lrsq_done:
  s_endpgm
.end_kernel
)ASM";

  // =========================================================================
  // rms_norm_w256_f32: 256-thread (8-wave) b128-vectorized RMSNorm (ka_rms_norm_t, 48 B)
  //   grid = { ne1, ne2, ne3 }, wg = { 256, 1, 1 }, lds = 32
  //   Single-pass register-cached path for (ne0 & 3)==0 && ne0 <= 8192 (ZERO Pass-2 reads!)
  //   + 2-pass 2x-prefetched fallback for arbitrary ne0 > 8192 or unaligned tail.
  // =========================================================================
  s += R"ASM(
.kernel rms_norm_w256_f32
  .workgroup_id x y z
  .vgprs 56
  .sgprs 32
  .lds 32
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_mov_b32   s22, s4                     ; save wg_z (i3) before loading s[4:7]
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0, nb01, nb1, eps
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb02, nb2, nb03, nb3
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s12, s22, s18
  s_mul_hi_u32 s13, s22, s18
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s3, s16
  s_mul_hi_u32 s13, s3, s16
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s2, s9
  s_mul_hi_u32 s13, s2, s9
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13

  s_mul_i32    s12, s22, s19
  s_mul_hi_u32 s13, s22, s19
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s3, s17
  s_mul_hi_u32 s13, s3, s17
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s2, s10
  s_mul_hi_u32 s13, s2, s10
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13

  s_lshr_b32    s18, s8, 2                ; n_vec4 = ne0 >> 2
  s_and_b32     s20, s8, 3                ; tail = ne0 & 3
  v_mov_b32_e32 v1, 0                     ; sum_sq = 0
  s_mov_b32     s21, 0                    ; 0 = 2-pass, 1 = single-pass

  s_cmp_eq_u32  s20, 0
  s_cbranch_scc0 .Lrw256_p1_2pass
  s_cmp_le_u32  s18, 2048
  s_cbranch_scc0 .Lrw256_p1_2pass
  s_mov_b32     s21, 1                    ; single-pass register-cached!
  v_mov_b32_e32 v2, v0                    ; idx = tid
  v_lshlrev_b32_e32 v3, 4, v0             ; byte_off = tid * 16
)ASM";
  for (int c = 0; c < 8; ++c) {
      char cb[512];
      std::snprintf(cb, sizeof(cb),
          "  s_cmp_gt_u32 s18, %d\n"
          "  s_cbranch_scc0 .Lrw256_sp_wt\n"
          "  v_cmp_gt_u32_e32 vcc_lo, s18, v2\n"
          "  s_and_saveexec_b32 s15, vcc_lo\n"
          "  s_cbranch_execz .Lrw256_sp_ld%d\n"
          "  global_load_b128 v[%d:%d], v3, s[4:5]\n"
          ".Lrw256_sp_ld%d:\n"
          "  s_mov_b32 exec_lo, s15\n"
          "%s",
          c * 256, c, 16 + c * 4, 19 + c * 4, c,
          (c < 7) ? "  v_add_nc_u32_e32 v2, 256, v2\n  v_add_nc_u32_e32 v3, 4096, v3\n" : "");
      s += cb;
  }
  s += ".Lrw256_sp_wt:\n  s_waitcnt vmcnt(0)\n  v_mov_b32_e32 v2, v0\n";
  for (int c = 0; c < 8; ++c) {
      char cb[512];
      const int vr = 16 + c * 4;
      std::snprintf(cb, sizeof(cb),
          "  s_cmp_gt_u32 s18, %d\n"
          "  s_cbranch_scc0 .Lrw256_red\n"
          "  v_cmp_gt_u32_e32 vcc_lo, s18, v2\n"
          "  s_and_saveexec_b32 s15, vcc_lo\n"
          "  v_fmac_f32_e32 v1, v%d, v%d\n"
          "  v_fmac_f32_e32 v1, v%d, v%d\n"
          "  v_fmac_f32_e32 v1, v%d, v%d\n"
          "  v_fmac_f32_e32 v1, v%d, v%d\n"
          "  s_mov_b32 exec_lo, s15\n"
          "%s",
          c * 256, vr, vr, vr + 1, vr + 1, vr + 2, vr + 2, vr + 3, vr + 3,
          (c < 7) ? "  v_add_nc_u32_e32 v2, 256, v2\n" : "");
      s += cb;
  }
  s += R"ASM(  s_branch .Lrw256_red

.Lrw256_p1_2pass:
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Lrw256_p1_lp:
  s_cmp_lt_u32  s14, s18
  s_cbranch_scc0 .Lrw256_p1_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrw256_p1_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
.Lrw256_p1_n:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s14, s14, 256
  s_branch .Lrw256_p1_lp

.Lrw256_p1_tail:
  s_lshl_b32 s24, s18, 2                  ; vec_end = n_vec4 * 4
  s_cmp_lt_u32 s24, s8
  s_cbranch_scc0 .Lrw256_red
  v_add_nc_u32_e32 v2, s24, v0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrw256_p1_td
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
.Lrw256_p1_td:
  s_mov_b32 exec_lo, s15

.Lrw256_red:
  ; Intra-wave32 butterfly reduction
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

  ; Cross-wave combine (8 waves -> 32 bytes LDS, 1 barrier)
  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrw256_rskip
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lrw256_rskip:
  s_mov_b32 exec_lo, s15
  s_barrier

  v_mov_b32_e32 v13, 0
  ds_load_b128  v[4:7],  v13 offset:0
  ds_load_b128  v[8:11], v13 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v1, v4, v8                ; total sum_sq
  v_cvt_f32_u32_e32 v8, s8                ; (float)ne0
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v1, v1, v8                ; mean_sq
  v_add_f32_e32 v1, s11, v1               ; mean_sq + eps
  v_sqrt_f32_e32 v1, v1
  v_rcp_f32_e32 v9, v1                    ; inv_rms

  s_cmp_eq_u32 s21, 1
  s_cbranch_scc0 .Lrw256_p2_2pass
  v_mov_b32_e32 v2, v0
  v_lshlrev_b32_e32 v3, 4, v0
)ASM";
  for (int c = 0; c < 8; ++c) {
      char cb[512];
      const int vr = 16 + c * 4;
      std::snprintf(cb, sizeof(cb),
          "  s_cmp_gt_u32 s18, %d\n"
          "  s_cbranch_scc0 .Lrw256_done\n"
          "  v_cmp_gt_u32_e32 vcc_lo, s18, v2\n"
          "  s_and_saveexec_b32 s15, vcc_lo\n"
          "  s_cbranch_execz .Lrw256_sp_st%d\n"
          "  v_mul_f32_e32 v%d, v%d, v9\n"
          "  v_mul_f32_e32 v%d, v%d, v9\n"
          "  v_mul_f32_e32 v%d, v%d, v9\n"
          "  v_mul_f32_e32 v%d, v%d, v9\n"
          "  global_store_b128 v3, v[%d:%d], s[6:7]\n"
          ".Lrw256_sp_st%d:\n"
          "  s_mov_b32 exec_lo, s15\n"
          "%s",
          c * 256, c, vr, vr, vr + 1, vr + 1, vr + 2, vr + 2, vr + 3, vr + 3,
          vr, vr + 3, c,
          (c < 7) ? "  v_add_nc_u32_e32 v2, 256, v2\n  v_add_nc_u32_e32 v3, 4096, v3\n" : "");
      s += cb;
  }
  s += R"ASM(  s_branch .Lrw256_done

.Lrw256_p2_2pass:
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Lrw256_p2_lp:
  s_cmp_lt_u32  s14, s18
  s_cbranch_scc0 .Lrw256_p2_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrw256_p2_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v9
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v9
  v_mul_f32_e32 v7, v7, v9
  global_store_b128 v3, v[4:7], s[6:7]
.Lrw256_p2_n:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s14, s14, 256
  s_branch .Lrw256_p2_lp

.Lrw256_p2_tail:
  s_lshl_b32 s24, s18, 2
  s_cmp_lt_u32 s24, s8
  s_cbranch_scc0 .Lrw256_done
  v_add_nc_u32_e32 v2, s24, v0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrw256_done
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v9
  global_store_b32 v3, v4, s[6:7]
.Lrw256_done:
  s_endpgm
.end_kernel
)ASM";

  // =========================================================================
  // mul_mat_w32_q4_0_dp4a (wg=128, 16 rows/WG) & mul_mat_w32_r4_q4_0_dp4a (wg=32, 4 rows/WG)
  //   Fast GFX11 Q4_0 x Q8_16 DP4A wave32 matvec (ka_mul_mat_vec4_t, ZERO LDS, ZERO barriers!)
  //   block_q4_0 (18 B, 32 elems): d@0 (f16), qs[16]@2 (lo nibbles=0..15, hi nibbles=16..31, q-8)
  // =========================================================================
  auto append_q4_0_dp4a = [&](const char * kname, bool wg128) {
      const std::string pfx = std::string(".L") + kname + "_";
      char hdr[256];
      std::snprintf(hdr, sizeof(hdr),
          "\n.kernel %s\n"
          "  .workgroup_id x y z\n"
          "  .vgprs 48\n"
          "  .sgprs 48\n"
          "  .lds 0\n"
          "  .kernarg_size 64\n"
          "  .max_workgroup_size %d\n"
          "  .arg by_value 0 64\n\n",
          kname, wg128 ? 128 : 32);
      s += hdr;
      s += R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(Q4_0), src1(Q8_16)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst_va
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk(K/32), N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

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
      if (wg128) {
          s += "  v_lshrrev_b32_e32 v1, 5, v0\n"
               "  v_and_b32_e32     v0, 31, v0\n"
               "  v_readfirstlane_b32 s29, v1\n"
               "  s_lshl_b32   s28, s2,  4\n"
               "  s_lshl_b32   s29, s29, 2\n"
               "  s_add_u32    s28, s28, s29\n";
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

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v5, 1, v0             ; blk = lane >> 1 (0..15)
  v_and_b32_e32     v6, 1, v0             ; sub = lane & 1  (0..1)
  v_mul_lo_u32      v7, v5, 18            ; w_d_off = blk * 18
  v_lshlrev_b32_e32 v8, 3, v6             ; sub * 8 (0 or 8)
  v_add_nc_u32_e32  v9, 2, v8             ; 2 + sub * 8
  v_add_nc_u32_e32  v9, v7, v9            ; w_qs_off
  v_mul_lo_u32      v10, v5, 48           ; x_blk_off = blk * 48 (2 x Q8_16)
  v_add_nc_u32_e32  v11, v10, v8          ; x_q0_off
  s_mov_b32         s26, 0

)ASM" + pfx + R"ASM(loop:
  s_cmp_lt_u32 s26, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v5
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(next
  global_load_b64 v[12:13], v11, s[34:35]
  global_load_b64 v[14:15], v10, s[34:35] offset:16
  global_load_b64 v[16:17], v11, s[34:35] offset:24
  global_load_b64 v[18:19], v10, s[34:35] offset:40
  global_load_u16 v20,      v7,  s[8:9]
  global_load_b64 v[24:25], v9,  s[8:9]
  global_load_u16 v21,      v7,  s[10:11]
  global_load_b64 v[26:27], v9,  s[10:11]
  global_load_u16 v22,      v7,  s[12:13]
  global_load_b64 v[28:29], v9,  s[12:13]
  global_load_u16 v23,      v7,  s[14:15]
  global_load_b64 v[30:31], v9,  s[14:15]
)ASM";
      static const char * kAcc[4] = { "v1", "v2", "v3", "v4" };
      for (int r = 0; r < 4; ++r) {
          char rb[1024];
          const int wait_n = (3 - r) * 2;
          const int q0 = 24 + 2 * r;
          const int q1 = 25 + 2 * r;
          std::snprintf(rb, sizeof(rb),
              "  s_waitcnt vmcnt(%d)\n"
              "%s"
              "  v_cvt_f32_f16_e32 v36, v%d\n"
              "  v_and_b32_e32     v38, 0x0f0f0f0f, v%d\n"
              "  v_and_b32_e32     v39, 0x0f0f0f0f, v%d\n"
              "  v_lshrrev_b32_e32 v40, 4, v%d\n"
              "  v_lshrrev_b32_e32 v41, 4, v%d\n"
              "  v_and_b32_e32     v40, 0x0f0f0f0f, v40\n"
              "  v_and_b32_e32     v41, 0x0f0f0f0f, v41\n"
              "  v_dot4_i32_iu8    v42, v38, v12, 0   neg_lo:[1,1,0]\n"
              "  v_dot4_i32_iu8    v42, v39, v13, v42 neg_lo:[1,1,0]\n"
              "  v_dot4_i32_iu8    v43, v40, v16, 0   neg_lo:[1,1,0]\n"
              "  v_dot4_i32_iu8    v43, v41, v17, v43 neg_lo:[1,1,0]\n"
              "  v_cvt_f32_i32_e32 v42, v42\n"
              "  v_cvt_f32_i32_e32 v43, v43\n"
              "  v_mul_f32_e32     v42, v42, v14\n"
              "  v_fmac_f32_e32    v42, v43, v18\n"
              "  v_fmac_f32_e32    v42, 0xc1000000, v47\n"
              "  v_fmac_f32_e32    %s,  v36, v42\n",
              wait_n,
              (r == 0) ? "  v_add_f32_e32 v47, v15, v19\n  v_add_f32_e32 v47, v47, v47\n" : "",
              20 + r, q0, q1, q0, q1, kAcc[r]);
          s += rb;
      }
      s += pfx + R"ASM(next:
  s_mov_b32 exec_lo, s27
  v_add_nc_u32_e32 v5,  16,  v5
  v_add_nc_u32_e32 v7,  288, v7
  v_add_nc_u32_e32 v9,  288, v9
  v_add_nc_u32_e32 v10, 768, v10
  v_add_nc_u32_e32 v11, 768, v11
  s_add_u32        s26, s26, 16
  s_branch )ASM" + pfx + R"ASM(loop

)ASM" + pfx + R"ASM(reduce:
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
      s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
           "  s_and_saveexec_b32 s24, vcc_lo\n"
           "  s_cbranch_execz " + pfx + "exit\n"
           "  v_mov_b32_e32 v32, 0\n"
           "  s_sub_u32 s25, s17, s28\n"
           "  s_cmp_ge_u32 s25, 4\n"
           "  s_cbranch_scc0 " + pfx + "st_tail\n"
           "  global_store_b128 v32, v[1:4], s[30:31]\n"
           "  s_branch " + pfx + "exit\n"
           + pfx + "st_tail:\n"
           "  global_store_b32 v32, v1, s[30:31] offset:0\n"
           "  s_cmp_ge_u32 s25, 2\n  s_cbranch_scc0 " + pfx + "exit\n"
           "  global_store_b32 v32, v2, s[30:31] offset:4\n"
           "  s_cmp_ge_u32 s25, 3\n  s_cbranch_scc0 " + pfx + "exit\n"
           "  global_store_b32 v32, v3, s[30:31] offset:8\n"
           + pfx + "exit:\n  s_endpgm\n.end_kernel\n";
  };
  append_q4_0_dp4a("mul_mat_w32_q4_0_dp4a",    true);
  append_q4_0_dp4a("mul_mat_w32_r4_q4_0_dp4a", false);

  // =========================================================================
  // mul_mat_id_t8_iq2_xxs_dp4a: expert-grouped 8-token IQ2_XXS x Q8_16 DP4A MoE kernel
  //   ka_mul_mat_id_t (80 B), moe_plan_t8 (40 B/task), WG=128 (32 rows/WG = 8 rows/wave)
  //   LDS = 3072 B: ksigns64[128] @ 0..1023 (from iq_lut_va+4096), iq2xxs_grid[256] @ 1024..3071 (from iq_lut_va+6144)
  // =========================================================================
  {
      const std::string pfx = ".Lmmid_t8_iq2xxs_";
      s += R"ASM(
.kernel mul_mat_id_t8_iq2_xxs_dp4a
  .workgroup_id x y z
  .vgprs 56
  .sgprs 80
  .lds 3072
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_mov_b32   s28, s4                     ; save wg_z (task idx)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va(IQ2_XXS), src1_va(Q8_16)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks8), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(K/256), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; iq_lut_va(24:25), dst_nb1(26), dst_nb2(27)
  s_waitcnt lgkmcnt(0)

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
  s_cbranch_scc1 .Lmmid_t8_iq2xxs_exit
  s_cmp_ge_u32  s31, s18
  s_cbranch_scc1 .Lmmid_t8_iq2xxs_exit

  ; Cooperatively preload 3072 B IQ2_XXS LUT into LDS:
  ;   ksigns64 (1024 B @ iq_lut+4096) -> LDS 0..1023
  ;   iq2xxs_grid (2048 B @ iq_lut+6144) -> LDS 1024..3071
  v_lshlrev_b32_e32 v20, 3, v0            ; tid * 8 (0..1016)
  v_lshlrev_b32_e32 v21, 4, v0            ; tid * 16 (0..2032)
  v_add_nc_u32_e32  v22, 4096, v20
  v_add_nc_u32_e32  v23, 6144, v21
  global_load_b64   v[24:25], v22, s[24:25]
  global_load_b128  v[26:29], v23, s[24:25]
  s_waitcnt vmcnt(0)
  ds_store_b64      v20, v[24:25] offset:0
  ds_store_b128     v21, v[26:29] offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_lshrrev_b32_e32 v1, 5, v0             ; wave (0..3)
  v_readfirstlane_b32 s29, v1             ; s_wave
  v_and_b32_e32 v0, 31, v0                ; lane (0..31)

  s_lshl_b32    s65, s2, 5
  s_add_u32     s65, s65, s29             ; row_base = wg_x*32 + wave
  s_cmp_ge_u32  s65, s17
  s_cbranch_scc1 .Lmmid_t8_iq2xxs_exit

  s_mul_i32     s34, s31, s21
  s_mul_hi_u32  s35, s31, s21
  s_add_u32     s66, s8,  s34
  s_addc_u32    s67, s9,  s35
  s_mov_b32     s68, s14
  s_mov_b32     s69, s15
  s_and_b32     s19, s19, 0x7fffffff
)ASM";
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
      s += pfx + R"ASM(xp_done:
  s_mov_b32     s64, 0
.Lmmid_t8_iq2xxs_rloop:
  s_lshl_b32    s34, s64, 2
  s_add_u32     s30, s65, s34             ; row = row_base + r_iter*4
  s_cmp_ge_u32  s30, s17
  s_cbranch_scc1 .Lmmid_t8_iq2xxs_exit
  s_mul_i32     s34, s30, s20
  s_mul_hi_u32  s35, s30, s20
  s_add_u32     s8,  s66, s34
  s_addc_u32    s9,  s67, s35
  s_lshl_b32    s34, s30, 2
  s_lshr_b32    s35, s30, 30
  s_add_u32     s14, s68, s34
  s_addc_u32    s15, s69, s35

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0

  v_lshrrev_b32_e32 v27, 1,  v0           ; ib16 = lane >> 1 (0..15)
  v_mul_lo_u32      v28, v27, 24          ; ib16 * 24
  v_and_b32_e32     v29, 1,  v0           ; half = lane & 1
  v_lshlrev_b32_e32 v29, 3,  v29          ; half * 8
  v_add_nc_u32_e32  v18, v28, v29         ; x_qs_off
  v_add_nc_u32_e32  v19, 16,  v28         ; x_d_off
  v_mov_b32_e32     v20, 0                ; d_off
  v_lshrrev_b32_e32 v27, 2,  v0           ; ib32 = lane >> 2 (0..7)
  v_lshlrev_b32_e32 v28, 3,  v27          ; 8 * ib32
  v_and_b32_e32     v29, 3,  v0           ; l = lane & 3 (0..3)
  v_add_nc_u32_e32  v21, 2,  v28
  v_add_nc_u32_e32  v21, v21, v29         ; g_off = 2 + 8*ib32 + l
  v_add_nc_u32_e32  v22, 6,  v28          ; aux1_off = 6 + 8*ib32
  v_mul_lo_u32      v23, v29, 7           ; sign_sh = 7 * l
  s_mov_b32         s33, 0

.Lmmid_t8_iq2xxs_qloop:
  s_cmp_lt_u32  s33, s16
  s_cbranch_scc0 .Lmmid_t8_iq2xxs_reduce
  global_load_u16  v24, v20, s[8:9]
  global_load_u8   v25, v21, s[8:9]
  global_load_b32  v26, v22, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v28, 3,    v25
  v_add_nc_u32_e32  v28, 1024, v28        ; grid_lds = 1024 + grid_idx * 8
  v_lshrrev_b32_e32 v29, v23,  v26
  v_and_b32_e32     v29, 127,  v29
  v_lshlrev_b32_e32 v29, 3,    v29        ; sign_lds = 0 + sign_idx * 8
  ds_load_b64       v[30:31], v28
  ds_load_b64       v[32:33], v29
  v_lshrrev_b32_e32 v34, 28,   v26
  v_cvt_f32_u32_e32 v34, v34
  v_add_f32_e32     v34, 0.5,  v34
  v_cvt_f32_f16_e32 v35, v24
  v_mul_f32_e32     v34, v35,  v34
  v_mul_f32_e32     v34, 0x3e800000, v34  ; w_scale = d * (0.5 + ls) * 0.25
  s_waitcnt lgkmcnt(0)
  v_xor_b32_e32     v30, v30, v32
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
      s += pfx + R"ASM(adv:
  v_add_nc_u32_e32  v20, 66,  v20
  v_add_nc_u32_e32  v21, 66,  v21
  v_add_nc_u32_e32  v22, 66,  v22
  v_add_nc_u32_e32  v18, 384, v18
  v_add_nc_u32_e32  v19, 384, v19
  s_add_u32         s33, s33, 1
  s_branch .Lmmid_t8_iq2xxs_qloop

.Lmmid_t8_iq2xxs_reduce:
  v_mov_b32_e32 v46, 0
)ASM";
      static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
      for (int t = 0; t < 8; ++t) {
          if (t > 0) {
              s += "  s_cmp_le_u32 s32, " + std::to_string(t) + "\n  s_cbranch_scc1 " + pfx + "rnext\n";
          }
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
      s += pfx + R"ASM(rnext:
  s_add_u32    s64, s64, 1
  s_cmp_lt_u32 s64, 8
  s_cbranch_scc1 .Lmmid_t8_iq2xxs_rloop
.Lmmid_t8_iq2xxs_exit:
  s_endpgm
.end_kernel
)ASM";
  }

  // =========================================================================
  // mul_mat_id_wmma_128x64_pq4_1_iu8: GFX11 128x64 INT8 WMMA MoE kernel for PQ4_1 x Q8_PQ128!
  //   ka_mul_mat_id_t (80 B), moe_plan_t64 (264 B/task), wg=256 (8 Wave32s), lds=28928 B
  //   grid = { div_ceil(N, 128), 1, max_tasks64 }
  //   Upgrades Inkling-2-Mini & NemoChonk PQ4_1 MUL_MAT_ID prefill from 64x32 to 128x64!
  // =========================================================================
  {
      s += R"ASM(
.kernel mul_mat_id_wmma_128x64_pq4_1_iu8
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
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpqid128_exit

  ; MoE task = tasks64_va + wg_z * 264
  s_mul_i32    s48, s4, 264
  s_mul_hi_u32 s49, s4, 264
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0    ; s46 = expert, s47 = count (0..64)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lpqid128_exit
  s_min_u32    s47, s47, 64

  ; Cache sh_pairs[0..count-1] in LDS @ 28672
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lpqid128_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:28672
.Lpqid128_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lpqid128_exit
  s_mul_i32    s48, s46, s21              ; e * nb02
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lpqid128_exp_ok
  s_mov_b32    s22, 0
.Lpqid128_exp_ok:

  s_mov_b32  s56, 0x0f0f0f0f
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

  v_mov_b32_e32 v83, s10
  v_mov_b32_e32 v84, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lpqid128_xptr_dn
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
.Lpqid128_xptr_dn:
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
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0           ; m_wave_cnt (0..32)

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v92, v37, 144
  v_add_nc_u32_e32  v92, 18432, v92

  v_bfe_u32         v38, v80, 4, 1
  v_lshlrev_b32_e32 v94, 2,   v35         ; w_m * 128
  v_lshlrev_b32_e32 v39, 5,   v38         ; half * 32
  v_add_nc_u32_e32  v94, v94, v39         ; dx0_rd
)ASM";
      if (is_gfx12) {
          s += "  v_lshlrev_b32_e32 v39, 3,   v38         ; half * 8 (GFX12 k-split)\n"
               "  v_add_nc_u32_e32  v91, v91, v39\n"
               "  v_add_nc_u32_e32  v92, v92, v39\n";
      }
      s += R"ASM(
  s_mov_b32 s48, 0
  v_mov_b32_e32 v88, 0
  v_mov_b32_e32 v89, 0
  v_mov_b32_e32 v90, 0
)ASM";
      for (int v = 112; v <= 127; ++v) {
          char zb[32];
          std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", v);
          s += zb;
      }
      auto emit_id128_loads = [&](const char * tag) {
          char lb[1536];
          std::snprintf(lb, sizeof(lb),
              "  s_mul_i32         s51, s48, 66\n"
              "  v_add_co_u32      v64, vcc_lo, s51, v81\n"
              "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
              "  v_add_co_u32      v66, vcc_lo, v64, v87\n"
              "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
              "  s_and_saveexec_b32 s50, s61\n"
              "  s_cbranch_execz .Lpqid128_%s_dr\n"
              "  global_load_u16   v90, v[64:65], off slc\n"
              ".Lpqid128_%s_dr:\n"
              "  s_mov_b32 exec_lo, s50\n"
              "  s_and_saveexec_b32 s50, s60\n"
              "  s_cbranch_execz .Lpqid128_%s_wld\n"
              "  global_load_b128  v[112:115], v[66:67], off offset:0 slc\n"
              "  global_load_b128  v[116:119], v[66:67], off offset:16 slc\n"
              ".Lpqid128_%s_wld:\n"
              "  s_mov_b32 exec_lo, s50\n"
              "  s_mul_i32         s52, s48, 144\n"
              "  v_add_co_u32      v64, vcc_lo, s52, v83\n"
              "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
              "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
              "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
              "  s_and_saveexec_b32 s50, s63\n"
              "  s_cbranch_execz .Lpqid128_%s_xd\n"
              "  global_load_b64   v[88:89], v[64:65], off offset:128\n"
              ".Lpqid128_%s_xd:\n"
              "  s_mov_b32 exec_lo, s50\n"
              "  s_and_saveexec_b32 s50, s62\n"
              "  s_cbranch_execz .Lpqid128_%s_xld\n"
              "  global_load_b128  v[120:123], v[66:67], off offset:0\n"
              "  global_load_b128  v[124:127], v[66:67], off offset:16\n"
              ".Lpqid128_%s_xld:\n"
              "  s_mov_b32 exec_lo, s50\n",
              tag, tag, tag, tag, tag, tag, tag, tag);
          s += lb;
      };
      s += "  s_cmp_lt_u32 s48, s46\n  s_cbranch_scc0 .Lpqid128_store\n";
      emit_id128_loads("pre");
      s += ".Lpqid128_kloop:\n  s_waitcnt vmcnt(0)\n"
           "  ds_store_b128     v86, v[120:123] offset:0\n"
           "  ds_store_b128     v86, v[124:127] offset:16\n"
           "  s_and_saveexec_b32 s50, s65\n"
           "  v_mul_f32_e32     v35, s57, v89\n";
      if (is_gfx12) {
          s += "  v_and_b32_e32     v33, 0xfc, v80\n";
      } else {
          s += "  v_and_b32_e32     v33, 0xc0, v80\n"
               "  v_and_b32_e32     v36, 4,    v80\n"
               "  v_lshlrev_b32_e32 v36, 3,    v36\n"
               "  v_and_b32_e32     v37, 0x38, v80\n"
               "  v_lshrrev_b32_e32 v37, 1,    v37\n"
               "  v_or_b32_e32      v33, v33,  v36\n"
               "  v_or_b32_e32      v33, v33,  v37\n";
      }
      s += "  ds_store_b32      v33, v88 offset:28160\n"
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
           "  ds_store_b128     v85, v[36:39] offset:80\n"
           "  s_waitcnt lgkmcnt(0)\n"
           "  s_barrier\n"
           "  s_add_u32 s48, s48, 1\n"
           "  s_cmp_lt_u32 s48, s46\n"
           "  s_cbranch_scc0 .Lpqid128_skip_pf\n";
      emit_id128_loads("pf");
      const char * id128_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
      const int    id128_vr = is_gfx12 ? 1 : 3;
      {
          char pf_go[384];
          std::snprintf(pf_go, sizeof(pf_go),
              ".Lpqid128_skip_pf:\n"
              "  s_cmp_eq_u32 s59, 0\n"
              "  s_cbranch_scc1 .Lpqid128_knext\n"
              "  s_cmp_gt_u32 s59, 16\n"
              "  s_cbranch_scc0 .Lpqid128_m16\n"
              "  %s v[64:%d], v91 offset:0\n"
              "  %s v[68:%d], v91 offset:2304\n"
              "  %s v[72:%d], v92 offset:0\n"
              "  %s v[76:%d], v92 offset:2304\n",
              id128_ld, 64 + id128_vr, id128_ld, 68 + id128_vr,
              id128_ld, 72 + id128_vr, id128_ld, 76 + id128_vr);
          s += pf_go;
      }
      for (int i = 32; i < 64; ++i) {
          char zb[32];
          std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
          s += zb;
      }
      auto emit_id128_scale_4 = [&](int acc0_base, int acc1_base, int dx_base, int n8_base) {
          for (int p = 0; p < 2; ++p) {
              const int r0 = p * 2, r1 = p * 2 + 1;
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
      for (int kk = 0; kk < 8; ++kk) {
          const int cw0 = (kk & 1) ? 96  : 64, cw1 = (kk & 1) ? 100 : 68;
          const int cx0 = (kk & 1) ? 104 : 72, cx1 = (kk & 1) ? 108 : 76;
          const int nw0 = (kk & 1) ? 64  : 96, nw1 = (kk & 1) ? 68  : 100;
          const int nx0 = (kk & 1) ? 72  : 104, nx1 = (kk & 1) ? 76  : 108;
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
                  id128_ld, nw0, nw0 + id128_vr, noff, id128_ld, nw1, nw1 + id128_vr, 2304 + noff,
                  id128_ld, nx0, nx0 + id128_vr, noff, id128_ld, nx1, nx1 + id128_vr, 2304 + noff,
                  cx0, cx0 + id128_vr, cw0, cw0 + id128_vr, cx0, cx0 + id128_vr, cw1, cw1 + id128_vr,
                  cx1, cx1 + id128_vr, cw0, cw0 + id128_vr, cx1, cx1 + id128_vr, cw1, cw1 + id128_vr);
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
                  "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,0,0]\n"
                  "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,0,0]\n"
                  "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,0,0]\n",
                  cx0, cx0 + id128_vr, cw0, cw0 + id128_vr, cx0, cx0 + id128_vr, cw1, cw1 + id128_vr,
                  cx1, cx1 + id128_vr, cw0, cw0 + id128_vr, cx1, cx1 + id128_vr, cw1, cw1 + id128_vr);
              s += wbuf;
          }
      }
      s += "  ds_load_b128 v[96:99],   v94 offset:28432\n"
           "  ds_load_b128 v[100:103], v94 offset:28224\n"
           "  ds_load_b128 v[104:107], v94 offset:28240\n"
           "  s_waitcnt lgkmcnt(3)\n";
      emit_id128_scale_4(32, 48, 68, 76);
      s += "  ds_load_b128 v[68:71],   v94 offset:28480\n"
           "  ds_load_b128 v[76:79],   v94 offset:28496\n"
           "  s_waitcnt lgkmcnt(4)\n";
      emit_id128_scale_4(36, 52, 72, 96);
      s += "  s_waitcnt lgkmcnt(0)\n";
      emit_id128_scale_4(40, 56, 100, 68);
      emit_id128_scale_4(44, 60, 104, 76);
      {
          char m16_go[256];
          std::snprintf(m16_go, sizeof(m16_go),
              "  s_branch .Lpqid128_knext\n"
              ".Lpqid128_m16:\n"
              "  %s v[64:%d], v91 offset:0\n"
              "  %s v[68:%d], v91 offset:2304\n"
              "  %s v[72:%d], v92 offset:0\n",
              id128_ld, 64 + id128_vr, id128_ld, 68 + id128_vr, id128_ld, 72 + id128_vr);
          s += m16_go;
      }
      for (int i = 32; i < 40; ++i) { char zb[32]; std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i); s += zb; }
      for (int i = 48; i < 56; ++i) { char zb[32]; std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i); s += zb; }
      for (int kk = 0; kk < 8; ++kk) {
          const int cw0 = (kk & 1) ? 96  : 64, cw1 = (kk & 1) ? 100 : 68, cx0 = (kk & 1) ? 104 : 72;
          const int nw0 = (kk & 1) ? 64  : 96, nw1 = (kk & 1) ? 68  : 100, nx0 = (kk & 1) ? 72  : 104;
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
                  id128_ld, nw0, nw0 + id128_vr, noff, id128_ld, nw1, nw1 + id128_vr, 2304 + noff,
                  id128_ld, nx0, nx0 + id128_vr, noff,
                  cx0, cx0 + id128_vr, cw0, cw0 + id128_vr, cx0, cx0 + id128_vr, cw1, cw1 + id128_vr);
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
                  cx0, cx0 + id128_vr, cw0, cw0 + id128_vr, cx0, cx0 + id128_vr, cw1, cw1 + id128_vr);
              s += wbuf;
          }
      }
      s += "  ds_load_b128 v[96:99], v94 offset:28432\n"
           "  s_waitcnt lgkmcnt(1)\n";
      emit_id128_scale_4(32, 48, 68, 76);
      s += "  s_waitcnt lgkmcnt(0)\n";
      emit_id128_scale_4(36, 52, 72, 96);
      s += R"ASM(.Lpqid128_knext:
  s_cmp_lt_u32 s48, s46
  s_cbranch_scc0 .Lpqid128_store
  s_barrier
  s_branch .Lpqid128_kloop

.Lpqid128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lpqid128_exit
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_and_b32_e32     v98, 3,  v98
  v_lshlrev_b32_e32 v98, 5,  v98
  v_add_nc_u32_e32  v97, v98, v97
  v_add_nc_u32_e32  v95, s28, v97         ; n_out0
  v_bfe_u32         v96, v80, 4, 1        ; half (0 or 1)
)ASM";
      if (is_gfx12) {
          s += "  v_lshlrev_b32_e32 v96, 3, v96           ; half * 8 (GFX12)\n";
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
                   "  s_cbranch_scc1 .Lpqid128_exit\n";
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
              const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
              const int acc0 = mh * 8 + r;
              const int acc1 = 16 + mh * 8 + r;
              char sb[2048];
              std::snprintf(sb, sizeof(sb),
                  "  v_add_nc_u32_e32 v100, %d, v96\n"
                  "  v_cmp_gt_u32_e32 vcc_lo, s59, v100\n"
                  "  s_mov_b32        s52, vcc_lo\n"
                  "  v_lshrrev_b32_e32 v101, 8,   v%d\n"
                  "  v_and_b32_e32     v102, 255, v%d\n"
                  "  v_mul_lo_u32      v103, v101, s27\n"
                  "  v_mul_hi_u32      v104, v101, s27\n"
                  "  v_add_co_u32      v105, vcc_lo, s14, v103\n"
                  "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                  "  v_mul_lo_u32      v103, v102, s26\n"
                  "  v_mul_hi_u32      v104, v102, s26\n"
                  "  v_add_co_u32      v105, vcc_lo, v105, v103\n"
                  "  v_add_co_ci_u32_e32 v106, vcc_lo, v106, v104, vcc_lo\n"
                  "  s_and_b32         s53, s52, s50\n"
                  "  s_and_saveexec_b32 s54, s53\n"
                  "  s_cbranch_execz .Lpqid128_s0_%d_%d\n"
                  "  v_add_co_u32      v107, vcc_lo, v105, v98\n"
                  "  v_add_co_ci_u32_e32 v108, vcc_lo, 0, v106, vcc_lo\n"
                  "  global_store_b32  v[107:108], v%d, off\n"
                  ".Lpqid128_s0_%d_%d:\n"
                  "  s_mov_b32 exec_lo, s54\n"
                  "  s_and_b32         s53, s52, s51\n"
                  "  s_and_saveexec_b32 s54, s53\n"
                  "  s_cbranch_execz .Lpqid128_s1_%d_%d\n"
                  "  v_add_co_u32      v107, vcc_lo, v105, v99\n"
                  "  v_add_co_ci_u32_e32 v108, vcc_lo, 0, v106, vcc_lo\n"
                  "  global_store_b32  v[107:108], v%d, off\n"
                  ".Lpqid128_s1_%d_%d:\n"
                  "  s_mov_b32 exec_lo, s54\n",
                  t_off, 32 + r, 32 + r,
                  mh, r, acc0, mh, r,
                  mh, r, acc1, mh, r);
              s += sb;
          }
      }
      s += ".Lpqid128_exit:\n  s_endpgm\n.end_kernel\n";
  }

  // nemochonk_gdn_qkv_prep_f32: GFX11 Wave32 port of Pattern 11F (10 nodes -> 1 kernel, 0 LDS, 128-bit coalesced!)
  //   ka_nemochonk_gdn_qkv_prep_t (64 B): grid = { h, T, 1 }, wg = { 32, 1, 1 }
  s += R"ASM(
.kernel nemochonk_gdn_qkv_prep_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 40
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x00      ; mixed_va[8:9], q_dst_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; k_dst_va[12:13], v_dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; h(16), r(17), T(18), mixed_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; q_nb3(20), k_nb3(21), v_nb3(22), eps(23)
  s_waitcnt lgkmcnt(0)

  ; s2 = head (0..h-1), s3 = tok (0..T-1), v0 = lane (0..31)
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  s_mul_i32    s24, s3, s20
  s_mul_hi_u32 s25, s3, s20
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25

  s_lshl_b32 s26, s16, 9                  ; h * 512
  s_lshl_b32 s27, s16, 8                  ; h * 256
  s_lshl_b32 s28, s2,  9                  ; head * 512
  s_lshl_b32 s29, s2,  8                  ; head * 256

  v_lshlrev_b32_e32 v1, 4, v0             ; lane * 16 (4 floats/lane = 128 floats)
  v_mov_b32_e32     v10, 0
  v_mov_b32_e32     v11, 0
  v_mov_b32_e32     v12, 0
  v_mov_b32_e32     v13, 0

  ; --- Part A: Q = l2_norm(mixed[0 .. h*128)) -> q_dst[step = r-1], zero slots 0..r-2 ---
  s_add_u32  s30, s8, s28
  s_addc_u32 s31, s9, 0
  global_load_b128 v[2:5], v1, s[30:31]
  s_waitcnt vmcnt(0)

  v_mul_f32_e32  v6, v2, v2
  v_fmac_f32_e32 v6, v3, v3
  v_fmac_f32_e32 v6, v4, v4
  v_fmac_f32_e32 v6, v5, v5
  v_add_f32_dpp  v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v6, v6, v6 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v6, v6, v6 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v7, v6 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v7
  v_add_f32_e32  v6, s23, v6
  v_rsq_f32_e32  v6, v6
  v_mul_f32_e32  v2, v2, v6
  v_mul_f32_e32  v3, v3, v6
  v_mul_f32_e32  v4, v4, v6
  v_mul_f32_e32  v5, v5, v6

  s_add_u32  s30, s10, s28
  s_addc_u32 s31, s11, 0
  s_sub_u32  s32, s17, 1
.Lqkv11_qz:
  s_cmp_gt_u32 s32, 0
  s_cbranch_scc0 .Lqkv11_qst
  global_store_b128 v1, v[10:13], s[30:31]
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  s_sub_u32  s32, s32, 1
  s_branch .Lqkv11_qz
.Lqkv11_qst:
  global_store_b128 v1, v[2:5], s[30:31]

  ; --- Part B: K = l2_norm(mixed[h*128 .. h*128*(1+r))) -> k_dst[0..r-1] ---
  s_add_u32  s30, s8,  s26
  s_addc_u32 s31, s9,  0
  s_add_u32  s30, s30, s28
  s_addc_u32 s31, s31, 0
  s_add_u32  s12, s12, s28
  s_addc_u32 s13, s13, 0
  s_mov_b32  s32, 0
.Lqkv11_klp:
  s_cmp_lt_u32 s32, s17
  s_cbranch_scc0 .Lqkv11_vpart
  global_load_b128 v[2:5], v1, s[30:31]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32  v6, v2, v2
  v_fmac_f32_e32 v6, v3, v3
  v_fmac_f32_e32 v6, v4, v4
  v_fmac_f32_e32 v6, v5, v5
  v_add_f32_dpp  v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v6, v6, v6 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp  v6, v6, v6 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v7, v6 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v7
  v_add_f32_e32  v6, s23, v6
  v_rsq_f32_e32  v6, v6
  v_mul_f32_e32  v2, v2, v6
  v_mul_f32_e32  v3, v3, v6
  v_mul_f32_e32  v4, v4, v6
  v_mul_f32_e32  v5, v5, v6
  global_store_b128 v1, v[2:5], s[12:13]
  s_add_u32  s30, s30, s26
  s_addc_u32 s31, s31, 0
  s_add_u32  s12, s12, s26
  s_addc_u32 s13, s13, 0
  s_add_u32  s32, s32, 1
  s_branch .Lqkv11_klp

  ; --- Part C: V = pad(mixed[h*128*(1+r) ..], rp0=64) -> v_dst[0..r-1] ---
.Lqkv11_vpart:
  s_add_u32    s33, s17, 1
  s_mul_i32    s24, s33, s26
  s_mul_hi_u32 s25, s33, s26
  s_add_u32    s30, s8,  s24
  s_addc_u32   s31, s9,  s25
  s_add_u32    s30, s30, s29
  s_addc_u32   s31, s31, 0
  s_add_u32    s14, s14, s28
  s_addc_u32   s15, s15, 0
  v_cmp_gt_u32_e32 vcc_lo, 16, v0         ; lane < 16
  s_mov_b32    s35, vcc_lo
  s_mov_b32    s32, 0
.Lqkv11_vlp:
  s_cmp_lt_u32 s32, s17
  s_cbranch_scc0 .Lqkv11_exit
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  s_and_saveexec_b32 s34, s35
  global_load_b128 v[2:5], v1, s[30:31]
  s_mov_b32 exec_lo, s34
  s_waitcnt vmcnt(0)
  global_store_b128 v1, v[2:5], s[14:15]
  s_add_u32  s30, s30, s27
  s_addc_u32 s31, s31, 0
  s_add_u32  s14, s14, s26
  s_addc_u32 s15, s15, 0
  s_add_u32  s32, s32, 1
  s_branch .Lqkv11_vlp

.Lqkv11_exit:
  s_endpgm
.end_kernel

.kernel concat3_vec4_b32
  .workgroup_id x y
  .vgprs 12
  .sgprs 32
  .lds 0
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[8:11],  s[0:1], 0x00      ; a_va[8:9], b_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; c_va[12:13], dst_va[14:15]
  s_load_b128 s[16:19], s[0:1], 0x20      ; na(16), nb(17), nc(18), nrows(19)
  s_waitcnt lgkmcnt(0)

  s_lshr_b32 s16, s16, 2                  ; na4
  s_lshr_b32 s17, s17, 2                  ; nb4
  s_lshr_b32 s18, s18, 2                  ; nc4
  s_add_u32  s20, s16, s17                ; nab4 = na4 + nb4
  s_add_u32  s21, s20, s18                ; tot4 = na4 + nb4 + nc4

  s_lshl_b32   s22, s16, 4
  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s8,  s8,  s24
  s_addc_u32   s9,  s9,  s25

  s_lshl_b32   s22, s17, 4
  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  s_lshl_b32   s22, s18, 4
  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  s_lshl_b32   s22, s21, 4
  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25

  v_lshl_add_u32 v1, s2, 8, v0            ; col4 = wg_x * 256 + tid
  v_cmp_gt_u32_e32 vcc_lo, s21, v1
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lc3v4_exit

  v_lshlrev_b32_e32 v2, 4, v1             ; dst byte off = col4 * 16

  ; Part A: col4 < na4
  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lc3v4_chk_b
  global_load_b128  v[4:7], v2, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[14:15]
.Lc3v4_chk_b:
  s_andn2_b32 exec_lo, s27, exec_lo
  s_cbranch_execz .Lc3v4_exit

  ; Part B: na4 <= col4 < nab4
  v_cmp_gt_u32_e32 vcc_lo, s20, v1
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lc3v4_chk_c
  v_subrev_nc_u32_e32 v3, s16, v1
  v_lshlrev_b32_e32 v3, 4, v3
  global_load_b128  v[4:7], v3, s[10:11]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[14:15]
.Lc3v4_chk_c:
  s_andn2_b32 exec_lo, s27, exec_lo
  s_cbranch_execz .Lc3v4_exit

  ; Part C: nab4 <= col4 < tot4
  v_subrev_nc_u32_e32 v3, s20, v1
  v_lshlrev_b32_e32 v3, 4, v3
  global_load_b128  v[4:7], v3, s[12:13]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[14:15]

.Lc3v4_exit:
  s_endpgm
.end_kernel
)ASM";
}

} // namespace ggml_kiln
