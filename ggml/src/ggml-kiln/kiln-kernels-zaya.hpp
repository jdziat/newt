#pragma once

// ZAYA1.5 Mega-Fused GFX11 AMDGCN Kernels for ggml-kiln:
//   - zaya_router_mlp_topk1_d256: 22-node ZAYA Router MLP + Softmax + BalBias + TopK(k=1) + Skip-Mask -> 1 kernel
//   - zaya_cca_v_bs1_f32:          8-node ZAYA CCA Delayed-V state read + update + concat -> 1 kernel
//   - zaya_cca_qk_bs1_hd128:      51-node ZAYA CCA QK conv_state + DW/Grp Conv1d + QK norm + Q NeoX RoPE -> 1 kernel

#include <cstdint>
#include <cstdio>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_zaya_router_topk1_t {
    uint64_t x_va;           // 0x00: F32 [256, n_tok]
    uint64_t norm_w_va;      // 0x08: F32 [256]
    uint64_t fc1_va;         // 0x10: F32 [256, 256]
    uint64_t fc1_b_va;       // 0x18: F32 [256]
    uint64_t fc2_va;         // 0x20: F32 [256, 256]
    uint64_t fc2_b_va;       // 0x28: F32 [256]
    uint64_t out_w_va;       // 0x30: F32 [256, n_out]
    uint64_t bal_b_va;       // 0x38: F32 [n_out]
    uint64_t out_w_dst_va;   // 0x40: F32 [n_tok]
    uint64_t out_i_dst_va;   // 0x48: I32 [n_tok]
    uint32_t n_out;          // 0x50: n_expert + 1 (<= 32)
    float    eps;            // 0x54: rms_norm eps
    uint32_t x_nb1;          // 0x58: byte stride per token of x
    uint32_t pad0;           // 0x5c
};
static_assert(sizeof(ka_zaya_router_topk1_t) == 96, "ka_zaya_router_topk1_t size");

struct alignas(8) ka_zaya_cca_v_bs1_t {
    uint64_t v_states_va;    // 0x00: F32 [v_half, rs_rows]
    uint64_t s_copy_va;      // 0x08: I32 [1]
    uint64_t v_cur_va;       // 0x10: F32 [v_half]
    uint64_t v_del_va;       // 0x18: F32 [v_half]
    uint64_t v_dst_va;       // 0x20: F32 [v_half] (recurrent state write target)
    uint64_t v_full_va;      // 0x28: F32 [2 * v_half]
    uint32_t v_half;         // 0x30
    uint32_t vs_nb1;         // 0x34: byte stride of v_states rows
};
static_assert(sizeof(ka_zaya_cca_v_bs1_t) == 56, "ka_zaya_cca_v_bs1_t size");

struct alignas(8) ka_zaya_cca_qk_bs1_t {
    uint64_t conv_states_va; // 0x00: F32 [2 * ch, rs_rows]
    uint64_t s_copy_va;      // 0x08: I32 [1]
    uint64_t q_proj_va;      // 0x10: F32 [n_head_q * 128]
    uint64_t k_proj_va;      // 0x18: F32 [n_head_kv * 128]
    uint64_t w_dw_va;        // 0x20: F16 [2, ch]
    uint64_t dw_bias_va;     // 0x28: F32 [ch] (0 if null)
    uint64_t w_grp_va;       // 0x30: F16 [128, 128, n_grp, 2]
    uint64_t grp_bias_va;    // 0x38: F32 [ch] (0 if null)
    uint64_t qk_temp_va;     // 0x40: F32 [n_head_kv]
    uint64_t inp_pos_va;     // 0x48: I32 [1]
    uint64_t dst_conv_va;    // 0x50: F32 [2 * ch]
    uint64_t out_q_va;       // 0x58: F32 [128, n_head_q]
    uint64_t out_k_va;       // 0x60: F32 [128, n_head_kv]
    uint32_t cs_nb1;         // 0x68: byte stride of conv_states rows
    uint32_t w_nb1;          // 0x6c: byte stride of w_grp dim1
    uint32_t w_nb2;          // 0x70: byte stride of w_grp dim2 (per group)
    uint32_t w_nb3;          // 0x74: byte stride of w_grp dim3 (tap 1 offset)
    uint32_t n_head_q;       // 0x78
    uint32_t n_head_kv;      // 0x7c
    uint32_t n_kv_grp;       // 0x80: n_head_q / n_head_kv
    uint32_t n_rot;          // 0x84: rotated dims (even, <= 128)
    float    eps;            // 0x88
    float    log2_theta_sc;  // 0x8c: log2(pow(freq_base, -2.0f / n_rot))
    float    freq_scale;     // 0x90
    uint32_t has_biases;     // 0x94: bit0=dw_bias, bit1=grp_bias
};
static_assert(sizeof(ka_zaya_cca_qk_bs1_t) == 152, "ka_zaya_cca_qk_bs1_t size");

struct alignas(8) ka_zaya_svdq_l2_se_t {
    uint64_t x_va;           // 0x00: F32 [d_in]
    uint64_t l2a_va;         // 0x08: F16 [d_in, rank, n_expert]
    uint64_t l2b_va;         // 0x10: F16 [d_in, rank, n_expert] (optional, 0 if single)
    uint64_t ids_va;         // 0x18: I32 [1]
    uint64_t se_ids_va;      // 0x20: I32 [n_se] (0 if n_se == 0)
    uint64_t w_va;           // 0x28: F32 [1] optional skip-weight (0 if none)
    uint64_t za_va;          // 0x30: F32 [rank]
    uint64_t zb_va;          // 0x38: F32 [rank]
    uint32_t d_in;           // 0x40
    uint32_t rank;           // 0x44
    uint32_t n_expert;       // 0x48
    uint32_t n_se;           // 0x4c
    uint32_t l2_nb1;         // 0x50
    uint32_t l2_nb2;         // 0x54
    uint32_t x_nb1;          // 0x58: byte stride between expert slots in x (0 if shared)
    uint32_t pad1;           // 0x5c
};
static_assert(sizeof(ka_zaya_svdq_l2_se_t) == 96, "ka_zaya_svdq_l2_se_t size");

struct alignas(8) ka_zaya_flute_se_gu_t {
    uint64_t x_va;           // 0x00
    uint64_t ids_va;         // 0x08
    uint64_t se_ids_va;      // 0x10
    uint64_t dst_va;         // 0x18
    uint64_t up_p_va;        // 0x20
    uint64_t up_s_va;        // 0x28
    uint64_t up_lut_va;      // 0x30
    uint64_t up_l1_va;       // 0x38
    uint64_t up_z_va;        // 0x40
    uint64_t up_se_va;       // 0x48
    uint64_t gt_p_va;        // 0x50
    uint64_t gt_s_va;        // 0x58
    uint64_t gt_lut_va;      // 0x60
    uint64_t gt_l1_va;       // 0x68
    uint64_t gt_z_va;        // 0x70
    uint64_t gt_se_va;       // 0x78
    uint32_t d_out;          // 0x80
    uint32_t n_words;        // 0x84
    uint32_t wpg_shift;      // 0x88
    uint32_t rank;           // 0x8c
    uint32_t n_expert;       // 0x90
    uint32_t n_se;           // 0x94
    uint32_t p_nb1;          // 0x98
    uint32_t p_nb2;          // 0x9c
    uint32_t s_nb1;          // 0xa0
    uint32_t s_nb2;          // 0xa4
    uint32_t l1_nb1;         // 0xa8
    uint32_t l1_nb2;         // 0xac
    uint32_t se_nb1;         // 0xb0
    uint32_t se_nb2;         // 0xb4
    uint32_t flags;          // 0xb8: bit0=up_csr, bit1=gt_csr, bit2=up_csr_f16, bit3=gt_csr_f16, bit4=up_bias, bit5=gt_bias
    uint32_t pad0;           // 0xbc
    uint64_t up_rp_va;       // 0xc0
    uint64_t up_ci_va;       // 0xc8
    uint64_t up_cv_va;       // 0xd0
    uint64_t up_bias_va;     // 0xd8
    uint64_t gt_rp_va;       // 0xe0
    uint64_t gt_ci_va;       // 0xe8
    uint64_t gt_cv_va;       // 0xf0
    uint64_t gt_bias_va;     // 0xf8
    uint64_t w_va;           // 0x100: optional skip-weight pointer (if != 0 && *w_va == 0.0f -> early exit!)
};
static_assert(sizeof(ka_zaya_flute_se_gu_t) == 264, "ka_zaya_flute_se_gu_t size");

struct alignas(8) ka_zaya_flute_se_dr_t {
    uint64_t x_va;           // 0x00
    uint64_t ids_va;         // 0x08
    uint64_t se_ids_va;      // 0x10
    uint64_t weights_va;     // 0x18
    uint64_t p_va;           // 0x20
    uint64_t s_va;           // 0x28
    uint64_t lut_va;         // 0x30
    uint64_t l1_va;          // 0x38
    uint64_t z_va;           // 0x40
    uint64_t se_va;          // 0x48
    uint64_t hb_va;          // 0x50
    uint64_t hs_va;          // 0x58
    uint64_t r_va;           // 0x60
    uint64_t rb_va;          // 0x68
    uint64_t rs_va;          // 0x70
    uint64_t dst_va;         // 0x78
    uint32_t d_out;          // 0x80
    uint32_t n_words;        // 0x84
    uint32_t wpg_shift;      // 0x88
    uint32_t rank;           // 0x8c
    uint32_t n_expert;       // 0x90
    uint32_t n_se;           // 0x94
    uint32_t p_nb1;          // 0x98
    uint32_t p_nb2;          // 0x9c
    uint32_t s_nb1;          // 0xa0
    uint32_t s_nb2;          // 0xa4
    uint32_t l1_nb1;         // 0xa8
    uint32_t l1_nb2;         // 0xac
    uint32_t se_nb1;         // 0xb0
    uint32_t se_nb2;         // 0xb4
    uint32_t res_flags;      // 0xb8: bit0..3=hb/hs/rb/rs vec, bit4=csr, bit5=csr_f16, bit6=bias, bit7=plain_moe_down
    uint32_t x_nb1;          // 0xbc: byte stride between expert slots in x (0 if shared)
    uint64_t rp_va;          // 0xc0
    uint64_t ci_va;          // 0xc8
    uint64_t cv_va;          // 0xd0
    uint64_t bias_va;        // 0xd8
};
static_assert(sizeof(ka_zaya_flute_se_dr_t) == 224, "ka_zaya_flute_se_dr_t size");

struct alignas(8) ka_zaya_router_fc1_t {
    uint64_t x_va;           // 0x00: F32 [256]
    uint64_t norm_w_va;      // 0x08: F32 [256]
    uint64_t fc1_va;         // 0x10: F32 [256, 256]
    uint64_t fc1_b_va;       // 0x18: F32 [256]
    uint64_t dst_va;         // 0x20: F32 [256]
    float    eps;            // 0x28
    uint32_t pad0;           // 0x2c
};
static_assert(sizeof(ka_zaya_router_fc1_t) == 48, "ka_zaya_router_fc1_t size");

struct alignas(8) ka_zaya_router_fc2_t {
    uint64_t x_va;           // 0x00: F32 [256]
    uint64_t fc2_va;         // 0x08: F32 [256, 256]
    uint64_t fc2_b_va;       // 0x10: F32 [256]
    uint64_t dst_va;         // 0x18: F32 [256]
};
static_assert(sizeof(ka_zaya_router_fc2_t) == 32, "ka_zaya_router_fc2_t size");

struct alignas(8) ka_zaya_router_out_topk1_t {
    uint64_t x_va;           // 0x00: F32 [256]
    uint64_t out_w_va;       // 0x08: F32 [256, n_out]
    uint64_t bal_b_va;       // 0x10: F32 [n_out]
    uint64_t out_w_dst_va;   // 0x18: F32 [1]
    uint64_t out_i_dst_va;   // 0x20: I32 [1]
    uint32_t n_out;          // 0x28
    uint32_t pad0;           // 0x2c
};
static_assert(sizeof(ka_zaya_router_out_topk1_t) == 48, "ka_zaya_router_out_topk1_t size");

struct alignas(8) ka_mul_mat_qkv4_t {
    uint64_t wq_va;          // 0x00
    uint64_t wk_va;          // 0x08
    uint64_t wvc_va;         // 0x10
    uint64_t wvd_va;         // 0x18
    uint64_t x_va;           // 0x20
    uint64_t dstq_va;        // 0x28
    uint64_t dstk_va;        // 0x30
    uint64_t dstvc_va;       // 0x38
    uint64_t dstvd_va;       // 0x40
    uint32_t K_blk;          // 0x48: K / 32
    uint32_t nq;             // 0x4c
    uint32_t nk;             // 0x50
    uint32_t nvc;            // 0x54
    uint32_t nvd;            // 0x58
    uint32_t nb01;           // 0x5c
};
static_assert(sizeof(ka_mul_mat_qkv4_t) == 96, "ka_mul_mat_qkv4_t size");

struct alignas(8) ka_zaya_gate_down_eda_t {
    uint64_t w_va;           // 0x00: F32 [K, N]
    uint64_t x_va;           // 0x08: F32 [K]
    uint64_t b_va;           // 0x10: F32 [N]
    uint64_t prev_va;        // 0x18: F32 [N] (0 if !has_eda)
    uint64_t eda_va;         // 0x20: F32 [N] (0 if !has_eda)
    uint64_t dst_va;         // 0x28: F32 [N]
    uint32_t K;              // 0x30
    uint32_t N;              // 0x34
    uint32_t nb01;           // 0x38
    uint32_t has_eda;        // 0x3c: bit0=has_eda, bit1=eda_is_vec
};
static_assert(sizeof(ka_zaya_gate_down_eda_t) == 64, "ka_zaya_gate_down_eda_t size");

struct alignas(8) ka_zaya_res_scale_norm_t {
    uint64_t h_va;           // 0x00: F32 [ne0, n_tok]
    uint64_t hb_va;          // 0x08: F32 [ne0 or 1]
    uint64_t hs_va;          // 0x10: F32 [ne0 or 1]
    uint64_t r_va;           // 0x18: F32 [ne0, n_tok]
    uint64_t rb_va;          // 0x20: F32 [ne0 or 1]
    uint64_t rs_va;          // 0x28: F32 [ne0 or 1]
    uint64_t norm_w_va;      // 0x30: F32 [ne0]
    uint64_t res_dst_va;     // 0x38: F32 [ne0, n_tok]
    uint64_t norm_dst_va;    // 0x40: F32 [ne0, n_tok]
    uint32_t ne0;            // 0x48
    float    eps;            // 0x4c
    uint32_t res_flags;      // 0x50: bit0..3 = hb/hs/rb/rs vec
    uint32_t stride_b;       // 0x54: byte stride per token (= ne0 * 4)
};
static_assert(sizeof(ka_zaya_res_scale_norm_t) == 88, "ka_zaya_res_scale_norm_t size");

inline void append_zaya_mega_kernels(std::string & s) {
    // Helper: emit GELU_ERF in-place on v_val using scratch v_a, v_t, v_p, v_s
    auto emit_gelu_erf = [&](int v_val, int v_a, int v_t, int v_p, int v_s) {
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32  v%d, 0x7fffffff, v%d\n"
            "  v_mul_f32_e32  v%d, 0x3f3504f3, v%d\n"
            "  v_mul_f32_e32  v%d, 0x3ea7ba05, v%d\n"
            "  v_add_f32_e32  v%d, 0x3f800000, v%d\n"
            "  v_rcp_f32_e32  v%d, v%d\n"
            "  v_mov_b32_e32  v%d, 0xbfba00e3\n"
            "  v_fmac_f32_e32 v%d, 0x3f87dc22, v%d\n"
            "  v_mul_f32_e32  v%d, v%d, v%d\n"
            "  v_add_f32_e32  v%d, 0x3fb5f0e3, v%d\n"
            "  v_mul_f32_e32  v%d, v%d, v%d\n"
            "  v_add_f32_e32  v%d, 0xbe91a98e, v%d\n"
            "  v_mul_f32_e32  v%d, v%d, v%d\n"
            "  v_add_f32_e32  v%d, 0x3e827906, v%d\n"
            "  v_mul_f32_e32  v%d, v%d, v%d\n"
            "  v_mul_f32_e32  v%d, v%d, v%d\n"
            "  v_mul_f32_e32  v%d, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32  v%d, v%d\n"
            "  v_mul_f32_e32  v%d, v%d, v%d\n"
            "  v_sub_f32_e32  v%d, 0x3f800000, v%d\n"
            "  v_and_b32_e32  v%d, 0x80000000, v%d\n"
            "  v_or_b32_e32   v%d, v%d, v%d\n"
            "  v_add_f32_e32  v%d, 0x3f800000, v%d\n"
            "  v_mul_f32_e32  v%d, 0x3f000000, v%d\n"
            "  v_mul_f32_e32  v%d, v%d, v%d\n",
            v_a, v_val,
            v_a, v_a,
            v_t, v_a,
            v_t, v_t,
            v_t, v_t,
            v_p,
            v_p, v_t,
            v_p, v_p, v_t,
            v_p, v_p,
            v_p, v_p, v_t,
            v_p, v_p,
            v_p, v_p, v_t,
            v_p, v_p,
            v_p, v_p, v_t,
            v_a, v_a, v_a,
            v_a, v_a,
            v_a, v_a,
            v_p, v_p, v_a,
            v_p, v_p,
            v_s, v_val,
            v_p, v_p, v_s,
            v_p, v_p,
            v_p, v_p,
            v_val, v_val, v_p);
        s += buf;
    };

    // Helper: emit 256x256 F32 matvec + bias + GELU_ERF using 32 subwarps of 8 lanes!
    //   Input vector in LDS at src_lds_off (0 or 1024), output stored to LDS at dst_lds_off (1024 or 0).
    //   Matrix base in s[w_sgpr : w_sgpr+1], bias base in s[b_sgpr : b_sgpr+1].
    //   v1 = sub_id (0..31), v2 = sub_lane (0..7), v3 = sub_lane * 16 (0..112 byte offset)
    auto emit_router_fc256 = [&](const char * lbl, int w_sgpr, int b_sgpr, int src_lds_off, int dst_lds_off) {
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  ; --- Router FC 256x256 + bias + GELU_ERF (%s) ---\n"
            "  s_mov_b32 s36, 0\n"
            "%s_rloop:\n"
            "  s_cmp_lt_u32 s36, 256\n"
            "  s_cbranch_scc0 %s_done\n"
            "  v_add_nc_u32_e32 v4, s36, v1            ; row = r_base + sub_id\n"
            "  v_lshlrev_b32_e32 v5, 10, v4            ; row * 1024 bytes\n"
            "  v_add_nc_u32_e32 v5, v5, v3             ; + sub_lane * 16\n"
            "  v_mov_b32_e32 v6, 0                     ; acc\n"
            "  v_mov_b32_e32 v7, v3                    ; lds_off = sub_lane * 16\n"
            "  s_mov_b32 s37, 0\n"
            "%s_kloop:\n"
            "  s_cmp_lt_u32 s37, 2\n"
            "  s_cbranch_scc0 %s_kdone\n"
            "  global_load_b128 v[8:11],  v5, s[%d:%d]\n"
            "  ds_load_b128     v[12:15], v7 offset:%d\n"
            "  global_load_b128 v[16:19], v5, s[%d:%d] offset:128\n"
            "  ds_load_b128     v[20:23], v7 offset:%d\n"
            "  global_load_b128 v[24:27], v5, s[%d:%d] offset:256\n"
            "  ds_load_b128     v[28:31], v7 offset:%d\n"
            "  global_load_b128 v[32:35], v5, s[%d:%d] offset:384\n"
            "  ds_load_b128     v[36:39], v7 offset:%d\n"
            "  s_waitcnt vmcnt(3) lgkmcnt(3)\n"
            "  v_fmac_f32_e32 v6, v8,  v12\n"
            "  v_fmac_f32_e32 v6, v9,  v13\n"
            "  v_fmac_f32_e32 v6, v10, v14\n"
            "  v_fmac_f32_e32 v6, v11, v15\n"
            "  s_waitcnt vmcnt(2) lgkmcnt(2)\n"
            "  v_fmac_f32_e32 v6, v16, v20\n"
            "  v_fmac_f32_e32 v6, v17, v21\n"
            "  v_fmac_f32_e32 v6, v18, v22\n"
            "  v_fmac_f32_e32 v6, v19, v23\n"
            "  s_waitcnt vmcnt(1) lgkmcnt(1)\n"
            "  v_fmac_f32_e32 v6, v24, v28\n"
            "  v_fmac_f32_e32 v6, v25, v29\n"
            "  v_fmac_f32_e32 v6, v26, v30\n"
            "  v_fmac_f32_e32 v6, v27, v31\n"
            "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
            "  v_fmac_f32_e32 v6, v32, v36\n"
            "  v_fmac_f32_e32 v6, v33, v37\n"
            "  v_fmac_f32_e32 v6, v34, v38\n"
            "  v_fmac_f32_e32 v6, v35, v39\n"
            "  v_add_nc_u32_e32 v5, 512, v5\n"
            "  v_add_nc_u32_e32 v7, 512, v7\n"
            "  s_add_u32 s37, s37, 1\n"
            "  s_branch %s_kloop\n"
            "%s_kdone:\n"
            "  ; 8-lane subwarp sum reduction\n"
            "  ds_swizzle_b32 v8, v6 offset:0x101f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32  v6, v6, v8\n"
            "  ds_swizzle_b32 v8, v6 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32  v6, v6, v8\n"
            "  ds_swizzle_b32 v8, v6 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32  v6, v6, v8\n"
            "  ; sub_lane == 0 adds bias, applies GELU_ERF, stores to LDS\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v2\n"
            "  s_and_saveexec_b32 s38, vcc_lo\n"
            "  s_cbranch_execz %s_skip_st\n"
            "  v_lshlrev_b32_e32 v7, 2, v4             ; row * 4\n"
            "  global_load_b32   v8, v7, s[%d:%d]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_add_f32_e32     v6, v6, v8\n",
            lbl, lbl, lbl, lbl, lbl,
            w_sgpr, w_sgpr + 1, src_lds_off,
            w_sgpr, w_sgpr + 1, src_lds_off + 128,
            w_sgpr, w_sgpr + 1, src_lds_off + 256,
            w_sgpr, w_sgpr + 1, src_lds_off + 384,
            lbl, lbl, lbl, b_sgpr, b_sgpr + 1);
        s += buf;
        emit_gelu_erf(6, 8, 9, 10, 11);
        std::snprintf(buf, sizeof(buf),
            "  ds_store_b32 v7, v6 offset:%d\n"
            "%s_skip_st:\n"
            "  s_mov_b32 exec_lo, s38\n"
            "  s_add_u32 s36, s36, 32\n"
            "  s_branch %s_rloop\n"
            "%s_done:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n",
            dst_lds_off, lbl, lbl, lbl);
        s += buf;
    };

    // =========================================================================
    // 1. zaya_router_mlp_topk1_d256:
    //    Grid = { n_tok, 1, 1 }, WG = { 256, 1, 1 } (8 wave32s, 2112 B LDS)
    //    LDS: 0..1023 = s_h[256], 1024..2047 = s_tmp[256], 2048..2079 = s_red[8]
    // =========================================================================
    s += R"ASM(
.kernel zaya_router_mlp_topk1_d256
  .workgroup_id x
  .vgprs 40
  .sgprs 48
  .lds 2112
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x0       ; s[4:5]=x_va,     s[6:7]=norm_w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; s[8:9]=fc1_va,   s[10:11]=fc1_b_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; s[12:13]=fc2_va, s[14:15]=fc2_b_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; s[16:17]=out_w,  s[18:19]=bal_b
  s_load_b128 s[20:23], s[0:1], 0x40      ; s[20:21]=out_w_dst, s[22:23]=out_i_dst
  s_load_b128 s[24:27], s[0:1], 0x50      ; s24=n_out, s25=eps, s26=x_nb1
  s_waitcnt lgkmcnt(0)

  ; Advance x_va by tok * x_nb1 (s2 = wg_x = tok)
  s_mul_i32    s28, s2, s26
  s_mul_hi_u32 s29, s2, s26
  s_add_u32    s4,  s4, s28
  s_addc_u32   s5,  s5, s29

  ; Step 1: RMSNorm(x[tok, 0..255], norm_w, eps) -> s_h[0..255]
  v_lshlrev_b32_e32 v4, 2, v0             ; tid * 4
  global_load_b32   v5, v4, s[4:5]        ; xv
  global_load_b32   v6, v4, s[6:7]        ; nw
  s_waitcnt vmcnt(0)
  v_mul_f32_e32     v7, v5, v5            ; xv^2
  ; Wave32 reduction
  ds_swizzle_b32 v8, v7 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8

  v_and_b32_e32     v16, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v17, 5,  v0           ; wave_id (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v16
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lzrm_wred_done
  v_lshlrev_b32_e32 v8, 2, v17
  ds_store_b32      v8, v7 offset:2048
.Lzrm_wred_done:
  s_mov_b32 exec_lo, s30
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Wave 0 combines 8 wave sums -> s_red[0] = rsqrt(sum/256 + eps)
  v_cmp_eq_u32_e32 vcc_lo, 0, v17
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lzrm_norm_done
  v_mov_b32_e32    v7, 0
  v_cmp_gt_u32_e32 vcc_lo, 8, v16
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lzrm_ld8_done
  v_lshlrev_b32_e32 v8, 2, v16
  ds_load_b32       v7, v8 offset:2048
  s_waitcnt lgkmcnt(0)
.Lzrm_ld8_done:
  s_mov_b32 exec_lo, s31
  ds_swizzle_b32 v8, v7 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  v_mul_f32_e32  v7, 0x3b800000, v7       ; sum / 256.0f (1/256 = 0x3b800000)
  v_add_f32_e32  v7, s25, v7              ; + eps
  v_rsq_f32_e32  v7, v7
  v_cmp_eq_u32_e32 vcc_lo, 0, v16
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lzrm_st0_done
  v_mov_b32_e32  v8, 0
  ds_store_b32   v8, v7 offset:2048
.Lzrm_st0_done:
  s_mov_b32 exec_lo, s31
.Lzrm_norm_done:
  s_mov_b32 exec_lo, s30
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32  v8, 0
  ds_load_b32    v7, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v5, v5, v7
  v_mul_f32_e32  v5, v5, v6
  ds_store_b32   v4, v5                   ; s_h[tid]
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Precompute subwarp indices for FC1/FC2/out_w
  v_lshrrev_b32_e32 v1, 3, v0             ; sub_id   = tid >> 3 (0..31)
  v_and_b32_e32     v2, 7, v0             ; sub_lane = tid & 7  (0..7)
  v_lshlrev_b32_e32 v3, 4, v2             ; sub_lane * 16 bytes
)ASM";
    emit_router_fc256(".Lzrm_fc1", 8, 10, 0, 1024);
    emit_router_fc256(".Lzrm_fc2", 12, 14, 1024, 0);

    s += R"ASM(
  ; Step 4: out_w projection (n_out <= 32 rows, 1 row per subwarp 0..n_out-1) -> s_tmp[0..n_out-1]
  v_cmp_gt_u32_e32 vcc_lo, s24, v1        ; sub_id < n_out
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lzrm_out_done
  v_lshlrev_b32_e32 v5, 10, v1            ; sub_id * 1024 bytes
  v_add_nc_u32_e32  v5, v5, v3            ; + sub_lane * 16
  v_mov_b32_e32     v6, 0
  v_mov_b32_e32     v7, v3
  s_mov_b32         s37, 0
.Lzrm_okloop:
  s_cmp_lt_u32 s37, 2
  s_cbranch_scc0 .Lzrm_okdone
  global_load_b128 v[8:11],  v5, s[16:17]
  ds_load_b128     v[12:15], v7
  global_load_b128 v[16:19], v5, s[16:17] offset:128
  ds_load_b128     v[20:23], v7 offset:128
  global_load_b128 v[24:27], v5, s[16:17] offset:256
  ds_load_b128     v[28:31], v7 offset:256
  global_load_b128 v[32:35], v5, s[16:17] offset:384
  ds_load_b128     v[36:39], v7 offset:384
  s_waitcnt vmcnt(3) lgkmcnt(3)
  v_fmac_f32_e32 v6, v8,  v12
  v_fmac_f32_e32 v6, v9,  v13
  v_fmac_f32_e32 v6, v10, v14
  v_fmac_f32_e32 v6, v11, v15
  s_waitcnt vmcnt(2) lgkmcnt(2)
  v_fmac_f32_e32 v6, v16, v20
  v_fmac_f32_e32 v6, v17, v21
  v_fmac_f32_e32 v6, v18, v22
  v_fmac_f32_e32 v6, v19, v23
  s_waitcnt vmcnt(1) lgkmcnt(1)
  v_fmac_f32_e32 v6, v24, v28
  v_fmac_f32_e32 v6, v25, v29
  v_fmac_f32_e32 v6, v26, v30
  v_fmac_f32_e32 v6, v27, v31
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32 v6, v32, v36
  v_fmac_f32_e32 v6, v33, v37
  v_fmac_f32_e32 v6, v34, v38
  v_fmac_f32_e32 v6, v35, v39
  v_add_nc_u32_e32 v5, 512, v5
  v_add_nc_u32_e32 v7, 512, v7
  s_add_u32 s37, s37, 1
  s_branch .Lzrm_okloop
.Lzrm_okdone:
  ds_swizzle_b32 v8, v6 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v8
  ds_swizzle_b32 v8, v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v8
  ds_swizzle_b32 v8, v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v8
  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lzrm_ost_done
  v_lshlrev_b32_e32 v7, 2, v1
  ds_store_b32      v7, v6 offset:1024    ; s_tmp[sub_id] = logit
.Lzrm_ost_done:
  s_mov_b32 exec_lo, s39
.Lzrm_out_done:
  s_mov_b32 exec_lo, s38
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Step 5: Wave 0 Softmax + BalBias + TopK(k=1) + Skip-Expert Mask
  v_and_b32_e32     v16, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v17, 5,  v0           ; wave_id (0..7)
  v_cmp_eq_u32_e32 vcc_lo, 0, v17         ; wave_id == 0
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lzrm_exit

  ; Load logit & bal_bias for lane < n_out (else -inf / 0)
  v_mov_b32_e32 v5, 0xff800000            ; -inf
  v_mov_b32_e32 v6, 0                     ; bal_bias
  v_cmp_gt_u32_e32 vcc_lo, s24, v16       ; lane < n_out
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lzrm_sm_ld_done
  v_lshlrev_b32_e32 v7, 2, v16
  ds_load_b32       v5, v7 offset:1024
  global_load_b32   v6, v7, s[18:19]
  s_waitcnt vmcnt(0) lgkmcnt(0)
.Lzrm_sm_ld_done:
  s_mov_b32 exec_lo, s39

  ; max_l across wave32
  v_mov_b32_e32 v7, v5
  ds_swizzle_b32 v8, v7 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8

  ; ex = (lane < n_out) ? exp(logit - max_l) : 0.0f
  v_sub_f32_e32  v8, v5, v7
  v_mul_f32_e32  v8, 0x3fb8aa3b, v8       ; * log2(e)
  v_exp_f32_e32  v8, v8
  v_cmp_gt_u32_e32 vcc_lo, s24, v16
  v_mov_b32_e32  v9, 0
  v_cndmask_b32_e32 v8, v9, v8, vcc_lo    ; ex

  ; sum across wave32
  v_mov_b32_e32 v9, v8
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  v_rcp_f32_e32  v9, v9
  v_mul_f32_e32  v8, v8, v9               ; prob

  ; Store prob[lane] to s_tmp[lane] (LDS 1024) so lane 0 can read prob[best_i] cleanly
  v_lshlrev_b32_e32 v7, 2, v16
  ds_store_b32      v7, v8 offset:1024
  s_waitcnt lgkmcnt(0)

  ; best_v = (lane < n_out) ? (prob + bal_bias) : -inf; best_i = lane
  v_add_f32_e32  v10, v8, v6
  v_mov_b32_e32  v11, 0xff800000
  v_cmp_gt_u32_e32 vcc_lo, s24, v16
  v_cndmask_b32_e32 v10, v11, v10, vcc_lo ; best_v
  v_mov_b32_e32  v11, v16                 ; best_i
)ASM";
    const char * sw_masks[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v12, v10 offset:%s\n"
            "  ds_swizzle_b32 v13, v11 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  ; take (v12, v13) if (v12 > v10) || (v12 == v10 && v13 < v11)\n"
            "  v_cmp_gt_f32_e32 vcc_lo, v12, v10\n"
            "  s_mov_b32        s32, vcc_lo\n"
            "  v_cmp_eq_f32_e32 vcc_lo, v12, v10\n"
            "  s_mov_b32        s33, vcc_lo\n"
            "  v_cmp_lt_u32_e32 vcc_lo, v13, v11\n"
            "  s_and_b32        s33, s33, vcc_lo\n"
            "  s_or_b32         vcc_lo, s32, s33\n"
            "  v_cndmask_b32_e32 v10, v10, v12, vcc_lo\n"
            "  v_cndmask_b32_e32 v11, v11, v13, vcc_lo\n",
            sw_masks[st], sw_masks[st]);
        s += buf;
    }
    s += R"ASM(
  ; Lane 0 writes out_weights[tok] and out_safe_idx[tok]
  v_cmp_eq_u32_e32 vcc_lo, 0, v16
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lzrm_exit
  v_lshlrev_b32_e32 v7, 2, v11            ; best_i * 4
  ds_load_b32       v8, v7 offset:1024    ; win_prob = prob[best_i]
  s_waitcnt lgkmcnt(0)
  s_sub_u32         s32, s24, 1           ; n_exp = n_out - 1
  s_sub_u32         s33, s32, 1           ; n_exp - 1
  v_cmp_le_u32_e32  vcc_lo, s32, v11      ; is_skip = (n_exp <= best_i)
  v_mov_b32_e32     v9, 0
  v_cndmask_b32_e32 v8, v8, v9, vcc_lo    ; out_w = is_skip ? 0.0f : win_prob
  v_mov_b32_e32     v9, s33
  v_cndmask_b32_e32 v11, v11, v9, vcc_lo  ; out_i = is_skip ? (n_exp - 1) : best_i
  s_lshl_b32        s34, s2, 2            ; tok * 4
  v_mov_b32_e32     v7, s34
  global_store_b32  v7, v8,  s[20:21]
  global_store_b32  v7, v11, s[22:23]
.Lzrm_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 2. zaya_cca_v_bs1_f32:
    //    Grid = { ceil(v_half / 64), 1, 1 }, WG = { 64, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel zaya_cca_v_bs1_f32
  .workgroup_id x
  .vgprs 12
  .sgprs 28
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0       ; v_states_va, s_copy_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; v_cur_va, v_del_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; v_dst_va, v_full_va
  s_load_b64  s[16:17], s[0:1], 0x30      ; v_half, vs_nb1
  v_lshl_add_u32 v1, s2, 6, v0            ; i = wg_x * 64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1        ; i < v_half
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lzcv_done

  s_load_b32   s18, s[6:7], 0x0           ; src_row = s_copy_main[0]
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s22, s18, s17
  s_mul_hi_u32 s23, s18, s17
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23

  v_lshlrev_b32_e32 v2, 2, v1             ; i * 4
  global_load_b32   v3, v2, s[4:5]        ; prev
  global_load_b32   v4, v2, s[8:9]        ; vc
  global_load_b32   v5, v2, s[10:11]      ; vd
  s_waitcnt vmcnt(0)

  global_store_b32  v2, v5, s[12:13]      ; v_dst[i] = vd
  global_store_b32  v2, v4, s[14:15]      ; v_full[i] = vc
  v_add_nc_u32_e32  v6, s16, v1           ; v_half + i
  v_lshlrev_b32_e32 v6, 2, v6
  global_store_b32  v6, v3, s[14:15]      ; v_full[v_half + i] = prev
.Lzcv_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 3. zaya_cca_qk_bs1_hd128:
    //    51-node bs=1 ZAYA CCA QK mega-kernel (HD = 128)!
    //    Grid = { n_head_q + n_head_kv, 1, 1 }, WG = { 256, 1, 1 } (8 wave32s, 1600 B LDS)
    //    Optimized: register-cached s_h0/s_h1 (0 LDS reads in Step 2!), batched 4x b128 slc
    //    weight loads (16 -> 4 DRAM round-trips!), 3-cycle DPP subwarp reduce, 1 less barrier!
    // =========================================================================
    s += R"ASM(
.kernel zaya_cca_qk_bs1_hd128
  .workgroup_id x
  .vgprs 64
  .sgprs 64
  .lds 1600
  .kernarg_size 152
  .max_workgroup_size 256
  .arg by_value 0 152

  s_load_b128 s[4:7],   s[0:1], 0x0       ; s[4:5]=conv_states, s[6:7]=s_copy
  s_load_b128 s[8:11],  s[0:1], 0x10      ; s[8:9]=q_proj,      s[10:11]=k_proj
  s_load_b128 s[12:15], s[0:1], 0x20      ; s[12:13]=w_dw,      s[14:15]=dw_bias
  s_load_b128 s[16:19], s[0:1], 0x30      ; s[16:17]=w_grp,     s[18:19]=grp_bias
  s_load_b128 s[20:23], s[0:1], 0x40      ; s[20:21]=qk_temp,   s[22:23]=inp_pos
  s_load_b128 s[24:27], s[0:1], 0x50      ; s[24:25]=dst_conv,  s[26:27]=out_q
  s_load_b128 s[28:31], s[0:1], 0x60      ; s[28:29]=out_k,     s30=cs_nb1, s31=w_nb1
  s_load_b128 s[32:35], s[0:1], 0x70      ; s32=w_nb2, s33=w_nb3, s34=n_head_q, s35=n_head_kv
  s_load_b128 s[36:39], s[0:1], 0x80      ; s36=n_kv_grp, s37=n_rot, s38=eps, s39=log2_theta_sc
  s_load_b64  s[40:41], s[0:1], 0x90      ; s40=freq_scale, s41=has_biases
  s_waitcnt lgkmcnt(0)

  ; s2 = g (0..n_head_q+n_head_kv-1); s42 = n_grp; s43 = ch = n_grp*128; s44 = g_off = g*128
  s_add_u32 s42, s34, s35
  s_lshl_b32 s43, s42, 7                  ; ch = n_grp * 128
  s_lshl_b32 s44, s2,  7                  ; g_off = g * 128
  s_lshl_b32 s45, s43, 2                  ; ch * 4 bytes

  ; Load src_row = s_copy_main[0] -> s46, advance conv_states to prev_row -> s[4:5]
  s_load_b32   s46, s[6:7], 0x0
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s48, s46, s30
  s_mul_hi_u32 s49, s46, s30
  s_add_u32    s4,  s4,  s48
  s_addc_u32   s5,  s5,  s49

  ; Step 1 (tid < 128): DW Conv1d (d_k=2, F16) -> s_h0[0..127], s_h1[0..127], and update dst_conv
  v_mov_b32_e32 v20, 0                    ; p1_reg
  v_mov_b32_e32 v21, 0                    ; p2_reg
  v_cmp_gt_u32_e32 vcc_lo, 128, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lzqk_dw_done

  v_add_nc_u32_e32  v1, s44, v0           ; ch_idx = g_off + tid
  v_lshlrev_b32_e32 v2, 2,   v1           ; ch_idx * 4 bytes
  v_add_nc_u32_e32  v3, s45, v2           ; (ch + ch_idx) * 4 bytes
  global_load_b32   v4,  v2, s[4:5]       ; p0 = prev_row[ch_idx]
  global_load_b32   v20, v3, s[4:5]       ; p1_reg = prev_row[ch + ch_idx]
  global_load_b32   v5,  v2, s[12:13]     ; half2 w_dw[ch_idx] (4 bytes)
  s_cmp_lt_u32 s2, s34
  s_cbranch_scc0 .Lzqk_ld_k
  global_load_b32 v21, v2, s[8:9]
  s_branch .Lzqk_ld_p2_done
.Lzqk_ld_k:
  s_sub_u32       s48, s2, s34
  s_lshl_b32      s48, s48, 9             ; (g - n_head_q) * 512 bytes
  v_lshlrev_b32_e32 v6, 2, v0
  v_add_nc_u32_e32  v6, s48, v6
  global_load_b32 v21, v6, s[10:11]
.Lzqk_ld_p2_done:
  v_mov_b32_e32 v7, 0                     ; dwb = 0
  s_and_b32 s48, s41, 1
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lzqk_no_dwb
  global_load_b32 v7, v2, s[14:15]
.Lzqk_no_dwb:
  s_waitcnt vmcnt(0)

  v_cvt_f32_f16_e32 v8, v5
  v_lshrrev_b32_e32 v9, 16, v5
  v_cvt_f32_f16_e32 v9, v9
  v_mov_b32_e32  v10, v7
  v_fmac_f32_e32 v10, v8, v4
  v_fmac_f32_e32 v10, v9, v20
  v_mov_b32_e32  v11, v7
  v_fmac_f32_e32 v11, v8, v20
  v_fmac_f32_e32 v11, v9, v21
  v_lshlrev_b32_e32 v12, 2, v0            ; tid * 4
  ds_store_b32   v12, v10                 ; s_h0[tid]
  ds_store_b32   v12, v11 offset:512      ; s_h1[tid]
.Lzqk_dw_done:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Update dst_conv in-place after barrier (safe even if aliasing conv_states[src_row])
  v_cmp_gt_u32_e32 vcc_lo, 128, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lzqk_st_conv_done
  v_add_nc_u32_e32  v1, s44, v0
  v_lshlrev_b32_e32 v2, 2,   v1
  v_add_nc_u32_e32  v3, s45, v2
  global_store_b32  v2, v20, s[24:25]
  global_store_b32  v3, v21, s[24:25]
.Lzqk_st_conv_done:
  s_mov_b32 exec_lo, s50

  ; Step 2: Grouped F16 Conv1d (g_k=2, 128x128x2) via 32 subwarps of 8 lanes!
  ; Preload ALL 16 F32s of s_h0 (v[32:47]) & s_h1 (v[48:63]) ONCE -> 0 LDS loads in loop!
  ; Each sub_lane reads 2x b128 (16 F16s = 32 B) per tap with slc -> 4 batched loads/iter!
  s_mul_i32    s48, s2, s32
  s_mul_hi_u32 s49, s2, s32
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
  s_add_u32    s52, s16, s33
  s_addc_u32   s53, s17, 0

  v_lshrrev_b32_e32 v1, 3, v0             ; sub_id   = tid >> 3 (0..31)
  v_and_b32_e32     v2, 7, v0             ; sub_lane = tid & 7  (0..7)
  v_lshlrev_b32_e32 v3, 4, v2             ; w_off = sub_lane * 16 bytes (8 F16s)
  v_lshlrev_b32_e32 v7, 5, v2             ; x_off = sub_lane * 32 bytes (8 F32s)
  ds_load_b128 v[32:35], v7 offset:0      ; s_h0[sub_lane*8 + 0..3]
  ds_load_b128 v[36:39], v7 offset:16     ; s_h0[sub_lane*8 + 4..7]
  ds_load_b128 v[40:43], v7 offset:256    ; s_h0[64 + sub_lane*8 + 0..3]
  ds_load_b128 v[44:47], v7 offset:272    ; s_h0[64 + sub_lane*8 + 4..7]
  ds_load_b128 v[48:51], v7 offset:512    ; s_h1[sub_lane*8 + 0..3]
  ds_load_b128 v[52:55], v7 offset:528    ; s_h1[sub_lane*8 + 4..7]
  ds_load_b128 v[56:59], v7 offset:768    ; s_h1[64 + sub_lane*8 + 0..3]
  ds_load_b128 v[60:63], v7 offset:784    ; s_h1[64 + sub_lane*8 + 4..7]
  s_waitcnt lgkmcnt(0)

  s_lshl_b32       s55, s31, 5            ; 32 * w_nb1
  v_mul_lo_u32     v5,  v1,  s31          ; sub_id * w_nb1
  v_add_nc_u32_e32 v5,  v5,  v3           ; + sub_lane * 16
  s_mov_b32 s54, 0                        ; o_base = 0, 32, 64, 96
.Lzqk_oloop:
  s_cmp_lt_u32 s54, 128
  s_cbranch_scc0 .Lzqk_grp_done
  global_load_b128 v[8:11],  v5, s[16:17] offset:0   slc ; w0[0..7]
  global_load_b128 v[12:15], v5, s[16:17] offset:128 slc ; w0[8..15]
  global_load_b128 v[16:19], v5, s[52:53] offset:0   slc ; w1[0..7]
  global_load_b128 v[24:27], v5, s[52:53] offset:128 slc ; w1[8..15]
  v_add_nc_u32_e32 v4, s54, v1            ; o = o_base + sub_id
  v_mov_b32_e32    v6, 0                  ; acc
  s_waitcnt vmcnt(2)
  ; Tap 0 lo (v[8:11] x v[32:39]) + Tap 0 hi (v[12:15] x v[40:47])
  v_lshrrev_b32_e32 v28, 16, v8
  v_lshrrev_b32_e32 v29, 16, v9
  v_lshrrev_b32_e32 v30, 16, v10
  v_lshrrev_b32_e32 v31, 16, v11
  v_cvt_f32_f16_e32 v8,  v8
  v_cvt_f32_f16_e32 v28, v28
  v_cvt_f32_f16_e32 v9,  v9
  v_cvt_f32_f16_e32 v29, v29
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_f16_e32 v30, v30
  v_cvt_f32_f16_e32 v11, v11
  v_cvt_f32_f16_e32 v31, v31
  v_fmac_f32_e32    v6, v8,  v32
  v_fmac_f32_e32    v6, v28, v33
  v_fmac_f32_e32    v6, v9,  v34
  v_fmac_f32_e32    v6, v29, v35
  v_fmac_f32_e32    v6, v10, v36
  v_fmac_f32_e32    v6, v30, v37
  v_fmac_f32_e32    v6, v11, v38
  v_fmac_f32_e32    v6, v31, v39

  v_lshrrev_b32_e32 v28, 16, v12
  v_lshrrev_b32_e32 v29, 16, v13
  v_lshrrev_b32_e32 v30, 16, v14
  v_lshrrev_b32_e32 v31, 16, v15
  v_cvt_f32_f16_e32 v12, v12
  v_cvt_f32_f16_e32 v28, v28
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v29, v29
  v_cvt_f32_f16_e32 v14, v14
  v_cvt_f32_f16_e32 v30, v30
  v_cvt_f32_f16_e32 v15, v15
  v_cvt_f32_f16_e32 v31, v31
  v_fmac_f32_e32    v6, v12, v40
  v_fmac_f32_e32    v6, v28, v41
  v_fmac_f32_e32    v6, v13, v42
  v_fmac_f32_e32    v6, v29, v43
  v_fmac_f32_e32    v6, v14, v44
  v_fmac_f32_e32    v6, v30, v45
  v_fmac_f32_e32    v6, v15, v46
  v_fmac_f32_e32    v6, v31, v47

  s_waitcnt vmcnt(0)
  ; Tap 1 lo (v[16:19] x v[48:55]) + Tap 1 hi (v[24:27] x v[56:63])
  v_lshrrev_b32_e32 v28, 16, v16
  v_lshrrev_b32_e32 v29, 16, v17
  v_lshrrev_b32_e32 v30, 16, v18
  v_lshrrev_b32_e32 v31, 16, v19
  v_cvt_f32_f16_e32 v16, v16
  v_cvt_f32_f16_e32 v28, v28
  v_cvt_f32_f16_e32 v17, v17
  v_cvt_f32_f16_e32 v29, v29
  v_cvt_f32_f16_e32 v18, v18
  v_cvt_f32_f16_e32 v30, v30
  v_cvt_f32_f16_e32 v19, v19
  v_cvt_f32_f16_e32 v31, v31
  v_fmac_f32_e32    v6, v16, v48
  v_fmac_f32_e32    v6, v28, v49
  v_fmac_f32_e32    v6, v17, v50
  v_fmac_f32_e32    v6, v29, v51
  v_fmac_f32_e32    v6, v18, v52
  v_fmac_f32_e32    v6, v30, v53
  v_fmac_f32_e32    v6, v19, v54
  v_fmac_f32_e32    v6, v31, v55

  v_lshrrev_b32_e32 v28, 16, v24
  v_lshrrev_b32_e32 v29, 16, v25
  v_lshrrev_b32_e32 v30, 16, v26
  v_lshrrev_b32_e32 v31, 16, v27
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v28, v28
  v_cvt_f32_f16_e32 v25, v25
  v_cvt_f32_f16_e32 v29, v29
  v_cvt_f32_f16_e32 v26, v26
  v_cvt_f32_f16_e32 v30, v30
  v_cvt_f32_f16_e32 v27, v27
  v_cvt_f32_f16_e32 v31, v31
  v_fmac_f32_e32    v6, v24, v56
  v_fmac_f32_e32    v6, v28, v57
  v_fmac_f32_e32    v6, v25, v58
  v_fmac_f32_e32    v6, v29, v59
  v_fmac_f32_e32    v6, v26, v60
  v_fmac_f32_e32    v6, v30, v61
  v_fmac_f32_e32    v6, v27, v62
  v_fmac_f32_e32    v6, v31, v63

  ; 3-cycle DPP 8-lane subwarp reduction (0 ds_swizzle, 0 lgkmcnt stalls!)
  v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v6, v6, v6 row_half_mirror row_mask:0xf bank_mask:0xf

  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s56, vcc_lo
  s_cbranch_execz .Lzqk_ost_done
  s_and_b32 s48, s41, 2
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lzqk_no_gb
  v_add_nc_u32_e32  v7, s44, v4           ; g_off + o
  v_lshlrev_b32_e32 v7, 2,   v7
  global_load_b32   v8, v7,  s[18:19]
  s_waitcnt vmcnt(0)
  v_add_f32_e32     v6, v6,  v8
.Lzqk_no_gb:
  v_lshlrev_b32_e32 v7, 2, v4
  ds_store_b32      v7, v6 offset:1024    ; s_val[o]
.Lzqk_ost_done:
  s_mov_b32 exec_lo, s56
  v_add_nc_u32_e32  v5, s55, v5           ; + 32 * w_nb1
  s_add_u32 s54, s54, 32
  s_branch .Lzqk_oloop
.Lzqk_grp_done:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Step 3: QK residual average + s_val + RMSNorm + qk_temp (K) or NeoX RoPE (Q)
  v_mov_b32_e32     v23, 0                ; val
  v_and_b32_e32     v26, 31, v0           ; lane
  v_lshrrev_b32_e32 v27, 5,  v0           ; wave_id (0..7)
  v_cmp_gt_u32_e32  vcc_lo, 128, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lzqk_res_done

  v_lshlrev_b32_e32 v12, 2, v0            ; tid * 4
  ds_load_b32       v13, v12 offset:1024  ; s_val[tid]
  s_cmp_lt_u32 s2, s34
  s_cbranch_scc0 .Lzqk_res_k
  s_mov_b32 s48, 0                        ; kv = 0
  s_mov_b32 s49, s2                       ; rem = g
.Lzqk_div:
  s_cmp_ge_u32 s49, s36
  s_cbranch_scc0 .Lzqk_div_done
  s_sub_u32 s49, s49, s36
  s_add_u32 s48, s48, 1
  s_branch .Lzqk_div
.Lzqk_div_done:
  s_lshl_b32       s49, s48, 9            ; kv * 512 bytes
  v_add_nc_u32_e32 v14, s49, v12
  global_load_b32  v15, v14, s[10:11]     ; k_proj[kv*128 + tid]
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_add_f32_e32    v23, v21, v15
  v_mul_f32_e32    v23, 0x3f000000, v23   ; 0.5 * (q + k)
  v_add_f32_e32    v23, v23, v13          ; + s_val[tid]
  s_branch .Lzqk_res_ss

.Lzqk_res_k:
  s_sub_u32 s48, s2, s34                  ; kv
  s_mul_i32 s49, s48, s36                 ; kv * n_kv_grp
  v_mov_b32_e32 v15, 0                    ; q_sum
  s_mov_b32 s51, 0                        ; qi = 0
.Lzqk_qsum:
  s_cmp_lt_u32 s51, s36
  s_cbranch_scc0 .Lzqk_qsum_done
  s_add_u32        s52, s49, s51
  s_lshl_b32       s52, s52, 9            ; head * 512 bytes
  v_add_nc_u32_e32 v14, s52, v12
  global_load_b32  v16, v14, s[8:9]
  s_waitcnt vmcnt(0)
  v_add_f32_e32    v15, v15, v16
  s_add_u32        s51, s51, 1
  s_branch .Lzqk_qsum
.Lzqk_qsum_done:
  s_waitcnt lgkmcnt(0)
  v_cvt_f32_u32_e32 v16, s36
  v_rcp_f32_e32     v16, v16              ; 1.0f / n_kv_grp
  v_mov_b32_e32     v23, v21
  v_fmac_f32_e32    v23, v15, v16         ; q_sum/n_kv_grp + k
  v_mul_f32_e32     v23, 0x3f000000, v23  ; * 0.5f
  v_add_f32_e32     v23, v23, v13         ; + s_val[tid]

.Lzqk_res_ss:
  ; Fast DPP + 1x ds_swizzle Wave32 sum-of-squares!
  v_mul_f32_e32 v7, v23, v23
  v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v7, v7, v7 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v8, v7 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  v_cmp_eq_u32_e32 vcc_lo, 0, v26
  s_and_saveexec_b32 s51, vcc_lo
  s_cbranch_execz .Lzqk_ss_st_done
  v_lshlrev_b32_e32 v8, 2, v27
  ds_store_b32      v8, v7 offset:1536    ; s_red[wave_id] (wave_id = 0..3)
.Lzqk_ss_st_done:
  s_mov_b32 exec_lo, s51
.Lzqk_res_done:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; All 4 active waves broadcast-load s_red[0..3] via 1x ds_load_b128 (deletes an entire s_barrier!)
  v_cmp_gt_u32_e32 vcc_lo, 128, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lzqk_norm_st_done
  v_mov_b32_e32  v8, 0
  ds_load_b128   v[4:7], v8 offset:1536
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v4, v4, v5
  v_add_f32_e32  v6, v6, v7
  v_add_f32_e32  v4, v4, v6
  v_mul_f32_e32  v4, 0x3c000000, v4       ; sum / 128.0f
  v_add_f32_e32  v4, s38, v4              ; + eps
  v_rsq_f32_e32  v7, v4                   ; inv_rms
  v_mul_f32_e32  v23, v23, v7             ; normed
  s_cmp_ge_u32   s2, s34
  s_cbranch_scc0 .Lzqk_q_st
  s_sub_u32       s48, s2, s34
  s_lshl_b32      s49, s48, 2             ; kv * 4
  s_load_b32      s51, s[20:21], s49      ; qk_temp[kv]
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32   v23, s51, v23
.Lzqk_q_st:
  v_lshlrev_b32_e32 v12, 2, v0
  ds_store_b32      v12, v23 offset:1024  ; s_val[tid] = normed (or K * qk_temp)
.Lzqk_norm_st_done:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; NeoX RoPE for BOTH Q (g < n_head_q -> out_q) and K (g >= n_head_q -> out_k)
  s_cmp_lt_u32 s2, s34
  s_cbranch_scc1 .Lzqk_rope_is_q
  s_mov_b32 s26, s28                      ; dst = out_k
  s_mov_b32 s27, s29
  s_sub_u32 s52, s2, s34                  ; kv = g - n_head_q
  s_lshl_b32 s52, s52, 9                  ; kv * 512 bytes
  s_branch .Lzqk_rope_go
.Lzqk_rope_is_q:
  s_lshl_b32 s52, s2, 9                   ; g * 512 bytes
.Lzqk_rope_go:
  s_load_b32 s48, s[22:23], 0x0           ; pos = inp_pos[0]
  s_lshr_b32 s49, s37, 1                  ; half_rot = n_rot >> 1
  s_waitcnt lgkmcnt(0)

  ; Rotated pairs: tid < half_rot (issue ds_load_b32 BEFORE transcendentals to hide LDS latency!)
  v_cmp_gt_u32_e32 vcc_lo, s49, v0
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lzqk_rope_pass
  v_lshlrev_b32_e32 v12, 2, v0
  v_add_nc_u32_e32  v13, s49, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_load_b32       v8, v12 offset:1024   ; x0
  ds_load_b32       v9, v13 offset:1024   ; x1
  v_cvt_f32_i32_e32 v3, s48               ; (float)pos
  v_cvt_f32_u32_e32 v4, v0                ; (float)tid
  v_mul_f32_e32     v5, s39, v4           ; tid * log2_theta_scale
  v_exp_f32_e32     v5, v5                ; pow(theta_scale, tid)
  v_mul_f32_e32     v5, v3,  v5
  v_mul_f32_e32     v5, s40, v5           ; theta = pos * pow * freq_scale
  v_mul_f32_e32     v5, 0x3e22f983, v5    ; / (2*pi)
  v_fract_f32_e32   v5, v5
  v_cos_f32_e32     v6, v5                ; c_th
  v_sin_f32_e32     v7, v5                ; s_th
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32     v10, v8, v6
  v_mul_f32_e32     v14, v9, v7
  v_sub_f32_e32     v10, v10, v14
  v_mul_f32_e32     v11, v8, v7
  v_fmac_f32_e32    v11, v9, v6
  v_add_nc_u32_e32  v12, s52, v12
  v_add_nc_u32_e32  v13, s52, v13
  global_store_b32  v12, v10, s[26:27]
  global_store_b32  v13, v11, s[26:27]
.Lzqk_rope_pass:
  s_mov_b32 exec_lo, s50
  ; Unrotated pass-through: n_rot <= tid < 128
  v_cmp_le_u32_e32 vcc_lo, s37, v0
  s_mov_b32        s51, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, 128, v0
  s_and_b32        s51, s51, vcc_lo
  s_and_saveexec_b32 s50, s51
  s_cbranch_execz .Lzqk_exit
  v_lshlrev_b32_e32 v12, 2, v0
  ds_load_b32       v8, v12 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v12, s52, v12
  global_store_b32  v12, v8, s[26:27]
.Lzqk_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 4. zaya_svdquant_l2_se_f32:
    //    4-wave Split-K SE-aware & skip-weight-aware single/dual SVDQuant L2 (bs=1, n_used>=1).
    //    Grid = { rank, (l2b_va ? 2 : 1), n_used }, WG = { 128, 1, 1 } (4 waves, 16 B LDS).
    // =========================================================================
    s += R"ASM(
.kernel zaya_svdquant_l2_se_f32
  .workgroup_id x y z
  .vgprs 32
  .sgprs 40
  .lds 16
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_mov_b32   s34,      s4                ; save wg_z = slot (0..n_used-1)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; s[4:5]=x_va, s[6:7]=l2a_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; s[8:9]=l2b_va, s[10:11]=ids_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; s[12:13]=se_ids_va, s[14:15]=w_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; s[16:17]=za_va, s[18:19]=zb_va
  s_load_b128 s[20:23], s[0:1], 0x40      ; s20=d_in, s21=rank, s22=n_expert, s23=n_se
  s_load_b64  s[24:25], s[0:1], 0x50      ; s24=l2_nb1, s25=l2_nb2
  s_load_b32  s35,      s[0:1], 0x58      ; s35=x_nb1
  s_waitcnt lgkmcnt(0)

  ; Advance x_va by slot * x_nb1, and za_va/zb_va by slot * 256 B
  s_mul_i32    s26, s34, s35
  s_mul_hi_u32 s27, s34, s35
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_lshl_b32   s26, s34, 8
  s_add_u32    s16, s16, s26
  s_addc_u32   s17, s17, 0
  s_add_u32    s18, s18, s26
  s_addc_u32   s19, s19, 0
  s_lshl_b32   s36, s34, 2                ; slot * 4 bytes

  ; Optional skip-weight check: if w_va != 0 && w_va[slot] == 0.0f -> exit immediately!
  s_or_b32     s26, s14, s15
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lzsl2_no_w
  s_load_b32   s26, s[14:15], s36
  s_waitcnt lgkmcnt(0)
  s_and_b32    s26, s26, 0x7fffffff
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lzsl2_exit
.Lzsl2_no_w:

  ; Load expert e = ids[slot]; exit if e >= n_expert or e in se_ids[0..n_se-1]
  s_load_b32   s26, s[10:11], s36
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s26, s22
  s_cbranch_scc1 .Lzsl2_exit

  s_mov_b32    s27, 0
.Lzsl2_se_lp:
  s_cmp_lt_u32 s27, s23
  s_cbranch_scc0 .Lzsl2_not_se
  s_lshl_b32   s28, s27, 2
  s_load_b32   s29, s[12:13], s28
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, s26
  s_cbranch_scc1 .Lzsl2_exit
  s_add_u32    s27, s27, 1
  s_branch .Lzsl2_se_lp

.Lzsl2_not_se:
  s_cmp_eq_u32 s3, 0
  s_cbranch_scc1 .Lzsl2_use_a
  s_mov_b64 s[6:7],   s[8:9]
  s_mov_b64 s[16:17], s[18:19]
.Lzsl2_use_a:
  s_mul_i32    s28, s26, s25
  s_mul_hi_u32 s29, s26, s25
  s_add_u32    s6,  s6,  s28
  s_addc_u32   s7,  s7,  s29
  s_mul_i32    s28, s2,  s24
  s_mul_hi_u32 s29, s2,  s24
  s_add_u32    s6,  s6,  s28
  s_addc_u32   s7,  s7,  s29

  v_mov_b32_e32 v1, 0
  s_lshr_b32    s30, s20, 2               ; d_in >> 2 (4 elems/lane -> 512 elems/iter)
  s_and_b32     s32, s30, 0xfffffe00      ; floor to multiple of 512 vec4s (2048 floats!)
  s_mov_b32     s33, 0
  v_mov_b32_e32 v2, v0
.Lzsl2_u4:
  s_cmp_lt_u32 s33, s32
  s_cbranch_scc0 .Lzsl2_loop
  v_lshlrev_b32_e32 v3,  4, v2
  v_lshlrev_b32_e32 v4,  3, v2
  v_add_nc_u32_e32  v29, 4096, v3
  ; Issue all 4 x b128 + 4 L2 b64 loads together (1 burst for d_in=2048!)
  global_load_b128  v[5:8],   v3,  s[4:5]
  global_load_b64   v[21:22], v4,  s[6:7]
  global_load_b128  v[9:12],  v3,  s[4:5] offset:2048
  global_load_b64   v[23:24], v4,  s[6:7] offset:1024
  global_load_b128  v[13:16], v29, s[4:5]
  global_load_b64   v[25:26], v4,  s[6:7] offset:2048
  global_load_b128  v[17:20], v29, s[4:5] offset:2048
  global_load_b64   v[27:28], v4,  s[6:7] offset:3072
  s_waitcnt vmcnt(6)
  v_and_b32_e32 v30, 0xffff, v21
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v5, v30
  v_lshrrev_b32_e32 v30, 16, v21
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v6, v30
  v_and_b32_e32 v30, 0xffff, v22
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v7, v30
  v_lshrrev_b32_e32 v30, 16, v22
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v8, v30
  s_waitcnt vmcnt(4)
  v_and_b32_e32 v30, 0xffff, v23
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v9, v30
  v_lshrrev_b32_e32 v30, 16, v23
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v10, v30
  v_and_b32_e32 v30, 0xffff, v24
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v11, v30
  v_lshrrev_b32_e32 v30, 16, v24
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v12, v30
  s_waitcnt vmcnt(2)
  v_and_b32_e32 v30, 0xffff, v25
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v13, v30
  v_lshrrev_b32_e32 v30, 16, v25
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v14, v30
  v_and_b32_e32 v30, 0xffff, v26
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v15, v30
  v_lshrrev_b32_e32 v30, 16, v26
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v16, v30
  s_waitcnt vmcnt(0)
  v_and_b32_e32 v30, 0xffff, v27
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v17, v30
  v_lshrrev_b32_e32 v30, 16, v27
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v18, v30
  v_and_b32_e32 v30, 0xffff, v28
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v19, v30
  v_lshrrev_b32_e32 v30, 16, v28
  v_cvt_f32_f16_e32 v30, v30
  v_fmac_f32_e32 v1, v20, v30
  v_add_nc_u32_e32 v2, 512, v2
  s_add_u32        s33, s33, 512
  s_branch .Lzsl2_u4
.Lzsl2_loop:
  s_cmp_lt_u32 s33, s30
  s_cbranch_scc0 .Lzsl2_red_ok
  v_cmp_gt_u32_e32 vcc_lo, s30, v2
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lzsl2_red
  v_lshlrev_b32_e32 v3, 4, v2
  v_lshlrev_b32_e32 v4, 3, v2
  global_load_b128  v[5:8],  v3, s[4:5]
  global_load_b64   v[9:10], v4, s[6:7]
  s_waitcnt vmcnt(0)
  v_and_b32_e32     v11, 0xffff, v9
  v_lshrrev_b32_e32 v12, 16, v9
  v_and_b32_e32     v13, 0xffff, v10
  v_lshrrev_b32_e32 v14, 16, v10
  v_cvt_f32_f16_e32 v11, v11
  v_cvt_f32_f16_e32 v12, v12
  v_cvt_f32_f16_e32 v13, v13
  v_cvt_f32_f16_e32 v14, v14
  v_fmac_f32_e32    v1, v5, v11
  v_fmac_f32_e32    v1, v6, v12
  v_fmac_f32_e32    v1, v7, v13
  v_fmac_f32_e32    v1, v8, v14
  s_mov_b32 exec_lo, s31
  v_add_nc_u32_e32  v2, 128, v2
  s_add_u32         s33, s33, 128
  s_branch .Lzsl2_loop

.Lzsl2_red:
  s_mov_b32 exec_lo, s31
.Lzsl2_red_ok:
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

  v_and_b32_e32     v3, 31, v0
  v_lshrrev_b32_e32 v4, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v3
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lzsl2_ws_dn
  v_lshlrev_b32_e32 v4, 2, v4
  ds_store_b32      v4, v1
.Lzsl2_ws_dn:
  s_mov_b32 exec_lo, s31
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lzsl2_exit
  v_mov_b32_e32    v3, 0
  ds_load_b128     v[5:8], v3
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32    v1, v5, v6
  v_add_f32_e32    v7, v7, v8
  v_add_f32_e32    v1, v1, v7
  s_lshl_b32       s28, s2, 2
  v_mov_b32_e32    v3, s28
  global_store_b32 v3, v1, s[16:17]
.Lzsl2_exit:
  s_endpgm
.end_kernel
)ASM";

    // Helpers for Zero-LDS, bank-conflict-free FLUTE4B 16-entry LUT via ds_bpermute_b32!
    // Uses dst_base+{0..7} for address calc (zero scratch VGPRs) and dst_base+0 for FMA partial.
    auto emit_fl4_bp = [&](int v_word, int v_lut, int dst_base) {
        char buf[1536];
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32     v%d, 15,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 2,    v%d\n"
            "  v_lshrrev_b32_e32 v%d, 2,    v%d\n"
            "  v_and_b32_e32     v%d, 0x3c, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 6,    v%d\n"
            "  v_and_b32_e32     v%d, 0x3c, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 10,   v%d\n"
            "  v_and_b32_e32     v%d, 0x3c, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 14,   v%d\n"
            "  v_and_b32_e32     v%d, 0x3c, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 18,   v%d\n"
            "  v_and_b32_e32     v%d, 0x3c, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 22,   v%d\n"
            "  v_and_b32_e32     v%d, 0x3c, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 26,   v%d\n"
            "  v_and_b32_e32     v%d, 0x3c, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n",
            dst_base + 0, v_word, dst_base + 0, dst_base + 0,
            dst_base + 1, v_word, dst_base + 1, dst_base + 1,
            dst_base + 2, v_word, dst_base + 2, dst_base + 2,
            dst_base + 3, v_word, dst_base + 3, dst_base + 3,
            dst_base + 4, v_word, dst_base + 4, dst_base + 4,
            dst_base + 5, v_word, dst_base + 5, dst_base + 5,
            dst_base + 6, v_word, dst_base + 6, dst_base + 6,
            dst_base + 7, v_word, dst_base + 7, dst_base + 7,
            dst_base + 0, dst_base + 0, v_lut,
            dst_base + 1, dst_base + 1, v_lut,
            dst_base + 2, dst_base + 2, v_lut,
            dst_base + 3, dst_base + 3, v_lut,
            dst_base + 4, dst_base + 4, v_lut,
            dst_base + 5, dst_base + 5, v_lut,
            dst_base + 6, dst_base + 6, v_lut,
            dst_base + 7, dst_base + 7, v_lut);
        s += buf;
    };
    auto emit_fl4_fma = [&](int src_base, int v_scale, int v_x0, int v_acc) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32  v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n",
            src_base + 0, src_base + 0, v_x0 + 0,
            src_base + 0, src_base + 1, v_x0 + 1,
            src_base + 0, src_base + 2, v_x0 + 2,
            src_base + 0, src_base + 3, v_x0 + 3,
            src_base + 0, src_base + 4, v_x0 + 4,
            src_base + 0, src_base + 5, v_x0 + 5,
            src_base + 0, src_base + 6, v_x0 + 6,
            src_base + 0, src_base + 7, v_x0 + 7,
            v_acc, src_base + 0, v_scale);
        s += buf;
    };

    // =========================================================================
    // 5. zaya_flute_se_gate_up_swiglu_bs1:
    //    Fused FLUTE4B(+SVDQ) OR Q8_0 Super-Expert Gate + Up + SwiGLU (bs=1, n_used>=1)!
    //    Grid = { ceil(d_out / 8), n_used, 1 }, WG = { 128, 1, 1 } (4 wave32s x 2 rows/wave = 8 rows/WG).
    //    ZERO LDS, ZERO s_barrier, bank-conflict-free ds_bpermute_b32 16-entry LUT!
    // =========================================================================
    s += R"ASM(
.kernel zaya_flute_se_gate_up_swiglu_bs1
  .workgroup_id x y
  .vgprs 64
  .sgprs 64
  .lds 0
  .kernarg_size 264
  .max_workgroup_size 128
  .arg by_value 0 264

  ; Optional skip-expert early-exit: if w_va != 0 && w_va[slot] == 0.0f -> skip entire gate+up+swiglu!
  s_load_b64   s[6:7],  s[0:1], 0x100
  s_load_b128 s[8:11],  s[0:1], 0x08      ; s[8:9]=ids_va, s[10:11]=se_ids_va
  s_load_b128 s[24:27], s[0:1], 0x80      ; s24=d_out, s25=n_words, s26=wpg_shift, s27=rank
  s_load_b64  s[28:29], s[0:1], 0x90      ; s28=n_expert, s29=n_se
  s_load_b32  s58,      s[0:1], 0xb8      ; s58=flags (preloaded!)
  s_waitcnt lgkmcnt(0)
  s_lshl_b32   s37, s3, 2                 ; slot * 4 bytes
  s_or_b32     s30, s6, s7
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lzfgu_no_skip
  s_load_b32   s30, s[6:7], s37
  s_waitcnt lgkmcnt(0)
  s_and_b32    s30, s30, 0x7fffffff
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lzfgu_exit
.Lzfgu_no_skip:

  ; Compute per-wave r0 = wg_x*8 + (tid>>5)*2 into s4, clamped r1 = min(r0+1, d_out-1) into s5; lx in v60
  v_lshrrev_b32_e32 v11, 5,  v0
  v_and_b32_e32     v60, 31, v0
  v_readfirstlane_b32 s4, v11
  s_lshl_b32        s4, s4, 1             ; wave_id * 2
  s_lshl_b32        s5, s2, 3             ; wg_x * 8
  s_add_u32         s4, s5, s4            ; s4 = r0
  s_sub_u32         s36, s24, 1
  s_add_u32         s5, s4, 1
  s_min_u32         s5, s5, s36           ; s5 = r1 (clamped)

  ; Load e = ids[slot] -> s30; check invalid expert or super-expert hit (UNIFORM across WG!)
  s_load_b32   s30, s[8:9], s37
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s30, s28
  s_cbranch_scc1 .Lzfgu_zero

  s_cmp_eq_u32 s29, 4
  s_cbranch_scc0 .Lzfgu_se_gen
  s_load_b128  s[32:35], s[10:11], 0x0    ; se_ids[0..3] in parallel!
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s31, 0
  s_cmp_eq_u32 s32, s30
  s_cbranch_scc1 .Lzfgu_se_q8
  s_mov_b32    s31, 1
  s_cmp_eq_u32 s33, s30
  s_cbranch_scc1 .Lzfgu_se_q8
  s_mov_b32    s31, 2
  s_cmp_eq_u32 s34, s30
  s_cbranch_scc1 .Lzfgu_se_q8
  s_mov_b32    s31, 3
  s_cmp_eq_u32 s35, s30
  s_cbranch_scc1 .Lzfgu_se_q8
  s_branch .Lzfgu_flute
.Lzfgu_se_gen:
  s_mov_b32    s31, 0                     ; si = 0
.Lzfgu_se_chk:
  s_cmp_lt_u32 s31, s29
  s_cbranch_scc0 .Lzfgu_flute
  s_lshl_b32   s32, s31, 2
  s_load_b32   s33, s[10:11], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s33, s30
  s_cbranch_scc1 .Lzfgu_se_q8
  s_add_u32    s31, s31, 1
  s_branch .Lzfgu_se_chk

  ; ==================== PATH A: FLUTE4B + SVDQUANT (Zero-LDS ds_bpermute 16-entry LUT!) ====================
.Lzfgu_flute:
  s_cmp_ge_u32 s4, s24                    ; r0 >= d_out -> exit
  s_cbranch_scc1 .Lzfgu_exit

  ; Load 16-entry scalar LUTs directly into v63 (up) and v62 (gt) — 64B each, ZERO LDS, ZERO barrier!
  s_load_b64  s[12:13], s[0:1], 0x30      ; up_lut_va
  s_load_b64  s[14:15], s[0:1], 0x60      ; gt_lut_va
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32     v12, 15, v60          ; lx & 15
  v_lshlrev_b32_e32 v12, 3,  v12          ; * 8 B (vec_lut[2*i])
  global_load_b32   v63, v12, s[12:13]    ; v_lut_up
  global_load_b32   v62, v12, s[14:15]    ; v_lut_gt

  ; Load FLUTE pointers & strides (overlapped with v63/v62 loads!)
  s_load_b64  s[6:7],   s[0:1], 0x00      ; x_va
  s_load_b64  s[8:9],   s[0:1], 0x18      ; dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; up_p_va, up_s_va
  s_load_b128 s[16:19], s[0:1], 0x50      ; gt_p_va, gt_s_va
  s_load_b128 s[32:35], s[0:1], 0x98      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_waitcnt lgkmcnt(0)

  ; Advance dst_va by slot * d_out * 4
  s_mul_i32    s36, s3, s24
  s_lshl_b32   s36, s36, 2
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  0

  ; Expert offset: e * p_nb2 -> s[36:37], e * s_nb2 -> s[38:39]
  s_mul_i32    s36, s30, s33
  s_mul_hi_u32 s37, s30, s33
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_add_u32    s16, s16, s36
  s_addc_u32   s17, s17, s37
  s_mul_i32    s38, s30, s35
  s_mul_hi_u32 s39, s30, s35
  s_add_u32    s14, s14, s38
  s_addc_u32   s15, s15, s39
  s_add_u32    s18, s18, s38
  s_addc_u32   s19, s19, s39

  ; Row 1 pointers: s[44:45]=up_p1, s[48:49]=gt_p1, s[46:47]=up_s1, s[50:51]=gt_s1
  s_mul_i32    s36, s5, s32
  s_mul_hi_u32 s37, s5, s32
  s_add_u32    s44, s12, s36
  s_addc_u32   s45, s13, s37
  s_add_u32    s48, s16, s36
  s_addc_u32   s49, s17, s37
  s_mul_i32    s38, s5, s34
  s_mul_hi_u32 s39, s5, s34
  s_add_u32    s46, s14, s38
  s_addc_u32   s47, s15, s39
  s_add_u32    s50, s18, s38
  s_addc_u32   s51, s19, s39

  ; Row 0 pointers: s[12:13]=up_p0, s[16:17]=gt_p0, s[14:15]=up_s0, s[18:19]=gt_s0
  s_mul_i32    s36, s4, s32
  s_mul_hi_u32 s37, s4, s32
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_add_u32    s16, s16, s36
  s_addc_u32   s17, s17, s37
  s_mul_i32    s38, s4, s34
  s_mul_hi_u32 s39, s4, s34
  s_add_u32    s14, s14, s38
  s_addc_u32   s15, s15, s39
  s_add_u32    s18, s18, s38
  s_addc_u32   s19, s19, s39

  v_mov_b32_e32 v48, 0                    ; acc_up0
  v_mov_b32_e32 v49, 0                    ; acc_gt0
  v_mov_b32_e32 v50, 0                    ; acc_up1
  v_mov_b32_e32 v51, 0                    ; acc_gt1
  v_lshlrev_b32_e32 v56, 2, v60           ; lx * 4
  s_mov_b32  s40, 0                       ; w0 = 0
  s_waitcnt  vmcnt(0)                     ; ensure v63/v62 LUTs landed
.Lzfgu_fl_lp:
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc0 .Lzfgu_fl_svdq
  v_add_nc_u32_e32 v57, s40, v56          ; w = w0 + lx*4
  v_cmp_gt_u32_e32 vcc_lo, s25, v57
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfgu_fl_nx

  v_lshlrev_b32_e32 v58, 5, v57           ; w * 32 B
  v_lshlrev_b32_e32 v59, 2, v57           ; w * 4 B
  v_lshrrev_b32_e32 v61, s26, v57         ; w >> wpg_shift
  v_lshlrev_b32_e32 v61, 1,   v61         ; * 2 B
  ; 12 simultaneous global loads: 4 packed b128 + 4 scales + 4 x b128!
  global_load_b128  v[0:3],   v59, s[12:13] ; up0_p
  global_load_b128  v[4:7],   v59, s[16:17] ; gt0_p
  global_load_b128  v[8:11],  v59, s[44:45] ; up1_p
  global_load_b128  v[12:15], v59, s[48:49] ; gt1_p
  global_load_u16   v52,      v61, s[14:15] ; s_up0
  global_load_u16   v53,      v61, s[18:19] ; s_gt0
  global_load_u16   v54,      v61, s[46:47] ; s_up1
  global_load_u16   v55,      v61, s[50:51] ; s_gt1
  global_load_b128  v[16:19], v58, s[6:7]
  global_load_b128  v[20:23], v58, s[6:7] offset:16
  global_load_b128  v[24:27], v58, s[6:7] offset:32
  global_load_b128  v[28:31], v58, s[6:7] offset:48
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16_e32 v52, v52
  v_cvt_f32_f16_e32 v53, v53
  v_cvt_f32_f16_e32 v54, v54
  v_cvt_f32_f16_e32 v55, v55
)ASM";
    // First 512 floats (x[0..15] in v[16:31]) shared across up0, gt0, up1, gt1!
    emit_fl4_bp(0,  63, 40);
    emit_fl4_bp(4,  62, 32);
    s += "  s_waitcnt vmcnt(0) lgkmcnt(8)\n";
    emit_fl4_fma(40, 52, 16, 48);
    emit_fl4_bp(1,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 53, 16, 49);
    emit_fl4_bp(5,  62, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 52, 24, 48);
    emit_fl4_bp(8,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 53, 24, 49);
    emit_fl4_bp(12, 62, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 54, 16, 50);
    emit_fl4_bp(9,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 55, 16, 51);
    // v[16:23] (x[0..7]) is now dead — prefetch x[16..23] overlapped with x[8..15] FMAs!
    s += "  global_load_b128  v[16:19], v58, s[6:7] offset:64\n"
         "  global_load_b128  v[20:23], v58, s[6:7] offset:80\n";
    emit_fl4_bp(13, 62, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 54, 24, 50);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_fl4_fma(32, 55, 24, 51);
    s += R"ASM(  global_load_b128  v[24:27], v58, s[6:7] offset:96
  global_load_b128  v[28:31], v58, s[6:7] offset:112
)ASM";
    // Second 512 floats (x[16..31] in v[16:31]) shared across up0, gt0, up1, gt1!
    emit_fl4_bp(2,  63, 40);
    emit_fl4_bp(6,  62, 32);
    s += "  s_waitcnt vmcnt(0) lgkmcnt(8)\n";
    emit_fl4_fma(40, 52, 16, 48);
    emit_fl4_bp(3,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 53, 16, 49);
    emit_fl4_bp(7,  62, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 52, 24, 48);
    emit_fl4_bp(10, 63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 53, 24, 49);
    emit_fl4_bp(14, 62, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 54, 16, 50);
    emit_fl4_bp(11, 63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 55, 16, 51);
    emit_fl4_bp(15, 62, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 54, 24, 50);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_fl4_fma(32, 55, 24, 51);
    s += R"ASM(.Lzfgu_fl_nx:
  s_mov_b32 exec_lo, s41
  s_add_u32 s40, s40, 128
  s_branch .Lzfgu_fl_lp

.Lzfgu_fl_svdq:
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lzfgu_fl_csr
  ; Load L1 & z pointers + l1 strides (reuse z_up, z_gt across BOTH rows!)
  s_load_b128 s[12:15], s[0:1], 0x38      ; up_l1_va, up_z_va
  s_load_b128 s[16:19], s[0:1], 0x68      ; gt_l1_va, gt_z_va
  s_load_b64  s[32:33], s[0:1], 0xa8      ; l1_nb1, l1_nb2
  s_waitcnt lgkmcnt(0)
  s_lshl_b32   s36, s3, 8                 ; slot * 256 B
  s_add_u32    s14, s14, s36
  s_addc_u32   s15, s15, 0
  s_add_u32    s18, s18, s36
  s_addc_u32   s19, s19, 0
  s_mul_i32    s36, s30, s33
  s_mul_hi_u32 s37, s30, s33
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_add_u32    s16, s16, s36
  s_addc_u32   s17, s17, s37
  s_mul_i32    s38, s5,  s32
  s_mul_hi_u32 s39, s5,  s32
  s_add_u32    s44, s12, s38              ; up_l1_r1
  s_addc_u32   s45, s13, s39
  s_add_u32    s48, s16, s38              ; gt_l1_r1
  s_addc_u32   s49, s17, s39
  s_mul_i32    s38, s4,  s32
  s_mul_hi_u32 s39, s4,  s32
  s_add_u32    s12, s12, s38              ; up_l1_r0
  s_addc_u32   s13, s13, s39
  s_add_u32    s16, s16, s38              ; gt_l1_r0
  s_addc_u32   s17, s17, s39

  s_mov_b32 s40, 0
.Lzfgu_sv_lp:
  s_cmp_lt_u32 s40, s27
  s_cbranch_scc0 .Lzfgu_fl_csr
  v_add_nc_u32_e32 v12, s40, v60          ; j = r0 + lx
  v_cmp_gt_u32_e32 vcc_lo, s27, v12
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfgu_sv_nx
  v_lshlrev_b32_e32 v13, 1, v12           ; j * 2 (F16)
  v_lshlrev_b32_e32 v14, 2, v12           ; j * 4 (F32)
  global_load_u16 v4, v13, s[12:13]       ; L1_up_r0
  global_load_u16 v5, v13, s[16:17]       ; L1_gt_r0
  global_load_u16 v8, v13, s[44:45]       ; L1_up_r1
  global_load_u16 v9, v13, s[48:49]       ; L1_gt_r1
  global_load_b32 v6, v14, s[14:15]       ; z_up
  global_load_b32 v7, v14, s[18:19]       ; z_gt
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_cvt_f32_f16_e32 v8, v8
  v_cvt_f32_f16_e32 v9, v9
  v_fmac_f32_e32    v48, v4, v6
  v_fmac_f32_e32    v49, v5, v7
  v_fmac_f32_e32    v50, v8, v6
  v_fmac_f32_e32    v51, v9, v7
.Lzfgu_sv_nx:
  s_mov_b32 exec_lo, s41
  s_add_u32 s40, s40, 32
  s_branch .Lzfgu_sv_lp

.Lzfgu_fl_csr:
  ; Batched parallel SpQR CSR (up+gt) + lb.bias (up+gt): 12 serial waits -> 4 waits!
  s_mov_b32   s34, s58
  s_cmp_eq_u32 s34, 0
  s_cbranch_scc1 .Lzfgu_reduce
  s_mul_i32   s35, s30, s24
  s_add_u32   s44, s35, s4                ; row_id0 = e*d_out + r0
  s_add_u32   s45, s35, s5                ; row_id1 = e*d_out + r1
  s_lshl_b32  s36, s44, 2                 ; row_id0 * 4
  s_lshl_b32  s46, s45, 2                 ; row_id1 * 4
  s_add_u32   s37, s36, 4                 ; (row_id0 + 1) * 4
  s_add_u32   s47, s46, 4                 ; (row_id1 + 1) * 4

  ; Burst 1: load ALL 8 CSR + bias pointers in ONE wait!
  s_load_b128 s[12:15], s[0:1], 0xc0      ; up_rp, up_ci
  s_load_b128 s[16:19], s[0:1], 0xd0      ; up_cv, up_bias
  s_load_b128 s[20:23], s[0:1], 0xe0      ; gt_rp, gt_ci
  s_load_b128 s[48:51], s[0:1], 0xf0      ; gt_cv, gt_bias
  s_waitcnt lgkmcnt(0)

  ; Burst 2: load ALL 6 row_ptr bounds + ALL 4 biases in ONE wait!
  s_mov_b32 s38, 0
  s_mov_b32 s39, 0
  s_mov_b32 s43, 0
  s_mov_b32 s52, 0
  s_mov_b32 s53, 0
  s_mov_b32 s54, 0
  s_mov_b32 s55, 0
  s_mov_b32 s56, 0
  s_mov_b32 s57, 0
  s_mov_b32 s59, 0
  s_bitcmp1_b32 s34, 0
  s_cbranch_scc0 .Lzfgu_no_urp
  s_load_b32 s38, s[12:13], s36           ; up_rp[rid0]
  s_load_b32 s39, s[12:13], s37           ; up_rp[rid0+1]
  s_load_b32 s43, s[12:13], s47           ; up_rp[rid1+1]
.Lzfgu_no_urp:
  s_bitcmp1_b32 s34, 1
  s_cbranch_scc0 .Lzfgu_no_grp
  s_load_b32 s52, s[20:21], s36           ; gt_rp[rid0]
  s_load_b32 s53, s[20:21], s37           ; gt_rp[rid0+1]
  s_load_b32 s54, s[20:21], s47           ; gt_rp[rid1+1]
.Lzfgu_no_grp:
  s_bitcmp1_b32 s34, 4
  s_cbranch_scc0 .Lzfgu_no_ubld
  s_load_b32 s55, s[18:19], s36           ; up_bias[rid0]
  s_load_b32 s56, s[18:19], s46           ; up_bias[rid1]
.Lzfgu_no_ubld:
  s_bitcmp1_b32 s34, 5
  s_cbranch_scc0 .Lzfgu_no_gbld
  s_load_b32 s57, s[50:51], s36           ; gt_bias[rid0]
  s_load_b32 s59, s[50:51], s46           ; gt_bias[rid1]
.Lzfgu_no_gbld:
  s_waitcnt lgkmcnt(0)

  ; Apply all 4 biases immediately on lane 0 (0.0f if disabled)
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s41, vcc_lo
  v_add_f32_e32 v48, s55, v48
  v_add_f32_e32 v50, s56, v50
  v_add_f32_e32 v49, s57, v49
  v_add_f32_e32 v51, s59, v51
  s_mov_b32 exec_lo, s41

  ; Clamp end1 when r1 == r0
  s_cmp_eq_u32  s4, s5
  s_cselect_b32 s43, s39, s43
  s_cselect_b32 s54, s53, s54
  s_sub_u32     s28, s43, s38             ; up_cnt
  s_sub_u32     s29, s54, s52             ; gt_cnt
  s_max_u32     s31, s28, s29             ; max_cnt
  s_cmp_eq_u32  s31, 0
  s_cbranch_scc1 .Lzfgu_reduce

  ; Burst 3 & 4: fused parallel UP + GATE CSR loop (both ci/cv together, then both x gathers together!)
  v_mov_b32_e32 v8, 0
  s_mov_b32     s40, 0
.Lzfgu_bcsr_lp:
  s_cmp_lt_u32  s40, s31
  s_cbranch_scc0 .Lzfgu_reduce
  s_add_u32     s32, s38, s40             ; up_base = up_start + off
  s_add_u32     s33, s52, s40             ; gt_base = gt_start + off
  v_add_nc_u32_e32 v12, s32, v60          ; u_idx
  v_add_nc_u32_e32 v15, s33, v60          ; g_idx
  v_cmp_gt_u32_e32 vcc_lo, s43, v12
  s_mov_b32     s41, vcc_lo               ; u_mask
  v_cmp_gt_u32_e32 vcc_lo, s54, v15
  s_mov_b32     s42, vcc_lo               ; g_mask

  ; Issue UP ci/cv loads (no wait!)
  s_and_saveexec_b32 s44, s41
  s_cbranch_execz .Lzfgu_bcsr_ug_skip
  v_lshlrev_b32_e32 v13, 2, v12
  global_load_b32   v4, v13, s[14:15]     ; up_ci
  s_bitcmp1_b32 s34, 2                    ; up_csr_f16
  s_cbranch_scc0 .Lzfgu_bcsr_uf32
  v_lshlrev_b32_e32 v14, 1, v12
  global_load_u16   v5, v14, s[16:17]     ; up_cv f16
  s_branch .Lzfgu_bcsr_ug_skip
.Lzfgu_bcsr_uf32:
  global_load_b32   v5, v13, s[16:17]     ; up_cv f32
.Lzfgu_bcsr_ug_skip:
  s_mov_b32 exec_lo, s44

  ; Issue GATE ci/cv loads in parallel!
  s_and_saveexec_b32 s44, s42
  s_cbranch_execz .Lzfgu_bcsr_gg_skip
  v_lshlrev_b32_e32 v13, 2, v15
  global_load_b32   v16, v13, s[22:23]    ; gt_ci
  s_bitcmp1_b32 s34, 3                    ; gt_csr_f16
  s_cbranch_scc0 .Lzfgu_bcsr_gf32
  v_lshlrev_b32_e32 v14, 1, v15
  global_load_u16   v17, v14, s[48:49]    ; gt_cv f16
  s_branch .Lzfgu_bcsr_gg_skip
.Lzfgu_bcsr_gf32:
  global_load_b32   v17, v13, s[48:49]    ; gt_cv f32
.Lzfgu_bcsr_gg_skip:
  s_mov_b32 exec_lo, s44

  ; ONE wait for BOTH up + gt ci/cv!
  s_waitcnt vmcnt(0)

  ; Issue BOTH x[up_ci] and x[gt_ci] gathers in parallel!
  s_and_saveexec_b32 s44, s41
  s_cbranch_execz .Lzfgu_bcsr_ux_skip
  s_bitcmp1_b32 s34, 2
  s_cbranch_scc0 .Lzfgu_bcsr_ucvt_dn
  v_cvt_f32_f16_e32 v5, v5
.Lzfgu_bcsr_ucvt_dn:
  v_lshlrev_b32_e32 v4, 2, v4
  global_load_b32   v6, v4, s[6:7]        ; x[up_ci]
.Lzfgu_bcsr_ux_skip:
  s_mov_b32 exec_lo, s44

  s_and_saveexec_b32 s44, s42
  s_cbranch_execz .Lzfgu_bcsr_gx_skip
  s_bitcmp1_b32 s34, 3
  s_cbranch_scc0 .Lzfgu_bcsr_gcvt_dn
  v_cvt_f32_f16_e32 v17, v17
.Lzfgu_bcsr_gcvt_dn:
  v_lshlrev_b32_e32 v16, 2, v16
  global_load_b32   v18, v16, s[6:7]      ; x[gt_ci]
.Lzfgu_bcsr_gx_skip:
  s_mov_b32 exec_lo, s44

  ; ONE wait for BOTH x gathers!
  s_waitcnt vmcnt(0)

  s_and_saveexec_b32 s44, s41
  s_cbranch_execz .Lzfgu_bcsr_ua_skip
  v_mul_f32_e32     v5, v5, v6
  v_cmp_gt_u32_e32  vcc_lo, s39, v12
  v_cndmask_b32_e32 v6, v8, v5, vcc_lo
  v_cndmask_b32_e32 v7, v5, v8, vcc_lo
  v_add_f32_e32     v48, v48, v6
  v_add_f32_e32     v50, v50, v7
.Lzfgu_bcsr_ua_skip:
  s_mov_b32 exec_lo, s44

  s_and_saveexec_b32 s44, s42
  s_cbranch_execz .Lzfgu_bcsr_ga_skip
  v_mul_f32_e32     v17, v17, v18
  v_cmp_gt_u32_e32  vcc_lo, s53, v15
  v_cndmask_b32_e32 v18, v8, v17, vcc_lo
  v_cndmask_b32_e32 v19, v17, v8, vcc_lo
  v_add_f32_e32     v49, v49, v18
  v_add_f32_e32     v51, v51, v19
.Lzfgu_bcsr_ga_skip:
  s_mov_b32 exec_lo, s44

  s_add_u32 s40, s40, 32
  s_branch .Lzfgu_bcsr_lp

  ; ==================== PATH B: SUPER-EXPERT Q8_0 (Zero-LDS Wave32, 2 rows/wave = 4x x-reuse!) ====================
.Lzfgu_se_q8:
  s_cmp_ge_u32 s4, s24
  s_cbranch_scc1 .Lzfgu_exit

  s_load_b64  s[6:7],   s[0:1], 0x00      ; x_va
  s_load_b64  s[8:9],   s[0:1], 0x18      ; dst_va
  s_load_b64  s[12:13], s[0:1], 0x48      ; up_se_va
  s_load_b64  s[16:17], s[0:1], 0x78      ; gt_se_va
  s_load_b64  s[32:33], s[0:1], 0xb0      ; se_nb1, se_nb2
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s36, s3, s24
  s_lshl_b32   s36, s36, 2
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  0

  ; Advance up_se & gt_se by si * se_nb2
  s_mul_i32    s36, s31, s33
  s_mul_hi_u32 s37, s31, s33
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_add_u32    s16, s16, s36
  s_addc_u32   s17, s17, s37

  ; Row 1: s[44:45]=up_r1, s[48:49]=gt_r1; Row 0: s[12:13]=up_r0, s[16:17]=gt_r0
  s_mul_i32    s38, s5, s32
  s_mul_hi_u32 s39, s5, s32
  s_add_u32    s44, s12, s38
  s_addc_u32   s45, s13, s39
  s_add_u32    s48, s16, s38
  s_addc_u32   s49, s17, s39
  s_mul_i32    s38, s4, s32
  s_mul_hi_u32 s39, s4, s32
  s_add_u32    s12, s12, s38
  s_addc_u32   s13, s13, s39
  s_add_u32    s16, s16, s38
  s_addc_u32   s17, s17, s39

  s_lshr_b32        s34, s25, 2           ; K_blk = n_words / 4
  v_mov_b32_e32     v48, 0
  v_mov_b32_e32     v49, 0
  v_mov_b32_e32     v50, 0
  v_mov_b32_e32     v51, 0
  v_lshrrev_b32_e32 v37, 3, v60           ; blk = lx >> 3 (0..3 -> 4 blocks/iter = 128 floats/iter)
  v_and_b32_e32     v38, 7, v60           ; sub = lx & 7 (0..7 -> 4 int8s/lane)
  v_mul_lo_u32      v39, v37, 34          ; d_off = blk * 34
  v_lshlrev_b32_e32 v40, 2, v38
  v_add_nc_u32_e32  v40, 2, v40
  v_add_nc_u32_e32  v40, v39, v40         ; q_off = blk*34 + 2 + sub*4
  v_lshlrev_b32_e32 v41, 4, v60           ; x_off = lx * 16 B (100% coalesced!)
  s_mov_b32         s40, 0
.Lzfgu_q8_lp:
  s_cmp_lt_u32 s40, s34
  s_cbranch_scc0 .Lzfgu_reduce
  v_cmp_gt_u32_e32 vcc_lo, s34, v37
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfgu_q8_nx
  global_load_b128 v[12:15], v41, s[6:7]  ; x[4] coalesced!
  global_load_u16  v16, v39, s[12:13]     ; up0 d
  global_load_b32  v17, v40, s[12:13]     ; up0 q
  global_load_u16  v18, v39, s[16:17]     ; gt0 d
  global_load_b32  v19, v40, s[16:17]     ; gt0 q
  global_load_u16  v20, v39, s[44:45]     ; up1 d
  global_load_b32  v21, v40, s[44:45]     ; up1 q
  global_load_u16  v22, v39, s[48:49]     ; gt1 d
  global_load_b32  v23, v40, s[48:49]     ; gt1 q
)ASM";
    auto emit_q8_dot4 = [&](int wait_cnt, int vd, int vq, int vacc) {
        char qbuf[768];
        std::snprintf(qbuf, sizeof(qbuf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_bfe_i32 v32, v%d, 0,  8\n  v_cvt_f32_i32_e32 v32, v32\n  v_mul_f32_e32  v33, v32, v12\n"
            "  v_bfe_i32 v32, v%d, 8,  8\n  v_cvt_f32_i32_e32 v32, v32\n  v_fmac_f32_e32 v33, v32, v13\n"
            "  v_bfe_i32 v32, v%d, 16, 8\n  v_cvt_f32_i32_e32 v32, v32\n  v_fmac_f32_e32 v33, v32, v14\n"
            "  v_bfe_i32 v32, v%d, 24, 8\n  v_cvt_f32_i32_e32 v32, v32\n  v_fmac_f32_e32 v33, v32, v15\n"
            "  v_fmac_f32_e32 v%d, v%d, v33\n",
            wait_cnt, vd, vd, vq, vq, vq, vq, vacc, vd);
        s += qbuf;
    };
    emit_q8_dot4(6, 16, 17, 48);
    emit_q8_dot4(4, 18, 19, 49);
    emit_q8_dot4(2, 20, 21, 50);
    emit_q8_dot4(0, 22, 23, 51);
    s += R"ASM(.Lzfgu_q8_nx:
  s_mov_b32        exec_lo, s41
  v_add_nc_u32_e32 v39, 136, v39          ; + 4 * 34 B
  v_add_nc_u32_e32 v40, 136, v40
  v_add_nc_u32_e32 v41, 512, v41          ; + 128 * 4 B
  v_add_nc_u32_e32 v37, 4,   v37
  s_add_u32        s40, s40, 4
  s_branch .Lzfgu_q8_lp

  ; ==================== BATCHED 4-ACC REDUCE + SWIGLU + STORE ====================
.Lzfgu_reduce:
)ASM";
    for (int st = 0; st < 5; ++st) {
        char rb[512];
        std::snprintf(rb, sizeof(rb),
            "  ds_swizzle_b32 v32, v48 offset:%s\n  ds_swizzle_b32 v33, v49 offset:%s\n"
            "  ds_swizzle_b32 v34, v50 offset:%s\n  ds_swizzle_b32 v35, v51 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v48, v48, v32\n  v_add_f32_e32 v49, v49, v33\n"
            "  v_add_f32_e32 v50, v50, v34\n  v_add_f32_e32 v51, v51, v35\n",
            sw_masks[st], sw_masks[st], sw_masks[st], sw_masks[st]);
        s += rb;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfgu_exit
  ; Row 0: silu(v49) * v48; Row 1: silu(v51) * v50
  v_mul_f32_e32  v3, 0xbfb8aa3b, v49
  v_mul_f32_e32  v4, 0xbfb8aa3b, v51
  v_exp_f32_e32  v3, v3
  v_exp_f32_e32  v4, v4
  v_add_f32_e32  v3, 0x3f800000, v3
  v_add_f32_e32  v4, 0x3f800000, v4
  v_rcp_f32_e32  v3, v3
  v_rcp_f32_e32  v4, v4
  v_mul_f32_e32  v49, v49, v3
  v_mul_f32_e32  v51, v51, v4
  v_mul_f32_e32  v48, v49, v48
  v_mul_f32_e32  v50, v51, v50
  s_lshl_b32     s36, s4, 2               ; r0 * 4
  v_mov_b32_e32  v4, s36
  global_store_b32 v4, v48, s[8:9]
  s_add_u32      s37, s4, 1
  s_cmp_lt_u32   s37, s24
  s_cbranch_scc0 .Lzfgu_exit
  global_store_b32 v4, v50, s[8:9] offset:4
  s_endpgm

.Lzfgu_zero:
  s_cmp_ge_u32 s4, s24
  s_cbranch_scc1 .Lzfgu_exit
  s_load_b64 s[8:9], s[0:1], 0x18         ; dst_va
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s36, s3, s24
  s_lshl_b32   s36, s36, 2
  s_add_u32    s8,  s8,  s36
  s_addc_u32   s9,  s9,  0
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfgu_exit
  s_lshl_b32     s36, s4, 2
  v_mov_b32_e32  v4, s36
  v_mov_b32_e32  v1, 0
  global_store_b32 v4, v1, s[8:9]
  s_add_u32      s37, s4, 1
  s_cmp_lt_u32   s37, s24
  s_cbranch_scc0 .Lzfgu_exit
  global_store_b32 v4, v1, s[8:9] offset:4
.Lzfgu_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 6. zaya_flute_se_down_w_res_bs1:
    //    Fused FLUTE4B(+SVDQ) OR Q8_0 SE Down [+ weights + Zaya Residual Scaling] (bs=1, n_used>=1)!
    //    Short-circuits completely when weights_va != 0 && weights[slot] == 0.0f.
    //    When res_flags & 128 (plain_moe_down), stores raw output directly to dst[slot, r].
    //    Grid = { ceil(d_out / 8), n_used, 1 }, WG = { 64, 1, 1 } (2 wave32s x 4 rows/wave = 8 rows/WG).
    // =========================================================================
    s += R"ASM(
.kernel zaya_flute_se_down_w_res_bs1
  .workgroup_id x y
  .vgprs 64
  .sgprs 64
  .lds 0
  .kernarg_size 224
  .max_workgroup_size 64
  .arg by_value 0 224

  ; r0 = wg_x*8 + (tid>>5)*4 into s4; lx = tid & 31 into v60
  v_lshrrev_b32_e32 v11, 5,  v0
  v_and_b32_e32     v60, 31, v0
  v_readfirstlane_b32 s4, v11
  s_lshl_b32        s4, s4, 2             ; wave_id * 4
  s_lshl_b32        s5, s2, 3             ; wg_x * 8
  s_add_u32         s4, s5, s4            ; s4 = r0

  s_load_b128 s[8:11],  s[0:1], 0x08      ; s[8:9]=ids_va, s[10:11]=se_ids_va
  s_load_b64  s[20:21], s[0:1], 0x18      ; weights_va
  s_load_b128 s[24:27], s[0:1], 0x80      ; d_out, n_words, wpg_shift, rank
  s_load_b64  s[28:29], s[0:1], 0x90      ; n_expert, n_se
  s_load_b32  s58,      s[0:1], 0xb8      ; res_flags (preloaded!)
  s_waitcnt lgkmcnt(0)

  ; Clamped r1..r3 in s52..s54
  s_sub_u32    s36, s24, 1
  s_add_u32    s52, s4,  1
  s_min_u32    s52, s52, s36
  s_add_u32    s53, s4,  2
  s_min_u32    s53, s53, s36
  s_add_u32    s54, s4,  3
  s_min_u32    s54, s54, s36

  ; Load e = ids[slot] -> s30; optional w = weights[slot] -> s22 (skip when weights_va == 0)
  s_lshl_b32   s37, s3, 2                 ; slot * 4 bytes
  s_load_b32   s30, s[8:9], s37           ; e = ids[slot]
  s_or_b32     s23, s20, s21
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lzfdr_no_w
  s_load_b32   s22, s[20:21], s37         ; w = weights[slot]
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
  s_and_b32    s23, s22, 0x7fffffff
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lzfdr_skip_epilogue
  s_branch .Lzfdr_chk_e
.Lzfdr_no_w:
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
.Lzfdr_chk_e:
  s_cmp_ge_u32 s30, s28
  s_cbranch_scc1 .Lzfdr_skip_epilogue

  ; Check super-expert hit
  s_cmp_eq_u32 s29, 4
  s_cbranch_scc0 .Lzfdr_se_gen
  s_load_b128  s[32:35], s[10:11], 0x0    ; se_ids[0..3] in parallel!
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s31, 0
  s_cmp_eq_u32 s32, s30
  s_cbranch_scc1 .Lzfdr_se_q8
  s_mov_b32    s31, 1
  s_cmp_eq_u32 s33, s30
  s_cbranch_scc1 .Lzfdr_se_q8
  s_mov_b32    s31, 2
  s_cmp_eq_u32 s34, s30
  s_cbranch_scc1 .Lzfdr_se_q8
  s_mov_b32    s31, 3
  s_cmp_eq_u32 s35, s30
  s_cbranch_scc1 .Lzfdr_se_q8
  s_branch .Lzfdr_flute
.Lzfdr_se_gen:
  s_mov_b32    s31, 0
.Lzfdr_se_chk:
  s_cmp_lt_u32 s31, s29
  s_cbranch_scc0 .Lzfdr_flute
  s_lshl_b32   s32, s31, 2
  s_load_b32   s33, s[10:11], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s33, s30
  s_cbranch_scc1 .Lzfdr_se_q8
  s_add_u32    s31, s31, 1
  s_branch .Lzfdr_se_chk

  ; ==================== PATH A: FLUTE4B + SVDQUANT (Zero-LDS ds_bpermute 16-entry LUT!) ====================
.Lzfdr_flute:
  s_cmp_ge_u32 s4, s24
  s_cbranch_scc1 .Lzfdr_exit

  ; Load 16-entry scalar LUT directly into v63 — 64B, ZERO LDS, ZERO barrier!
  s_load_b64  s[12:13], s[0:1], 0x30      ; lut_va
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32     v12, 15, v60
  v_lshlrev_b32_e32 v12, 3,  v12
  global_load_b32   v63, v12, s[12:13]

  s_load_b64  s[6:7],   s[0:1], 0x00      ; x_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; p_va, s_va
  s_load_b128 s[32:35], s[0:1], 0x98      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b32  s36,      s[0:1], 0xbc      ; x_nb1
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s37, s3, s36
  s_mul_hi_u32 s38, s3, s36
  s_add_u32    s6,  s6,  s37
  s_addc_u32   s7,  s7,  s38

  ; Expert offset
  s_mul_i32    s36, s30, s33
  s_mul_hi_u32 s37, s30, s33
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_mul_i32    s38, s30, s35
  s_mul_hi_u32 s39, s30, s35
  s_add_u32    s14, s14, s38
  s_addc_u32   s15, s15, s39

  ; 4 row pointers for p (s[12:13], s[16:17], s[18:19], s[44:45]) and s (s[14:15], s[46:47], s[48:49], s[50:51])
  s_mul_i32    s36, s52, s32
  s_mul_hi_u32 s37, s52, s32
  s_add_u32    s16, s12, s36
  s_addc_u32   s17, s13, s37
  s_mul_i32    s36, s53, s32
  s_mul_hi_u32 s37, s53, s32
  s_add_u32    s18, s12, s36
  s_addc_u32   s19, s13, s37
  s_mul_i32    s36, s54, s32
  s_mul_hi_u32 s37, s54, s32
  s_add_u32    s44, s12, s36
  s_addc_u32   s45, s13, s37
  s_mul_i32    s36, s4,  s32
  s_mul_hi_u32 s37, s4,  s32
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37

  s_mul_i32    s38, s52, s34
  s_mul_hi_u32 s39, s52, s34
  s_add_u32    s46, s14, s38
  s_addc_u32   s47, s15, s39
  s_mul_i32    s38, s53, s34
  s_mul_hi_u32 s39, s53, s34
  s_add_u32    s48, s14, s38
  s_addc_u32   s49, s15, s39
  s_mul_i32    s38, s54, s34
  s_mul_hi_u32 s39, s54, s34
  s_add_u32    s50, s14, s38
  s_addc_u32   s51, s15, s39
  s_mul_i32    s38, s4,  s34
  s_mul_hi_u32 s39, s4,  s34
  s_add_u32    s14, s14, s38
  s_addc_u32   s15, s15, s39

  v_lshlrev_b32_e32 v56, 2, v60           ; lx * 4
  s_mov_b32  s40, 0
  s_waitcnt  vmcnt(0)                     ; ensure v63 LUT landed

  ; Fast full-wave32 pass for K=512 (n_words == 64, wpg_shift >= 1): all 32 lanes active (2 words/lane)!
  s_cmp_eq_u32 s25, 64
  s_cbranch_scc0 .Lzfdr_fl_lp
  s_cmp_ge_u32 s26, 1
  s_cbranch_scc0 .Lzfdr_fl_lp
  v_lshlrev_b32_e32 v57, 1, v60           ; lx * 2 (0..62)
  v_lshlrev_b32_e32 v58, 5, v57           ; w * 32 B (lx * 64 B)
  v_lshlrev_b32_e32 v59, 2, v57           ; w * 4 B  (lx * 8 B)
  v_lshrrev_b32_e32 v61, s26, v57         ; w >> wpg_shift
  v_lshlrev_b32_e32 v61, 1,   v61         ; * 2 B
  global_load_b64   v[0:1],   v59, s[12:13] ; p0[0..1]
  global_load_b64   v[4:5],   v59, s[16:17] ; p1[0..1]
  global_load_b64   v[8:9],   v59, s[18:19] ; p2[0..1]
  global_load_b64   v[12:13], v59, s[44:45] ; p3[0..1]
  global_load_u16   v52,      v61, s[14:15] ; s0
  global_load_u16   v53,      v61, s[46:47] ; s1
  global_load_u16   v54,      v61, s[48:49] ; s2
  global_load_u16   v55,      v61, s[50:51] ; s3
  global_load_b128  v[16:19], v58, s[6:7]
  global_load_b128  v[20:23], v58, s[6:7] offset:16
  global_load_b128  v[24:27], v58, s[6:7] offset:32
  global_load_b128  v[28:31], v58, s[6:7] offset:48
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16_e32 v52, v52
  v_cvt_f32_f16_e32 v53, v53
  v_cvt_f32_f16_e32 v54, v54
  v_cvt_f32_f16_e32 v55, v55
)ASM";
    emit_fl4_bp(0,  63, 40);
    emit_fl4_bp(1,  63, 32);
    s += "  s_waitcnt vmcnt(0) lgkmcnt(8)\n";
    emit_fl4_fma(40, 52, 16, 48);
    emit_fl4_bp(4,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 52, 24, 48);
    emit_fl4_bp(5,  63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 53, 16, 49);
    emit_fl4_bp(8,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 53, 24, 49);
    emit_fl4_bp(9,  63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 54, 16, 50);
    emit_fl4_bp(12, 63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 54, 24, 50);
    emit_fl4_bp(13, 63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 55, 16, 51);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_fl4_fma(32, 55, 24, 51);
    s += R"ASM(  s_branch .Lzfdr_fl_svdq

.Lzfdr_fl_lp:
  s_cmp_lt_u32 s40, s25
  s_cbranch_scc0 .Lzfdr_fl_svdq
  v_add_nc_u32_e32 v57, s40, v56
  v_cmp_gt_u32_e32 vcc_lo, s25, v57
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfdr_fl_nx

  v_lshlrev_b32_e32 v58, 5, v57           ; w * 32 B
  v_lshlrev_b32_e32 v59, 2, v57           ; w * 4 B
  v_lshrrev_b32_e32 v61, s26, v57         ; w >> wpg_shift
  v_lshlrev_b32_e32 v61, 1,   v61         ; * 2 B
  ; 12 simultaneous global loads: 4 rows p b128 + 4 rows scales + 4 x b128!
  global_load_b128  v[0:3],   v59, s[12:13] ; p0
  global_load_b128  v[4:7],   v59, s[16:17] ; p1
  global_load_b128  v[8:11],  v59, s[18:19] ; p2
  global_load_b128  v[12:15], v59, s[44:45] ; p3
  global_load_u16   v52,      v61, s[14:15] ; s0
  global_load_u16   v53,      v61, s[46:47] ; s1
  global_load_u16   v54,      v61, s[48:49] ; s2
  global_load_u16   v55,      v61, s[50:51] ; s3
  global_load_b128  v[16:19], v58, s[6:7]
  global_load_b128  v[20:23], v58, s[6:7] offset:16
  global_load_b128  v[24:27], v58, s[6:7] offset:32
  global_load_b128  v[28:31], v58, s[6:7] offset:48
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16_e32 v52, v52
  v_cvt_f32_f16_e32 v53, v53
  v_cvt_f32_f16_e32 v54, v54
  v_cvt_f32_f16_e32 v55, v55
)ASM";
    emit_fl4_bp(0,  63, 40);
    emit_fl4_bp(1,  63, 32);
    s += "  s_waitcnt vmcnt(0) lgkmcnt(8)\n";
    emit_fl4_fma(40, 52, 16, 48);
    emit_fl4_bp(4,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 52, 24, 48);
    emit_fl4_bp(5,  63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 53, 16, 49);
    emit_fl4_bp(8,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 53, 24, 49);
    emit_fl4_bp(9,  63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 54, 16, 50);
    emit_fl4_bp(12, 63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 54, 24, 50);
    emit_fl4_bp(13, 63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 55, 16, 51);
    // v[16:23] (x[0..7]) is now dead — prefetch x[16..23] overlapped with final x[8..15] FMA!
    s += "  global_load_b128  v[16:19], v58, s[6:7] offset:64\n"
         "  global_load_b128  v[20:23], v58, s[6:7] offset:80\n"
         "  s_waitcnt lgkmcnt(0)\n";
    emit_fl4_fma(32, 55, 24, 51);
    s += R"ASM(  global_load_b128  v[24:27], v58, s[6:7] offset:96
  global_load_b128  v[28:31], v58, s[6:7] offset:112
)ASM";
    emit_fl4_bp(2,  63, 40);
    emit_fl4_bp(3,  63, 32);
    s += "  s_waitcnt vmcnt(0) lgkmcnt(8)\n";
    emit_fl4_fma(40, 52, 16, 48);
    emit_fl4_bp(6,  63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 52, 24, 48);
    emit_fl4_bp(7,  63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 53, 16, 49);
    emit_fl4_bp(10, 63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 53, 24, 49);
    emit_fl4_bp(11, 63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 54, 16, 50);
    emit_fl4_bp(14, 63, 40);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(32, 54, 24, 50);
    emit_fl4_bp(15, 63, 32);
    s += "  s_waitcnt lgkmcnt(8)\n";
    emit_fl4_fma(40, 55, 16, 51);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_fl4_fma(32, 55, 24, 51);
    s += R"ASM(.Lzfdr_fl_nx:
  s_mov_b32 exec_lo, s41
  s_add_u32 s40, s40, 128
  s_branch .Lzfdr_fl_lp

.Lzfdr_fl_svdq:
  s_cmp_gt_u32 s27, 0
  s_cbranch_scc0 .Lzfdr_fl_csr
  s_load_b128 s[12:15], s[0:1], 0x38      ; l1_va, z_va
  s_load_b64  s[32:33], s[0:1], 0xa8      ; l1_nb1, l1_nb2
  s_waitcnt lgkmcnt(0)
  s_lshl_b32   s36, s3, 8                 ; slot * 256 B
  s_add_u32    s14, s14, s36
  s_addc_u32   s15, s15, 0
  s_mul_i32    s36, s30, s33
  s_mul_hi_u32 s37, s30, s33
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_mul_i32    s38, s52, s32
  s_mul_hi_u32 s39, s52, s32
  s_add_u32    s16, s12, s38              ; l1_r1
  s_addc_u32   s17, s13, s39
  s_mul_i32    s38, s53, s32
  s_mul_hi_u32 s39, s53, s32
  s_add_u32    s18, s12, s38              ; l1_r2
  s_addc_u32   s19, s13, s39
  s_mul_i32    s38, s54, s32
  s_mul_hi_u32 s39, s54, s32
  s_add_u32    s44, s12, s38              ; l1_r3
  s_addc_u32   s45, s13, s39
  s_mul_i32    s38, s4,  s32
  s_mul_hi_u32 s39, s4,  s32
  s_add_u32    s12, s12, s38              ; l1_r0
  s_addc_u32   s13, s13, s39

  s_mov_b32 s40, 0
.Lzfdr_sv_lp:
  s_cmp_lt_u32 s40, s27
  s_cbranch_scc0 .Lzfdr_fl_csr
  v_add_nc_u32_e32 v12, s40, v60
  v_cmp_gt_u32_e32 vcc_lo, s27, v12
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfdr_sv_nx
  v_lshlrev_b32_e32 v13, 1, v12
  v_lshlrev_b32_e32 v14, 2, v12
  global_load_u16 v4, v13, s[12:13]
  global_load_u16 v5, v13, s[16:17]
  global_load_u16 v7, v13, s[18:19]
  global_load_u16 v8, v13, s[44:45]
  global_load_b32 v6, v14, s[14:15]       ; z (reused 4x!)
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_cvt_f32_f16_e32 v7, v7
  v_cvt_f32_f16_e32 v8, v8
  v_fmac_f32_e32    v48, v4, v6
  v_fmac_f32_e32    v49, v5, v6
  v_fmac_f32_e32    v50, v7, v6
  v_fmac_f32_e32    v51, v8, v6
.Lzfdr_sv_nx:
  s_mov_b32 exec_lo, s41
  s_add_u32 s40, s40, 32
  s_branch .Lzfdr_sv_lp

.Lzfdr_fl_csr:
  ; Optional SpQR CSR (bit 4) + lb.bias (bit 6) on FLUTE path ONLY for r0..r3 — s58 preloaded!
  s_mov_b32   s34, s58
  s_and_b32   s35, s34, 80                ; bit4 (16) | bit6 (64)
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lzfdr_reduce
  s_mul_i32   s35, s30, s24               ; e * d_out
  s_add_u32   s44, s35, s4                ; rid0
  s_add_u32   s45, s35, s52               ; rid1
  s_add_u32   s46, s35, s53               ; rid2
  s_add_u32   s47, s35, s54               ; rid3
  s_lshl_b32  s44, s44, 2
  s_lshl_b32  s45, s45, 2
  s_lshl_b32  s46, s46, 2
  s_lshl_b32  s47, s47, 2

  ; Batched CSR + bias pointer burst (1 wait instead of 2!)
  s_load_b128 s[12:15], s[0:1], 0xc0      ; rp, ci
  s_load_b128 s[16:19], s[0:1], 0xd0      ; cv, bias
  s_waitcnt lgkmcnt(0)
  s_mov_b32   s38, 0
  s_mov_b32   s39, 0
  s_mov_b32   s43, 0
  s_mov_b32   s55, 0
  s_mov_b32   s56, 0
  s_mov_b32   s26, 0
  s_mov_b32   s27, 0
  s_mov_b32   s28, 0
  s_mov_b32   s29, 0
  ; Combined rp[rid0..rid3+1] + bias[rid0..rid3] scalar burst (1 wait instead of 2!)
  s_bitcmp1_b32 s34, 4                    ; csr
  s_cbranch_scc0 .Lzfdr_no_rp_ld
  s_load_b32  s38, s[12:13], s44          ; e0 = rp[rid0]
  s_add_u32   s37, s44, 4
  s_load_b32  s39, s[12:13], s37          ; e1 = rp[rid0+1]
  s_add_u32   s37, s45, 4
  s_load_b32  s43, s[12:13], s37          ; e2 = rp[rid1+1]
  s_add_u32   s37, s46, 4
  s_load_b32  s55, s[12:13], s37          ; e3 = rp[rid2+1]
  s_add_u32   s37, s47, 4
  s_load_b32  s56, s[12:13], s37          ; e4 = rp[rid3+1]
.Lzfdr_no_rp_ld:
  s_bitcmp1_b32 s34, 6                    ; bias
  s_cbranch_scc0 .Lzfdr_no_b_ld
  s_load_b32  s26, s[18:19], s44
  s_load_b32  s27, s[18:19], s45
  s_load_b32  s28, s[18:19], s46
  s_load_b32  s29, s[18:19], s47
.Lzfdr_no_b_ld:
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s41, vcc_lo
  v_add_f32_e32 v48, s26, v48
  v_add_f32_e32 v49, s27, v49
  v_add_f32_e32 v50, s28, v50
  v_add_f32_e32 v51, s29, v51
  s_mov_b32 exec_lo, s41

  s_bitcmp1_b32 s34, 4
  s_cbranch_scc0 .Lzfdr_reduce
  s_and_b32   s42, s34, 32                ; csr_f16
  s_cmp_eq_u32  s52, s4
  s_cselect_b32 s43, s39, s43
  s_cmp_eq_u32  s53, s52
  s_cselect_b32 s55, s43, s55
  s_cmp_eq_u32  s54, s53
  s_cselect_b32 s56, s55, s56
  v_mov_b32_e32 v8, 0
  s_mov_b32     s40, s38
.Lzfdr_csr_lp:
  s_cmp_lt_u32 s40, s56
  s_cbranch_scc0 .Lzfdr_reduce
  v_add_nc_u32_e32 v12, s40, v60
  v_cmp_gt_u32_e32 vcc_lo, s56, v12
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfdr_csr_nx
  v_lshlrev_b32_e32 v13, 2, v12
  global_load_b32   v4, v13, s[14:15]
  s_cmp_eq_u32 s42, 0
  s_cbranch_scc1 .Lzfdr_csr_f32
  v_lshlrev_b32_e32 v14, 1, v12
  global_load_u16   v5, v14, s[16:17]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v5, v5
  s_branch .Lzfdr_csr_ldx
.Lzfdr_csr_f32:
  global_load_b32   v5, v13, s[16:17]
  s_waitcnt vmcnt(0)
.Lzfdr_csr_ldx:
  v_lshlrev_b32_e32 v4, 2, v4
  global_load_b32   v6, v4, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32     v5, v5, v6
  ; Route to v48..v51 by [e0..e1), [e1..e2), [e2..e3), [e3..e4)
  v_cmp_gt_u32_e32  vcc_lo, s39, v12
  v_cndmask_b32_e32 v6, v8, v5, vcc_lo
  v_add_f32_e32     v48, v48, v6
  v_cmp_le_u32_e32  vcc_lo, s39, v12
  s_mov_b32         s37, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s43, v12
  s_and_b32         vcc_lo, s37, vcc_lo
  v_cndmask_b32_e32 v6, v8, v5, vcc_lo
  v_add_f32_e32     v49, v49, v6
  v_cmp_le_u32_e32  vcc_lo, s43, v12
  s_mov_b32         s37, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s55, v12
  s_and_b32         vcc_lo, s37, vcc_lo
  v_cndmask_b32_e32 v6, v8, v5, vcc_lo
  v_add_f32_e32     v50, v50, v6
  v_cmp_le_u32_e32  vcc_lo, s55, v12
  v_cndmask_b32_e32 v6, v8, v5, vcc_lo
  v_add_f32_e32     v51, v51, v6
.Lzfdr_csr_nx:
  s_mov_b32 exec_lo, s41
  s_add_u32 s40, s40, 32
  s_branch .Lzfdr_csr_lp

  ; ==================== PATH B: SUPER-EXPERT Q8_0 (Zero-LDS Wave32, 4 rows/wave = 4x x-reuse!) ====================
.Lzfdr_se_q8:
  s_cmp_ge_u32 s4, s24
  s_cbranch_scc1 .Lzfdr_exit

  s_load_b64  s[6:7],   s[0:1], 0x00      ; x_va
  s_load_b64  s[12:13], s[0:1], 0x48      ; se_va
  s_load_b64  s[32:33], s[0:1], 0xb0      ; se_nb1, se_nb2
  s_load_b32  s36,      s[0:1], 0xbc      ; x_nb1
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s37, s3, s36
  s_mul_hi_u32 s38, s3, s36
  s_add_u32    s6,  s6,  s37
  s_addc_u32   s7,  s7,  s38
  s_mul_i32    s36, s31, s33
  s_mul_hi_u32 s37, s31, s33
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37

  s_mul_i32    s50, s52, s32
  s_mul_hi_u32 s51, s52, s32
  s_add_u32    s14, s12, s50
  s_addc_u32   s15, s13, s51
  s_mul_i32    s50, s53, s32
  s_mul_hi_u32 s51, s53, s32
  s_add_u32    s16, s12, s50
  s_addc_u32   s17, s13, s51
  s_mul_i32    s50, s54, s32
  s_mul_hi_u32 s51, s54, s32
  s_add_u32    s18, s12, s50
  s_addc_u32   s19, s13, s51
  s_mul_i32    s50, s4,  s32
  s_mul_hi_u32 s51, s4,  s32
  s_add_u32    s12, s12, s50
  s_addc_u32   s13, s13, s51

  s_lshr_b32        s34, s25, 2           ; K_blk = n_words / 4
  v_lshrrev_b32_e32 v37, 3, v60           ; blk = lx >> 3 (0..3)
  v_and_b32_e32     v38, 7, v60           ; sub = lx & 7 (0..7)
  v_mul_lo_u32      v39, v37, 34
  v_lshlrev_b32_e32 v40, 2, v38
  v_add_nc_u32_e32  v40, 2, v40
  v_add_nc_u32_e32  v40, v39, v40
  v_lshlrev_b32_e32 v41, 4, v60           ; x_off = lx * 16 B (coalesced!)
  s_mov_b32         s40, 0
.Lzfdr_q8_lp:
  s_cmp_lt_u32 s40, s34
  s_cbranch_scc0 .Lzfdr_reduce
  v_cmp_gt_u32_e32 vcc_lo, s34, v37
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lzfdr_q8_nx
  global_load_b128 v[12:15], v41, s[6:7]
  global_load_u16  v16, v39, s[12:13]
  global_load_b32  v17, v40, s[12:13]
  global_load_u16  v18, v39, s[14:15]
  global_load_b32  v19, v40, s[14:15]
  global_load_u16  v20, v39, s[16:17]
  global_load_b32  v21, v40, s[16:17]
  global_load_u16  v22, v39, s[18:19]
  global_load_b32  v23, v40, s[18:19]
)ASM";
    emit_q8_dot4(6, 16, 17, 48);
    emit_q8_dot4(4, 18, 19, 49);
    emit_q8_dot4(2, 20, 21, 50);
    emit_q8_dot4(0, 22, 23, 51);
    s += R"ASM(.Lzfdr_q8_nx:
  s_mov_b32        exec_lo, s41
  v_add_nc_u32_e32 v39, 136, v39
  v_add_nc_u32_e32 v40, 136, v40
  v_add_nc_u32_e32 v41, 512, v41
  v_add_nc_u32_e32 v37, 4,   v37
  s_add_u32        s40, s40, 4
  s_branch .Lzfdr_q8_lp

  ; ==================== BATCHED 4-ROW REDUCE + PARALLEL 4-LANE RES_SCALE + STORE ====================
.Lzfdr_reduce:
  ; Prefetch residual pointers BEFORE 5-stage ds_swizzle (100% hidden latency!)
  s_load_b128 s[8:11],  s[0:1], 0x50      ; hb_va, hs_va
  s_load_b128 s[12:15], s[0:1], 0x60      ; r_va, rb_va
  s_load_b128 s[16:19], s[0:1], 0x70      ; rs_va, dst_va
)ASM";
    for (int st = 0; st < 5; ++st) {
        char rb[512];
        std::snprintf(rb, sizeof(rb),
            "  ds_swizzle_b32 v32, v48 offset:%s\n  ds_swizzle_b32 v33, v49 offset:%s\n"
            "  ds_swizzle_b32 v34, v50 offset:%s\n  ds_swizzle_b32 v35, v51 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v48, v48, v32\n  v_add_f32_e32 v49, v49, v33\n"
            "  v_add_f32_e32 v50, v50, v34\n  v_add_f32_e32 v51, v51, v35\n",
            sw_masks[st], sw_masks[st], sw_masks[st], sw_masks[st]);
        s += rb;
    }
    s += R"ASM(  s_branch .Lzfdr_epilogue
.Lzfdr_skip_epilogue:
  s_load_b128 s[8:11],  s[0:1], 0x50      ; hb_va, hs_va
  s_load_b128 s[12:15], s[0:1], 0x60      ; r_va, rb_va
  s_load_b128 s[16:19], s[0:1], 0x70      ; rs_va, dst_va
  s_waitcnt lgkmcnt(0)
.Lzfdr_epilogue:
  s_cmp_ge_u32 s4, s24
  s_cbranch_scc1 .Lzfdr_exit
  ; Lanes 0..3 each handle row = r0 + lx in parallel (all 4 sums live in every lane after XOR swizzle!)
  v_mov_b32_e32    v1, v48
  v_cmp_eq_u32_e32 vcc_lo, 1, v60
  v_cndmask_b32_e32 v1, v1, v49, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 2, v60
  v_cndmask_b32_e32 v1, v1, v50, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 3, v60
  v_cndmask_b32_e32 v1, v1, v51, vcc_lo

  v_add_nc_u32_e32 v2, s4, v60            ; row = r0 + lx
  v_cmp_gt_u32_e32 vcc_lo, 4, v60         ; lx < 4
  s_mov_b32        s36, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, s24, v2        ; row < d_out
  s_and_b32        s36, s36, vcc_lo
  s_and_saveexec_b32 s41, s36
  s_cbranch_execz .Lzfdr_exit

  s_mov_b32  s32, s58                     ; res_flags (preloaded!)

  v_lshlrev_b32_e32 v3, 2, v2             ; row * 4 bytes
  s_bitcmp1_b32 s32, 7                    ; plain_moe_down: store directly to dst[slot, row]
  s_cbranch_scc0 .Lzfdr_res_scale
  s_mul_i32    s34, s3, s24
  s_lshl_b32   s34, s34, 2
  s_add_u32    s18, s18, s34
  s_addc_u32   s19, s19, 0
  global_store_b32 v3, v1, s[18:19]
  s_endpgm
.Lzfdr_res_scale:
  s_and_b32     s34, s32, 1
  s_cmp_eq_u32  s34, 0
  s_cselect_b32 s34, 0, -1
  v_and_b32_e32 v5,  s34, v3              ; hb_off = (flags & 1) ? row*4 : 0
  s_and_b32     s35, s32, 2
  s_cmp_eq_u32  s35, 0
  s_cselect_b32 s35, 0, -1
  v_and_b32_e32 v6,  s35, v3              ; hs_off
  s_and_b32     s36, s32, 4
  s_cmp_eq_u32  s36, 0
  s_cselect_b32 s36, 0, -1
  v_and_b32_e32 v7,  s36, v3              ; rb_off
  s_and_b32     s37, s32, 8
  s_cmp_eq_u32  s37, 0
  s_cselect_b32 s37, 0, -1
  v_and_b32_e32 v8,  s37, v3              ; rs_off

  global_load_b32 v10, v5, s[8:9]         ; hb
  global_load_b32 v11, v6, s[10:11]       ; hs
  global_load_b32 v12, v3, s[12:13]       ; r[row]
  global_load_b32 v13, v7, s[14:15]       ; rb
  global_load_b32 v14, v8, s[16:17]       ; rs
  s_waitcnt vmcnt(0)

  ; out = (v1 * w + hb) * hs + (r + rb) * rs
  v_mul_f32_e32  v1,  s22, v1             ; y = acc * weights[0]
  v_add_f32_e32  v1,  v10, v1             ; y + hb
  v_mul_f32_e32  v1,  v11, v1             ; (y + hb) * hs
  v_add_f32_e32  v12, v13, v12            ; r + rb
  v_fmac_f32_e32 v1,  v14, v12            ; + (r + rb) * rs
  global_store_b32 v3, v1, s[18:19]
.Lzfdr_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 7. zaya_router_fc1_bs1:
    //    Multi-CU bs=1 Router Stage 1: RMSNorm(x[256], norm_w) + FC1(256x256) + bias + GELU_ERF
    //    Grid = { 64, 1, 1 }, WG = { 128, 1, 1 } (4 wave32s = 4 rows/WG, 1040 B LDS).
    // =========================================================================
    s += R"ASM(
.kernel zaya_router_fc1_bs1
  .workgroup_id x
  .vgprs 24
  .sgprs 32
  .lds 1040
  .kernarg_size 48
  .max_workgroup_size 128
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; s[4:5]=x_va,     s[6:7]=norm_w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; s[8:9]=fc1_va,   s[10:11]=fc1_b_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; s[12:13]=dst_va, s14=eps
  s_waitcnt lgkmcnt(0)

  ; Load x[0..255] & norm_w[0..255] (2 floats/thread)
  v_lshlrev_b32_e32 v1, 2, v0             ; tid * 4
  v_add_nc_u32_e32  v2, 512, v1           ; (tid + 128) * 4
  global_load_b32   v3, v1, s[4:5]        ; x0
  global_load_b32   v4, v2, s[4:5]        ; x1
  global_load_b32   v5, v1, s[6:7]        ; nw0
  global_load_b32   v6, v2, s[6:7]        ; nw1
  s_waitcnt vmcnt(0)

  v_mul_f32_e32     v7, v3, v3
  v_fmac_f32_e32    v7, v4, v4
  ds_swizzle_b32 v8, v7 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v7, v7, v8

  v_and_b32_e32     v9,  31, v0           ; lane
  v_lshrrev_b32_e32 v10, 5,  v0           ; wave_id (0..3)
  v_cmp_eq_u32_e32  vcc_lo, 0, v9
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lzrf1_ws_dn
  v_lshlrev_b32_e32 v11, 2, v10
  ds_store_b32      v11, v7 offset:1024
.Lzrf1_ws_dn:
  s_mov_b32 exec_lo, s20
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_mov_b32_e32  v11, 0
  ds_load_b128   v[12:15], v11 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v12, v12, v13
  v_add_f32_e32  v14, v14, v15
  v_add_f32_e32  v12, v12, v14
  v_mul_f32_e32  v12, 0x3b800000, v12     ; / 256.0f
  v_add_f32_e32  v12, s14, v12            ; + eps
  v_rsq_f32_e32  v12, v12                 ; inv_rms
  v_mul_f32_e32  v3, v3, v12
  v_mul_f32_e32  v3, v3, v5
  v_mul_f32_e32  v4, v4, v12
  v_mul_f32_e32  v4, v4, v6
  ds_store_b32   v1, v3
  ds_store_b32   v2, v4
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 1 row per wave32: row = wg_x * 4 + wave_id, fully unrolled 2x b128 (256 floats!)
  v_readfirstlane_b32 s16, v10
  s_lshl_b32     s17, s2, 2
  s_add_u32      s16, s17, s16            ; row
  s_lshl_b32     s18, s16, 10             ; row * 1024 B
  s_add_u32      s8,  s8,  s18
  s_addc_u32     s9,  s9,  0

  v_lshlrev_b32_e32 v11, 4, v9            ; lane * 16 B
  global_load_b128  v[12:15], v11, s[8:9]
  global_load_b128  v[16:19], v11, s[8:9] offset:512
  ds_load_b128      v[1:4],   v11
  ds_load_b128      v[5:8],   v11 offset:512
  s_waitcnt vmcnt(0) lgkmcnt(0)

  v_mul_f32_e32  v20, v12, v1
  v_fmac_f32_e32 v20, v13, v2
  v_fmac_f32_e32 v20, v14, v3
  v_fmac_f32_e32 v20, v15, v4
  v_fmac_f32_e32 v20, v16, v5
  v_fmac_f32_e32 v20, v17, v6
  v_fmac_f32_e32 v20, v18, v7
  v_fmac_f32_e32 v20, v19, v8

  ds_swizzle_b32 v21, v20 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21

  v_cmp_eq_u32_e32 vcc_lo, 0, v9
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lzrf1_exit
  s_lshl_b32     s18, s16, 2
  s_load_b32     s19, s[10:11], s18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, s19, v20
)ASM";
    emit_gelu_erf(20, 12, 13, 14, 15);
    s += R"ASM(  v_mov_b32_e32    v11, s18
  global_store_b32 v11, v20, s[12:13]
.Lzrf1_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 8. zaya_router_fc2_bs1:
    //    Multi-CU bs=1 Router Stage 2: FC2(256x256) + bias + GELU_ERF
    //    Grid = { 64, 1, 1 }, WG = { 128, 1, 1 } (4 wave32s = 4 rows/WG, 1024 B LDS).
    // =========================================================================
    s += R"ASM(
.kernel zaya_router_fc2_bs1
  .workgroup_id x
  .vgprs 24
  .sgprs 28
  .lds 1024
  .kernarg_size 32
  .max_workgroup_size 128
  .arg by_value 0 32

  s_load_b128 s[4:7],  s[0:1], 0x0        ; s[4:5]=x_va,     s[6:7]=fc2_va
  s_load_b128 s[8:11], s[0:1], 0x10       ; s[8:9]=fc2_b_va, s[10:11]=dst_va
  s_waitcnt lgkmcnt(0)

  v_lshlrev_b32_e32 v1, 2, v0
  v_add_nc_u32_e32  v2, 512, v1
  global_load_b32   v3, v1, s[4:5]
  global_load_b32   v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  ds_store_b32      v1, v3
  ds_store_b32      v2, v4
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_and_b32_e32     v9,  31, v0
  v_lshrrev_b32_e32 v10, 5,  v0
  v_readfirstlane_b32 s16, v10
  s_lshl_b32     s17, s2, 2
  s_add_u32      s16, s17, s16            ; row
  s_lshl_b32     s18, s16, 10             ; row * 1024 B
  s_add_u32      s6,  s6,  s18
  s_addc_u32     s7,  s7,  0

  v_lshlrev_b32_e32 v11, 4, v9
  global_load_b128  v[12:15], v11, s[6:7]
  global_load_b128  v[16:19], v11, s[6:7] offset:512
  ds_load_b128      v[1:4],   v11
  ds_load_b128      v[5:8],   v11 offset:512
  s_waitcnt vmcnt(0) lgkmcnt(0)

  v_mul_f32_e32  v20, v12, v1
  v_fmac_f32_e32 v20, v13, v2
  v_fmac_f32_e32 v20, v14, v3
  v_fmac_f32_e32 v20, v15, v4
  v_fmac_f32_e32 v20, v16, v5
  v_fmac_f32_e32 v20, v17, v6
  v_fmac_f32_e32 v20, v18, v7
  v_fmac_f32_e32 v20, v19, v8

  ds_swizzle_b32 v21, v20 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, v20, v21

  v_cmp_eq_u32_e32 vcc_lo, 0, v9
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lzrf2_exit
  s_lshl_b32     s18, s16, 2
  s_load_b32     s19, s[8:9], s18
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v20, s19, v20
)ASM";
    emit_gelu_erf(20, 12, 13, 14, 15);
    s += R"ASM(  v_mov_b32_e32    v11, s18
  global_store_b32 v11, v20, s[10:11]
.Lzrf2_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 9. zaya_router_out_topk1_bs1:
    //    bs=1 Router Stage 3: out_w(n_out x 256) + Softmax + BalBias + TopK(k=1) + Skip-Mask
    //    Grid = { 1, 1, 1 }, WG = { 256, 1, 1 } (8 wave32s = 32 subwarps of 8 lanes, 1152 B LDS).
    // =========================================================================
    s += R"ASM(
.kernel zaya_router_out_topk1_bs1
  .workgroup_id x
  .vgprs 40
  .sgprs 44
  .lds 1152
  .kernarg_size 48
  .max_workgroup_size 256
  .arg by_value 0 48

  s_load_b128 s[4:7],   s[0:1], 0x0       ; s[4:5]=x_va,         s[6:7]=out_w_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; s[8:9]=bal_b_va,     s[10:11]=out_w_dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; s[12:13]=out_i_dst,  s14=n_out
  s_waitcnt lgkmcnt(0)

  ; Load x[0..255] into LDS 0..1023
  v_lshlrev_b32_e32 v4, 2, v0
  global_load_b32   v5, v4, s[4:5]
  s_waitcnt vmcnt(0)
  ds_store_b32      v4, v5
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_lshrrev_b32_e32 v1, 3, v0             ; sub_id   (0..31)
  v_and_b32_e32     v2, 7, v0             ; sub_lane (0..7)
  v_lshlrev_b32_e32 v3, 4, v2             ; sub_lane * 16 B
  v_and_b32_e32     v16, 31, v0           ; lane
  v_lshrrev_b32_e32 v17, 5,  v0           ; wave_id

  v_cmp_gt_u32_e32 vcc_lo, s14, v1        ; sub_id < n_out
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lzro_out_dn
  v_lshlrev_b32_e32 v5, 10, v1            ; sub_id * 1024 B
  v_add_nc_u32_e32  v5, v5, v3
  v_mov_b32_e32     v6, 0
  v_mov_b32_e32     v7, v3
  s_mov_b32         s37, 0
.Lzro_klp:
  s_cmp_lt_u32 s37, 2
  s_cbranch_scc0 .Lzro_kdn
  global_load_b128 v[8:11],  v5, s[6:7]
  ds_load_b128     v[12:15], v7
  global_load_b128 v[16:19], v5, s[6:7] offset:128
  ds_load_b128     v[20:23], v7 offset:128
  global_load_b128 v[24:27], v5, s[6:7] offset:256
  ds_load_b128     v[28:31], v7 offset:256
  global_load_b128 v[32:35], v5, s[6:7] offset:384
  ds_load_b128     v[36:39], v7 offset:384
  s_waitcnt vmcnt(3) lgkmcnt(3)
  v_fmac_f32_e32 v6, v8,  v12
  v_fmac_f32_e32 v6, v9,  v13
  v_fmac_f32_e32 v6, v10, v14
  v_fmac_f32_e32 v6, v11, v15
  s_waitcnt vmcnt(2) lgkmcnt(2)
  v_fmac_f32_e32 v6, v16, v20
  v_fmac_f32_e32 v6, v17, v21
  v_fmac_f32_e32 v6, v18, v22
  v_fmac_f32_e32 v6, v19, v23
  s_waitcnt vmcnt(1) lgkmcnt(1)
  v_fmac_f32_e32 v6, v24, v28
  v_fmac_f32_e32 v6, v25, v29
  v_fmac_f32_e32 v6, v26, v30
  v_fmac_f32_e32 v6, v27, v31
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_fmac_f32_e32 v6, v32, v36
  v_fmac_f32_e32 v6, v33, v37
  v_fmac_f32_e32 v6, v34, v38
  v_fmac_f32_e32 v6, v35, v39
  v_add_nc_u32_e32 v5, 512, v5
  v_add_nc_u32_e32 v7, 512, v7
  s_add_u32 s37, s37, 1
  s_branch .Lzro_klp
.Lzro_kdn:
  ds_swizzle_b32 v8, v6 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v8
  ds_swizzle_b32 v8, v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v8
  ds_swizzle_b32 v8, v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v6, v6, v8
  v_cmp_eq_u32_e32 vcc_lo, 0, v2
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lzro_ost_dn
  v_lshlrev_b32_e32 v7, 2, v1
  ds_store_b32      v7, v6 offset:1024
.Lzro_ost_dn:
  s_mov_b32 exec_lo, s39
.Lzro_out_dn:
  s_mov_b32 exec_lo, s38
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Wave 0: Softmax + BalBias + TopK(k=1) + Skip-Mask
  v_and_b32_e32     v16, 31, v0
  v_lshrrev_b32_e32 v17, 5,  v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v17
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lzro_exit

  v_mov_b32_e32 v5, 0xff800000
  v_mov_b32_e32 v6, 0
  v_cmp_gt_u32_e32 vcc_lo, s14, v16
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lzro_ld_dn
  v_lshlrev_b32_e32 v7, 2, v16
  ds_load_b32       v5, v7 offset:1024
  global_load_b32   v6, v7, s[8:9]
  s_waitcnt vmcnt(0) lgkmcnt(0)
.Lzro_ld_dn:
  s_mov_b32 exec_lo, s39

  v_mov_b32_e32 v7, v5
  ds_swizzle_b32 v8, v7 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8

  v_sub_f32_e32  v8, v5, v7
  v_mul_f32_e32  v8, 0x3fb8aa3b, v8
  v_exp_f32_e32  v8, v8
  v_cmp_gt_u32_e32 vcc_lo, s14, v16
  v_mov_b32_e32  v9, 0
  v_cndmask_b32_e32 v8, v9, v8, vcc_lo

  v_mov_b32_e32 v9, v8
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  v_rcp_f32_e32  v9, v9
  v_mul_f32_e32  v8, v8, v9

  v_lshlrev_b32_e32 v7, 2, v16
  ds_store_b32      v7, v8 offset:1024
  s_waitcnt lgkmcnt(0)

  v_add_f32_e32  v10, v8, v6
  v_mov_b32_e32  v11, 0xff800000
  v_cmp_gt_u32_e32 vcc_lo, s14, v16
  v_cndmask_b32_e32 v10, v11, v10, vcc_lo
  v_mov_b32_e32  v11, v16
)ASM";
    for (int st = 0; st < 5; ++st) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  ds_swizzle_b32 v12, v10 offset:%s\n"
            "  ds_swizzle_b32 v13, v11 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_cmp_gt_f32_e32 vcc_lo, v12, v10\n"
            "  s_mov_b32        s32, vcc_lo\n"
            "  v_cmp_eq_f32_e32 vcc_lo, v12, v10\n"
            "  s_mov_b32        s33, vcc_lo\n"
            "  v_cmp_lt_u32_e32 vcc_lo, v13, v11\n"
            "  s_and_b32        s33, s33, vcc_lo\n"
            "  s_or_b32         vcc_lo, s32, s33\n"
            "  v_cndmask_b32_e32 v10, v10, v12, vcc_lo\n"
            "  v_cndmask_b32_e32 v11, v11, v13, vcc_lo\n",
            sw_masks[st], sw_masks[st]);
        s += buf;
    }
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v16
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lzro_exit
  v_lshlrev_b32_e32 v7, 2, v11
  ds_load_b32       v8, v7 offset:1024
  s_waitcnt lgkmcnt(0)
  s_sub_u32         s32, s14, 1
  s_sub_u32         s33, s32, 1
  v_cmp_le_u32_e32  vcc_lo, s32, v11
  v_mov_b32_e32     v9, 0
  v_cndmask_b32_e32 v8, v8, v9, vcc_lo
  v_mov_b32_e32     v9, s33
  v_cndmask_b32_e32 v11, v11, v9, vcc_lo
  v_mov_b32_e32     v7, 0
  global_store_b32  v7, v8,  s[10:11]
  global_store_b32  v7, v11, s[12:13]
.Lzro_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 10. mul_mat_qkv4_q8_0:
    //     Fused 4-output Q8_0 matvec sharing x (Q + K + V_cur + V_del, bs=1)!
    //     4-wave Split-K, 4 rows/WG, 100% coalesced b128 x shared 4x (matches mul_mat_vec4_q8_0 230 GB/s!).
    //     Grid = { ceil(nq/4)+ceil(nk/4)+ceil(nvc/4)+ceil(nvd/4), 1, 1 }, WG = { 128, 1, 1 }, 64 B LDS.
    // =========================================================================
    s += R"ASM(
.kernel mul_mat_qkv4_q8_0
  .workgroup_id x
  .vgprs 44
  .sgprs 52
  .lds 64
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x0       ; wq_va, wk_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wvc_va, wvd_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; x_va, dstq_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; dstk_va, dstvc_va
  s_load_b128 s[20:23], s[0:1], 0x40      ; dstvd_va, K_blk, nq
  s_load_b128 s[24:27], s[0:1], 0x50      ; nk, nvc, nvd, nb01
  s_waitcnt lgkmcnt(0)

  s_add_u32  s28, s23, 3
  s_lshr_b32 s28, s28, 2                  ; g0
  s_add_u32  s29, s24, 3
  s_lshr_b32 s29, s29, 2
  s_add_u32  s29, s28, s29                ; g1
  s_add_u32  s30, s25, 3
  s_lshr_b32 s30, s30, 2
  s_add_u32  s30, s29, s30                ; g2

  s_cmp_lt_u32 s2, s28
  s_cbranch_scc1 .Lqkv4_sel_q
  s_cmp_lt_u32 s2, s29
  s_cbranch_scc1 .Lqkv4_sel_k
  s_cmp_lt_u32 s2, s30
  s_cbranch_scc1 .Lqkv4_sel_vc
  s_mov_b64 s[32:33], s[10:11]
  s_mov_b64 s[34:35], s[20:21]
  s_mov_b32 s36,      s26
  s_sub_u32 s37,      s2, s30
  s_branch .Lqkv4_go
.Lqkv4_sel_q:
  s_mov_b64 s[32:33], s[4:5]
  s_mov_b64 s[34:35], s[14:15]
  s_mov_b32 s36,      s23
  s_mov_b32 s37,      s2
  s_branch .Lqkv4_go
.Lqkv4_sel_k:
  s_mov_b64 s[32:33], s[6:7]
  s_mov_b64 s[34:35], s[16:17]
  s_mov_b32 s36,      s24
  s_sub_u32 s37,      s2, s28
  s_branch .Lqkv4_go
.Lqkv4_sel_vc:
  s_mov_b64 s[32:33], s[8:9]
  s_mov_b64 s[34:35], s[18:19]
  s_mov_b32 s36,      s25
  s_sub_u32 s37,      s2, s29

.Lqkv4_go:
  s_lshl_b32   s38, s37, 2                ; r0 = local_wg_x * 4
  s_cmp_ge_u32 s38, s36
  s_cbranch_scc1 .Lqkv4_exit

  ; 4 clamped row pointers in s[32:33], s[44:45], s[46:47], s[48:49]
  s_sub_u32    s39, s36, 1
  s_add_u32    s40, s38, 1
  s_min_u32    s40, s40, s39
  s_add_u32    s41, s38, 2
  s_min_u32    s41, s41, s39
  s_add_u32    s42, s38, 3
  s_min_u32    s42, s42, s39

  s_mul_i32    s50, s40, s27
  s_mul_hi_u32 s51, s40, s27
  s_add_u32    s44, s32, s50
  s_addc_u32   s45, s33, s51
  s_mul_i32    s50, s41, s27
  s_mul_hi_u32 s51, s41, s27
  s_add_u32    s46, s32, s50
  s_addc_u32   s47, s33, s51
  s_mul_i32    s50, s42, s27
  s_mul_hi_u32 s51, s42, s27
  s_add_u32    s48, s32, s50
  s_addc_u32   s49, s33, s51
  s_mul_i32    s50, s38, s27
  s_mul_hi_u32 s51, s38, s27
  s_add_u32    s32, s32, s50
  s_addc_u32   s33, s33, s51

  v_mov_b32_e32     v1,  0
  v_mov_b32_e32     v2,  0
  v_mov_b32_e32     v3,  0
  v_mov_b32_e32     v4,  0
  v_lshrrev_b32_e32 v37, 3, v0            ; blk = tid >> 3 (0..15)
  v_and_b32_e32     v38, 7, v0            ; sub = tid & 7 (0..7)
  v_mul_lo_u32      v39, v37, 34
  v_lshlrev_b32_e32 v40, 2, v38
  v_add_nc_u32_e32  v40, 2, v40
  v_add_nc_u32_e32  v40, v39, v40
  v_lshlrev_b32_e32 v41, 4, v0            ; x_off = tid * 16 B (coalesced!)
  s_mov_b32         s41, 0
.Lqkv4_lp:
  s_cmp_lt_u32 s41, s22
  s_cbranch_scc0 .Lqkv4_red
  v_cmp_gt_u32_e32 vcc_lo, s22, v37
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lqkv4_nx
  global_load_b128 v[12:15], v41, s[12:13]
  global_load_u16  v16, v39, s[32:33]
  global_load_b32  v17, v40, s[32:33]
  global_load_u16  v18, v39, s[44:45]
  global_load_b32  v19, v40, s[44:45]
  global_load_u16  v20, v39, s[46:47]
  global_load_b32  v21, v40, s[46:47]
  global_load_u16  v22, v39, s[48:49]
  global_load_b32  v23, v40, s[48:49]
)ASM";
    for (int r = 0; r < 4; ++r) {
        emit_q8_dot4(6 - r * 2, 16 + r * 2, 17 + r * 2, 1 + r);
    }
    s += R"ASM(.Lqkv4_nx:
  s_mov_b32        exec_lo, s42
  v_add_nc_u32_e32 v39, 544,  v39
  v_add_nc_u32_e32 v40, 544,  v40
  v_add_nc_u32_e32 v41, 2048, v41
  v_add_nc_u32_e32 v37, 16,   v37
  s_add_u32        s41, s41,  16
  s_branch .Lqkv4_lp

.Lqkv4_red:
)ASM";
    for (int st = 0; st < 5; ++st) {
        char rb[1024];
        std::snprintf(rb, sizeof(rb),
            "  ds_swizzle_b32 v32, v1 offset:%s\n  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  ds_swizzle_b32 v34, v3 offset:%s\n  ds_swizzle_b32 v35, v4 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n  v_add_f32_e32 v2, v2, v33\n"
            "  v_add_f32_e32 v3, v3, v34\n  v_add_f32_e32 v4, v4, v35\n",
            sw_masks[st], sw_masks[st], sw_masks[st], sw_masks[st]);
        s += rb;
    }
    s += R"ASM(  v_and_b32_e32     v36, 31, v0
  v_lshrrev_b32_e32 v37, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v36
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lqkv4_ws
  v_lshlrev_b32_e32 v38, 4, v37
  ds_store_b128     v38, v[1:4]
  s_waitcnt lgkmcnt(0)
.Lqkv4_ws:
  s_mov_b32 exec_lo, s42
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lqkv4_exit
  v_mov_b32_e32 v38, 0
  ds_load_b128  v[16:19], v38 offset:16
  ds_load_b128  v[20:23], v38 offset:32
  ds_load_b128  v[24:27], v38 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v1, v1, v20
  v_add_f32_e32 v2, v2, v21
  v_add_f32_e32 v3, v3, v22
  v_add_f32_e32 v4, v4, v23
  v_add_f32_e32 v1, v1, v24
  v_add_f32_e32 v2, v2, v25
  v_add_f32_e32 v3, v3, v26
  v_add_f32_e32 v4, v4, v27
  s_sub_u32     s39, s36, s38
  s_lshl_b32    s40, s38, 2
  v_mov_b32_e32 v16, s40
  global_store_b32 v16, v1, s[34:35]
  s_cmp_lt_u32  s39, 2
  s_cbranch_scc1 .Lqkv4_exit
  global_store_b32 v16, v2, s[34:35] offset:4
  s_cmp_lt_u32  s39, 3
  s_cbranch_scc1 .Lqkv4_exit
  global_store_b32 v16, v3, s[34:35] offset:8
  s_cmp_lt_u32  s39, 4
  s_cbranch_scc1 .Lqkv4_exit
  global_store_b32 v16, v4, s[34:35] offset:12
.Lqkv4_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 10b. mul_mat_qkv4_q6_K:
    //      Fused 4-output Q6_K matvec sharing x (Q + K + V_cur + V_del, bs=1)!
    //      4-wave Split-K, 4 rows/WG, 4 full 256-elem Q6_K blocks (1,024 elems)/iter!
    // =========================================================================
    s += R"ASM(
.kernel mul_mat_qkv4_q6_K
  .workgroup_id x
  .vgprs 52
  .sgprs 52
  .lds 64
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x0       ; wq_va, wk_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wvc_va, wvd_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; x_va, dstq_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; dstk_va, dstvc_va
  s_load_b128 s[20:23], s[0:1], 0x40      ; dstvd_va, K_blk (ne0/256), nq
  s_load_b128 s[24:27], s[0:1], 0x50      ; nk, nvc, nvd, nb01
  s_waitcnt lgkmcnt(0)

  s_add_u32  s28, s23, 3
  s_lshr_b32 s28, s28, 2                  ; g0
  s_add_u32  s29, s24, 3
  s_lshr_b32 s29, s29, 2
  s_add_u32  s29, s28, s29                ; g1
  s_add_u32  s30, s25, 3
  s_lshr_b32 s30, s30, 2
  s_add_u32  s30, s29, s30                ; g2

  s_cmp_lt_u32 s2, s28
  s_cbranch_scc1 .Lqkv4q6_sel_q
  s_cmp_lt_u32 s2, s29
  s_cbranch_scc1 .Lqkv4q6_sel_k
  s_cmp_lt_u32 s2, s30
  s_cbranch_scc1 .Lqkv4q6_sel_vc
  s_mov_b64 s[32:33], s[10:11]
  s_mov_b64 s[34:35], s[20:21]
  s_mov_b32 s36,      s26
  s_sub_u32 s37,      s2, s30
  s_branch .Lqkv4q6_go
.Lqkv4q6_sel_q:
  s_mov_b64 s[32:33], s[4:5]
  s_mov_b64 s[34:35], s[14:15]
  s_mov_b32 s36,      s23
  s_mov_b32 s37,      s2
  s_branch .Lqkv4q6_go
.Lqkv4q6_sel_k:
  s_mov_b64 s[32:33], s[6:7]
  s_mov_b64 s[34:35], s[16:17]
  s_mov_b32 s36,      s24
  s_sub_u32 s37,      s2, s28
  s_branch .Lqkv4q6_go
.Lqkv4q6_sel_vc:
  s_mov_b64 s[32:33], s[8:9]
  s_mov_b64 s[34:35], s[18:19]
  s_mov_b32 s36,      s25
  s_sub_u32 s37,      s2, s29

.Lqkv4q6_go:
  s_lshl_b32   s38, s37, 2                ; r0 = local_wg_x * 4
  s_cmp_ge_u32 s38, s36
  s_cbranch_scc1 .Lqkv4q6_exit

  s_sub_u32    s39, s36, 1
  s_add_u32    s40, s38, 1
  s_min_u32    s40, s40, s39
  s_add_u32    s41, s38, 2
  s_min_u32    s41, s41, s39
  s_add_u32    s42, s38, 3
  s_min_u32    s42, s42, s39

  s_mul_i32    s50, s40, s27
  s_mul_hi_u32 s51, s40, s27
  s_add_u32    s44, s32, s50
  s_addc_u32   s45, s33, s51
  s_mul_i32    s50, s41, s27
  s_mul_hi_u32 s51, s41, s27
  s_add_u32    s46, s32, s50
  s_addc_u32   s47, s33, s51
  s_mul_i32    s50, s42, s27
  s_mul_hi_u32 s51, s42, s27
  s_add_u32    s48, s32, s50
  s_addc_u32   s49, s33, s51
  s_mul_i32    s50, s38, s27
  s_mul_hi_u32 s51, s38, s27
  s_add_u32    s32, s32, s50
  s_addc_u32   s33, s33, s51

  v_lshrrev_b32_e32 v6,  5,  v0           ; wave (0..3)
  v_readfirstlane_b32 s41, v6             ; b = wave (0..3)
  s_mul_i32         s42, s41, 210
  s_add_u32         s32, s32, s42
  s_addc_u32        s33, s33, 0
  s_add_u32         s44, s44, s42
  s_addc_u32        s45, s45, 0
  s_add_u32         s46, s46, s42
  s_addc_u32        s47, s47, 0
  s_add_u32         s48, s48, s42
  s_addc_u32        s49, s49, 0
  s_lshl_b32        s42, s41, 10          ; wave * 1024 B (256 floats)
  s_add_u32         s12, s12, s42
  s_addc_u32        s13, s13, 0

  v_mov_b32_e32     v1,  0
  v_mov_b32_e32     v2,  0
  v_mov_b32_e32     v3,  0
  v_mov_b32_e32     v4,  0

  v_and_b32_e32     v20, 31, v0           ; lane
  v_lshrrev_b32_e32 v21, 4,  v20          ; h
  v_bfe_u32         v22, v20, 3, 1        ; sub
  v_and_b32_e32     v23, 7,  v20
  v_lshlrev_b32_e32 v23, 2,  v23          ; l4
  v_lshlrev_b32_e32 v5,  7,  v21
  v_lshlrev_b32_e32 v24, 5,  v22
  v_add_nc_u32_e32  v5,  v5, v24
  v_add_nc_u32_e32  v5,  v5, v23
  v_lshlrev_b32_e32 v5,  2,  v5
  v_lshlrev_b32_e32 v7,  2,  v20
  v_lshlrev_b32_e32 v8,  5,  v21
  v_add_nc_u32_e32  v8,  v8, v23
  v_add_nc_u32_e32  v8,  128, v8
  v_lshlrev_b32_e32 v9,  3,  v21
  v_lshrrev_b32_e32 v24, 4,  v23
  v_add_nc_u32_e32  v9,  v9, v24
  v_lshlrev_b32_e32 v24, 1,  v22
  v_add_nc_u32_e32  v9,  v9, v24
  v_add_nc_u32_e32  v9,  192, v9
  v_lshlrev_b32_e32 v10, 1,  v22
  v_add_nc_u32_e32  v11, 4,  v10
  v_mov_b32_e32     v6,  0
.Lqkv4q6_lp:
  s_cmp_lt_u32  s41, s22
  s_cbranch_scc0 .Lqkv4q6_red
  global_load_b128 v[12:15], v5, s[12:13]
  global_load_b128 v[16:19], v5, s[12:13] offset:256
  global_load_u16  v20, v6, s[32:33] offset:208
  global_load_b32  v21, v7, s[32:33]
  global_load_b32  v22, v8, s[32:33]
  global_load_i8   v23, v9, s[32:33]
  global_load_i8   v24, v9, s[32:33] offset:4
  global_load_u16  v25, v6, s[44:45] offset:208
  global_load_b32  v26, v7, s[44:45]
  global_load_b32  v27, v8, s[44:45]
  global_load_i8   v28, v9, s[44:45]
  global_load_i8   v29, v9, s[44:45] offset:4
  global_load_u16  v30, v6, s[46:47] offset:208
  global_load_b32  v31, v7, s[46:47]
  global_load_b32  v32, v8, s[46:47]
  global_load_i8   v33, v9, s[46:47]
  global_load_i8   v34, v9, s[46:47] offset:4
  global_load_u16  v35, v6, s[48:49] offset:208
  global_load_b32  v36, v7, s[48:49]
  global_load_b32  v37, v8, s[48:49]
  global_load_i8   v38, v9, s[48:49]
  global_load_i8   v39, v9, s[48:49] offset:4
)ASM";
    const int q6w[4] = { 15, 10, 5, 0 };
    for (int r = 0; r < 4; ++r) {
        int vd = 20 + r * 5;
        int vql = vd + 1, vqh = vd + 2, vs0 = vd + 3, vs1 = vd + 4;
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v40, v%d\n"
            "  v_cvt_f32_i32_e32 v41, v%d\n"
            "  v_cvt_f32_i32_e32 v42, v%d\n"
            "  v_mul_f32_e32     v41, v40, v41\n"
            "  v_mul_f32_e32     v42, v40, v42\n"
            "  v_lshrrev_b32_e32 v43, v10, v%d\n"
            "  v_lshrrev_b32_e32 v44, v11, v%d\n",
            q6w[r], vd, vs0, vs1, vqh, vqh);
        s += buf;
        for (int b = 0; b < 4; ++b) {
            char bbuf[1024];
            const char * op = (b == 0) ? "v_mul_f32_e32 " : "v_fmac_f32_e32";
            std::snprintf(bbuf, sizeof(bbuf),
                "  v_bfe_u32           v45, v%d, %d, 4\n"
                "  v_bfe_u32           v46, v43, %d, 2\n"
                "  v_lshlrev_b32_e32   v46, 4,   v46\n"
                "  v_or_b32_e32        v45, v45, v46\n"
                "  v_subrev_nc_u32_e32 v45, 32,  v45\n"
                "  v_cvt_f32_i32_e32   v45, v45\n"
                "  %s                  v40, v45, v%d\n"
                "  v_bfe_u32           v45, v%d, %d, 4\n"
                "  v_bfe_u32           v46, v44, %d, 2\n"
                "  v_lshlrev_b32_e32   v46, 4,   v46\n"
                "  v_or_b32_e32        v45, v45, v46\n"
                "  v_subrev_nc_u32_e32 v45, 32,  v45\n"
                "  v_cvt_f32_i32_e32   v45, v45\n"
                "  %s                  v47, v45, v%d\n",
                vql, b * 8,     b * 8, op, 12 + b,
                vql, b * 8 + 4, b * 8, op, 16 + b);
            s += bbuf;
        }
        char ebuf[128];
        std::snprintf(ebuf, sizeof(ebuf),
            "  v_fmac_f32_e32 v%d, v41, v40\n"
            "  v_fmac_f32_e32 v%d, v42, v47\n",
            r + 1, r + 1);
        s += ebuf;
    }
    s += R"ASM(  v_add_nc_u32_e32 v6,  840,  v6
  v_add_nc_u32_e32 v7,  840,  v7
  v_add_nc_u32_e32 v8,  840,  v8
  v_add_nc_u32_e32 v9,  840,  v9
  v_add_nc_u32_e32 v5,  4096, v5
  s_add_u32        s41, s41,  4
  s_branch .Lqkv4q6_lp

.Lqkv4q6_red:
)ASM";
    for (int st = 0; st < 5; ++st) {
        char rb[1024];
        std::snprintf(rb, sizeof(rb),
            "  ds_swizzle_b32 v32, v1 offset:%s\n  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  ds_swizzle_b32 v34, v3 offset:%s\n  ds_swizzle_b32 v35, v4 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n  v_add_f32_e32 v2, v2, v33\n"
            "  v_add_f32_e32 v3, v3, v34\n  v_add_f32_e32 v4, v4, v35\n",
            sw_masks[st], sw_masks[st], sw_masks[st], sw_masks[st]);
        s += rb;
    }
    s += R"ASM(  v_and_b32_e32     v36, 31, v0
  v_lshrrev_b32_e32 v37, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v36
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lqkv4q6_ws
  v_lshlrev_b32_e32 v38, 4, v37
  ds_store_b128     v38, v[1:4]
  s_waitcnt lgkmcnt(0)
.Lqkv4q6_ws:
  s_mov_b32 exec_lo, s42
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lqkv4q6_exit
  v_mov_b32_e32 v38, 0
  ds_load_b128  v[16:19], v38 offset:16
  ds_load_b128  v[20:23], v38 offset:32
  ds_load_b128  v[24:27], v38 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v1, v1, v20
  v_add_f32_e32 v2, v2, v21
  v_add_f32_e32 v3, v3, v22
  v_add_f32_e32 v4, v4, v23
  v_add_f32_e32 v1, v1, v24
  v_add_f32_e32 v2, v2, v25
  v_add_f32_e32 v3, v3, v26
  v_add_f32_e32 v4, v4, v27
  s_sub_u32     s39, s36, s38
  s_lshl_b32    s40, s38, 2
  v_mov_b32_e32 v16, s40
  global_store_b32 v16, v1, s[34:35]
  s_cmp_lt_u32  s39, 2
  s_cbranch_scc1 .Lqkv4q6_exit
  global_store_b32 v16, v2, s[34:35] offset:4
  s_cmp_lt_u32  s39, 3
  s_cbranch_scc1 .Lqkv4q6_exit
  global_store_b32 v16, v3, s[34:35] offset:8
  s_cmp_lt_u32  s39, 4
  s_cbranch_scc1 .Lqkv4q6_exit
  global_store_b32 v16, v4, s[34:35] offset:12
.Lqkv4q6_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 11. zaya_gate_down_eda_f32:
    //     Fused bs=1 F32 matvec + bias [+ prev * eda_scale]
    //     Grid = { ceil(N/4), 1, 1 }, WG = { 128, 1, 1 } (4 wave32s = 4 rows/WG).
    // =========================================================================
    s += R"ASM(
.kernel zaya_gate_down_eda_f32
  .workgroup_id x
  .vgprs 40
  .sgprs 36
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; w_va, x_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; b_va, prev_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; eda_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; K, N, nb01, has_eda
  s_waitcnt lgkmcnt(0)

  ; 1 row/WG (grid_x = N = 256 -> 6.4 WGs/CU!), 4x unrolled b128 = 1 burst for K=2048!
  s_mov_b32    s20, s2                    ; row = wg_x
  s_cmp_ge_u32 s20, s17
  s_cbranch_scc1 .Lzgde_exit

  s_mul_i32    s22, s20, s18
  s_mul_hi_u32 s23, s20, s18
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23

  s_lshr_b32    s24, s16, 2               ; K4 = K / 4
  s_and_b32     s27, s24, 0xfffffe00      ; floor to multiple of 512 vec4s (2048 floats)
  v_mov_b32_e32 v1,  0                    ; acc
  v_mov_b32_e32 v2,  v0                   ; k4 = tid (0..127)
  s_mov_b32     s25, 0
.Lzgde_u4:
  s_cmp_lt_u32 s25, s27
  s_cbranch_scc0 .Lzgde_lp
  v_lshlrev_b32_e32 v3,  4, v2
  v_add_nc_u32_e32  v36, 4096, v3
  ; Issue all 4 w + 4 x b128 loads in ONE burst!
  global_load_b128  v[4:7],   v3,  s[4:5]
  global_load_b128  v[20:23], v3,  s[6:7]
  global_load_b128  v[8:11],  v3,  s[4:5] offset:2048
  global_load_b128  v[24:27], v3,  s[6:7] offset:2048
  global_load_b128  v[12:15], v36, s[4:5]
  global_load_b128  v[28:31], v36, s[6:7]
  global_load_b128  v[16:19], v36, s[4:5] offset:2048
  global_load_b128  v[32:35], v36, s[6:7] offset:2048
  s_waitcnt vmcnt(6)
  v_fmac_f32_e32 v1, v4,  v20
  v_fmac_f32_e32 v1, v5,  v21
  v_fmac_f32_e32 v1, v6,  v22
  v_fmac_f32_e32 v1, v7,  v23
  s_waitcnt vmcnt(4)
  v_fmac_f32_e32 v1, v8,  v24
  v_fmac_f32_e32 v1, v9,  v25
  v_fmac_f32_e32 v1, v10, v26
  v_fmac_f32_e32 v1, v11, v27
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v1, v12, v28
  v_fmac_f32_e32 v1, v13, v29
  v_fmac_f32_e32 v1, v14, v30
  v_fmac_f32_e32 v1, v15, v31
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v32
  v_fmac_f32_e32 v1, v17, v33
  v_fmac_f32_e32 v1, v18, v34
  v_fmac_f32_e32 v1, v19, v35
  v_add_nc_u32_e32 v2, 512, v2
  s_add_u32        s25, s25, 512
  s_branch .Lzgde_u4

.Lzgde_lp:
  s_cmp_lt_u32 s25, s24
  s_cbranch_scc0 .Lzgde_red
  v_cmp_gt_u32_e32 vcc_lo, s24, v2
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lzgde_nx
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128  v[4:7],  v3, s[4:5]
  global_load_b128  v[8:11], v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v8
  v_fmac_f32_e32 v1, v5, v9
  v_fmac_f32_e32 v1, v6, v10
  v_fmac_f32_e32 v1, v7, v11
.Lzgde_nx:
  s_mov_b32 exec_lo, s26
  v_add_nc_u32_e32 v2, 128, v2
  s_add_u32        s25, s25, 128
  s_branch .Lzgde_lp

.Lzgde_red:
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

  v_and_b32_e32     v13, 31, v0
  v_lshrrev_b32_e32 v14, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v13
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lzgde_ws_dn
  v_lshlrev_b32_e32 v14, 2, v14
  ds_store_b32      v14, v1
.Lzgde_ws_dn:
  s_mov_b32 exec_lo, s26
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lzgde_exit
  v_mov_b32_e32 v3, 0
  ds_load_b128  v[4:7], v3
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v1, v1, v6
  s_lshl_b32   s22, s20, 2                ; row * 4
  s_load_b32   s27, s[8:9], s22           ; b[row]
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, s27, v1

  s_and_b32    s28, s19, 1
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lzgde_st
  s_and_b32    s29, s19, 2
  s_cmp_eq_u32 s29, 0
  s_cselect_b32 s29, 0, s22               ; eda_off = (eda_is_vec) ? row*4 : 0
  s_load_b32   s30, s[10:11], s22         ; prev[row]
  s_load_b32   s31, s[12:13], s29         ; eda
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32  v2, s30
  v_fmac_f32_e32 v1, s31, v2
.Lzgde_st:
  v_mov_b32_e32    v3, s22
  global_store_b32 v3, v1, s[14:15]
.Lzgde_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 12. zaya_res_scale_rms_norm_f32:
    //     Fused ZayaResScale(5 ops) + RMS_NORM + MUL -> writes BOTH res_dst & norm_dst!
    //     Works for BOTH tg (n_tok=1) and pp (n_tok>1)! Requires (ne0 % 4) == 0.
    //     Grid = { n_tok, 1, 1 }, WG = { 256, 1, 1 } (8 wave32s, 32 B LDS).
    //     Optimized: 1-pass register-cached fast path for ne0 <= 4096 (0 res_dst reload,
    //     norm_w preloaded behind DPP+barrier reduction!) + general fallback for ne0 > 4096.
    // =========================================================================
    s += R"ASM(
.kernel zaya_res_scale_rms_norm_f32
  .workgroup_id x
  .vgprs 48
  .sgprs 48
  .lds 32
  .kernarg_size 88
  .max_workgroup_size 256
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x0       ; h_va, hb_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; hs_va, r_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; rb_va, rs_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; norm_w_va, res_dst_va
  s_load_b128 s[20:23], s[0:1], 0x40      ; norm_dst_va, ne0, eps
  s_load_b64  s[24:25], s[0:1], 0x50      ; res_flags, stride_b
  s_waitcnt lgkmcnt(0)

  ; Advance h, r, res_dst, norm_dst by wg_x * stride_b
  s_mul_i32    s26, s2,  s25
  s_mul_hi_u32 s27, s2,  s25
  s_add_u32    s4,  s4,  s26
  s_addc_u32   s5,  s5,  s27
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_add_u32    s18, s18, s26
  s_addc_u32   s19, s19, s27
  s_add_u32    s20, s20, s26
  s_addc_u32   s21, s21, s27

  ; Preload scalar hb/hs/rb/rs into s32..s35 when flag bit == 0
  s_load_b32 s32, s[6:7],   0x0
  s_load_b32 s33, s[8:9],   0x0
  s_load_b32 s34, s[12:13], 0x0
  s_load_b32 s35, s[14:15], 0x0
  s_waitcnt lgkmcnt(0)

  s_lshr_b32    s28, s22, 2               ; ne0_4 = ne0 / 4
  v_mov_b32_e32 v1,  0                    ; ss
  s_cmp_le_u32  s28, 1024                 ; ne0 <= 4096 -> 1-pass register-cached path!
  s_cbranch_scc0 .Lzrsn_gen_p1

  ; Fast 1-pass register-cached path (ne0 <= 4096, up to 4 b128 chunks in v[32:47], norm_w in v[12:27])
  ; Chunk c = 0..3
)ASM";
    for (int c = 0; c < 4; ++c) {
        const int rbase = 32 + c * 4;
        char cb[4096];
        std::snprintf(cb, sizeof(cb),
            "  s_cmp_gt_u32 s28, %d\n"
            "  s_cbranch_scc0 .Lzrsn_f_prew\n"
            "  v_add_nc_u32_e32 v2, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s28, v2\n"
            "  s_and_saveexec_b32 s30, vcc_lo\n"
            "  s_cbranch_execz .Lzrsn_fc_%d_nx\n"
            "  v_lshlrev_b32_e32 v3, 4, v2\n"
            "  global_load_b128  v[4:7],  v3, s[4:5]\n"
            "  global_load_b128  v[8:11], v3, s[10:11]\n"
            "  s_bitcmp1_b32 s24, 0\n"
            "  s_cbranch_scc0 .Lzrsn_fc%d_hb_sc\n"
            "  global_load_b128  v[12:15], v3, s[6:7]\n"
            "  s_branch .Lzrsn_fc%d_hb_dn\n"
            ".Lzrsn_fc%d_hb_sc:\n"
            "  v_mov_b32_e32 v12, s32\n  v_mov_b32_e32 v13, s32\n"
            "  v_mov_b32_e32 v14, s32\n  v_mov_b32_e32 v15, s32\n"
            ".Lzrsn_fc%d_hb_dn:\n"
            "  s_bitcmp1_b32 s24, 1\n"
            "  s_cbranch_scc0 .Lzrsn_fc%d_hs_sc\n"
            "  global_load_b128  v[16:19], v3, s[8:9]\n"
            "  s_branch .Lzrsn_fc%d_hs_dn\n"
            ".Lzrsn_fc%d_hs_sc:\n"
            "  v_mov_b32_e32 v16, s33\n  v_mov_b32_e32 v17, s33\n"
            "  v_mov_b32_e32 v18, s33\n  v_mov_b32_e32 v19, s33\n"
            ".Lzrsn_fc%d_hs_dn:\n"
            "  s_bitcmp1_b32 s24, 2\n"
            "  s_cbranch_scc0 .Lzrsn_fc%d_rb_sc\n"
            "  global_load_b128  v[20:23], v3, s[12:13]\n"
            "  s_branch .Lzrsn_fc%d_rb_dn\n"
            ".Lzrsn_fc%d_rb_sc:\n"
            "  v_mov_b32_e32 v20, s34\n  v_mov_b32_e32 v21, s34\n"
            "  v_mov_b32_e32 v22, s34\n  v_mov_b32_e32 v23, s34\n"
            ".Lzrsn_fc%d_rb_dn:\n"
            "  s_bitcmp1_b32 s24, 3\n"
            "  s_cbranch_scc0 .Lzrsn_fc%d_rs_sc\n"
            "  global_load_b128  v[24:27], v3, s[14:15]\n"
            "  s_branch .Lzrsn_fc%d_rs_dn\n"
            ".Lzrsn_fc%d_rs_sc:\n"
            "  v_mov_b32_e32 v24, s35\n  v_mov_b32_e32 v25, s35\n"
            "  v_mov_b32_e32 v26, s35\n  v_mov_b32_e32 v27, s35\n"
            ".Lzrsn_fc%d_rs_dn:\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_add_f32_e32  v%d, v4,  v12\n"
            "  v_add_f32_e32  v%d, v5,  v13\n"
            "  v_add_f32_e32  v%d, v6,  v14\n"
            "  v_add_f32_e32  v%d, v7,  v15\n"
            "  v_mul_f32_e32  v%d, v%d, v16\n"
            "  v_mul_f32_e32  v%d, v%d, v17\n"
            "  v_mul_f32_e32  v%d, v%d, v18\n"
            "  v_mul_f32_e32  v%d, v%d, v19\n"
            "  v_add_f32_e32  v8,  v8,  v20\n"
            "  v_add_f32_e32  v9,  v9,  v21\n"
            "  v_add_f32_e32  v10, v10, v22\n"
            "  v_add_f32_e32  v11, v11, v23\n"
            "  v_fmac_f32_e32 v%d, v8,  v24\n"
            "  v_fmac_f32_e32 v%d, v9,  v25\n"
            "  v_fmac_f32_e32 v%d, v10, v26\n"
            "  v_fmac_f32_e32 v%d, v11, v27\n"
            "  global_store_b128 v3, v[%d:%d], s[18:19]\n"
            "  v_fmac_f32_e32 v1, v%d, v%d\n"
            "  v_fmac_f32_e32 v1, v%d, v%d\n"
            "  v_fmac_f32_e32 v1, v%d, v%d\n"
            "  v_fmac_f32_e32 v1, v%d, v%d\n"
            ".Lzrsn_fc_%d_nx:\n"
            "  s_mov_b32 exec_lo, s30\n",
            c * 256, c * 256, c,
            c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c,
            rbase, rbase+1, rbase+2, rbase+3,
            rbase, rbase, rbase+1, rbase+1, rbase+2, rbase+2, rbase+3, rbase+3,
            rbase, rbase+1, rbase+2, rbase+3,
            rbase, rbase+3,
            rbase, rbase, rbase+1, rbase+1, rbase+2, rbase+2, rbase+3, rbase+3,
            c);
        s += cb;
    }
    s += ".Lzrsn_f_prew:\n"
         "  ; Preload ALL active norm_w chunks into v[12:27] BEFORE reduction to hide DRAM latency!\n";
    for (int c = 0; c < 4; ++c) {
        const int wbase = 12 + c * 4;
        char wb[384];
        std::snprintf(wb, sizeof(wb),
            "  s_cmp_gt_u32 s28, %d\n"
            "  s_cbranch_scc0 .Lzrsn_f_red\n"
            "  v_add_nc_u32_e32 v2, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s28, v2\n"
            "  s_and_saveexec_b32 s30, vcc_lo\n"
            "  s_cbranch_execz .Lzrsn_fw_%d_nx\n"
            "  v_lshlrev_b32_e32 v3, 4, v2\n"
            "  global_load_b128  v[%d:%d], v3, s[16:17]\n"
            ".Lzrsn_fw_%d_nx:\n"
            "  s_mov_b32 exec_lo, s30\n",
            c * 256, c * 256, c, wbase, wbase + 3, c);
        s += wb;
    }
    s += R"ASM(.Lzrsn_f_red:
  ; Fast DPP + 1x ds_swizzle Wave32 reduction (hiding norm_w loads in flight!)
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v3

  v_and_b32_e32     v29, 31, v0
  v_lshrrev_b32_e32 v30, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v29
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lzrsn_fws_dn
  v_lshlrev_b32_e32 v3, 2, v30
  ds_store_b32      v3, v1
.Lzrsn_fws_dn:
  s_mov_b32 exec_lo, s30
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
  v_add_f32_e32 v4, v4, v8
  v_cvt_f32_u32_e32 v5, s22
  v_rcp_f32_e32     v5, v5
  v_mul_f32_e32     v4, v4, v5
  v_add_f32_e32     v4, s23, v4
  v_rsq_f32_e32     v28, v4               ; inv_rms
  s_waitcnt vmcnt(0)                      ; norm_w[0..3] ready!
)ASM";
    for (int c = 0; c < 4; ++c) {
        const int rbase = 32 + c * 4;
        const int wbase = 12 + c * 4;
        char sb[640];
        std::snprintf(sb, sizeof(sb),
            "  s_cmp_gt_u32 s28, %d\n"
            "  s_cbranch_scc0 .Lzrsn_exit\n"
            "  v_add_nc_u32_e32 v2, %d, v0\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s28, v2\n"
            "  s_and_saveexec_b32 s30, vcc_lo\n"
            "  s_cbranch_execz .Lzrsn_fs_%d_nx\n"
            "  v_lshlrev_b32_e32 v3, 4, v2\n"
            "  v_mul_f32_e32 v%d, v%d, v28\n"
            "  v_mul_f32_e32 v%d, v%d, v28\n"
            "  v_mul_f32_e32 v%d, v%d, v28\n"
            "  v_mul_f32_e32 v%d, v%d, v28\n"
            "  v_mul_f32_e32 v%d, v%d, v%d\n"
            "  v_mul_f32_e32 v%d, v%d, v%d\n"
            "  v_mul_f32_e32 v%d, v%d, v%d\n"
            "  v_mul_f32_e32 v%d, v%d, v%d\n"
            "  global_store_b128 v3, v[%d:%d], s[20:21]\n"
            ".Lzrsn_fs_%d_nx:\n"
            "  s_mov_b32 exec_lo, s30\n",
            c * 256, c * 256, c,
            rbase, rbase, rbase+1, rbase+1, rbase+2, rbase+2, rbase+3, rbase+3,
            rbase, rbase, wbase, rbase+1, rbase+1, wbase+1, rbase+2, rbase+2, wbase+2, rbase+3, rbase+3, wbase+3,
            rbase, rbase+3, c);
        s += sb;
    }
    s += R"ASM(  s_branch .Lzrsn_exit

  ; General fallback for ne0 > 4096
.Lzrsn_gen_p1:
  s_mov_b32     s29, 0                    ; i0 = 0
.Lzrsn_p1:
  s_cmp_lt_u32 s29, s28
  s_cbranch_scc0 .Lzrsn_red
  v_add_nc_u32_e32 v2, s29, v0            ; idx4 = i0 + tid
  v_cmp_gt_u32_e32 vcc_lo, s28, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lzrsn_p1_nx
  v_lshlrev_b32_e32 v3, 4, v2             ; idx4 * 16 B
  global_load_b128  v[4:7],  v3, s[4:5]   ; h
  global_load_b128  v[8:11], v3, s[10:11] ; r
  s_bitcmp1_b32 s24, 0
  s_cbranch_scc0 .Lzrsn_hb_sc
  global_load_b128  v[12:15], v3, s[6:7]
  s_branch .Lzrsn_hb_dn
.Lzrsn_hb_sc:
  v_mov_b32_e32 v12, s32
  v_mov_b32_e32 v13, s32
  v_mov_b32_e32 v14, s32
  v_mov_b32_e32 v15, s32
.Lzrsn_hb_dn:
  s_bitcmp1_b32 s24, 1
  s_cbranch_scc0 .Lzrsn_hs_sc
  global_load_b128  v[16:19], v3, s[8:9]
  s_branch .Lzrsn_hs_dn
.Lzrsn_hs_sc:
  v_mov_b32_e32 v16, s33
  v_mov_b32_e32 v17, s33
  v_mov_b32_e32 v18, s33
  v_mov_b32_e32 v19, s33
.Lzrsn_hs_dn:
  s_bitcmp1_b32 s24, 2
  s_cbranch_scc0 .Lzrsn_rb_sc
  global_load_b128  v[20:23], v3, s[12:13]
  s_branch .Lzrsn_rb_dn
.Lzrsn_rb_sc:
  v_mov_b32_e32 v20, s34
  v_mov_b32_e32 v21, s34
  v_mov_b32_e32 v22, s34
  v_mov_b32_e32 v23, s34
.Lzrsn_rb_dn:
  s_bitcmp1_b32 s24, 3
  s_cbranch_scc0 .Lzrsn_rs_sc
  global_load_b128  v[24:27], v3, s[14:15]
  s_branch .Lzrsn_rs_dn
.Lzrsn_rs_sc:
  v_mov_b32_e32 v24, s35
  v_mov_b32_e32 v25, s35
  v_mov_b32_e32 v26, s35
  v_mov_b32_e32 v27, s35
.Lzrsn_rs_dn:
  s_waitcnt vmcnt(0)

  v_add_f32_e32  v4,  v4,  v12
  v_add_f32_e32  v5,  v5,  v13
  v_add_f32_e32  v6,  v6,  v14
  v_add_f32_e32  v7,  v7,  v15
  v_mul_f32_e32  v4,  v4,  v16
  v_mul_f32_e32  v5,  v5,  v17
  v_mul_f32_e32  v6,  v6,  v18
  v_mul_f32_e32  v7,  v7,  v19
  v_add_f32_e32  v8,  v8,  v20
  v_add_f32_e32  v9,  v9,  v21
  v_add_f32_e32  v10, v10, v22
  v_add_f32_e32  v11, v11, v23
  v_fmac_f32_e32 v4,  v8,  v24
  v_fmac_f32_e32 v5,  v9,  v25
  v_fmac_f32_e32 v6,  v10, v26
  v_fmac_f32_e32 v7,  v11, v27
  global_store_b128 v3, v[4:7], s[18:19]  ; res_dst
  v_fmac_f32_e32 v1,  v4,  v4
  v_fmac_f32_e32 v1,  v5,  v5
  v_fmac_f32_e32 v1,  v6,  v6
  v_fmac_f32_e32 v1,  v7,  v7
.Lzrsn_p1_nx:
  s_mov_b32 exec_lo, s30
  s_add_u32 s29, s29, 256
  s_branch .Lzrsn_p1

.Lzrsn_red:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v3

  v_and_b32_e32     v29, 31, v0           ; lane
  v_lshrrev_b32_e32 v30, 5,  v0           ; wave_id (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v29
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lzrsn_ws_dn
  v_lshlrev_b32_e32 v3, 2, v30
  ds_store_b32      v3, v1
.Lzrsn_ws_dn:
  s_mov_b32 exec_lo, s30
  s_waitcnt vmcnt(0) lgkmcnt(0)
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
  v_add_f32_e32 v4, v4, v8                ; total ss
  v_cvt_f32_u32_e32 v5, s22               ; (float)ne0
  v_rcp_f32_e32     v5, v5
  v_mul_f32_e32     v4, v4, v5            ; mean
  v_add_f32_e32     v4, s23, v4           ; + eps
  v_rsq_f32_e32     v28, v4               ; inv_rms

  ; Pass 2: norm_dst = res_dst * inv_rms * norm_w
  s_mov_b32 s29, 0
.Lzrsn_p2:
  s_cmp_lt_u32 s29, s28
  s_cbranch_scc0 .Lzrsn_exit
  v_add_nc_u32_e32 v2, s29, v0
  v_cmp_gt_u32_e32 vcc_lo, s28, v2
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lzrsn_p2_nx
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128  v[4:7],  v3, s[18:19] ; res_dst (L0 hot!)
  global_load_b128  v[8:11], v3, s[16:17] ; norm_w
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v28
  v_mul_f32_e32 v5, v5, v28
  v_mul_f32_e32 v6, v6, v28
  v_mul_f32_e32 v7, v7, v28
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[20:21]  ; norm_dst
.Lzrsn_p2_nx:
  s_mov_b32 exec_lo, s30
  s_add_u32 s29, s29, 256
  s_branch .Lzrsn_p2

.Lzrsn_exit:
  s_endpgm
.end_kernel
)ASM";
}

} // namespace ggml_kiln
