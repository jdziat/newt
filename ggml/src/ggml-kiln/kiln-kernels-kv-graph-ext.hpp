#pragma once

// =================================================================================================
// Extended Graph-Native GGML KV-Cache Compression Kernels for ggml-kiln (GFX11 -> GFX9):
//
//   1. fattn_ggml_kv_d256_f32     : Native Qwen4 DK==DV==256 8-Wave32 (WG=256) fused decode for
//                                   OSCAR2 / TQ2_QJL / TQ3_QJL / mixed K/V (v_mode in 0..3) with
//                                   fast c2/c3 LDS LUTs, F16 mask fast-skip, optional sinks, and
//                                   FP16 exact sink+recent bypass.
//   2. kv_2kb_encode_rows_f32     : Direct GPU GGML_OP_KV_2KB_ENCODE packing z_lat [d_lat, T, B]
//                                   into shared cross-layer INT4 Q4_0 blocks (18 B / 32 dims) at
//                                   row indices row_idxs [T, B].
//   3. fattn_ggml_2kb_f32         : Direct GPU GGML_OP_KV_2KB_ATTN (prefill N_Q>=1 & decode N_Q==1)
//                                   attending directly in 2KB INT4 code space with cyclic sector
//                                   sharding, F16 mask, optional sinks, and FP16 exact bypass.
// =================================================================================================

#include "kiln-kernels-kv-graph.hpp"
#include <cstdint>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_kv_2kb_encode_rows_t {
    uint64_t z_va;      //  0: [d_lat, n_tok, n_stream] FP32
    uint64_t idx_va;    //  8: [n_tok, idx_ne1] I32 or I64
    uint64_t dst_va;    // 16: [tok_stride, n_cells, n_stream] I8 (U8 bytes)
    uint32_t z_nb1;     // 24
    uint32_t z_nb2;     // 28
    uint32_t idx_nb0;   // 32: 4 (I32) or 8 (I64)
    uint32_t idx_nb1;   // 36: 0 if idx_ne1 == 1
    uint32_t dst_nb1;   // 40
    uint32_t dst_nb2;   // 44
    uint32_t n_cells;   // 48
    uint32_t idx_ne1;   // 52
};
static_assert(sizeof(ka_kv_2kb_encode_rows_t) == 56, "ka_kv_2kb_encode_rows_t size");

struct alignas(8) ka_fattn_ggml_2kb_t {
    uint64_t q_va;            //   0: [d_head, N_Q, H_Q, B] FP32
    uint64_t codes_va;        //   8: [tok_stride, N_KV, B_c] I8
    uint64_t wk_va;           //  16: [d_slice, d_head, H_KV] FP32
    uint64_t wv_va;           //  24: [d_slice, d_head, H_KV] FP32
    uint64_t k_exact_va;      //  32: optional [d_head, exact_cap, H_KV, B_e] FP16
    uint64_t v_exact_va;      //  40: optional [d_head, exact_cap, H_KV, B_e] FP16
    uint64_t exact_map_va;    //  48: optional [N_KV, emap_ne1] I32
    uint64_t mask_va;         //  56: optional [N_KV, N_Q, m_ne2, m_ne3] FP16
    uint64_t sinks_va;        //  64: optional [H_Q, sinks_ne1] FP32
    uint64_t dst_va;          //  72: [d_head, H_Q, N_Q, B] FP32
    uint32_t N_KV;            //  80
    uint32_t d_head;          //  84
    uint32_t n_lat_blocks;    //  88
    uint32_t slice_block_off; //  92
    uint32_t slice_blocks;    //  96
    uint32_t gqa;             // 100
    float    scale_log2e;     // 104
    uint32_t q_nb1;           // 108
    uint32_t q_nb2;           // 112
    uint32_t q_nb3;           // 116
    uint32_t codes_nb1;       // 120
    uint32_t codes_nb2;       // 124
    uint32_t wk_nb2;          // 128
    uint32_t wv_nb2;          // 132
    uint32_t k_ex_nb1;        // 136
    uint32_t k_ex_nb2;        // 140
    uint32_t v_ex_nb1;        // 144
    uint32_t v_ex_nb2;        // 148
    uint32_t m_nb1;           // 152
    uint32_t m_nb2;           // 156
    uint32_t m_ne2;           // 160
    uint32_t dst_nb1;         // 164
    uint32_t dst_nb2;         // 168
    uint32_t dst_nb3;         // 172
    uint32_t emap_nb1;        // 176
    uint32_t emap_ne1;        // 180
    uint32_t k_ex_nb3;        // 184
    uint32_t v_ex_nb3;        // 188
    uint32_t m_nb3;           // 192
    uint32_t m_ne3;           // 196
    uint32_t sinks_nb0;       // 200
    uint32_t sinks_nb1;       // 204
    uint32_t sinks_ne1;       // 208
    uint32_t codes_ne2;       // 212
};
static_assert(sizeof(ka_fattn_ggml_2kb_t) == 216, "ka_fattn_ggml_2kb_t size");

inline std::string get_kv_graph_ext_kernels_asm() {
    std::string out;
    out.reserve(49152);

    // =============================================================================================
    // 1. fattn_ggml_kv_d256_f32 (WG = 256 = 8 Wave32s, grid = (H_Q, B, n_splits))
    //    Uses ka_fattn_ggml_tq_qjl_d128_t (248 B). Native Qwen4 DK==DV==256 fused decode with
    //    Split-KV (grid.z = n_splits) and QSA sparse kv_rows indirection!
    //    Each lane owns 4 elems in block 0 (0..127) and 4 elems in block 1 (128..255).
    //
    //    LDS (26880 B):
    //      0x0000..0x1fff : partial_acc_rot[8][256]   (wave*1024 + b*512)
    //      0x2000..0x3fff : partial_acc_jl[8][256]    (also q_jl[256] at 0x2000..0x23ff during setup)
    //      0x4000..0x5fff : partial_acc_exact[8][256]
    //      0x6000..0x601f : m_wave[8]
    //      0x6020..0x603f : l_wave[8]
    //      0x6040..0x605f : rot_m[4], jl_m[4]
    //      0x6060..0x607f : c3[8]
    //      0x6080..0x608f : c2[4]
    //      0x6090..0x6097 : q_sum_b0, q_sum_b1
    //      0x60a0..0x649f : q_rot[256] (b0: 0x60a0, b1: 0x62a0)
    //      0x64a0..0x689f : q_orig[256] (b0: 0x64a0, b1: 0x66a0)
    // =============================================================================================
    out += R"ASM(
.kernel fattn_ggml_kv_d256_f32
  .workgroup_id x
  .workgroup_id y
  .workgroup_id z
  .vgprs 96
  .sgprs 96
  .lds 26880
  .kernarg_size 248

  s_load_b128 s[8:11],  s[0:1], 0x00    ; q_va(8:9), k_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10    ; v_va(12:13), mask_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x20    ; sinks_va(16:17), dst_va(18:19)
  s_load_b128 s[20:23], s[0:1], 0x30    ; N_KV(20), H_Q(21), gqa(22), scale_log2e(23)
  s_load_b128 s[24:27], s[0:1], 0x40    ; q_nb2(24), q_nb3(25), k_nb1(26), k_nb2(27)
  s_load_b128 s[28:31], s[0:1], 0x50    ; k_nb3(28), v_nb1(29), v_nb2(30), v_nb3(31)
  s_load_b128 s[32:35], s[0:1], 0x60    ; m_nb2(32), m_nb3(33), m_ne2(34), m_ne3(35)
  s_load_b128 s[36:39], s[0:1], 0x70    ; dst_nb1(36), dst_nb3(37), sinks_nb0(38), sinks_nb1(39)
  s_load_b128 s[40:43], s[0:1], 0x80    ; sinks_ne1(40), emap_nb1(41), k_mode(42), v_mode(43)
  s_load_b128 s[84:87], s[0:1], 0x90    ; rot_m[0..3]
  s_load_b128 s[88:91], s[0:1], 0xa0    ; jl_m[0..3]
  s_waitcnt   lgkmcnt(0)

  s_cmp_ge_u32 s2, s21
  s_cbranch_scc1 .Ld256_done

  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s50, v2           ; wave_id (0..7)
  v_and_b32_e32 v1, 31, v0              ; lane (0..31)
  s_waitcnt_depctr depctr_va_sdst(0)

  ; Wave 0 lane 0 writes rot_m, jl_m, c3[8], c2[4] to LDS 0x6040..0x608f
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc0 .Ld256_tbl_dn
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_saveexec_b32 s51, vcc_lo
  v_mov_b32_e32 v2, 0x6040
  v_mov_b32_e32 v3, s84
  ds_store_b32  v2, v3 offset:0
  v_mov_b32_e32 v3, s85
  ds_store_b32  v2, v3 offset:4
  v_mov_b32_e32 v3, s86
  ds_store_b32  v2, v3 offset:8
  v_mov_b32_e32 v3, s87
  ds_store_b32  v2, v3 offset:12
  v_mov_b32_e32 v3, s88
  ds_store_b32  v2, v3 offset:16
  v_mov_b32_e32 v3, s89
  ds_store_b32  v2, v3 offset:20
  v_mov_b32_e32 v3, s90
  ds_store_b32  v2, v3 offset:24
  v_mov_b32_e32 v3, s91
  ds_store_b32  v2, v3 offset:28
  v_mov_b32_e32 v3, 0xc009b99c
  ds_store_b32  v2, v3 offset:32
  v_mov_b32_e32 v3, 0xbfac0529
  ds_store_b32  v2, v3 offset:36
  v_mov_b32_e32 v3, 0xbf418987
  ds_store_b32  v2, v3 offset:40
  v_mov_b32_e32 v3, 0xbe7afb7f
  ds_store_b32  v2, v3 offset:44
  v_mov_b32_e32 v3, 0x3e7afb7f
  ds_store_b32  v2, v3 offset:48
  v_mov_b32_e32 v3, 0x3f418987
  ds_store_b32  v2, v3 offset:52
  v_mov_b32_e32 v3, 0x3fac0529
  ds_store_b32  v2, v3 offset:56
  v_mov_b32_e32 v3, 0x4009b99c
  ds_store_b32  v2, v3 offset:60
  v_mov_b32_e32 v3, 0xbfc15564
  ds_store_b32  v2, v3 offset:64
  v_mov_b32_e32 v3, 0xbee7d373
  ds_store_b32  v2, v3 offset:68
  v_mov_b32_e32 v3, 0x3ee7d373
  ds_store_b32  v2, v3 offset:72
  v_mov_b32_e32 v3, 0x3fc15564
  ds_store_b32  v2, v3 offset:76
  s_mov_b32     exec_lo, s51
  s_waitcnt     lgkmcnt(0)
.Ld256_tbl_dn:

  ; Load exact bypass + Split-KV + kv_rows kernargs
  s_load_b64  s[80:81], s[0:1], 0xb0    ; k_exact_va(80:81)
  s_load_b64  s[82:83], s[0:1], 0xb8    ; v_exact_va(82:83)
  s_load_b64  s[76:77], s[0:1], 0xc0    ; exact_map_va(76:77)
  s_load_b64  s[84:85], s[0:1], 0xc8    ; k_ex_nb1(84), k_ex_nb2(85)
  s_load_b64  s[88:89], s[0:1], 0xd0    ; k_ex_nb3(88), v_ex_nb1(89)
  s_load_b64  s[92:93], s[0:1], 0xd8    ; v_ex_nb2(92), v_ex_nb3(93)
  s_load_b32  s94,      s[0:1], 0xe0    ; emap_ne1(94)
  s_load_b32  s5,       s[0:1], 0xe4    ; n_splits_cfg: low16=n_splits, high16=log2(n_splits)
  s_load_b64  s[6:7],   s[0:1], 0xe8    ; kv_rows_va(6:7)
  s_load_b64  s[72:73], s[0:1], 0xf0    ; kv_rows_nb1(72), kv_rows_ne1(73)
  s_waitcnt   lgkmcnt(0)

  ; Unpack n_splits (s5 >= 1) and n_splits_log2 (s95), guard wg_z (s4) < n_splits
  s_lshr_b32   s95, s5, 16
  s_and_b32    s5, s5, 0xffff
  s_cmp_eq_u32 s5, 0
  s_cselect_b32 s5, 1, s5
  s_cmp_ge_u32 s4, s5
  s_cbranch_scc1 .Ld256_done

  ; Advance kv_rows_va (s[6:7]) if non-null -> s75 = has_kv_rows
  s_mov_b32    s75, 0
  s_or_b32     s46, s6, s7
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ld256_kvr_dn
  s_mov_b32    s75, 1
  s_mov_b32    s46, s3
.Ld256_kvr_mod:
  s_cmp_ge_u32 s46, s73
  s_cbranch_scc0 .Ld256_kvr_mod_dn
  s_sub_u32    s46, s46, s73
  s_branch     .Ld256_kvr_mod
.Ld256_kvr_mod_dn:
  s_mul_i32    s47, s46, s72
  s_mul_hi_u32 s48, s46, s72
  s_add_u32    s6, s6, s47
  s_addc_u32   s7, s7, s48
.Ld256_kvr_dn:

  ; h_kv = h_q / gqa -> s44
  s_mov_b32 s44, 0
  s_mov_b32 s45, s2
.Ld256_div:
  s_cmp_ge_u32 s45, s22
  s_cbranch_scc0 .Ld256_div_dn
  s_sub_u32 s45, s45, s22
  s_add_u32 s44, s44, 1
  s_branch  .Ld256_div
.Ld256_div_dn:

  ; Advance exact pointers if all 3 non-null -> s78 = has_exact
  s_mov_b32    s78, 0
  s_or_b32     s46, s80, s81
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ld256_ex_dn
  s_or_b32     s46, s82, s83
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ld256_ex_dn
  s_or_b32     s46, s76, s77
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ld256_ex_dn
  s_mov_b32    s78, 1
  s_mul_i32    s46, s44, s85
  s_mul_hi_u32 s47, s44, s85
  s_add_u32    s80, s80, s46
  s_addc_u32   s81, s81, s47
  s_mul_i32    s46, s3, s88
  s_mul_hi_u32 s47, s3, s88
  s_add_u32    s80, s80, s46
  s_addc_u32   s81, s81, s47
  s_mul_i32    s46, s44, s92
  s_mul_hi_u32 s47, s44, s92
  s_add_u32    s82, s82, s46
  s_addc_u32   s83, s83, s47
  s_mul_i32    s46, s3, s93
  s_mul_hi_u32 s47, s3, s93
  s_add_u32    s82, s82, s46
  s_addc_u32   s83, s83, s47
  s_mov_b32    s46, s3
.Ld256_em_mod:
  s_cmp_ge_u32 s46, s94
  s_cbranch_scc0 .Ld256_em_mod_dn
  s_sub_u32    s46, s46, s94
  s_branch     .Ld256_em_mod
.Ld256_em_mod_dn:
  s_mul_i32    s47, s46, s41
  s_mul_hi_u32 s48, s46, s41
  s_add_u32    s76, s76, s47
  s_addc_u32   s77, s77, s48
.Ld256_ex_dn:
  s_mov_b32    s85, s89                 ; s85 = v_ex_nb1 (s84 = k_ex_nb1)

  ; Advance Q, K, V, dst
  s_mul_i32    s46, s2, s24
  s_mul_hi_u32 s47, s2, s24
  s_add_u32    s8, s8, s46
  s_addc_u32   s9, s9, s47
  s_mul_i32    s46, s3, s25
  s_mul_hi_u32 s47, s3, s25
  s_add_u32    s8, s8, s46
  s_addc_u32   s9, s9, s47

  s_mul_i32    s46, s44, s27
  s_mul_hi_u32 s47, s44, s27
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47
  s_mul_i32    s46, s3, s28
  s_mul_hi_u32 s47, s3, s28
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47

  s_mul_i32    s46, s44, s30
  s_mul_hi_u32 s47, s44, s30
  s_add_u32    s12, s12, s46
  s_addc_u32   s13, s13, s47
  s_mul_i32    s46, s3, s31
  s_mul_hi_u32 s47, s3, s31
  s_add_u32    s12, s12, s46
  s_addc_u32   s13, s13, s47

  s_mul_i32    s46, s2, s36
  s_mul_hi_u32 s47, s2, s36
  s_add_u32    s18, s18, s46
  s_addc_u32   s19, s19, s47
  s_mul_i32    s46, s3, s37
  s_mul_hi_u32 s47, s3, s37
  s_add_u32    s18, s18, s46
  s_addc_u32   s19, s19, s47

  ; Advance mask (s45 = has_mask)
  s_or_b32     s45, s14, s15
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Ld256_nomask
  s_mov_b32 s46, s2
.Ld256_m2:
  s_cmp_ge_u32 s46, s34
  s_cbranch_scc0 .Ld256_m2d
  s_sub_u32 s46, s46, s34
  s_branch  .Ld256_m2
.Ld256_m2d:
  s_mov_b32 s47, s3
.Ld256_m3:
  s_cmp_ge_u32 s47, s35
  s_cbranch_scc0 .Ld256_m3d
  s_sub_u32 s47, s47, s35
  s_branch  .Ld256_m3
.Ld256_m3d:
  s_mul_i32    s48, s46, s32
  s_mul_hi_u32 s49, s46, s32
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_mul_i32    s48, s47, s33
  s_mul_hi_u32 s49, s47, s33
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
.Ld256_nomask:

  ; Advance sinks (s46 = has_sinks)
  s_or_b32     s46, s16, s17
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Ld256_nosink
  s_mov_b32 s47, s3
.Ld256_s1:
  s_cmp_ge_u32 s47, s40
  s_cbranch_scc0 .Ld256_s1d
  s_sub_u32 s47, s47, s40
  s_branch  .Ld256_s1
.Ld256_s1d:
  s_mul_i32    s48, s2, s38
  s_mul_hi_u32 s49, s2, s38
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
  s_mul_i32    s48, s47, s39
  s_mul_hi_u32 s49, s47, s39
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
.Ld256_nosink:

  ; Wave 0 prepares block 0 and block 1 of Q (q_orig -> 0x64a0, q_rot -> 0x60a0, q_jl -> 0x2000)
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc0 .Ld256_wait_q

  s_mov_b32 s79, 0                      ; blk = 0..1
.Ld256_qblk_lp:
  s_lshl_b32        s51, s79, 9         ; blk * 512
  v_lshlrev_b32_e32 v2, 4, v1
  v_add_nc_u32_e32  v3, s51, v2         ; byte off in Q (blk*512 + 16*lane)
  global_load_b128  v[4:7], v3, s[8:9]
  v_lshrrev_b32_e32 v10, 3, v1
  v_lshlrev_b32_e32 v10, 2, v10
  v_add_nc_u32_e32  v10, 0x6040, v10    ; rot_m
  ds_load_b32       v8, v10
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_add_nc_u32_e32  v11, 0x64a0, v3     ; q_orig
  ds_store_b128     v11, v[4:7]
  s_cmp_eq_u32      s42, 0
  s_cbranch_scc1    .Ld256_qb_st
  v_and_b32_e32     v10, 7, v1
  v_lshlrev_b32_e32 v10, 2, v10
  v_lshrrev_b32_e32 v8, v10, v8
  v_xor_b32_e32     v9, 0x80000000, v4
  v_and_b32_e32     v10, 1, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v4, v9, v4, vcc_lo
  v_xor_b32_e32     v9, 0x80000000, v5
  v_and_b32_e32     v10, 2, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v5, v9, v5, vcc_lo
  v_xor_b32_e32     v9, 0x80000000, v6
  v_and_b32_e32     v10, 4, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v6, v9, v6, vcc_lo
  v_xor_b32_e32     v9, 0x80000000, v7
  v_and_b32_e32     v10, 8, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v7, v9, v7, vcc_lo
.Ld256_qb_st:
  v_add_nc_u32_e32  v11, 0x60a0, v3     ; q_rot base for this blk
  ds_store_b128     v11, v[4:7]
  s_waitcnt         lgkmcnt(0)

  ; FWHT-128 on LDS (0x60a0 + blk*512)
  s_add_u32 s55, s51, 0x60a0
  s_mov_b32 s52, 1
  s_mov_b32 s53, 0
.Ld256_qfw_s:
  s_sub_u32 s54, s52, 1
  s_mov_b32 s47, 0
.Ld256_qfw_p:
  v_add_nc_u32_e32  v12, s47, v1
  v_lshrrev_b32_e32 v4, s53, v12
  v_and_b32_e32     v5, s54, v12
  v_lshlrev_b32_e32 v4, s53, v4
  v_lshlrev_b32_e32 v4, 1, v4
  v_add_nc_u32_e32  v4, v4, v5
  v_add_nc_u32_e32  v5, s52, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v4, s55, v4
  v_add_nc_u32_e32  v5, s55, v5
  ds_load_b32       v6, v4
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v4, v8
  ds_store_b32      v5, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s47, s47, 32
  s_cmp_lt_u32      s47, 64
  s_cbranch_scc1    .Ld256_qfw_p
  s_lshl_b32        s52, s52, 1
  s_add_u32         s53, s53, 1
  s_cmp_lt_u32      s52, 128
  s_cbranch_scc1    .Ld256_qfw_s

  ds_load_b128      v[4:7], v11
  v_lshrrev_b32_e32 v10, 3, v1
  v_lshlrev_b32_e32 v10, 2, v10
  v_add_nc_u32_e32  v10, 0x6050, v10    ; jl_m
  ds_load_b32       v8, v10
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v4, 0x3db504f3, v4
  v_mul_f32_e32     v5, 0x3db504f3, v5
  v_mul_f32_e32     v6, 0x3db504f3, v6
  v_mul_f32_e32     v7, 0x3db504f3, v7
  ds_store_b128     v11, v[4:7]
  s_waitcnt         lgkmcnt(0)
  s_cmp_eq_u32      s42, 0
  s_cbranch_scc1    .Ld256_qblk_n

  v_and_b32_e32     v10, 7, v1
  v_lshlrev_b32_e32 v10, 2, v10
  v_lshrrev_b32_e32 v8, v10, v8
  v_xor_b32_e32     v9, 0x80000000, v4
  v_and_b32_e32     v10, 1, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v4, v9, v4, vcc_lo
  v_xor_b32_e32     v9, 0x80000000, v5
  v_and_b32_e32     v10, 2, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v5, v9, v5, vcc_lo
  v_xor_b32_e32     v9, 0x80000000, v6
  v_and_b32_e32     v10, 4, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v6, v9, v6, vcc_lo
  v_xor_b32_e32     v9, 0x80000000, v7
  v_and_b32_e32     v10, 8, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v10
  v_cndmask_b32_e32 v7, v9, v7, vcc_lo
  v_add_nc_u32_e32  v12, 0x2000, v3
  ds_store_b128     v12, v[4:7]
  s_waitcnt         lgkmcnt(0)

  s_add_u32 s55, s51, 0x2000
  s_mov_b32 s52, 1
  s_mov_b32 s53, 0
.Ld256_jfw_s:
  s_sub_u32 s54, s52, 1
  s_mov_b32 s47, 0
.Ld256_jfw_p:
  v_add_nc_u32_e32  v12, s47, v1
  v_lshrrev_b32_e32 v4, s53, v12
  v_and_b32_e32     v5, s54, v12
  v_lshlrev_b32_e32 v4, s53, v4
  v_lshlrev_b32_e32 v4, 1, v4
  v_add_nc_u32_e32  v4, v4, v5
  v_add_nc_u32_e32  v5, s52, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v4, s55, v4
  v_add_nc_u32_e32  v5, s55, v5
  ds_load_b32       v6, v4
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v4, v8
  ds_store_b32      v5, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s47, s47, 32
  s_cmp_lt_u32      s47, 64
  s_cbranch_scc1    .Ld256_jfw_p
  s_lshl_b32        s52, s52, 1
  s_add_u32         s53, s53, 1
  s_cmp_lt_u32      s52, 128
  s_cbranch_scc1    .Ld256_jfw_s

.Ld256_qblk_n:
  s_add_u32     s79, s79, 1
  s_cmp_lt_u32  s79, 2
  s_cbranch_scc1 .Ld256_qblk_lp

.Ld256_wait_q:
  s_barrier

  ; Every wave loads q_rot_b0(16:19), q_rot_b1(20:23), q_jl_b0(24:27), q_jl_b1(28:31), q_sum_b0(s86), q_sum_b1(s87)
  v_lshlrev_b32_e32 v2, 4, v1
  v_add_nc_u32_e32  v3, 0x60a0, v2
  ds_load_b128      v[16:19], v3
  v_add_nc_u32_e32  v3, 0x62a0, v2
  ds_load_b128      v[20:23], v3
  v_add_nc_u32_e32  v3, 0x2000, v2
  ds_load_b128      v[24:27], v3
  v_add_nc_u32_e32  v3, 0x2200, v2
  ds_load_b128      v[28:31], v3
  s_waitcnt         lgkmcnt(0)

  ; q_sum_b0 -> s86, q_sum_b1 -> s87
  v_add_f32_e32     v4, v16, v17
  v_add_f32_e32     v4, v4, v18
  v_add_f32_e32     v4, v4, v19
  v_add_f32_e32     v5, v20, v21
  v_add_f32_e32     v5, v5, v22
  v_add_f32_e32     v5, v5, v23
  ds_swizzle_b32    v6, v4 offset:0x401f
  ds_swizzle_b32    v7, v5 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v6
  v_add_f32_e32     v5, v5, v7
  ds_swizzle_b32    v6, v4 offset:0x201f
  ds_swizzle_b32    v7, v5 offset:0x201f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v6
  v_add_f32_e32     v5, v5, v7
  ds_swizzle_b32    v6, v4 offset:0x101f
  ds_swizzle_b32    v7, v5 offset:0x101f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v6
  v_add_f32_e32     v5, v5, v7
  ds_swizzle_b32    v6, v4 offset:0x081f
  ds_swizzle_b32    v7, v5 offset:0x081f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v6
  v_add_f32_e32     v5, v5, v7
  ds_swizzle_b32    v6, v4 offset:0x041f
  ds_swizzle_b32    v7, v5 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v6
  v_add_f32_e32     v5, v5, v7
  v_readfirstlane_b32 s86, v4
  v_readfirstlane_b32 s87, v5
  s_waitcnt_depctr depctr_va_sdst(0)
  s_barrier

  ; Init accumulators
  s_mov_b32     s56, 0xff800000
  s_mov_b32     s57, 0
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  v_mov_b32_e32 v54, 0
  v_mov_b32_e32 v55, 0

  ; k_blk_bytes -> s66 (36/52/68), v_blk_bytes -> s67 (36/52/68/256)
  s_mov_b32     s66, 36
  s_cmp_eq_u32  s42, 1
  s_cselect_b32 s66, 52, s66
  s_cmp_eq_u32  s42, 2
  s_cselect_b32 s66, 68, s66

  s_mov_b32     s67, 36
  s_cmp_eq_u32  s43, 1
  s_cselect_b32 s67, 52, s67
  s_cmp_eq_u32  s43, 2
  s_cselect_b32 s67, 68, s67
  s_cmp_eq_u32  s43, 3
  s_cselect_b32 s67, 256, s67

  ; Per-lane block-0 & block-1 byte offsets
  v_add_nc_u32_e32  v56, 4, v1          ; 2b/oscar b0 qs off
  v_lshrrev_b32_e32 v57, 1, v1
  v_mul_lo_u32      v57, v57, 3
  v_add_nc_u32_e32  v57, 4, v57         ; 3b b0 qs off
  v_and_b32_e32     v90, 3, v57         ; 3b byte alignment offset (0..3)
  v_and_b32_e32     v57, 0xfffffffc, v57 ; 4-byte aligned 3b b0 qs off
  v_and_b32_e32     v58, 1, v1
  v_mul_lo_u32      v58, v58, 12        ; 3b shift
  v_and_b32_e32     v59, 1, v1
  v_lshlrev_b32_e32 v59, 2, v59         ; qjl nibble shift

  s_mov_b32         s58, 36
  s_cmp_eq_u32      s42, 2
  s_cselect_b32     s58, 52, s58
  v_lshrrev_b32_e32 v60, 1, v1
  v_add_nc_u32_e32  v60, s58, v60       ; k b0 qjl off
  v_add_nc_u32_e32  v61, s66, v60       ; k b1 qjl off
  v_add_nc_u32_e32  v62, s66, v56       ; k b1 2b/oscar qs off
  v_add_nc_u32_e32  v63, s66, v57       ; k b1 3b qs off

  s_mov_b32         s59, 36
  s_cmp_eq_u32      s43, 2
  s_cselect_b32     s59, 52, s59
  v_lshrrev_b32_e32 v64, 1, v1
  v_add_nc_u32_e32  v64, s59, v64       ; v b0 qjl off
  v_add_nc_u32_e32  v65, s67, v64       ; v b1 qjl off
  v_add_nc_u32_e32  v66, s67, v56       ; v b1 2b/oscar qs off
  v_add_nc_u32_e32  v67, s67, v57       ; v b1 3b qs off

  ; Strided 32-token vectorized mask-bitmask loop across (n_splits * 8) waves:
  ;   s55 = saved exec_lo (all 32 lanes active)
  ;   s53 = s_wmask = 0x01010101 << wave_id (modulo-8 interleaved across 8 waves in WG)
  ;   s51 = chunk_stride = n_splits * 32
  ;   s52 = t_chunk = sp * 32 (strides by n_splits * 32 -> load-balanced on sparse QSA masks)
  s_mov_b32     s55, exec_lo
  s_mov_b32     s53, 0x01010101
  s_lshl_b32    s53, s53, s50
  s_lshl_b32    s51, s5, 5              ; chunk_stride = n_splits * 32
  s_lshl_b32    s52, s4, 5              ; t_chunk = sp * 32
  v_lshlrev_b32_e32 v93, 1, v1          ; lane * 2 (mask F16 byte offset)
  v_lshlrev_b32_e32 v94, 2, v1          ; lane * 4 (exact_map I32 byte offset)

  ; Advance mask pointer by t_chunk * 2 (and dense exact_map pointer by t_chunk * 4)
  s_lshl_b32    s47, s52, 1
  s_lshr_b32    s48, s52, 31
  s_add_u32     s64, s14, s47
  s_addc_u32    s65, s15, s48
  s_cmp_eq_u32  s75, 0
  s_cbranch_scc0 .Ld256_chunk_lp
  s_lshl_b32    s47, s52, 2
  s_lshr_b32    s48, s52, 30
  s_add_u32     s76, s76, s47
  s_addc_u32    s77, s77, s48

.Ld256_chunk_lp:
  s_cmp_lt_u32  s52, s20
  s_cbranch_scc0 .Ld256_kv_done

  ; In-bounds lane bitmask for [t_chunk .. t_chunk + 31] < N_KV -> s54
  v_add_nc_u32_e32 v2, s52, v1
  v_cmp_gt_u32_e32 vcc_lo, s20, v2
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s54, s55, vcc_lo
  v_mov_b32_e32 v91, 0
  v_mov_b32_e32 v92, -1

  ; Vectorized 32-token mask load & -inf (0xfc00) fast-skip
  s_cmp_eq_u32  s45, 0
  s_cbranch_scc1 .Ld256_chk_apply_wmask
  s_mov_b32     exec_lo, s54
  global_load_u16 v91, v93, s[64:65]
  s_mov_b32     exec_lo, s55
  s_waitcnt     vmcnt(0)
  v_cmp_ne_u32_e32 vcc_lo, 0xfc00, v91
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s54, s54, vcc_lo

.Ld256_chk_apply_wmask:
  s_and_b32     s54, s54, s53
  s_cmp_eq_u32  s54, 0
  s_cbranch_scc1 .Ld256_next_chunk

  ; Preload exact_map ONLY for active lanes in this chunk (dense path)
  s_cmp_eq_u32  s75, 0
  s_cbranch_scc0 .Ld256_bit_lp
  s_cmp_eq_u32  s78, 0
  s_cbranch_scc1 .Ld256_bit_lp
  s_mov_b32     exec_lo, s54
  global_load_b32 v92, v94, s[76:77]
  s_mov_b32     exec_lo, s55
  s_waitcnt     vmcnt(0)

.Ld256_bit_lp:
  s_cmp_eq_u32  s54, 0
  s_cbranch_scc1 .Ld256_next_chunk
  s_ctz_i32_b32 s47, s54
  s_sub_u32     s48, s54, 1
  s_and_b32     s54, s54, s48
  s_add_u32     s72, s52, s47           ; t = t_chunk + bit
  v_readlane_b32 s74, v91, s47          ; mask_f16 (already in VGPR)
  s_cmp_eq_u32  s75, 0
  s_cbranch_scc0 .Ld256_bit_kvr
  v_readlane_b32 s92, v92, s47          ; exact_map slot (already in VGPR)
  s_waitcnt_depctr depctr_va_sdst(0)
  s_mov_b32     s73, s72
  s_branch      .Ld256_bit_ptrs
.Ld256_bit_kvr:
  s_waitcnt_depctr depctr_va_sdst(0)
  s_lshl_b32    s47, s72, 2
  s_lshr_b32    s49, s72, 30
  s_add_u32     s48, s6, s47
  s_addc_u32    s49, s7, s49
  s_load_b32    s73, s[48:49], 0x0
  s_waitcnt     lgkmcnt(0)
  s_cmp_lt_i32  s73, 0
  s_cbranch_scc1 .Ld256_bit_lp
  s_mov_b32     s92, -1
  s_cmp_eq_u32  s78, 0
  s_cbranch_scc1 .Ld256_bit_ptrs
  s_lshl_b32    s47, s73, 2
  s_lshr_b32    s49, s73, 30
  s_add_u32     s48, s76, s47
  s_addc_u32    s49, s77, s49
  s_load_b32    s92, s[48:49], 0x0
  s_waitcnt     lgkmcnt(0)
.Ld256_bit_ptrs:
  s_mul_i32     s47, s73, s26
  s_mul_hi_u32  s48, s73, s26
  s_add_u32     s60, s10, s47
  s_addc_u32    s61, s11, s48
  s_mul_i32     s47, s73, s29
  s_mul_hi_u32  s48, s73, s29
  s_add_u32     s62, s12, s47
  s_addc_u32    s63, s13, s48

.Ld256_exchk:
  s_cmp_lt_i32  s92, 0
  s_cbranch_scc1 .Ld256_comp

  ; Exact FP16 hit for 256 dims (block 0 at +0, block 1 at +256)
  s_mul_i32     s47, s92, s84
  s_mul_hi_u32  s48, s92, s84
  s_add_u32     s90, s80, s47
  s_addc_u32    s91, s81, s48
  v_lshlrev_b32_e32 v2, 3, v1
  v_add_nc_u32_e32  v3, 256, v2
  global_load_b64   v[68:69], v2, s[90:91]
  global_load_b64   v[70:71], v3, s[90:91]
  s_mul_i32     s47, s92, s85
  s_mul_hi_u32  s48, s92, s85
  s_add_u32     s90, s82, s47
  s_addc_u32    s91, s83, s48
  global_load_b64   v[72:73], v2, s[90:91]
  global_load_b64   v[74:75], v3, s[90:91]
  v_lshlrev_b32_e32 v4, 4, v1
  v_add_nc_u32_e32  v5, 0x64a0, v4
  ds_load_b128      v[6:9], v5
  v_add_nc_u32_e32  v5, 0x66a0, v4
  ds_load_b128      v[10:13], v5
  s_waitcnt         vmcnt(2) lgkmcnt(0)

  v_and_b32_e32     v4, 0xffff, v68
  v_lshrrev_b32_e32 v5, 16, v68
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32     v80, v6, v4
  v_fma_f32         v80, v7, v5, v80
  v_and_b32_e32     v4, 0xffff, v69
  v_lshrrev_b32_e32 v5, 16, v69
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_fma_f32         v80, v8, v4, v80
  v_fma_f32         v80, v9, v5, v80
  v_and_b32_e32     v4, 0xffff, v70
  v_lshrrev_b32_e32 v5, 16, v70
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_fma_f32         v80, v10, v4, v80
  v_fma_f32         v80, v11, v5, v80
  v_and_b32_e32     v4, 0xffff, v71
  v_lshrrev_b32_e32 v5, 16, v71
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_fma_f32         v80, v12, v4, v80
  v_fma_f32         v80, v13, v5, v80

  ds_swizzle_b32 v4, v80 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4

  v_mul_f32_e32  v80, s23, v80
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v80, 0x3fb8aa3b, v6, v80
  s_waitcnt      vmcnt(0)

  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v80
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Ld256_next

  v_mov_b32_e32  v5, s56
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32      s47, s57, 0x7fffffff
  s_cmp_eq_u32   s47, 0
  s_cbranch_scc1 .Ld256_ex_first
  v_max_f32_e32  v6, v5, v80
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Ld256_ex_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7
  v_mul_f32_e32  v32, v7, v32
  v_mul_f32_e32  v33, v7, v33
  v_mul_f32_e32  v34, v7, v34
  v_mul_f32_e32  v35, v7, v35
  v_mul_f32_e32  v36, v7, v36
  v_mul_f32_e32  v37, v7, v37
  v_mul_f32_e32  v38, v7, v38
  v_mul_f32_e32  v39, v7, v39
  v_mul_f32_e32  v40, v7, v40
  v_mul_f32_e32  v41, v7, v41
  v_mul_f32_e32  v42, v7, v42
  v_mul_f32_e32  v43, v7, v43
  v_mul_f32_e32  v44, v7, v44
  v_mul_f32_e32  v45, v7, v45
  v_mul_f32_e32  v46, v7, v46
  v_mul_f32_e32  v47, v7, v47
  v_mul_f32_e32  v48, v7, v48
  v_mul_f32_e32  v49, v7, v49
  v_mul_f32_e32  v50, v7, v50
  v_mul_f32_e32  v51, v7, v51
  v_mul_f32_e32  v52, v7, v52
  v_mul_f32_e32  v53, v7, v53
  v_mul_f32_e32  v54, v7, v54
  v_mul_f32_e32  v55, v7, v55
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Ld256_ex_w
.Ld256_ex_first:
  v_mov_b32_e32  v6, v80
  v_mov_b32_e32  v8, 0
  s_branch       .Ld256_ex_w
.Ld256_ex_nores:
  v_mov_b32_e32  v8, s57
.Ld256_ex_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v80, v80, v6
  v_exp_f32_e32  v80, v80
  v_add_f32_e32  v8, v8, v80
  v_readfirstlane_b32 s57, v8
  s_waitcnt_depctr depctr_va_sdst(0)

  v_and_b32_e32     v4, 0xffff, v72
  v_lshrrev_b32_e32 v5, 16, v72
  v_and_b32_e32     v6, 0xffff, v73
  v_lshrrev_b32_e32 v7, 16, v73
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_cvt_f32_f16_e32 v6, v6
  v_cvt_f32_f16_e32 v7, v7
  v_fma_f32         v48, v80, v4, v48
  v_fma_f32         v49, v80, v5, v49
  v_fma_f32         v50, v80, v6, v50
  v_fma_f32         v51, v80, v7, v51
  v_and_b32_e32     v4, 0xffff, v74
  v_lshrrev_b32_e32 v5, 16, v74
  v_and_b32_e32     v6, 0xffff, v75
  v_lshrrev_b32_e32 v7, 16, v75
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_cvt_f32_f16_e32 v6, v6
  v_cvt_f32_f16_e32 v7, v7
  v_fma_f32         v52, v80, v4, v52
  v_fma_f32         v53, v80, v5, v53
  v_fma_f32         v54, v80, v6, v54
  v_fma_f32         v55, v80, v7, v55
  s_branch          .Ld256_next

  ; Compressed 2-block K & V path
.Ld256_comp:
  s_load_b32    s68, s[60:61], 0x0      ; K b0 hdr
  s_load_b32    s69, s[60:61], s66      ; K b1 hdr
  s_cmp_eq_u32  s42, 0
  s_cbranch_scc1 .Ld256_c_no_kqjl
  global_load_u8 v76, v60, s[60:61]     ; K b0 qjl
  global_load_u8 v77, v61, s[60:61]     ; K b1 qjl
.Ld256_c_no_kqjl:
  s_cmp_eq_u32  s42, 2
  s_cbranch_scc1 .Ld256_c_k3
  global_load_u8 v68, v56, s[60:61]     ; K b0 2b/oscar
  global_load_u8 v69, v62, s[60:61]     ; K b1 2b/oscar
  s_branch      .Ld256_c_vld
.Ld256_c_k3:
  global_load_b32 v68, v57, s[60:61]
  global_load_b32 v70, v57, s[60:61] offset:4
  global_load_b32 v69, v63, s[60:61]
  global_load_b32 v72, v63, s[60:61] offset:4

.Ld256_c_vld:
  s_cmp_eq_u32  s43, 3
  s_cbranch_scc1 .Ld256_c_vf16
  s_load_b32    s70, s[62:63], 0x0      ; V b0 hdr
  s_load_b32    s71, s[62:63], s67      ; V b1 hdr
  s_cmp_eq_u32  s43, 0
  s_cbranch_scc1 .Ld256_c_v2b
  global_load_u8 v78, v64, s[62:63]     ; V b0 qjl
  global_load_u8 v79, v65, s[62:63]     ; V b1 qjl
  s_cmp_eq_u32  s43, 2
  s_cbranch_scc1 .Ld256_c_v3
.Ld256_c_v2b:
  global_load_u8 v84, v56, s[62:63]
  global_load_u8 v85, v66, s[62:63]
  s_branch      .Ld256_c_kd
.Ld256_c_v3:
  global_load_b32 v84, v57, s[62:63]
  global_load_b32 v86, v57, s[62:63] offset:4
  global_load_b32 v85, v67, s[62:63]
  global_load_b32 v88, v67, s[62:63] offset:4
  s_branch      .Ld256_c_kd
.Ld256_c_vf16:
  v_lshlrev_b32_e32 v2, 3, v1
  v_add_nc_u32_e32  v3, 256, v2
  global_load_b64   v[84:85], v2, s[62:63]
  global_load_b64   v[86:87], v3, s[62:63]

.Ld256_c_kd:
  s_waitcnt     vmcnt(0) lgkmcnt(0)
  s_cmp_eq_u32  s42, 0
  s_cbranch_scc1 .Ld256_kd_osc
  s_cmp_eq_u32  s42, 2
  s_cbranch_scc1 .Ld256_kd_3

  ; K TQ2 LDS LUT (b0 -> v80, b1 -> v81, all 8 ds_load batched under 1 lgkmcnt!)
  v_and_b32_e32     v4, 3, v68
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v68
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v68
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v68
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v9, v4
  v_and_b32_e32     v4, 3, v69
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v10, v4
  v_lshrrev_b32_e32 v4, 2, v69
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v11, v4
  v_lshrrev_b32_e32 v4, 4, v69
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v12, v4
  v_lshrrev_b32_e32 v4, 6, v69
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v13, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v80, v16, v6
  v_fma_f32         v80, v17, v7, v80
  v_fma_f32         v80, v18, v8, v80
  v_fma_f32         v80, v19, v9, v80
  v_mul_f32_e32     v81, v20, v10
  v_fma_f32         v81, v21, v11, v81
  v_fma_f32         v81, v22, v12, v81
  v_fma_f32         v81, v23, v13, v81
  s_branch          .Ld256_kd_qjl

.Ld256_kd_osc:
  v_and_b32_e32     v4, 3, v68
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v80, v16, v4
  v_lshrrev_b32_e32 v4, 2, v68
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v80, v17, v4, v80
  v_lshrrev_b32_e32 v4, 4, v68
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v80, v18, v4, v80
  v_lshrrev_b32_e32 v4, 6, v68
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v80, v19, v4, v80

  v_and_b32_e32     v4, 3, v69
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v81, v20, v4
  v_lshrrev_b32_e32 v4, 2, v69
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v81, v21, v4, v81
  v_lshrrev_b32_e32 v4, 4, v69
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v81, v22, v4, v81
  v_lshrrev_b32_e32 v4, 6, v69
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v81, v23, v4, v81

  ; Reduce v80 and v81 separately for per-block OSCAR2 scale/zero
  ds_swizzle_b32 v4, v80 offset:0x401f
  ds_swizzle_b32 v5, v81 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  v_add_f32_e32  v81, v81, v5
  ds_swizzle_b32 v4, v80 offset:0x201f
  ds_swizzle_b32 v5, v81 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  v_add_f32_e32  v81, v81, v5
  ds_swizzle_b32 v4, v80 offset:0x101f
  ds_swizzle_b32 v5, v81 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  v_add_f32_e32  v81, v81, v5
  ds_swizzle_b32 v4, v80 offset:0x081f
  ds_swizzle_b32 v5, v81 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  v_add_f32_e32  v81, v81, v5
  ds_swizzle_b32 v4, v80 offset:0x041f
  ds_swizzle_b32 v5, v81 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  v_add_f32_e32  v81, v81, v5

  s_and_b32      s47, s68, 0xffff
  s_lshr_b32     s48, s68, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s86, v5
  v_fma_f32      v80, v80, v4, v5

  s_and_b32      s47, s69, 0xffff
  s_lshr_b32     s48, s69, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s87, v5
  v_fma_f32      v81, v81, v4, v5
  v_add_f32_e32  v80, v80, v81
  s_branch       .Ld256_score

.Ld256_kd_3:
  v_alignbyte_b32   v68, v70, v68, v90
  v_lshrrev_b32_e32 v68, v58, v68
  v_alignbyte_b32   v69, v72, v69, v90
  v_lshrrev_b32_e32 v69, v58, v69

  v_and_b32_e32     v4, 7, v68
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v68
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v68
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v68
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v9, v4
  v_and_b32_e32     v4, 7, v69
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v10, v4
  v_lshrrev_b32_e32 v4, 3, v69
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v11, v4
  v_lshrrev_b32_e32 v4, 6, v69
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v12, v4
  v_lshrrev_b32_e32 v4, 9, v69
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v13, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v80, v16, v6
  v_fma_f32         v80, v17, v7, v80
  v_fma_f32         v80, v18, v8, v80
  v_fma_f32         v80, v19, v9, v80
  v_mul_f32_e32     v81, v20, v10
  v_fma_f32         v81, v21, v11, v81
  v_fma_f32         v81, v22, v12, v81
  v_fma_f32         v81, v23, v13, v81

.Ld256_kd_qjl:
  ; Scale b0 & b1 by nx*inv_sqrt128 and add QJL terms, then sum b0+b1 before single wave32 reduce!
  s_and_b32      s47, s68, 0xffff
  s_lshr_b32     s48, s68, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v6, 0x3db504f3, v4
  v_mul_f32_e32  v80, v80, v6
  v_lshrrev_b32_e32 v7, v59, v76
  v_xor_b32_e32  v8, 0x80000000, v24
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v24, vcc_lo
  v_xor_b32_e32  v8, 0x80000000, v25
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v25, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v26
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v26, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v27
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v27, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_mul_f32_e32  v5, v4, v5
  v_mul_f32_e32  v5, 0x3c206c99, v5
  v_fma_f32      v80, v5, v10, v80

  s_and_b32      s47, s69, 0xffff
  s_lshr_b32     s48, s69, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v6, 0x3db504f3, v4
  v_mul_f32_e32  v81, v81, v6
  v_lshrrev_b32_e32 v7, v59, v77
  v_xor_b32_e32  v8, 0x80000000, v28
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v28, vcc_lo
  v_xor_b32_e32  v8, 0x80000000, v29
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v29, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v30
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v30, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v31
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v31, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_mul_f32_e32  v5, v4, v5
  v_mul_f32_e32  v5, 0x3c206c99, v5
  v_fma_f32      v81, v5, v10, v81

  v_add_f32_e32  v80, v80, v81
  ds_swizzle_b32 v4, v80 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4
  ds_swizzle_b32 v4, v80 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v80, v80, v4

.Ld256_score:
  v_mul_f32_e32  v80, s23, v80
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v80, 0x3fb8aa3b, v6, v80

  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v80
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Ld256_next

  ; Online softmax update
  v_mov_b32_e32  v5, s56
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32      s47, s57, 0x7fffffff
  s_cmp_eq_u32   s47, 0
  s_cbranch_scc1 .Ld256_sm_first
  v_max_f32_e32  v6, v5, v80
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Ld256_sm_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7
  v_mul_f32_e32  v32, v7, v32
  v_mul_f32_e32  v33, v7, v33
  v_mul_f32_e32  v34, v7, v34
  v_mul_f32_e32  v35, v7, v35
  v_mul_f32_e32  v36, v7, v36
  v_mul_f32_e32  v37, v7, v37
  v_mul_f32_e32  v38, v7, v38
  v_mul_f32_e32  v39, v7, v39
  v_mul_f32_e32  v40, v7, v40
  v_mul_f32_e32  v41, v7, v41
  v_mul_f32_e32  v42, v7, v42
  v_mul_f32_e32  v43, v7, v43
  v_mul_f32_e32  v44, v7, v44
  v_mul_f32_e32  v45, v7, v45
  v_mul_f32_e32  v46, v7, v46
  v_mul_f32_e32  v47, v7, v47
  v_mul_f32_e32  v48, v7, v48
  v_mul_f32_e32  v49, v7, v49
  v_mul_f32_e32  v50, v7, v50
  v_mul_f32_e32  v51, v7, v51
  v_mul_f32_e32  v52, v7, v52
  v_mul_f32_e32  v53, v7, v53
  v_mul_f32_e32  v54, v7, v54
  v_mul_f32_e32  v55, v7, v55
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Ld256_sm_w
.Ld256_sm_first:
  v_mov_b32_e32  v6, v80
  v_mov_b32_e32  v8, 0
  s_branch       .Ld256_sm_w
.Ld256_sm_nores:
  v_mov_b32_e32  v8, s57
.Ld256_sm_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v80, v80, v6
  v_exp_f32_e32  v80, v80               ; w
  v_add_f32_e32  v8, v8, v80
  v_readfirstlane_b32 s57, v8
  s_waitcnt_depctr depctr_va_sdst(0)

  ; Accumulate V (b0 & b1) according to v_mode
  s_cmp_eq_u32   s43, 3
  s_cbranch_scc1 .Ld256_va_f16
  s_cmp_eq_u32   s43, 0
  s_cbranch_scc1 .Ld256_va_osc

  ; V TQ2 or TQ3 (b0: s70, v84/v86/v87, v78; b1: s71, v85/v88/v89, v79)
  s_and_b32      s47, s70, 0xffff
  s_lshr_b32     s48, s70, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v80, v4
  v_mul_f32_e32  v12, 0x3db504f3, v4    ; b0 centroid scale
  v_mul_f32_e32  v13, v4, v5
  v_mul_f32_e32  v13, 0x3bcc422a, v13   ; b0 QJL scale

  s_and_b32      s47, s71, 0xffff
  s_lshr_b32     s48, s71, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v80, v4
  v_mul_f32_e32  v14, 0x3db504f3, v4    ; b1 centroid scale
  v_mul_f32_e32  v15, v4, v5
  v_mul_f32_e32  v15, 0x3bcc422a, v15   ; b1 QJL scale

  ; QJL accum b0 -> v40..v43, b1 -> v44..v47
  v_lshrrev_b32_e32 v7, v59, v78
  v_xor_b32_e32  v8, 0x80000000, v13
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v40, v40, v10
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v41, v41, v10
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v42, v42, v10
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v43, v43, v10

  v_lshrrev_b32_e32 v7, v59, v79
  v_xor_b32_e32  v8, 0x80000000, v15
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v44, v44, v10
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v45, v45, v10
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v46, v46, v10
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v47, v47, v10

  s_cmp_eq_u32   s43, 2
  s_cbranch_scc1 .Ld256_va_3

  ; V TQ2 LDS LUT (b0 -> v32..v35, b1 -> v36..v39, all 8 ds_load batched under 1 lgkmcnt!)
  v_and_b32_e32     v4, 3, v84
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v84
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v84
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v84
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v9, v4
  v_and_b32_e32     v4, 3, v85
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v10, v4
  v_lshrrev_b32_e32 v4, 2, v85
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v11, v4
  v_lshrrev_b32_e32 v4, 4, v85
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v86, v4
  v_lshrrev_b32_e32 v4, 6, v85
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6080, v4
  ds_load_b32       v87, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v32, v12, v6, v32
  v_fma_f32         v33, v12, v7, v33
  v_fma_f32         v34, v12, v8, v34
  v_fma_f32         v35, v12, v9, v35
  v_fma_f32         v36, v14, v10, v36
  v_fma_f32         v37, v14, v11, v37
  v_fma_f32         v38, v14, v86, v38
  v_fma_f32         v39, v14, v87, v39
  s_branch          .Ld256_next

.Ld256_va_3:
  v_alignbyte_b32   v84, v86, v84, v90
  v_lshrrev_b32_e32 v84, v58, v84
  v_alignbyte_b32   v85, v88, v85, v90
  v_lshrrev_b32_e32 v85, v58, v85

  v_and_b32_e32     v4, 7, v84
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v84
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v84
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v84
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v9, v4
  v_and_b32_e32     v4, 7, v85
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v10, v4
  v_lshrrev_b32_e32 v4, 3, v85
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v11, v4
  v_lshrrev_b32_e32 v4, 6, v85
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v86, v4
  v_lshrrev_b32_e32 v4, 9, v85
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6060, v4
  ds_load_b32       v87, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v32, v12, v6, v32
  v_fma_f32         v33, v12, v7, v33
  v_fma_f32         v34, v12, v8, v34
  v_fma_f32         v35, v12, v9, v35
  v_fma_f32         v36, v14, v10, v36
  v_fma_f32         v37, v14, v11, v37
  v_fma_f32         v38, v14, v86, v38
  v_fma_f32         v39, v14, v87, v39
  s_branch          .Ld256_next

.Ld256_va_osc:
  s_and_b32      s47, s70, 0xffff
  s_lshr_b32     s48, s70, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v80, v4
  v_mul_f32_e32  v5, v80, v5
  v_add_f32_e32  v32, v32, v5
  v_add_f32_e32  v33, v33, v5
  v_add_f32_e32  v34, v34, v5
  v_add_f32_e32  v35, v35, v5
  v_and_b32_e32     v6, 3, v84
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v32, v4, v6, v32
  v_lshrrev_b32_e32 v6, 2, v84
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v33, v4, v6, v33
  v_lshrrev_b32_e32 v6, 4, v84
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v34, v4, v6, v34
  v_lshrrev_b32_e32 v6, 6, v84
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v35, v4, v6, v35

  s_and_b32      s47, s71, 0xffff
  s_lshr_b32     s48, s71, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v80, v4
  v_mul_f32_e32  v5, v80, v5
  v_add_f32_e32  v36, v36, v5
  v_add_f32_e32  v37, v37, v5
  v_add_f32_e32  v38, v38, v5
  v_add_f32_e32  v39, v39, v5
  v_and_b32_e32     v6, 3, v85
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v36, v4, v6, v36
  v_lshrrev_b32_e32 v6, 2, v85
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v37, v4, v6, v37
  v_lshrrev_b32_e32 v6, 4, v85
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v38, v4, v6, v38
  v_lshrrev_b32_e32 v6, 6, v85
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v39, v4, v6, v39
  s_branch          .Ld256_next

.Ld256_va_f16:
  v_and_b32_e32     v4, 0xffff, v84
  v_lshrrev_b32_e32 v5, 16, v84
  v_and_b32_e32     v6, 0xffff, v85
  v_lshrrev_b32_e32 v7, 16, v85
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_cvt_f32_f16_e32 v6, v6
  v_cvt_f32_f16_e32 v7, v7
  v_fma_f32         v48, v80, v4, v48
  v_fma_f32         v49, v80, v5, v49
  v_fma_f32         v50, v80, v6, v50
  v_fma_f32         v51, v80, v7, v51
  v_and_b32_e32     v4, 0xffff, v86
  v_lshrrev_b32_e32 v5, 16, v86
  v_and_b32_e32     v6, 0xffff, v87
  v_lshrrev_b32_e32 v7, 16, v87
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_cvt_f32_f16_e32 v6, v6
  v_cvt_f32_f16_e32 v7, v7
  v_fma_f32         v52, v80, v4, v52
  v_fma_f32         v53, v80, v5, v53
  v_fma_f32         v54, v80, v6, v54
  v_fma_f32         v55, v80, v7, v55

.Ld256_next:
  s_branch      .Ld256_bit_lp

.Ld256_next_chunk:
  s_add_u32     s52, s52, s51
  s_lshl_b32    s47, s51, 1
  s_add_u32     s64, s64, s47
  s_addc_u32    s65, s65, 0
  s_cmp_eq_u32  s75, 0
  s_cbranch_scc0 .Ld256_chunk_lp
  s_lshl_b32    s47, s51, 2
  s_add_u32     s76, s76, s47
  s_addc_u32    s77, s77, 0
  s_branch      .Ld256_chunk_lp

  ; Dump wave partials (wave * 1024 + blk * 512) to LDS
.Ld256_kv_done:
  s_lshl_b32    s47, s50, 10            ; wave_id * 1024
  v_lshlrev_b32_e32 v2, 4, v1
  v_add_nc_u32_e32  v3, s47, v2
  ds_store_b128 v3, v[32:35]
  v_add_nc_u32_e32  v4, 512, v3
  ds_store_b128 v4, v[36:39]
  v_add_nc_u32_e32  v4, 0x2000, v3
  ds_store_b128 v4, v[40:43]
  v_add_nc_u32_e32  v4, 0x2200, v3
  ds_store_b128 v4, v[44:47]
  v_add_nc_u32_e32  v4, 0x4000, v3
  ds_store_b128 v4, v[48:51]
  v_add_nc_u32_e32  v4, 0x4200, v3
  ds_store_b128 v4, v[52:55]
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_saveexec_b32 s48, vcc_lo
  s_lshl_b32    s47, s50, 2
  v_mov_b32_e32 v4, s47
  v_add_nc_u32_e32 v4, 0x6000, v4
  v_mov_b32_e32 v5, s56
  ds_store_b32  v4, v5
  v_add_nc_u32_e32 v4, 0x20, v4
  v_mov_b32_e32 v5, s57
  ds_store_b32  v4, v5
  s_mov_b32     exec_lo, s48
  s_waitcnt     lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32  s50, 0
  s_cbranch_scc0 .Ld256_done

  ; Wave 0 merges 8 waves across both blocks!
  s_mov_b32     s56, 0xff800000
  s_mov_b32     s57, 0
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  v_mov_b32_e32 v54, 0
  v_mov_b32_e32 v55, 0

  s_mov_b32     s51, 0
.Ld256_mmax:
  s_lshl_b32    s47, s51, 2
  v_mov_b32_e32 v3, s47
  v_add_nc_u32_e32 v4, 0x6000, v3
  ds_load_b32   v5, v4
  v_add_nc_u32_e32 v4, 0x6020, v3
  ds_load_b32   v6, v4
  s_waitcnt     lgkmcnt(0)
  v_readfirstlane_b32 s48, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s48, s48, 0x7fffffff
  s_cmp_eq_u32  s48, 0
  s_cbranch_scc1 .Ld256_mmax_n
  v_mov_b32_e32 v7, s56
  v_max_f32_e32 v7, v7, v5
  v_readfirstlane_b32 s56, v7
  s_waitcnt_depctr depctr_va_sdst(0)
.Ld256_mmax_n:
  s_add_u32     s51, s51, 1
  s_cmp_lt_u32  s51, 8
  s_cbranch_scc1 .Ld256_mmax

  s_mov_b32     s51, 0
.Ld256_macc:
  s_lshl_b32    s47, s51, 2
  v_mov_b32_e32 v3, s47
  v_add_nc_u32_e32 v4, 0x6000, v3
  ds_load_b32   v5, v4
  v_add_nc_u32_e32 v4, 0x6020, v3
  ds_load_b32   v6, v4
  s_waitcnt     lgkmcnt(0)
  v_readfirstlane_b32 s48, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s48, s48, 0x7fffffff
  s_cmp_eq_u32  s48, 0
  s_cbranch_scc1 .Ld256_macc_n
  v_subrev_f32_e32 v5, s56, v5
  v_exp_f32_e32 v5, v5                  ; alpha_w
  v_mov_b32_e32 v7, s57
  v_fma_f32     v7, v5, v6, v7
  v_readfirstlane_b32 s57, v7
  s_waitcnt_depctr depctr_va_sdst(0)
  s_lshl_b32    s47, s51, 10
  v_add_nc_u32_e32 v4, s47, v2
  ds_load_b128  v[8:11], v4
  v_add_nc_u32_e32 v3, 512, v4
  ds_load_b128  v[12:15], v3
  v_add_nc_u32_e32 v3, 0x2000, v4
  ds_load_b128  v[68:71], v3
  v_add_nc_u32_e32 v3, 0x2200, v4
  ds_load_b128  v[72:75], v3
  v_add_nc_u32_e32 v3, 0x4000, v4
  ds_load_b128  v[76:79], v3
  v_add_nc_u32_e32 v3, 0x4200, v4
  ds_load_b128  v[80:83], v3
  s_waitcnt     lgkmcnt(0)
  v_fma_f32     v32, v5, v8, v32
  v_fma_f32     v33, v5, v9, v33
  v_fma_f32     v34, v5, v10, v34
  v_fma_f32     v35, v5, v11, v35
  v_fma_f32     v36, v5, v12, v36
  v_fma_f32     v37, v5, v13, v37
  v_fma_f32     v38, v5, v14, v38
  v_fma_f32     v39, v5, v15, v39
  v_fma_f32     v40, v5, v68, v40
  v_fma_f32     v41, v5, v69, v41
  v_fma_f32     v42, v5, v70, v42
  v_fma_f32     v43, v5, v71, v43
  v_fma_f32     v44, v5, v72, v44
  v_fma_f32     v45, v5, v73, v45
  v_fma_f32     v46, v5, v74, v46
  v_fma_f32     v47, v5, v75, v47
  v_fma_f32     v48, v5, v76, v48
  v_fma_f32     v49, v5, v77, v49
  v_fma_f32     v50, v5, v78, v50
  v_fma_f32     v51, v5, v79, v51
  v_fma_f32     v52, v5, v80, v52
  v_fma_f32     v53, v5, v81, v53
  v_fma_f32     v54, v5, v82, v54
  v_fma_f32     v55, v5, v83, v55
.Ld256_macc_n:
  s_add_u32     s51, s51, 1
  s_cmp_lt_u32  s51, 8
  s_cbranch_scc1 .Ld256_macc

  ; Split-KV output mode (s5 > 1): write [m_sp, l_sp] header to dst_va + sp*1040, advance dst_va += 16,
  ; skip sinks, and set v15 = (l_sp > 0) ? 1.0f : 0.0f so the shared IFWHT epilogue writes unnormalized O_sp!
  s_cmp_gt_u32  s5, 1
  s_cbranch_scc0 .Ld256_no_split_out
  s_mov_b32     s49, 1040
  s_mul_i32     s47, s4, s49
  s_mul_hi_u32  s48, s4, s49
  s_add_u32     s18, s18, s47
  s_addc_u32    s19, s19, s48
  s_mov_b32     s46, s18
  s_mov_b32     s47, s19
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_saveexec_b32 s48, vcc_lo
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v6, s56
  v_mov_b32_e32 v7, s57
  global_store_b64 v4, v[6:7], s[46:47]
  s_mov_b32     exec_lo, s48
  s_add_u32     s18, s18, 16
  s_addc_u32    s19, s19, 0
  v_mov_b32_e32 v13, s57
  v_mov_b32_e32 v15, 0x3f800000
  v_cmp_lt_f32_e32 vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, 0, v15, vcc_lo
  s_branch      .Ld256_after_scale

.Ld256_no_split_out:
  ; Optional sink
  v_mov_b32_e32 v16, 0x3f800000
  s_cmp_eq_u32  s46, 0
  s_cbranch_scc1 .Ld256_sink_dn
  s_load_b32    s47, s[16:17], 0x0
  s_waitcnt     lgkmcnt(0)
  v_mov_b32_e32 v5, s47
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s48, s57, 0x7fffffff
  s_cmp_eq_u32  s48, 0
  s_cbranch_scc1 .Ld256_sink_only
  v_mov_b32_e32 v6, s56
  v_max_f32_e32 v7, v6, v5
  v_sub_f32_e32 v16, v6, v7
  v_exp_f32_e32 v16, v16
  v_sub_f32_e32 v8, v5, v7
  v_exp_f32_e32 v8, v8
  v_mov_b32_e32 v9, s57
  v_fma_f32     v9, v9, v16, v8
  v_readfirstlane_b32 s57, v9
  s_waitcnt_depctr depctr_va_sdst(0)
  s_branch      .Ld256_sink_dn
.Ld256_sink_only:
  s_mov_b32     s57, 0x3f800000
.Ld256_sink_dn:

  v_mov_b32_e32     v13, s57
  v_rcp_f32_e32     v15, v13
  v_mul_f32_e32     v15, v16, v15       ; final_inv_l
  v_cmp_lt_f32_e32  vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, 0, v15, vcc_lo

.Ld256_after_scale:

  ; If v_mode == 3 (F16), all V is in acc_exact (v48..v55)
  s_cmp_eq_u32  s43, 3
  s_cbranch_scc0 .Ld256_unrot
  v_mul_f32_e32 v48, v15, v48
  v_mul_f32_e32 v49, v15, v49
  v_mul_f32_e32 v50, v15, v50
  v_mul_f32_e32 v51, v15, v51
  v_mul_f32_e32 v52, v15, v52
  v_mul_f32_e32 v53, v15, v53
  v_mul_f32_e32 v54, v15, v54
  v_mul_f32_e32 v55, v15, v55
  global_store_b128 v2, v[48:51], s[18:19]
  v_add_nc_u32_e32  v3, 512, v2
  global_store_b128 v3, v[52:55], s[18:19]
  s_branch      .Ld256_done

.Ld256_unrot:
  ; Store merged rot -> 0x0000(b0), 0x0200(b1); jl -> 0x2000(b0), 0x2200(b1); exact -> 0x4000(b0), 0x4200(b1)
  ds_store_b128 v2, v[32:35]
  v_add_nc_u32_e32 v3, 512, v2
  ds_store_b128 v3, v[36:39]
  v_add_nc_u32_e32 v3, 0x2000, v2
  ds_store_b128 v3, v[40:43]
  v_add_nc_u32_e32 v3, 0x2200, v2
  ds_store_b128 v3, v[44:47]
  v_add_nc_u32_e32 v3, 0x4000, v2
  ds_store_b128 v3, v[48:51]
  v_add_nc_u32_e32 v3, 0x4200, v2
  ds_store_b128 v3, v[52:55]
  s_waitcnt     lgkmcnt(0)

  ; Loop blk = 0..1: optional JL adjoint + FWHT-128 unrotate + optional rot_m + add acc_exact + store
  s_mov_b32 s79, 0
.Ld256_ublk_lp:
  s_lshl_b32 s55, s79, 9                ; blk * 512
  s_cmp_eq_u32 s43, 0
  s_cbranch_scc1 .Ld256_uvfw

  ; JL adjoint on (0x2000 + blk*512)
  s_add_u32 s49, s55, 0x2000
  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Ld256_ujla_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Ld256_ujla_p:
  v_add_nc_u32_e32  v4, s54, v1
  v_lshrrev_b32_e32 v5, s52, v4
  v_and_b32_e32     v6, s53, v4
  v_lshlrev_b32_e32 v5, s52, v5
  v_lshlrev_b32_e32 v5, 1, v5
  v_add_nc_u32_e32  v5, v5, v6
  v_add_nc_u32_e32  v6, s51, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v6, 2, v6
  v_add_nc_u32_e32  v5, s49, v5
  v_add_nc_u32_e32  v6, s49, v6
  ds_load_b32       v7, v5
  ds_load_b32       v8, v6
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v9, v7, v8
  v_sub_f32_e32     v10, v7, v8
  ds_store_b32      v5, v9
  ds_store_b32      v6, v10
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s54, s54, 32
  s_cmp_lt_u32      s54, 64
  s_cbranch_scc1    .Ld256_ujla_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Ld256_ujla_s

  v_add_nc_u32_e32  v3, s55, v2
  ds_load_b128      v[32:35], v3
  v_add_nc_u32_e32  v4, 0x2000, v3
  ds_load_b128      v[40:43], v4
  v_lshrrev_b32_e32 v4, 3, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6050, v4      ; jl_m
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v4, 7, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshrrev_b32_e32 v5, v4, v5
  v_xor_b32_e32     v6, 0x80000000, v40
  v_and_b32_e32     v7, 1, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v40, v6, v40, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v41
  v_and_b32_e32     v7, 2, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v41, v6, v41, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v42
  v_and_b32_e32     v7, 4, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v42, v6, v42, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v43
  v_and_b32_e32     v7, 8, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v43, v6, v43, vcc_lo
  v_add_f32_e32     v32, v32, v40
  v_add_f32_e32     v33, v33, v41
  v_add_f32_e32     v34, v34, v42
  v_add_f32_e32     v35, v35, v43
  ds_store_b128     v3, v[32:35]
  s_waitcnt         lgkmcnt(0)

.Ld256_uvfw:
  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Ld256_uvfw_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Ld256_uvfw_p:
  v_add_nc_u32_e32  v4, s54, v1
  v_lshrrev_b32_e32 v5, s52, v4
  v_and_b32_e32     v6, s53, v4
  v_lshlrev_b32_e32 v5, s52, v5
  v_lshlrev_b32_e32 v5, 1, v5
  v_add_nc_u32_e32  v5, v5, v6
  v_add_nc_u32_e32  v6, s51, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v6, 2, v6
  v_add_nc_u32_e32  v5, s55, v5
  v_add_nc_u32_e32  v6, s55, v6
  ds_load_b32       v7, v5
  ds_load_b32       v8, v6
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v9, v7, v8
  v_sub_f32_e32     v10, v7, v8
  ds_store_b32      v5, v9
  ds_store_b32      v6, v10
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s54, s54, 32
  s_cmp_lt_u32      s54, 64
  s_cbranch_scc1    .Ld256_uvfw_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Ld256_uvfw_s

  v_mul_f32_e32     v14, 0x3db504f3, v15
  v_add_nc_u32_e32  v3, s55, v2
  ds_load_b128      v[32:35], v3
  v_add_nc_u32_e32  v4, 0x4000, v3
  ds_load_b128      v[48:51], v4
  v_lshrrev_b32_e32 v4, 3, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x6040, v4      ; rot_m
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v32, v14, v32
  v_mul_f32_e32     v33, v14, v33
  v_mul_f32_e32     v34, v14, v34
  v_mul_f32_e32     v35, v14, v35
  s_cmp_eq_u32      s43, 0
  s_cbranch_scc1    .Ld256_uadd_ex
  v_and_b32_e32     v4, 7, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshrrev_b32_e32 v5, v4, v5
  v_xor_b32_e32     v6, 0x80000000, v32
  v_and_b32_e32     v7, 1, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v32, v6, v32, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v33
  v_and_b32_e32     v7, 2, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v33, v6, v33, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v34
  v_and_b32_e32     v7, 4, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v34, v6, v34, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v35
  v_and_b32_e32     v7, 8, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v35, v6, v35, vcc_lo
.Ld256_uadd_ex:
  v_fma_f32         v32, v15, v48, v32
  v_fma_f32         v33, v15, v49, v33
  v_fma_f32         v34, v15, v50, v34
  v_fma_f32         v35, v15, v51, v35
  global_store_b128 v3, v[32:35], s[18:19]

  s_add_u32     s79, s79, 1
  s_cmp_lt_u32  s79, 2
  s_cbranch_scc1 .Ld256_ublk_lp

.Ld256_done:
  s_endpgm
.end_kernel
)ASM";

    // =============================================================================================
    // 1b. fattn_ggml_kv_reduce_f32 (WG = 32 = 1 Wave32, grid = (H_Q, B, 1))
    //     Uses ka_fattn_ggml_kv_reduce_t (64 B). Merges n_splits unnormalized partial outputs
    //     [m_sp, l_sp, 0, 0, O_sp[0..D-1]] for D in {128, 256}, applies optional sinks once,
    //     and writes final normalized dst_va!
    // =============================================================================================
    out += R"ASM(
.kernel fattn_ggml_kv_reduce_f32
  .workgroup_id x
  .workgroup_id y
  .vgprs 32
  .sgprs 48
  .lds 0
  .kernarg_size 64

  s_load_b128 s[8:11],  s[0:1], 0x00    ; split_va(8:9), sinks_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10    ; dst_va(12:13), H_Q(14), D(15)
  s_load_b128 s[16:19], s[0:1], 0x20    ; n_splits(16), slot_bytes(17), dst_nb1(18), dst_nb3(19)
  s_load_b128 s[20:23], s[0:1], 0x30    ; sinks_nb0(20), sinks_nb1(21), sinks_ne1(22), pad0(23)
  s_waitcnt   lgkmcnt(0)

  s_cmp_ge_u32 s2, s14
  s_cbranch_scc1 .Lkvred_done

  v_and_b32_e32     v1, 31, v0          ; lane (0..31)
  v_lshlrev_b32_e32 v2, 4, v1           ; lane * 16 (block 0)
  v_add_nc_u32_e32  v3, 512, v2         ; 512 + lane * 16 (block 1)

  ; Advance dst_va by h_q * dst_nb1 + b * dst_nb3
  s_mul_i32    s24, s2, s18
  s_mul_hi_u32 s25, s2, s18
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  ; Advance split_va by (b * H_Q + h_q) * (n_splits * slot_bytes)
  s_mul_i32    s24, s3, s14
  s_add_u32    s24, s24, s2
  s_mul_i32    s25, s16, s17
  s_mul_i32    s26, s24, s25
  s_mul_hi_u32 s27, s24, s25
  s_add_u32    s8, s8, s26
  s_addc_u32   s9, s9, s27

  ; Advance sinks_va if non-null -> s28 = has_sinks
  s_or_b32     s28, s10, s11
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lkvred_nosink_ptr
  s_mov_b32    s24, s3
.Lkvred_s1:
  s_cmp_ge_u32 s24, s22
  s_cbranch_scc0 .Lkvred_s1d
  s_sub_u32    s24, s24, s22
  s_branch     .Lkvred_s1
.Lkvred_s1d:
  s_mul_i32    s26, s2, s20
  s_mul_hi_u32 s27, s2, s20
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_mul_i32    s26, s24, s21
  s_mul_hi_u32 s27, s24, s21
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
.Lkvred_nosink_ptr:

  ; Pass 1: find m_global (v25) across non-empty splits using vector-L2 coherent global_load_b64
  ; (avoids stale Scalar K$ reads when split_va reuses the scratch BO across layers/tokens).
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0xff800000
  v_mov_b32_e32 v26, 0
  s_mov_b32     s32, s8
  s_mov_b32     s33, s9
  s_mov_b32     s29, 0
.Lkvred_p1:
  s_cmp_lt_u32  s29, s16
  s_cbranch_scc0 .Lkvred_p1_dn
  global_load_b64 v[4:5], v24, s[32:33]
  s_waitcnt     vmcnt(0)
  v_and_b32_e32 v6, 0x7fffffff, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_max_f32_e32 v7, v25, v4
  v_cndmask_b32_e32 v25, v25, v7, vcc_lo
  s_add_u32     s32, s32, s17
  s_addc_u32    s33, s33, 0
  s_add_u32     s29, s29, 1
  s_branch      .Lkvred_p1
.Lkvred_p1_dn:

  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 0
  v_mov_b32_e32 v23, 0

  ; Pass 2: accumulate rescaled O_sp and l_sp (coherent global_load_b64)
  s_mov_b32     s32, s8
  s_mov_b32     s33, s9
  s_mov_b32     s29, 0
.Lkvred_p2:
  s_cmp_lt_u32  s29, s16
  s_cbranch_scc0 .Lkvred_p2_dn
  global_load_b64 v[4:5], v24, s[32:33]
  s_waitcnt     vmcnt(0)
  v_and_b32_e32 v6, 0x7fffffff, v5
  v_readfirstlane_b32 s26, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32  s26, 0
  s_cbranch_scc1 .Lkvred_p2_n
  v_sub_f32_e32 v4, v4, v25
  v_exp_f32_e32 v4, v4
  v_fma_f32     v26, v4, v5, v26
  global_load_b128 v[8:11], v2, s[32:33] offset:16
  s_cmp_eq_u32  s15, 256
  s_cbranch_scc0 .Lkvred_p2_w
  global_load_b128 v[12:15], v3, s[32:33] offset:16
.Lkvred_p2_w:
  s_waitcnt     vmcnt(0)
  v_fma_f32     v16, v4, v8,  v16
  v_fma_f32     v17, v4, v9,  v17
  v_fma_f32     v18, v4, v10, v18
  v_fma_f32     v19, v4, v11, v19
  s_cmp_eq_u32  s15, 256
  s_cbranch_scc0 .Lkvred_p2_n
  v_fma_f32     v20, v4, v12, v20
  v_fma_f32     v21, v4, v13, v21
  v_fma_f32     v22, v4, v14, v22
  v_fma_f32     v23, v4, v15, v23
.Lkvred_p2_n:
  s_add_u32     s32, s32, s17
  s_addc_u32    s33, s33, 0
  s_add_u32     s29, s29, 1
  s_branch      .Lkvred_p2
.Lkvred_p2_dn:

  ; Optional sink
  v_mov_b32_e32 v7, 0x3f800000
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc1 .Lkvred_sink_dn
  s_load_b32    s24, s[10:11], 0x0
  s_waitcnt     lgkmcnt(0)
  v_mov_b32_e32 v5, s24
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  v_and_b32_e32 v6, 0x7fffffff, v26
  v_readfirstlane_b32 s26, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32  s26, 0
  s_cbranch_scc1 .Lkvred_sink_only
  v_max_f32_e32 v8, v25, v5
  v_sub_f32_e32 v7, v25, v8
  v_exp_f32_e32 v7, v7
  v_sub_f32_e32 v9, v5, v8
  v_exp_f32_e32 v9, v9
  v_fma_f32     v26, v26, v7, v9
  s_branch      .Lkvred_sink_dn
.Lkvred_sink_only:
  v_mov_b32_e32 v26, 0x3f800000
.Lkvred_sink_dn:

  v_rcp_f32_e32     v11, v26
  v_mul_f32_e32     v11, v7, v11
  v_cmp_lt_f32_e32  vcc_lo, 0, v26
  v_cndmask_b32_e32 v11, 0, v11, vcc_lo

  v_mul_f32_e32 v16, v11, v16
  v_mul_f32_e32 v17, v11, v17
  v_mul_f32_e32 v18, v11, v18
  v_mul_f32_e32 v19, v11, v19
  global_store_b128 v2, v[16:19], s[12:13]
  s_cmp_eq_u32  s15, 256
  s_cbranch_scc0 .Lkvred_done
  v_mul_f32_e32 v20, v11, v20
  v_mul_f32_e32 v21, v11, v21
  v_mul_f32_e32 v22, v11, v22
  v_mul_f32_e32 v23, v11, v23
  global_store_b128 v3, v[20:23], s[12:13]

.Lkvred_done:
  s_endpgm
.end_kernel
)ASM";

    // =============================================================================================
    // 2. kv_2kb_encode_rows_f32 (WG = 32, grid = (n_lat_blocks, n_tok, n_stream))
    //    Direct GPU GGML_OP_KV_2KB_ENCODE: encodes 32 floats -> 18-byte Q4_0 block at cell = idx[t,s]
    // =============================================================================================
    out += R"ASM(
.kernel kv_2kb_encode_rows_f32
  .workgroup_id x
  .workgroup_id y
  .workgroup_id z
  .vgprs 24
  .sgprs 48
  .lds 0
  .kernarg_size 56

  s_load_b128 s[8:11],  s[0:1], 0x00    ; z_va(8:9), idx_va(10:11)
  s_load_b64  s[12:13], s[0:1], 0x10    ; dst_va(12:13)
  s_load_b128 s[16:19], s[0:1], 0x18    ; z_nb1(16), z_nb2(17), idx_nb0(18), idx_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x28    ; dst_nb1(20), dst_nb2(21), n_cells(22), idx_ne1(23)
  s_waitcnt   lgkmcnt(0)

  ; s_idx = s4 % idx_ne1 -> s24
  s_mov_b32 s24, s4
.Lk2er_mod:
  s_cmp_ge_u32 s24, s23
  s_cbranch_scc0 .Lk2er_mod_dn
  s_sub_u32 s24, s24, s23
  s_branch  .Lk2er_mod
.Lk2er_mod_dn:

  ; Load cell = idx[s3, s24]
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s10, s10, s25
  s_addc_u32   s11, s11, s26
  s_mul_i32    s25, s3, s18
  s_mul_hi_u32 s26, s3, s18
  s_add_u32    s10, s10, s25
  s_addc_u32   s11, s11, s26
  s_load_b32   s27, s[10:11], 0x0       ; low 32 bits of cell
  s_cmp_eq_u32 s18, 8
  s_cbranch_scc0 .Lk2er_i32
  s_load_b32   s28, s[10:11], 0x4       ; high 32 bits of I64 cell
  s_waitcnt    lgkmcnt(0)
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc0 .Lk2er_done
  s_branch     .Lk2er_chk
.Lk2er_i32:
  s_waitcnt    lgkmcnt(0)
.Lk2er_chk:
  s_cmp_ge_u32 s27, s22
  s_cbranch_scc1 .Lk2er_done

  ; z_ptr = z_va + s4*z_nb2 + s3*z_nb1 + s2*128 -> s[8:9]
  s_mul_i32    s25, s4, s17
  s_mul_hi_u32 s26, s4, s17
  s_add_u32    s8, s8, s25
  s_addc_u32   s9, s9, s26
  s_mul_i32    s25, s3, s16
  s_mul_hi_u32 s26, s3, s16
  s_add_u32    s8, s8, s25
  s_addc_u32   s9, s9, s26
  s_lshl_b32   s25, s2, 7
  s_lshr_b32   s26, s2, 25
  s_add_u32    s8, s8, s25
  s_addc_u32   s9, s9, s26

  ; dst_ptr = dst_va + s4*dst_nb2 + cell*dst_nb1 + s2*18 -> s[12:13]
  s_mul_i32    s25, s4, s21
  s_mul_hi_u32 s26, s4, s21
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26
  s_mul_i32    s25, s27, s20
  s_mul_hi_u32 s26, s27, s20
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26
  s_mul_i32    s25, s2, 18
  s_mul_hi_u32 s26, s2, 18
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26

  v_lshlrev_b32_e32 v1, 2, v0
  global_load_b32   v2, v1, s[8:9]
  s_waitcnt         vmcnt(0)

  ; Wave32 max(|v2|) -> v3
  v_and_b32_e32     v3, 0x7fffffff, v2
  ds_swizzle_b32    v4, v3 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x201f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x101f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x081f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4

  v_mul_f32_e32     v3, 0x3e124925, v3  ; d = amax / 7.0f
  v_cvt_f16_f32_e32 v4, v3              ; hd
  v_and_b32_e32     v4, 0xffff, v4
  v_cvt_f32_f16_e32 v5, v4              ; rd

  ; Lane 0 writes 16-bit scale at dst_ptr + 0
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s30, vcc_lo
  v_mov_b32_e32     v6, 0
  global_store_b16  v6, v4, s[12:13]
  s_mov_b32         exec_lo, s30

  ; inv_d = (rd > 1e-30f) ? 1/rd : 0
  v_rcp_f32_e32     v6, v5
  v_cmp_lt_f32_e32  vcc_lo, 0x0da24260, v5
  v_cndmask_b32_e32 v6, 0, v6, vcc_lo

  v_mul_f32_e32     v7, v2, v6
  v_rndne_f32_e32   v7, v7
  v_add_f32_e32     v7, 0x41000000, v7  ; + 8.0f
  v_max_f32_e32     v7, 0, v7
  v_min_f32_e32     v7, 0x41700000, v7  ; 15.0f
  v_cvt_u32_f32_e32 v8, v7

  ; Swizzle lane+16 into lane 0..15 and pack 2 nibbles/byte
  ds_swizzle_b32    v9, v8 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_lshlrev_b32_e32 v9, 4, v9
  v_or_b32_e32      v8, v8, v9
  v_cmp_gt_u32_e32  vcc_lo, 16, v0
  s_and_saveexec_b32 s30, vcc_lo
  v_add_nc_u32_e32  v10, 2, v0
  global_store_b8   v10, v8, s[12:13]
  s_mov_b32         exec_lo, s30

.Lk2er_done:
  s_endpgm
.end_kernel
)ASM";

    // =============================================================================================
    // 2b. set_rows_q8_0_f32 (WG = 32, grid = (n_q8_blocks, n_tok, n_stream))
    //     Uses ka_kv_2kb_encode_rows_t (56 B). Direct GPU GGML_OP_SET_ROWS for F32 -> Q8_0
    //     (34-byte blocks: fp16 d + 32x int8 qs) with vector-L2 coherent index loads.
    // =============================================================================================
    out += R"ASM(
.kernel set_rows_q8_0_f32
  .workgroup_id x
  .workgroup_id y
  .workgroup_id z
  .vgprs 16
  .sgprs 48
  .lds 0
  .kernarg_size 56

  s_load_b128 s[8:11],  s[0:1], 0x00    ; src0_va(8:9), idx_va(10:11)
  s_load_b64  s[12:13], s[0:1], 0x10    ; dst_va(12:13)
  s_load_b128 s[16:19], s[0:1], 0x18    ; src0_nb1(16), src0_nb2(17), idx_nb0(18), idx_nb1(19)
  s_load_b128 s[20:23], s[0:1], 0x28    ; dst_nb1(20), dst_nb2(21), n_cells(22), idx_ne1(23)
  s_waitcnt   lgkmcnt(0)

  ; s_idx = s4 % idx_ne1 -> s24
  s_mov_b32 s24, s4
.Lsrq8_mod:
  s_cmp_ge_u32 s24, s23
  s_cbranch_scc0 .Lsrq8_mod_dn
  s_sub_u32 s24, s24, s23
  s_branch  .Lsrq8_mod
.Lsrq8_mod_dn:

  ; Load cell = idx[s3, s24] via vector-L2 coherent global_load_b32
  s_mul_i32    s25, s24, s19
  s_mul_hi_u32 s26, s24, s19
  s_add_u32    s10, s10, s25
  s_addc_u32   s11, s11, s26
  s_mul_i32    s25, s3, s18
  s_mul_hi_u32 s26, s3, s18
  s_add_u32    s10, s10, s25
  s_addc_u32   s11, s11, s26
  v_mov_b32_e32 v1, 0
  global_load_b32 v2, v1, s[10:11]
  s_cmp_eq_u32 s18, 8
  s_cbranch_scc0 .Lsrq8_i32
  v_mov_b32_e32 v3, 4
  global_load_b32 v4, v3, s[10:11]
  s_waitcnt    vmcnt(0)
  v_readfirstlane_b32 s27, v2
  v_readfirstlane_b32 s28, v4
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc0 .Lsrq8_done
  s_branch     .Lsrq8_chk
.Lsrq8_i32:
  s_waitcnt    vmcnt(0)
  v_readfirstlane_b32 s27, v2
  s_waitcnt_depctr depctr_va_sdst(0)
.Lsrq8_chk:
  s_cmp_ge_u32 s27, s22
  s_cbranch_scc1 .Lsrq8_done

  ; src0_ptr = src0_va + s4*src0_nb2 + s3*src0_nb1 + s2*128 -> s[8:9]
  s_mul_i32    s25, s4, s17
  s_mul_hi_u32 s26, s4, s17
  s_add_u32    s8, s8, s25
  s_addc_u32   s9, s9, s26
  s_mul_i32    s25, s3, s16
  s_mul_hi_u32 s26, s3, s16
  s_add_u32    s8, s8, s25
  s_addc_u32   s9, s9, s26
  s_lshl_b32   s25, s2, 7
  s_lshr_b32   s26, s2, 25
  s_add_u32    s8, s8, s25
  s_addc_u32   s9, s9, s26

  ; dst_ptr = dst_va + s4*dst_nb2 + cell*dst_nb1 + s2*34 -> s[12:13]
  s_mul_i32    s25, s4, s21
  s_mul_hi_u32 s26, s4, s21
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26
  s_mul_i32    s25, s27, s20
  s_mul_hi_u32 s26, s27, s20
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26
  s_mul_i32    s25, s2, 34
  s_mul_hi_u32 s26, s2, 34
  s_add_u32    s12, s12, s25
  s_addc_u32   s13, s13, s26

  v_lshlrev_b32_e32 v1, 2, v0
  global_load_b32   v2, v1, s[8:9]
  s_waitcnt         vmcnt(0)

  ; Wave32 max(|v2|) -> v3
  v_and_b32_e32     v3, 0x7fffffff, v2
  ds_swizzle_b32    v4, v3 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x201f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x101f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x081f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4
  ds_swizzle_b32    v4, v3 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_max_f32_e32     v3, v3, v4

  v_mul_f32_e32     v3, 0x3c010204, v3  ; d = amax / 127.0f
  v_cvt_f16_f32_e32 v4, v3              ; hd
  v_and_b32_e32     v4, 0xffff, v4
  v_cvt_f32_f16_e32 v5, v4              ; rd

  ; Lane 0 writes 16-bit fp16 scale at dst_ptr + 0
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s30, vcc_lo
  v_mov_b32_e32     v6, 0
  global_store_b16  v6, v4, s[12:13]
  s_mov_b32         exec_lo, s30

  ; inv_d = (rd > 1e-30f) ? 1/rd : 0
  v_rcp_f32_e32     v6, v5
  v_cmp_lt_f32_e32  vcc_lo, 0x0da24260, v5
  v_cndmask_b32_e32 v6, 0, v6, vcc_lo

  v_mul_f32_e32     v7, v2, v6
  v_rndne_f32_e32   v7, v7
  v_max_f32_e32     v7, 0xc2fe0000, v7  ; -127.0f
  v_min_f32_e32     v7, 0x42fe0000, v7  ; +127.0f
  v_cvt_i32_f32_e32 v8, v7
  v_add_nc_u32_e32  v9, 2, v0
  global_store_b8   v9, v8, s[12:13]

.Lsrq8_done:
  s_endpgm
.end_kernel
)ASM";

    // =============================================================================================
    // 3. fattn_ggml_2kb_f32 (WG = 64 = 2 Wave32s, grid = (H_Q, N_Q, B))
    //    Graph-native GGML_OP_KV_2KB_ATTN (both prefill N_Q>=1 & decode N_Q==1!)
    //    LDS (51264 B, supports d_head <= 256, slice_blocks <= 128 -> d_slice <= 4096):
    //      0x0000..0x3fff : q_code[4096]      (16384 B)
    //      0x4000..0x7fff : z_code_w0[4096]   (16384 B)
    //      0x8000..0xbfff : z_code_w1[4096]   (16384 B)
    //      0xc000..0xc3ff : acc_ex_w0[256]    ( 1024 B)
    //      0xc400..0xc7ff : acc_ex_w1[256]    ( 1024 B)
    //      0xc800..0xc81f : m_wave[2], l_wave[2]
    // =============================================================================================
    out += R"ASM(
.kernel fattn_ggml_2kb_f32
  .workgroup_id x
  .workgroup_id y
  .workgroup_id z
  .vgprs 48
  .sgprs 96
  .lds 51264
  .kernarg_size 216

  s_load_b128 s[8:11],  s[0:1], 0x00    ; q_va(8:9), codes_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10    ; wk_va(12:13), wv_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x20    ; k_exact_va(16:17), v_exact_va(18:19)
  s_load_b128 s[20:23], s[0:1], 0x30    ; exact_map_va(20:21), mask_va(22:23)
  s_load_b128 s[24:27], s[0:1], 0x40    ; sinks_va(24:25), dst_va(26:27)
  s_load_b128 s[28:31], s[0:1], 0x50    ; N_KV(28), d_head(29), n_lat_blocks(30), slice_block_off(31)
  s_load_b128 s[32:35], s[0:1], 0x60    ; slice_blocks(32), gqa(33), scale_log2e(34), q_nb1(35)
  s_load_b128 s[36:39], s[0:1], 0x70    ; q_nb2(36), q_nb3(37), codes_nb1(38), codes_nb2(39)
  s_load_b128 s[40:43], s[0:1], 0x80    ; wk_nb2(40), wv_nb2(41), k_ex_nb1(42), k_ex_nb2(43)
  s_load_b128 s[44:47], s[0:1], 0x90    ; v_ex_nb1(44), v_ex_nb2(45), m_nb1(46), m_nb2(47)
  s_load_b128 s[48:51], s[0:1], 0xa0    ; m_ne2(48), dst_nb1(49), dst_nb2(50), dst_nb3(51)
  s_load_b128 s[52:55], s[0:1], 0xb0    ; emap_nb1(52), emap_ne1(53), k_ex_nb3(54), v_ex_nb3(55)
  s_load_b128 s[56:59], s[0:1], 0xc0    ; m_nb3(56), m_ne3(57), sinks_nb0(58), sinks_nb1(59)
  s_load_b64  s[60:61], s[0:1], 0xd0    ; sinks_ne1(60), codes_ne2(61)
  s_waitcnt   lgkmcnt(0)

  ; s2 = h_q, s3 = iq1, s4 = batch
  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s62, v1           ; wave_id (0 or 1)
  v_and_b32_e32     v1, 31, v0          ; lane (0..31)

  ; h_kv = h_q / gqa -> s63
  s_mov_b32 s63, 0
  s_mov_b32 s64, s2
.Lg2k_div:
  s_cmp_ge_u32 s64, s33
  s_cbranch_scc0 .Lg2k_div_dn
  s_sub_u32 s64, s64, s33
  s_add_u32 s63, s63, 1
  s_branch  .Lg2k_div
.Lg2k_div_dn:

  ; Advance Q -> q_va + iq1*q_nb1 + h_q*q_nb2 + batch*q_nb3
  s_mul_i32    s64, s3, s35
  s_mul_hi_u32 s65, s3, s35
  s_add_u32    s8, s8, s64
  s_addc_u32   s9, s9, s65
  s_mul_i32    s64, s2, s36
  s_mul_hi_u32 s65, s2, s36
  s_add_u32    s8, s8, s64
  s_addc_u32   s9, s9, s65
  s_mul_i32    s64, s4, s37
  s_mul_hi_u32 s65, s4, s37
  s_add_u32    s8, s8, s64
  s_addc_u32   s9, s9, s65

  ; Advance codes -> codes_va + (batch % codes_ne2)*codes_nb2
  s_mov_b32    s64, s4
.Lg2k_cmod:
  s_cmp_ge_u32 s64, s61
  s_cbranch_scc0 .Lg2k_cmod_dn
  s_sub_u32    s64, s64, s61
  s_branch     .Lg2k_cmod
.Lg2k_cmod_dn:
  s_mul_i32    s65, s64, s39
  s_mul_hi_u32 s66, s64, s39
  s_add_u32    s10, s10, s65
  s_addc_u32   s11, s11, s66

  ; Advance wk, wv by h_kv * nb2
  s_mul_i32    s64, s63, s40
  s_mul_hi_u32 s65, s63, s40
  s_add_u32    s12, s12, s64
  s_addc_u32   s13, s13, s65
  s_mul_i32    s64, s63, s41
  s_mul_hi_u32 s65, s63, s41
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65

  ; Advance dst -> dst_va + h_q*dst_nb1 + iq1*dst_nb2 + batch*dst_nb3
  s_mul_i32    s64, s2, s49
  s_mul_hi_u32 s65, s2, s49
  s_add_u32    s26, s26, s64
  s_addc_u32   s27, s27, s65
  s_mul_i32    s64, s3, s50
  s_mul_hi_u32 s65, s3, s50
  s_add_u32    s26, s26, s64
  s_addc_u32   s27, s27, s65
  s_mul_i32    s64, s4, s51
  s_mul_hi_u32 s65, s4, s51
  s_add_u32    s26, s26, s64
  s_addc_u32   s27, s27, s65

  ; has_exact -> s66; advance k_exact, v_exact, exact_map
  s_mov_b32    s66, 0
  s_or_b32     s64, s16, s17
  s_cmp_eq_u32 s64, 0
  s_cbranch_scc1 .Lg2k_ex_dn
  s_or_b32     s64, s18, s19
  s_cmp_eq_u32 s64, 0
  s_cbranch_scc1 .Lg2k_ex_dn
  s_or_b32     s64, s20, s21
  s_cmp_eq_u32 s64, 0
  s_cbranch_scc1 .Lg2k_ex_dn
  s_mov_b32    s66, 1
  s_mul_i32    s64, s63, s43
  s_mul_hi_u32 s65, s63, s43
  s_add_u32    s16, s16, s64
  s_addc_u32   s17, s17, s65
  s_mul_i32    s64, s4, s54
  s_mul_hi_u32 s65, s4, s54
  s_add_u32    s16, s16, s64
  s_addc_u32   s17, s17, s65
  s_mul_i32    s64, s63, s45
  s_mul_hi_u32 s65, s63, s45
  s_add_u32    s18, s18, s64
  s_addc_u32   s19, s19, s65
  s_mul_i32    s64, s4, s55
  s_mul_hi_u32 s65, s4, s55
  s_add_u32    s18, s18, s64
  s_addc_u32   s19, s19, s65
  s_mov_b32    s64, s4
.Lg2k_emod:
  s_cmp_ge_u32 s64, s53
  s_cbranch_scc0 .Lg2k_emod_dn
  s_sub_u32    s64, s64, s53
  s_branch     .Lg2k_emod
.Lg2k_emod_dn:
  s_mul_i32    s65, s64, s52
  s_mul_hi_u32 s67, s64, s52
  s_add_u32    s20, s20, s65
  s_addc_u32   s21, s21, s67
.Lg2k_ex_dn:

  ; has_mask -> s67; advance mask_va + iq1*m_nb1 + (h_q%m_ne2)*m_nb2 + (batch%m_ne3)*m_nb3
  s_or_b32     s67, s22, s23
  s_cmp_eq_u32 s67, 0
  s_cbranch_scc1 .Lg2k_m_dn
  s_mul_i32    s64, s3, s46
  s_mul_hi_u32 s65, s3, s46
  s_add_u32    s22, s22, s64
  s_addc_u32   s23, s23, s65
  s_mov_b32    s64, s2
.Lg2k_m2:
  s_cmp_ge_u32 s64, s48
  s_cbranch_scc0 .Lg2k_m2_dn
  s_sub_u32    s64, s64, s48
  s_branch     .Lg2k_m2
.Lg2k_m2_dn:
  s_mul_i32    s65, s64, s47
  s_mul_hi_u32 s68, s64, s47
  s_add_u32    s22, s22, s65
  s_addc_u32   s23, s23, s68
  s_mov_b32    s64, s4
.Lg2k_m3:
  s_cmp_ge_u32 s64, s57
  s_cbranch_scc0 .Lg2k_m3_dn
  s_sub_u32    s64, s64, s57
  s_branch     .Lg2k_m3
.Lg2k_m3_dn:
  s_mul_i32    s65, s64, s56
  s_mul_hi_u32 s68, s64, s56
  s_add_u32    s22, s22, s65
  s_addc_u32   s23, s23, s68
.Lg2k_m_dn:

  ; has_sinks -> s68; advance sinks_va + h_q*sinks_nb0 + (iq1%sinks_ne1)*sinks_nb1
  s_or_b32     s68, s24, s25
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lg2k_sk_dn
  s_mov_b32    s64, s3
.Lg2k_s1:
  s_cmp_ge_u32 s64, s60
  s_cbranch_scc0 .Lg2k_s1_dn
  s_sub_u32    s64, s64, s60
  s_branch     .Lg2k_s1
.Lg2k_s1_dn:
  s_mul_i32    s65, s2, s58
  s_mul_hi_u32 s69, s2, s58
  s_add_u32    s24, s24, s65
  s_addc_u32   s25, s25, s69
  s_mul_i32    s65, s64, s59
  s_mul_hi_u32 s69, s64, s59
  s_add_u32    s24, s24, s65
  s_addc_u32   s25, s25, s69
.Lg2k_sk_dn:

  ; d_slice = slice_blocks * 32 -> s69
  s_lshl_b32   s69, s32, 5

  ; 1) Collaboratively fold Q into q_code[0..d_slice-1] in LDS 0x0000 (64 threads)
  ;    And zero z_code_w0 (0x4000), z_code_w1 (0x8000), acc_ex_w0 (0xc000), acc_ex_w1 (0xc400)
  v_mov_b32_e32 v2, v0                  ; j = tid
.Lg2k_qc_lp:
  v_cmp_gt_u32_e32 vcc_lo, s69, v2
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_qc_dn
  v_mov_b32_e32    v3, 0                ; acc
  s_mov_b32        s70, 0               ; d = 0..d_head-1
.Lg2k_qc_d:
  s_lshl_b32       s71, s70, 2
  s_load_b32       s72, s[8:9], s71     ; q[d]
  s_waitcnt        lgkmcnt(0)
  s_mul_i32        s73, s70, s69        ; d * d_slice
  v_add_nc_u32_e32 v4, s73, v2
  v_lshlrev_b32_e32 v4, 2, v4
  v_cmp_gt_u32_e32 vcc_lo, s69, v2
  s_and_saveexec_b32 s74, vcc_lo
  global_load_b32  v5, v4, s[12:13]     ; wk[d, j]
  s_waitcnt        vmcnt(0)
  v_fma_f32        v3, s72, v5, v3
  s_mov_b32        exec_lo, s74
  s_add_u32        s70, s70, 1
  s_cmp_lt_u32     s70, s29
  s_cbranch_scc1   .Lg2k_qc_d

  v_cmp_gt_u32_e32 vcc_lo, s69, v2
  s_and_saveexec_b32 s74, vcc_lo
  v_lshlrev_b32_e32 v4, 2, v2
  ds_store_b32     v4, v3
  v_mov_b32_e32    v6, 0
  v_add_nc_u32_e32 v5, 0x4000, v4
  ds_store_b32     v5, v6
  v_add_nc_u32_e32 v5, 0x8000, v4
  ds_store_b32     v5, v6
  s_mov_b32        exec_lo, s74
  v_add_nc_u32_e32 v2, 64, v2
  s_branch         .Lg2k_qc_lp
.Lg2k_qc_dn:

  ; Zero acc_ex_w0 (0xc000) & acc_ex_w1 (0xc400)
  v_mov_b32_e32 v2, v0
  v_mov_b32_e32 v6, 0
.Lg2k_zex_lp:
  v_cmp_gt_u32_e32 vcc_lo, s29, v2
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_zex_dn
  s_and_saveexec_b32 s74, vcc_lo
  v_lshlrev_b32_e32 v4, 2, v2
  v_add_nc_u32_e32 v5, 0xc000, v4
  ds_store_b32     v5, v6
  v_add_nc_u32_e32 v5, 0xc400, v4
  ds_store_b32     v5, v6
  s_mov_b32        exec_lo, s74
  v_add_nc_u32_e32 v2, 64, v2
  s_branch         .Lg2k_zex_lp
.Lg2k_zex_dn:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 2) Split-KV across 2 Wave32s: z_base = wave==0 ? 0x4000 : 0x8000 (s70), ex_base = wave==0 ? 0xc000 : 0xc400 (s71)
  s_mov_b32     s70, 0x4000
  s_mov_b32     s71, 0xc000
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32  s62, 0
  s_cbranch_scc1 .Lg2k_wbase_dn
  s_mov_b32     s70, 0x8000
  s_mov_b32     s71, 0xc400
.Lg2k_wbase_dn:

  s_mov_b32     s72, 0xff800000         ; m_max
  s_mov_b32     s73, 0                  ; l_sum

  ; chunk = (N_KV + 1) >> 1; t = wave*chunk; t_end = min(t+chunk, N_KV)
  s_add_u32     s74, s28, 1
  s_lshr_b32    s74, s74, 1
  s_mul_i32     s75, s62, s74           ; t
  s_add_u32     s76, s75, s74           ; t_end
  s_min_u32     s76, s76, s28

.Lg2k_kv_lp:
  s_cmp_lt_u32  s75, s76
  s_cbranch_scc0 .Lg2k_kv_done

  ; Optional mask check at mask_va + t*2
  s_mov_b32     s77, 0
  s_cmp_eq_u32  s67, 0
  s_cbranch_scc1 .Lg2k_exchk
  s_lshl_b32    s78, s75, 1
  v_mov_b32_e32 v10, s78
  global_load_u16 v11, v10, s[22:23]
  s_waitcnt     vmcnt(0)
  v_readfirstlane_b32 s77, v11
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32  s77, 0xfc00
  s_cbranch_scc1 .Lg2k_kv_next

.Lg2k_exchk:
  s_mov_b32     s78, 0xffffffff         ; slot = -1
  s_cmp_eq_u32  s66, 0
  s_cbranch_scc1 .Lg2k_do_code
  s_lshl_b32    s79, s75, 2
  s_lshr_b32    s80, s75, 30
  s_add_u32     s82, s20, s79
  s_addc_u32    s83, s21, s80
  s_load_b32    s78, s[82:83], 0x0
  s_waitcnt     lgkmcnt(0)
  s_cmp_lt_i32  s78, 0
  s_cbranch_scc1 .Lg2k_do_code

  ; --- Exact FP16 token dot <q, k_exact[slot]> ---
  s_mul_i32     s79, s78, s42           ; slot * k_ex_nb1
  s_mul_hi_u32  s80, s78, s42
  s_add_u32     s82, s16, s79
  s_addc_u32    s83, s17, s80
  v_mov_b32_e32 v2, 0                   ; partial dot
  v_mov_b32_e32 v3, v1                  ; d = lane
.Lg2k_ex_dot:
  v_cmp_gt_u32_e32 vcc_lo, s29, v3
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_ex_dot_dn
  s_and_saveexec_b32 s79, vcc_lo
  v_lshlrev_b32_e32 v4, 2, v3
  global_load_b32   v5, v4, s[8:9]
  v_lshlrev_b32_e32 v4, 1, v3
  global_load_u16   v6, v4, s[82:83]
  s_waitcnt         vmcnt(0)
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32         v2, v5, v6, v2
  s_mov_b32         exec_lo, s79
  v_add_nc_u32_e32  v3, 32, v3
  s_branch          .Lg2k_ex_dot
.Lg2k_ex_dot_dn:
  ds_swizzle_b32 v4, v2 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  s_branch       .Lg2k_sm

  ; --- Compressed INT4 code-space dot ---
.Lg2k_do_code:
  s_mul_i32     s79, s75, s38           ; t * codes_nb1
  s_mul_hi_u32  s80, s75, s38
  s_add_u32     s82, s10, s79
  s_addc_u32    s83, s11, s80           ; ct ptr
  v_mov_b32_e32 v2, 0                   ; partial dot
  s_mov_b32     s79, 0                  ; sb = 0..slice_blocks-1
.Lg2k_cd_lp:
  ; cb = (slice_block_off + sb) % n_lat_blocks -> s80
  s_add_u32     s80, s31, s79
.Lg2k_cb_mod:
  s_cmp_ge_u32  s80, s30
  s_cbranch_scc0 .Lg2k_cb_ok
  s_sub_u32     s80, s80, s30
  s_branch      .Lg2k_cb_mod
.Lg2k_cb_ok:
  s_mul_i32     s81, s80, 18            ; cb * 18
  v_mov_b32_e32 v3, s81
  global_load_u16 v4, v3, s[82:83]      ; scale f16
  v_and_b32_e32 v5, 15, v1              ; k = lane & 15
  v_add_nc_u32_e32 v6, 2, v5
  v_add_nc_u32_e32 v6, s81, v6
  global_load_u8 v7, v6, s[82:83]       ; packed byte (lo=lane<16, hi=lane>=16)
  ; q_code[sb*32 + lane] from LDS 0x0000
  s_lshl_b32    s84, s79, 7             ; sb * 128 bytes
  v_lshlrev_b32_e32 v8, 2, v1
  v_add_nc_u32_e32 v8, s84, v8
  ds_load_b32   v9, v8
  s_waitcnt     vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v4, v4              ; sc
  v_lshrrev_b32_e32 v10, 4, v1          ; 0 for lane<16, 1 for lane>=16
  v_lshlrev_b32_e32 v10, 2, v10         ; 0 or 4
  v_lshrrev_b32_e32 v7, v10, v7
  v_and_b32_e32 v7, 15, v7
  v_cvt_f32_u32_e32 v7, v7
  v_add_f32_e32 v7, 0xc1000000, v7      ; q - 8.0f
  v_mul_f32_e32 v7, v7, v4              ; val = (q-8)*sc
  v_fma_f32     v2, v9, v7, v2
  s_add_u32     s79, s79, 1
  s_cmp_lt_u32  s79, s32
  s_cbranch_scc1 .Lg2k_cd_lp

  ds_swizzle_b32 v4, v2 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4
  ds_swizzle_b32 v4, v2 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v2, v2, v4

.Lg2k_sm:
  v_mul_f32_e32  v2, s34, v2            ; dot * scale_log2e
  v_mov_b32_e32  v3, s77
  v_cvt_f32_f16_e32 v3, v3
  v_fma_f32      v2, 0x3fb8aa3b, v3, v2

  v_cmp_gt_f32_e32 vcc_lo, 0xf1000000, v2
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Lg2k_kv_next

  ; Online softmax update
  v_mov_b32_e32  v4, s72
  s_and_b32      s79, s73, 0x7fffffff
  s_cmp_eq_u32   s79, 0
  s_cbranch_scc1 .Lg2k_sm_first
  v_max_f32_e32  v5, v4, v2
  v_cmp_lt_f32_e32 vcc_lo, v4, v5
  s_cbranch_vccz .Lg2k_sm_nores
  v_sub_f32_e32  v6, v4, v5
  v_exp_f32_e32  v6, v6                 ; alpha
  ; Rescale z_code[0..d_slice-1] at s70
  v_mov_b32_e32  v7, v1
.Lg2k_rz_lp:
  v_cmp_gt_u32_e32 vcc_lo, s69, v7
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_rz_dn
  s_and_saveexec_b32 s79, vcc_lo
  v_lshlrev_b32_e32 v8, 2, v7
  v_add_nc_u32_e32 v8, s70, v8
  ds_load_b32    v9, v8
  s_waitcnt      lgkmcnt(0)
  v_mul_f32_e32  v9, v6, v9
  ds_store_b32   v8, v9
  s_mov_b32      exec_lo, s79
  v_add_nc_u32_e32 v7, 32, v7
  s_branch       .Lg2k_rz_lp
.Lg2k_rz_dn:
  ; Rescale acc_ex[0..d_head-1] at s71
  v_mov_b32_e32  v7, v1
.Lg2k_re_lp:
  v_cmp_gt_u32_e32 vcc_lo, s29, v7
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_re_dn
  s_and_saveexec_b32 s79, vcc_lo
  v_lshlrev_b32_e32 v8, 2, v7
  v_add_nc_u32_e32 v8, s71, v8
  ds_load_b32    v9, v8
  s_waitcnt      lgkmcnt(0)
  v_mul_f32_e32  v9, v6, v9
  ds_store_b32   v8, v9
  s_mov_b32      exec_lo, s79
  v_add_nc_u32_e32 v7, 32, v7
  s_branch       .Lg2k_re_lp
.Lg2k_re_dn:
  s_waitcnt      lgkmcnt(0)
  v_mov_b32_e32  v8, s73
  v_mul_f32_e32  v8, v8, v6
  s_branch       .Lg2k_sm_w
.Lg2k_sm_first:
  v_mov_b32_e32  v5, v2
  v_mov_b32_e32  v8, 0
  s_branch       .Lg2k_sm_w
.Lg2k_sm_nores:
  v_mov_b32_e32  v8, s73
.Lg2k_sm_w:
  v_readfirstlane_b32 s72, v5
  v_sub_f32_e32  v2, v2, v5
  v_exp_f32_e32  v2, v2                 ; w
  v_add_f32_e32  v8, v8, v2
  v_readfirstlane_b32 s73, v8

  ; Accumulate V (exact FP16 if s78 >= 0, else code-space z_code!)
  s_cmp_lt_i32  s78, 0
  s_cbranch_scc1 .Lg2k_v_code

  s_mul_i32     s79, s78, s44           ; slot * v_ex_nb1
  s_mul_hi_u32  s80, s78, s44
  s_add_u32     s82, s18, s79
  s_addc_u32    s83, s19, s80
  v_mov_b32_e32 v3, v1
.Lg2k_vex_lp:
  v_cmp_gt_u32_e32 vcc_lo, s29, v3
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_kv_next
  s_and_saveexec_b32 s79, vcc_lo
  v_lshlrev_b32_e32 v4, 1, v3
  global_load_u16 v5, v4, s[82:83]
  v_lshlrev_b32_e32 v6, 2, v3
  v_add_nc_u32_e32 v6, s71, v6
  ds_load_b32   v7, v6
  s_waitcnt     vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v5, v5
  v_fma_f32     v7, v2, v5, v7
  ds_store_b32  v6, v7
  s_waitcnt     lgkmcnt(0)
  s_mov_b32     exec_lo, s79
  v_add_nc_u32_e32 v3, 32, v3
  s_branch      .Lg2k_vex_lp

.Lg2k_v_code:
  ; s[82:83] already holds ct ptr from .Lg2k_do_code!
  s_mov_b32     s79, 0
.Lg2k_vc_lp:
  s_add_u32     s80, s31, s79
.Lg2k_vcb_mod:
  s_cmp_ge_u32  s80, s30
  s_cbranch_scc0 .Lg2k_vcb_ok
  s_sub_u32     s80, s80, s30
  s_branch      .Lg2k_vcb_mod
.Lg2k_vcb_ok:
  s_mul_i32     s81, s80, 18
  v_mov_b32_e32 v3, s81
  global_load_u16 v4, v3, s[82:83]
  v_and_b32_e32 v5, 15, v1
  v_add_nc_u32_e32 v6, 2, v5
  v_add_nc_u32_e32 v6, s81, v6
  global_load_u8 v7, v6, s[82:83]
  s_lshl_b32    s84, s79, 7
  v_lshlrev_b32_e32 v8, 2, v1
  v_add_nc_u32_e32 v8, s84, v8
  v_add_nc_u32_e32 v8, s70, v8
  ds_load_b32   v9, v8
  s_waitcnt     vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  v_mul_f32_e32 v4, v2, v4              ; w * sc
  v_lshrrev_b32_e32 v10, 4, v1
  v_lshlrev_b32_e32 v10, 2, v10
  v_lshrrev_b32_e32 v7, v10, v7
  v_and_b32_e32 v7, 15, v7
  v_cvt_f32_u32_e32 v7, v7
  v_add_f32_e32 v7, 0xc1000000, v7
  v_fma_f32     v9, v4, v7, v9
  ds_store_b32  v8, v9
  s_waitcnt     lgkmcnt(0)
  s_add_u32     s79, s79, 1
  s_cmp_lt_u32  s79, s32
  s_cbranch_scc1 .Lg2k_vc_lp

.Lg2k_kv_next:
  s_add_u32     s75, s75, 1
  s_branch      .Lg2k_kv_lp

  ; 3) Store (m_wave, l_wave) to LDS 0xc800 and merge the 2 waves!
.Lg2k_kv_done:
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s79, vcc_lo
  s_lshl_b32    s80, s62, 2
  v_mov_b32_e32 v3, s80
  v_add_nc_u32_e32 v3, 0xc800, v3
  v_mov_b32_e32 v4, s72
  ds_store_b32  v3, v4
  v_add_nc_u32_e32 v3, 8, v3
  v_mov_b32_e32 v4, s73
  ds_store_b32  v3, v4
  s_mov_b32     exec_lo, s79
  s_waitcnt     lgkmcnt(0)
  s_barrier

  ; Both waves read m0, m1, l0, l1 -> compute a0, a1, inv_l
  v_mov_b32_e32 v3, 0xc800
  ds_load_b32   v4, v3 offset:0         ; m0
  ds_load_b32   v5, v3 offset:4         ; m1
  ds_load_b32   v6, v3 offset:8         ; l0
  ds_load_b32   v7, v3 offset:12        ; l1
  s_waitcnt     lgkmcnt(0)
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_mov_b32_e32 v8, 0xff800000
  v_cndmask_b32_e32 v4, v8, v4, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v5, v8, v5, vcc_lo
  v_max_f32_e32 v9, v4, v5              ; m_glob
  v_sub_f32_e32 v10, v4, v9
  v_exp_f32_e32 v10, v10                ; a0
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v10, 0, v10, vcc_lo
  v_sub_f32_e32 v11, v5, v9
  v_exp_f32_e32 v11, v11                ; a1
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v11, 0, v11, vcc_lo
  v_mul_f32_e32 v12, v10, v6
  v_fma_f32     v12, v11, v7, v12       ; l_glob

  ; Optional sink (s68 != 0)
  v_mov_b32_e32 v13, 0x3f800000         ; scale_old
  s_cmp_eq_u32  s68, 0
  s_cbranch_scc1 .Lg2k_sk_mrg_dn
  s_load_b32    s79, s[24:25], 0x0
  s_waitcnt     lgkmcnt(0)
  v_mov_b32_e32 v14, s79
  v_mul_f32_e32 v14, 0x3fb8aa3b, v14    ; s_log2e
  v_cmp_lt_f32_e32 vcc_lo, 0, v12
  s_cmp_eq_u32  vcc_lo, 0
  s_cbranch_scc1 .Lg2k_sk_only
  v_max_f32_e32 v15, v9, v14            ; m_new
  v_sub_f32_e32 v13, v9, v15
  v_exp_f32_e32 v13, v13
  v_sub_f32_e32 v14, v14, v15
  v_exp_f32_e32 v14, v14
  v_fma_f32     v12, v12, v13, v14
  s_branch      .Lg2k_sk_mrg_dn
.Lg2k_sk_only:
  v_mov_b32_e32 v12, 0x3f800000
  v_mov_b32_e32 v13, 0
.Lg2k_sk_mrg_dn:

  v_rcp_f32_e32 v14, v12
  v_mul_f32_e32 v14, v13, v14           ; inv_l = scale_old / l_glob
  v_cmp_lt_f32_e32 vcc_lo, 0, v12
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_mul_f32_e32 v10, v10, v14           ; w0 = a0 * inv_l
  v_mul_f32_e32 v11, v11, v14           ; w1 = a1 * inv_l

  ; Merge z_code into 0x4000 (all 64 threads)
  v_mov_b32_e32 v2, v0
.Lg2k_mz_lp:
  v_cmp_gt_u32_e32 vcc_lo, s69, v2
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_mz_dn
  s_and_saveexec_b32 s79, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v2
  v_add_nc_u32_e32 v4, 0x4000, v3
  v_add_nc_u32_e32 v5, 0x8000, v3
  ds_load_b32   v6, v4
  ds_load_b32   v7, v5
  s_waitcnt     lgkmcnt(0)
  v_mul_f32_e32 v6, v10, v6
  v_fma_f32     v6, v11, v7, v6
  ds_store_b32  v4, v6
  s_mov_b32     exec_lo, s79
  v_add_nc_u32_e32 v2, 64, v2
  s_branch      .Lg2k_mz_lp
.Lg2k_mz_dn:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 4) Project W_V * z_code + merged acc_ex ONCE and write dst[0..d_head-1] (64 threads)
  v_mov_b32_e32 v2, v0
.Lg2k_out_lp:
  v_cmp_gt_u32_e32 vcc_lo, s29, v2
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc1   .Lg2k_done
  ; Load merged acc_ex[d]
  v_cmp_gt_u32_e32 vcc_lo, s29, v2
  s_and_saveexec_b32 s79, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v2
  v_add_nc_u32_e32 v4, 0xc000, v3
  v_add_nc_u32_e32 v5, 0xc400, v3
  ds_load_b32   v6, v4
  ds_load_b32   v7, v5
  s_waitcnt     lgkmcnt(0)
  v_mul_f32_e32 v16, v10, v6
  v_fma_f32     v16, v11, v7, v16       ; acc = w0*ex0 + w1*ex1
  v_mul_lo_u32  v17, v2, s69            ; d * d_slice
  s_mov_b32     exec_lo, s79

  s_mov_b32     s80, 0                  ; j = 0..d_slice-1
.Lg2k_wv_j:
  s_lshl_b32    s81, s80, 2
  v_mov_b32_e32 v4, s81
  v_add_nc_u32_e32 v4, 0x4000, v4
  ds_load_b32   v18, v4                 ; z_code[j]
  s_waitcnt     lgkmcnt(0)
  v_cmp_gt_u32_e32 vcc_lo, s29, v2
  s_and_saveexec_b32 s79, vcc_lo
  v_add_nc_u32_e32 v5, s80, v17
  v_lshlrev_b32_e32 v5, 2, v5
  global_load_b32 v19, v5, s[14:15]     ; wv[d, j]
  s_waitcnt     vmcnt(0)
  v_fma_f32     v16, v19, v18, v16
  s_mov_b32     exec_lo, s79
  s_add_u32     s80, s80, 1
  s_cmp_lt_u32  s80, s69
  s_cbranch_scc1 .Lg2k_wv_j

  v_cmp_gt_u32_e32 vcc_lo, s29, v2
  s_and_saveexec_b32 s79, vcc_lo
  v_lshlrev_b32_e32 v3, 2, v2
  global_store_b32 v3, v16, s[26:27]
  s_mov_b32     exec_lo, s79
  v_add_nc_u32_e32 v2, 64, v2
  s_branch      .Lg2k_out_lp

.Lg2k_done:
  s_endpgm
.end_kernel
)ASM";

    return out;
}

} // namespace ggml_kiln
