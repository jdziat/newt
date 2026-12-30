#pragma once

// =================================================================================================
// Graph-Native GGML KV-Cache Compression Kernels for ggml-kiln (GFX11 Wave32 -> GFX9 Wave64):
//
//   1. set_rows_kv_compress_f32    : Direct GPU GGML_OP_SET_ROWS into GGML_TYPE_OSCAR2 / TQ2_QJL /
//                                    TQ3_QJL KV cache tensors (WG=32, 1 wave per 128-elem block).
//   2. dequant_kv_compress_f16     : Direct GPU block dequantizer to contiguous F16 scratch for
//                                    prefill (N_Q > 1), DK != 128, mixed K/V types, softcap, bias.
//   3. fattn_ggml_oscar2_d128_f32  : 8-Wave32 (WG=256) register-resident 4-token pipelined decode
//                                    for GGML_OP_FLASH_ATTN_EXT (N_Q==1, DK==DV==128, OSCAR2) with
//                                    in-LDS FWHT-128, arbitrary GGML strides, F16 mask fast-skip,
//                                    and optional attention sinks.
//   4. fattn_ggml_tq_qjl_d128_f32  : 8-Wave32 (WG=256) register-resident 2-token pipelined decode
//                                    for GGML_OP_FLASH_ATTN_EXT (N_Q==1, DK==DV==128, TQ2/TQ3_QJL)
//                                    with arbitrary GGML strides, F16 mask fast-skip, and sinks.
// =================================================================================================

#include <cstdint>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_set_rows_kv_compress_t {
    uint64_t src0_va;      //  0: [ne0, nr, ne2] FP32
    uint64_t src1_va;      //  8: [nr, ne11] I32 or I64 row indices
    uint64_t dst_va;       // 16: [ne0, dst_ne1, ne2] OSCAR2 / TQ2_QJL / TQ3_QJL
    uint32_t nb01;         // 24
    uint32_t nb02;         // 28
    uint32_t nb10;         // 32: 4 (I32) or 8 (I64)
    uint32_t nb11;         // 36: 0 if src1->ne[1] == 1
    uint32_t nb1;          // 40
    uint32_t nb2;          // 44
    uint32_t dst_ne1;      // 48
    uint32_t mode;         // 52: 0=OSCAR2, 1=TQ2_QJL, 2=TQ3_QJL
    uint32_t blk_bytes;    // 56: 36, 52, or 68
    uint32_t pad0;         // 60
    uint32_t rot_m[4];     // 64: 128 SplitMix64 sign bits for TQ FWHT
    uint32_t jl_m[4];      // 80: 128 SplitMix64 sign bits for TQ QJL
};
static_assert(sizeof(ka_set_rows_kv_compress_t) == 96, "ka_set_rows_kv_compress_t size");

struct alignas(8) ka_dequant_kv_compress_f16_t {
    uint64_t src_va;       //  0: [DK, N_KV, H_KV] OSCAR2 / TQ2_QJL / TQ3_QJL
    uint64_t dst_va;       //  8: [DK, N_KV, H_KV] contiguous FP16
    uint32_t src_nb1;      // 16
    uint32_t src_nb2;      // 20
    uint32_t dst_nb1;      // 24
    uint32_t dst_nb2;      // 28
    uint32_t mode;         // 32: 0=OSCAR2, 1=TQ2_QJL, 2=TQ3_QJL
    uint32_t blk_bytes;    // 36: 36, 52, or 68
    uint32_t is_key;       // 40: 1 => sqrt(pi/2)/128 (K), 0 => sqrt(2/pi)/128 (V)
    uint32_t pad0;         // 44
    uint32_t rot_m[4];     // 48: 128 SplitMix64 sign bits for TQ FWHT
    uint32_t jl_m[4];      // 64: 128 SplitMix64 sign bits for TQ QJL
    uint64_t exact_va;     // 80: optional [DK, exact_cap, H_KV] FP16 (0 if none)
    uint64_t exact_map_va; // 88: optional [N_KV] I32 slot map (0 if none)
    uint32_t exact_nb1;    // 96
    uint32_t exact_nb2;    // 100
};
static_assert(sizeof(ka_dequant_kv_compress_f16_t) == 104, "ka_dequant_kv_compress_f16_t size");

struct alignas(8) ka_fattn_ggml_oscar2_d128_t {
    uint64_t q_va;         //   0: [128, 1, H_Q, B] FP32
    uint64_t k_va;         //   8: [128, N_KV, H_KV, B] OSCAR2
    uint64_t v_va;         //  16: [128, N_KV, H_KV, B] OSCAR2
    uint64_t mask_va;      //  24: optional [N_KV, 1, m_ne2, m_ne3] FP16 (0 if none)
    uint64_t sinks_va;     //  32: optional [H_Q, sinks_ne1] FP32 (0 if none)
    uint64_t dst_va;       //  40: [128, H_Q, 1, B] FP32
    uint32_t N_KV;         //  48
    uint32_t H_Q;          //  52
    uint32_t gqa;          //  56: H_Q / H_KV
    float    scale_log2e;  //  60: scale * 1.4426950408889634f
    uint32_t q_nb2;        //  64
    uint32_t q_nb3;        //  68
    uint32_t k_nb1;        //  72
    uint32_t k_nb2;        //  76
    uint32_t k_nb3;        //  80
    uint32_t v_nb1;        //  84
    uint32_t v_nb2;        //  88
    uint32_t v_nb3;        //  92
    uint32_t m_nb2;        //  96
    uint32_t m_nb3;        // 100
    uint32_t m_ne2;        // 104
    uint32_t m_ne3;        // 108
    uint32_t dst_nb1;      // 112
    uint32_t dst_nb3;      // 116
    uint32_t sinks_nb0;    // 120
    uint32_t sinks_nb1;    // 124
    uint32_t sinks_ne1;    // 128
    uint32_t emap_nb1;     // 132
    uint64_t k_exact_va;   // 136: optional [128, exact_cap, H_KV, B_k] FP16
    uint64_t v_exact_va;   // 144: optional [128, exact_cap, H_KV, B_v] FP16
    uint64_t exact_map_va; // 152: optional [N_KV, emap_ne1] I32
    uint32_t k_ex_nb1;     // 160
    uint32_t k_ex_nb2;     // 164
    uint32_t k_ex_nb3;     // 168
    uint32_t v_ex_nb1;     // 172
    uint32_t v_ex_nb2;     // 176
    uint32_t v_ex_nb3;     // 180
    uint32_t emap_ne1;     // 184
    uint32_t pad0;         // 188
};
static_assert(sizeof(ka_fattn_ggml_oscar2_d128_t) == 192, "ka_fattn_ggml_oscar2_d128_t size");

struct alignas(8) ka_fattn_ggml_tq_qjl_d128_t {
    uint64_t q_va;         //   0
    uint64_t k_va;         //   8
    uint64_t v_va;         //  16
    uint64_t mask_va;      //  24
    uint64_t sinks_va;     //  32
    uint64_t dst_va;       //  40
    uint32_t N_KV;         //  48
    uint32_t H_Q;          //  52
    uint32_t gqa;          //  56
    float    scale_log2e;  //  60
    uint32_t q_nb2;        //  64
    uint32_t q_nb3;        //  68
    uint32_t k_nb1;        //  72
    uint32_t k_nb2;        //  76
    uint32_t k_nb3;        //  80
    uint32_t v_nb1;        //  84
    uint32_t v_nb2;        //  88
    uint32_t v_nb3;        //  92
    uint32_t m_nb2;        //  96
    uint32_t m_nb3;        // 100
    uint32_t m_ne2;        // 104
    uint32_t m_ne3;        // 108
    uint32_t dst_nb1;      // 112
    uint32_t dst_nb3;      // 116
    uint32_t sinks_nb0;    // 120
    uint32_t sinks_nb1;    // 124
    uint32_t sinks_ne1;    // 128
    uint32_t emap_nb1;     // 132
    uint32_t k_mode;       // 136: 0=OSCAR2, 1=TQ2_QJL, 2=TQ3_QJL
    uint32_t v_mode;       // 140: 0=OSCAR2, 1=TQ2_QJL, 2=TQ3_QJL, 3=F16
    uint32_t rot_m[4];     // 144: 128 SplitMix64 sign bits
    uint32_t jl_m[4];      // 160: 128 SplitMix64 sign bits
    uint64_t k_exact_va;   // 176: optional [D, exact_cap, H_KV, B_k] FP16
    uint64_t v_exact_va;   // 184: optional [D, exact_cap, H_KV, B_v] FP16
    uint64_t exact_map_va; // 192: optional [N_KV, emap_ne1] I32
    uint32_t k_ex_nb1;     // 200
    uint32_t k_ex_nb2;     // 204
    uint32_t k_ex_nb3;     // 208
    uint32_t v_ex_nb1;     // 212
    uint32_t v_ex_nb2;     // 216
    uint32_t v_ex_nb3;     // 220
    uint32_t emap_ne1;     // 224
    uint32_t n_splits;     // 228: low16=n_splits (<=1 single-pass, pow2>1 Split-KV), high16=log2(n_splits)
    uint64_t kv_rows_va;   // 232: optional [N_KV, kv_rows_ne1] I32 selected physical KV cells (0 if dense)
    uint32_t kv_rows_nb1;  // 240
    uint32_t kv_rows_ne1;  // 244
};
static_assert(sizeof(ka_fattn_ggml_tq_qjl_d128_t) == 248, "ka_fattn_ggml_tq_qjl_d128_t size");

struct alignas(8) ka_fattn_ggml_kv_reduce_t {
    uint64_t split_va;     //  0: [B, H_Q, n_splits] * slot_bytes (16B [m_sp, l_sp, 0, 0] + D*4 floats)
    uint64_t sinks_va;     //  8: optional [H_Q, sinks_ne1] FP32 (0 if none)
    uint64_t dst_va;       // 16: [D, H_Q, 1, B] FP32
    uint32_t H_Q;          // 24
    uint32_t D;            // 28: 128 or 256
    uint32_t n_splits;     // 32: >= 2
    uint32_t slot_bytes;   // 36: 16 + D * 4 (528 for D=128, 1040 for D=256)
    uint32_t dst_nb1;      // 40
    uint32_t dst_nb3;      // 44
    uint32_t sinks_nb0;    // 48
    uint32_t sinks_nb1;    // 52
    uint32_t sinks_ne1;    // 56
    uint32_t pad0;         // 60
};
static_assert(sizeof(ka_fattn_ggml_kv_reduce_t) == 64, "ka_fattn_ggml_kv_reduce_t size");

inline std::string get_kv_graph_kernels_asm() {
    std::string out;
    out.reserve(65536);

    // =============================================================================================
    // 1. set_rows_kv_compress_f32 (WG = 32, grid = (ne0/128, nr, ne2))
    //    LDS (1120 B):
    //      0x000..0x1ff : buf[128] float (512 B)
    //      0x200..0x3ff : res[128] float (512 B, TQ residual)
    //      0x400..0x41f : rot_m[4], jl_m[4] (32 B)
    //      0x420..0x43f : c3[8] float (32 B)
    // =============================================================================================
    out += R"ASM(
.kernel set_rows_kv_compress_f32
  .workgroup_id x
  .workgroup_id y
  .workgroup_id z
  .vgprs 72
  .sgprs 64
  .lds 1120
  .kernarg_size 96

  s_load_b128 s[8:11],  s[0:1], 0x00    ; src0_va(8:9), src1_va(10:11)
  s_load_b64  s[12:13], s[0:1], 0x10    ; dst_va(12:13)
  s_load_b128 s[16:19], s[0:1], 0x18    ; nb01(16), nb02(17), nb10(18), nb11(19)
  s_load_b128 s[20:23], s[0:1], 0x28    ; nb1(20), nb2(21), dst_ne1(22), mode(23)
  s_load_b64  s[24:25], s[0:1], 0x38    ; blk_bytes(24), pad0(25)
  s_load_b128 s[28:31], s[0:1], 0x40    ; rot_m[0..3]
  s_load_b128 s[32:35], s[0:1], 0x50    ; jl_m[0..3]
  s_waitcnt   lgkmcnt(0)

  ; Load dst_row from src1_va + s4*nb11 + s3*nb10
  s_mul_i32    s36, s4, s19
  s_mul_hi_u32 s37, s4, s19
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_mul_i32    s36, s3, s18
  s_mul_hi_u32 s37, s3, s18
  s_add_u32    s10, s10, s36
  s_addc_u32   s11, s11, s37
  s_load_b32   s38, s[10:11], 0x0       ; low 32 bits of dst_row
  s_cmp_eq_u32 s18, 8
  s_cbranch_scc0 .Lsrkv_i32
  s_load_b32   s39, s[10:11], 0x4       ; high 32 bits of I64 dst_row
  s_waitcnt    lgkmcnt(0)
  s_cmp_eq_u32 s39, 0
  s_cbranch_scc0 .Lsrkv_done
  s_branch     .Lsrkv_chk
.Lsrkv_i32:
  s_waitcnt    lgkmcnt(0)
.Lsrkv_chk:
  s_cmp_ge_u32 s38, s22                 ; unsigned check catches negative & >= dst_ne1
  s_cbranch_scc1 .Lsrkv_done

  ; src_ptr = src0_va + s4*nb02 + s3*nb01 + s2*512 -> s[8:9]
  s_mul_i32    s36, s4, s17
  s_mul_hi_u32 s37, s4, s17
  s_add_u32    s8, s8, s36
  s_addc_u32   s9, s9, s37
  s_mul_i32    s36, s3, s16
  s_mul_hi_u32 s37, s3, s16
  s_add_u32    s8, s8, s36
  s_addc_u32   s9, s9, s37
  s_lshl_b32   s36, s2, 9
  s_lshr_b32   s37, s2, 23
  s_add_u32    s8, s8, s36
  s_addc_u32   s9, s9, s37

  ; dst_ptr = dst_va + s4*nb2 + s38*nb1 + s2*blk_bytes -> s[12:13]
  s_mul_i32    s36, s4, s21
  s_mul_hi_u32 s37, s4, s21
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_mul_i32    s36, s38, s20
  s_mul_hi_u32 s37, s38, s20
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37
  s_mul_i32    s36, s2, s24
  s_mul_hi_u32 s37, s2, s24
  s_add_u32    s12, s12, s36
  s_addc_u32   s13, s13, s37

  ; Store rot_m[0..3], jl_m[0..3] to LDS 0x400..0x41f
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lsrkv_oscar2

  ; --- TQ2_QJL (mode==1) or TQ3_QJL (mode==2) ---
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_saveexec_b32 s40, vcc_lo
  v_mov_b32_e32 v1, 0x400
  v_mov_b32_e32 v2, s28
  ds_store_b32  v1, v2 offset:0
  v_mov_b32_e32 v2, s29
  ds_store_b32  v1, v2 offset:4
  v_mov_b32_e32 v2, s30
  ds_store_b32  v1, v2 offset:8
  v_mov_b32_e32 v2, s31
  ds_store_b32  v1, v2 offset:12
  v_mov_b32_e32 v2, s32
  ds_store_b32  v1, v2 offset:16
  v_mov_b32_e32 v2, s33
  ds_store_b32  v1, v2 offset:20
  v_mov_b32_e32 v2, s34
  ds_store_b32  v1, v2 offset:24
  v_mov_b32_e32 v2, s35
  ds_store_b32  v1, v2 offset:28
  ; c3 centroids at 0x420
  v_mov_b32_e32 v2, 0xc009b99c
  ds_store_b32  v1, v2 offset:32
  v_mov_b32_e32 v2, 0xbfac0529
  ds_store_b32  v1, v2 offset:36
  v_mov_b32_e32 v2, 0xbf418987
  ds_store_b32  v1, v2 offset:40
  v_mov_b32_e32 v2, 0xbe7afb7f
  ds_store_b32  v1, v2 offset:44
  v_mov_b32_e32 v2, 0x3e7afb7f
  ds_store_b32  v1, v2 offset:48
  v_mov_b32_e32 v2, 0x3f418987
  ds_store_b32  v1, v2 offset:52
  v_mov_b32_e32 v2, 0x3fac0529
  ds_store_b32  v1, v2 offset:56
  v_mov_b32_e32 v2, 0x4009b99c
  ds_store_b32  v1, v2 offset:60
  s_mov_b32     exec_lo, s40
  s_waitcnt     lgkmcnt(0)

  ; Load 128 floats (4/lane), compute norm_x^2, apply rot_m signs, store to LDS 0x000
  v_lshlrev_b32_e32 v1, 4, v0           ; byte offset 16*lane
  global_load_b128  v[4:7], v1, s[8:9]
  v_lshrrev_b32_e32 v2, 3, v0           ; word idx = (4*lane)/32 = lane >> 3
  v_lshlrev_b32_e32 v2, 2, v2
  v_add_nc_u32_e32  v2, 0x400, v2
  ds_load_b32       v8, v2              ; rot_m word for elements 4*lane..4*lane+3
  s_waitcnt         vmcnt(0) lgkmcnt(0)

  v_mul_f32_e32 v9,  v4, v4
  v_fma_f32     v9,  v5, v5, v9
  v_fma_f32     v9,  v6, v6, v9
  v_fma_f32     v9,  v7, v7, v9
  ; Wave32 sum reduce v9
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v9, v9, v10
  v_sqrt_f32_e32 v9, v9                 ; norm_x
  v_readfirstlane_b32 s41, v9

  ; Zero-vector guard
  v_cmp_lt_f32_e32  vcc_lo, 0, v9
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0   .Lsrkv_tq_nz
  ; Zero out dst[0..blk_bytes-1]
  v_mov_b32_e32    v10, 0
  v_lshlrev_b32_e32 v11, 2, v0
  v_cmp_gt_u32_e32  vcc_lo, s24, v11
  s_and_saveexec_b32 s40, vcc_lo
  global_store_b32 v11, v10, s[12:13]
  s_mov_b32        exec_lo, s40
  s_branch         .Lsrkv_done

.Lsrkv_tq_nz:
  ; Apply rot_m signs to v4..v7 and store to LDS 0x000
  v_and_b32_e32     v2, 7, v0
  v_lshlrev_b32_e32 v2, 2, v2           ; bit shift = (lane & 7) * 4
  v_lshrrev_b32_e32 v8, v2, v8
  v_xor_b32_e32     v10, 0x80000000, v4
  v_and_b32_e32     v11, 1, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v4, v10, v4, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v5
  v_and_b32_e32     v11, 2, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v5, v10, v5, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v6
  v_and_b32_e32     v11, 4, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v6, v10, v6, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v7
  v_and_b32_e32     v11, 8, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v7, v10, v7, vcc_lo
  ds_store_b128     v1, v[4:7]
  s_waitcnt         lgkmcnt(0)

  ; 7-stage FWHT-128 in LDS 0x000
  s_mov_b32 s42, 1
  s_mov_b32 s43, 0
.Lsrkv_fw1_s:
  s_sub_u32 s44, s42, 1
  s_mov_b32 s45, 0
.Lsrkv_fw1_p:
  v_add_nc_u32_e32  v2, s45, v0
  v_lshrrev_b32_e32 v3, s43, v2
  v_and_b32_e32     v10, s44, v2
  v_lshlrev_b32_e32 v3, s43, v3
  v_lshlrev_b32_e32 v3, 1, v3
  v_add_nc_u32_e32  v3, v3, v10
  v_add_nc_u32_e32  v10, s42, v3
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshlrev_b32_e32 v10, 2, v10
  ds_load_b32       v4, v3
  ds_load_b32       v5, v10
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v3, v6
  ds_store_b32      v10, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s45, s45, 32
  s_cmp_lt_u32      s45, 64
  s_cbranch_scc1    .Lsrkv_fw1_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Lsrkv_fw1_s

  ; Scale rotated u by 1/(sqrt(128)*norm_x), quantize 4 elems/lane
  v_rcp_f32_e32     v12, v9             ; inv_norm_x
  v_mul_f32_e32     v13, 0x3db504f3, v12 ; inv_sqrt128 / norm_x
  ds_load_b128      v[4:7], v1
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v4, v4, v13         ; u0
  v_mul_f32_e32     v5, v5, v13         ; u1
  v_mul_f32_e32     v6, v6, v13         ; u2
  v_mul_f32_e32     v7, v7, v13         ; u3

  s_cmp_eq_u32 s23, 2
  s_cbranch_scc1 .Lsrkv_tq3

  ; --- TQ2_QJL: quantize 4 values -> 1 byte per lane at dst+4+lane ---
  v_mov_b32_e32     v14, 0              ; packed byte
  v_mov_b32_e32     v15, 0              ; r2 accum
  ; Helper macro expanded inline for v4, v5, v6, v7 (z = u * sqrt(128))
  ; elem 0 (v4)
  v_mul_f32_e32     v16, 0x413504f3, v4
  v_mov_b32_e32     v17, 0
  v_cmp_le_f32_e32  vcc_lo, 0xbf7b4a2b, v16; -0.981599
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0x3f7b4a2b, v16; +0.981599
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_or_b32_e32      v14, v14, v17
  v_mov_b32_e32     v19, 0xbfc15564     ; -1.510418
  v_cmp_eq_u32_e32  vcc_lo, 1, v17
  v_mov_b32_e32     v70, 0xbee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo; -0.452780
  v_cmp_eq_u32_e32  vcc_lo, 2, v17
  v_mov_b32_e32     v70, 0x3ee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo; +0.452780
  v_cmp_eq_u32_e32  vcc_lo, 3, v17
  v_mov_b32_e32     v70, 0x3fc15564
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo; +1.510418
  v_mul_f32_e32     v19, 0x3db504f3, v19
  v_sub_f32_e32     v4, v4, v19
  v_fma_f32         v15, v4, v4, v15

  ; elem 1 (v5)
  v_mul_f32_e32     v16, 0x413504f3, v5
  v_mov_b32_e32     v17, 0
  v_cmp_le_f32_e32  vcc_lo, 0xbf7b4a2b, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0x3f7b4a2b, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_lshlrev_b32_e32 v18, 2, v17
  v_or_b32_e32      v14, v14, v18
  v_mov_b32_e32     v19, 0xbfc15564
  v_cmp_eq_u32_e32  vcc_lo, 1, v17
  v_mov_b32_e32     v70, 0xbee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 2, v17
  v_mov_b32_e32     v70, 0x3ee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 3, v17
  v_mov_b32_e32     v70, 0x3fc15564
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_mul_f32_e32     v19, 0x3db504f3, v19
  v_sub_f32_e32     v5, v5, v19
  v_fma_f32         v15, v5, v5, v15

  ; elem 2 (v6)
  v_mul_f32_e32     v16, 0x413504f3, v6
  v_mov_b32_e32     v17, 0
  v_cmp_le_f32_e32  vcc_lo, 0xbf7b4a2b, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0x3f7b4a2b, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_lshlrev_b32_e32 v18, 4, v17
  v_or_b32_e32      v14, v14, v18
  v_mov_b32_e32     v19, 0xbfc15564
  v_cmp_eq_u32_e32  vcc_lo, 1, v17
  v_mov_b32_e32     v70, 0xbee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 2, v17
  v_mov_b32_e32     v70, 0x3ee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 3, v17
  v_mov_b32_e32     v70, 0x3fc15564
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_mul_f32_e32     v19, 0x3db504f3, v19
  v_sub_f32_e32     v6, v6, v19
  v_fma_f32         v15, v6, v6, v15

  ; elem 3 (v7)
  v_mul_f32_e32     v16, 0x413504f3, v7
  v_mov_b32_e32     v17, 0
  v_cmp_le_f32_e32  vcc_lo, 0xbf7b4a2b, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_cmp_le_f32_e32  vcc_lo, 0x3f7b4a2b, v16
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v18, 0, v70, vcc_lo
  v_add_nc_u32_e32  v17, v17, v18
  v_lshlrev_b32_e32 v18, 6, v17
  v_or_b32_e32      v14, v14, v18
  v_mov_b32_e32     v19, 0xbfc15564
  v_cmp_eq_u32_e32  vcc_lo, 1, v17
  v_mov_b32_e32     v70, 0xbee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 2, v17
  v_mov_b32_e32     v70, 0x3ee7d373
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 3, v17
  v_mov_b32_e32     v70, 0x3fc15564
  v_cndmask_b32_e32 v19, v19, v70, vcc_lo
  v_mul_f32_e32     v19, 0x3db504f3, v19
  v_sub_f32_e32     v7, v7, v19
  v_fma_f32         v15, v7, v7, v15

  ; Store qs[lane] at dst + 4 + lane
  v_add_nc_u32_e32  v20, 4, v0
  global_store_b8   v20, v14, s[12:13]
  s_mov_b32         s46, 36             ; qjl byte offset = 4 + 32
  s_branch          .Lsrkv_tq_qjl

.Lsrkv_tq3:
  ; --- TQ3_QJL: quantize 4 values/lane -> store 12-bit half-group to LDS, lanes 0..15 pack 3B ---
  v_mov_b32_e32     v14, 0
  v_mov_b32_e32     v15, 0
  ; Store u[0..127] scaled to LDS 0x000, quantize in loop k=0..3
  ds_store_b128     v1, v[4:7]
  s_waitcnt         lgkmcnt(0)
  s_mov_b32         s45, 0
.Lsrkv_q3_lp:
  v_lshlrev_b32_e32 v16, 2, v0
  v_add_nc_u32_e32  v16, s45, v16
  v_lshlrev_b32_e32 v16, 2, v16
  ds_load_b32       v17, v16            ; u_val
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v18, 0x413504f3, v17 ; z = u * sqrt(128)
  v_mov_b32_e32     v19, 0
  v_cmp_le_f32_e32  vcc_lo, 0xbfdfbc11, v18; -1.747927
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v20, 0, v70, vcc_lo
  v_add_nc_u32_e32  v19, v19, v20
  v_cmp_le_f32_e32  vcc_lo, 0xbf8664dc, v18; -1.049957
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v20, 0, v70, vcc_lo
  v_add_nc_u32_e32  v19, v19, v20
  v_cmp_le_f32_e32  vcc_lo, 0xbf00240b, v18; -0.500550
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v20, 0, v70, vcc_lo
  v_add_nc_u32_e32  v19, v19, v20
  v_cmp_le_f32_e32  vcc_lo, 0, v18
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v20, 0, v70, vcc_lo
  v_add_nc_u32_e32  v19, v19, v20
  v_cmp_le_f32_e32  vcc_lo, 0x3f00240b, v18; +0.500550
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v20, 0, v70, vcc_lo
  v_add_nc_u32_e32  v19, v19, v20
  v_cmp_le_f32_e32  vcc_lo, 0x3f8664dc, v18; +1.049957
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v20, 0, v70, vcc_lo
  v_add_nc_u32_e32  v19, v19, v20
  v_cmp_le_f32_e32  vcc_lo, 0x3fdfbc11, v18; +1.747927
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v20, 0, v70, vcc_lo
  v_add_nc_u32_e32  v19, v19, v20
  ; Pack 3 bits at shift = s45 * 3
  s_mul_i32         s47, s45, 3
  v_lshlrev_b32_e32 v20, s47, v19
  v_or_b32_e32      v14, v14, v20
  ; Load centroid c3[v19] from LDS 0x420
  v_lshlrev_b32_e32 v20, 2, v19
  v_add_nc_u32_e32  v20, 0x420, v20
  ds_load_b32       v21, v20
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v21, 0x3db504f3, v21
  v_sub_f32_e32     v17, v17, v21
  v_fma_f32         v15, v17, v17, v15
  v_add_nc_u32_e32  v22, 0x200, v16
  ds_store_b32      v22, v17
  s_add_u32         s45, s45, 1
  s_cmp_lt_u32      s45, 4
  s_cbranch_scc1    .Lsrkv_q3_lp
  s_waitcnt         lgkmcnt(0)

  ; Combine odd/even lanes (12b + 12b = 24b -> 3 bytes) via ds_swizzle xor 1
  ds_swizzle_b32    v16, v14 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_lshlrev_b32_e32 v16, 12, v16
  v_or_b32_e32      v14, v14, v16       ; even lanes hold full 24-bit word!
  v_and_b32_e32     v17, 1, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v17
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_and_saveexec_b32 s40, vcc_lo
  v_lshrrev_b32_e32 v18, 1, v0          ; grp = lane >> 1 (0..15)
  v_mul_lo_u32      v18, v18, 3
  v_add_nc_u32_e32  v18, 4, v18         ; dst + 4 + grp*3
  v_and_b32_e32     v19, 0xff, v14
  global_store_b8   v18, v19, s[12:13]
  v_lshrrev_b32_e32 v19, 8, v14
  v_and_b32_e32     v19, 0xff, v19
  global_store_b8   v18, v19, s[12:13] offset:1
  v_lshrrev_b32_e32 v19, 16, v14
  v_and_b32_e32     v19, 0xff, v19
  global_store_b8   v18, v19, s[12:13] offset:2
  s_mov_b32         exec_lo, s40

  ; Reload residual v4..v7 from LDS 0x200
  v_add_nc_u32_e32  v20, 0x200, v1
  ds_load_b128      v[4:7], v20
  s_waitcnt         lgkmcnt(0)
  s_mov_b32         s46, 52             ; qjl byte offset = 4 + 48

.Lsrkv_tq_qjl:
  ; Reduce r2 (v15) -> norm_r
  ds_swizzle_b32 v10, v15 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v15, v15, v10
  ds_swizzle_b32 v10, v15 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v15, v15, v10
  ds_swizzle_b32 v10, v15 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v15, v15, v10
  ds_swizzle_b32 v10, v15 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v15, v15, v10
  ds_swizzle_b32 v10, v15 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v15, v15, v10
  v_sqrt_f32_e32 v15, v15               ; norm_r

  ; Lane 0 writes [norm_x_f16 | (norm_r_f16 << 16)] at dst + 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  v_cvt_f16_f32_e32 v16, v9
  v_cvt_f16_f32_e32 v17, v15
  v_and_b32_e32     v16, 0xffff, v16
  v_lshlrev_b32_e32 v17, 16, v17
  v_or_b32_e32      v16, v16, v17
  v_mov_b32_e32     v18, 0
  global_store_b32  v18, v16, s[12:13]
  s_mov_b32         exec_lo, s40

  ; Apply jl_m signs to residual v4..v7, store to LDS 0x200, run FWHT-128
  v_lshrrev_b32_e32 v2, 3, v0
  v_lshlrev_b32_e32 v2, 2, v2
  v_add_nc_u32_e32  v2, 0x410, v2       ; jl_m word
  ds_load_b32       v8, v2
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v2, 7, v0
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshrrev_b32_e32 v8, v2, v8
  v_xor_b32_e32     v10, 0x80000000, v4
  v_and_b32_e32     v11, 1, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v4, v10, v4, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v5
  v_and_b32_e32     v11, 2, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v5, v10, v5, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v6
  v_and_b32_e32     v11, 4, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v6, v10, v6, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v7
  v_and_b32_e32     v11, 8, v8
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v7, v10, v7, vcc_lo
  v_add_nc_u32_e32  v20, 0x200, v1
  ds_store_b128     v20, v[4:7]
  s_waitcnt         lgkmcnt(0)

  s_mov_b32 s42, 1
  s_mov_b32 s43, 0
.Lsrkv_fw2_s:
  s_sub_u32 s44, s42, 1
  s_mov_b32 s45, 0
.Lsrkv_fw2_p:
  v_add_nc_u32_e32  v2, s45, v0
  v_lshrrev_b32_e32 v3, s43, v2
  v_and_b32_e32     v10, s44, v2
  v_lshlrev_b32_e32 v3, s43, v3
  v_lshlrev_b32_e32 v3, 1, v3
  v_add_nc_u32_e32  v3, v3, v10
  v_add_nc_u32_e32  v10, s42, v3
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshlrev_b32_e32 v10, 2, v10
  v_add_nc_u32_e32  v3, 0x200, v3
  v_add_nc_u32_e32  v10, 0x200, v10
  ds_load_b32       v4, v3
  ds_load_b32       v5, v10
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v3, v6
  ds_store_b32      v10, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s45, s45, 32
  s_cmp_lt_u32      s45, 64
  s_cbranch_scc1    .Lsrkv_fw2_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Lsrkv_fw2_s

  ; Pack 128 sign bits -> 16 bytes (even lanes write 1 byte each via xor-1 swizzle)
  ds_load_b128      v[4:7], v20
  s_waitcnt         lgkmcnt(0)
  v_mov_b32_e32     v14, 0
  v_cmp_le_f32_e32  vcc_lo, 0, v4
  v_mov_b32_e32     v70, 1
  v_cndmask_b32_e32 v10, 0, v70, vcc_lo
  v_or_b32_e32      v14, v14, v10
  v_cmp_le_f32_e32  vcc_lo, 0, v5
  v_mov_b32_e32     v70, 2
  v_cndmask_b32_e32 v10, 0, v70, vcc_lo
  v_or_b32_e32      v14, v14, v10
  v_cmp_le_f32_e32  vcc_lo, 0, v6
  v_mov_b32_e32     v70, 4
  v_cndmask_b32_e32 v10, 0, v70, vcc_lo
  v_or_b32_e32      v14, v14, v10
  v_cmp_le_f32_e32  vcc_lo, 0, v7
  v_mov_b32_e32     v70, 8
  v_cndmask_b32_e32 v10, 0, v70, vcc_lo
  v_or_b32_e32      v14, v14, v10
  ds_swizzle_b32    v16, v14 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_lshlrev_b32_e32 v16, 4, v16
  v_or_b32_e32      v14, v14, v16
  ; If norm_r <= 0, store 0
  v_cmp_lt_f32_e32  vcc_lo, 0, v15
  v_cndmask_b32_e32 v14, 0, v14, vcc_lo
  v_and_b32_e32     v17, 1, v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v17
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_and_saveexec_b32 s40, vcc_lo
  v_lshrrev_b32_e32 v18, 1, v0
  v_add_nc_u32_e32  v18, s46, v18       ; dst + qjl_off + (lane>>1)
  global_store_b8   v18, v14, s[12:13]
  s_mov_b32         exec_lo, s40
  s_branch          .Lsrkv_done

  ; --- OSCAR2 (mode == 0): FWHT-128 + clip_sigma=2.15 + INT2 pack ---
.Lsrkv_oscar2:
  v_lshlrev_b32_e32 v1, 4, v0
  global_load_b128  v[4:7], v1, s[8:9]
  s_waitcnt         vmcnt(0)
  ds_store_b128     v1, v[4:7]
  s_waitcnt         lgkmcnt(0)

  s_mov_b32 s42, 1
  s_mov_b32 s43, 0
.Lsrkv_ofw_s:
  s_sub_u32 s44, s42, 1
  s_mov_b32 s45, 0
.Lsrkv_ofw_p:
  v_add_nc_u32_e32  v2, s45, v0
  v_lshrrev_b32_e32 v3, s43, v2
  v_and_b32_e32     v10, s44, v2
  v_lshlrev_b32_e32 v3, s43, v3
  v_lshlrev_b32_e32 v3, 1, v3
  v_add_nc_u32_e32  v3, v3, v10
  v_add_nc_u32_e32  v10, s42, v3
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshlrev_b32_e32 v10, 2, v10
  ds_load_b32       v4, v3
  ds_load_b32       v5, v10
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v3, v6
  ds_store_b32      v10, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s45, s45, 32
  s_cmp_lt_u32      s45, 64
  s_cbranch_scc1    .Lsrkv_ofw_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Lsrkv_ofw_s

  ds_load_b128      v[4:7], v1
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v4, 0x3db504f3, v4
  v_mul_f32_e32     v5, 0x3db504f3, v5
  v_mul_f32_e32     v6, 0x3db504f3, v6
  v_mul_f32_e32     v7, 0x3db504f3, v7

  ; sum -> v8, sum2 -> v9
  v_add_f32_e32     v8, v4, v5
  v_add_f32_e32     v8, v8, v6
  v_add_f32_e32     v8, v8, v7
  v_mul_f32_e32     v9, v4, v4
  v_fma_f32         v9, v5, v5, v9
  v_fma_f32         v9, v6, v6, v9
  v_fma_f32         v9, v7, v7, v9

  ds_swizzle_b32    v10, v8 offset:0x401f
  ds_swizzle_b32    v11, v9 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v8, v10
  v_add_f32_e32     v9, v9, v11
  ds_swizzle_b32    v10, v8 offset:0x201f
  ds_swizzle_b32    v11, v9 offset:0x201f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v8, v10
  v_add_f32_e32     v9, v9, v11
  ds_swizzle_b32    v10, v8 offset:0x101f
  ds_swizzle_b32    v11, v9 offset:0x101f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v8, v10
  v_add_f32_e32     v9, v9, v11
  ds_swizzle_b32    v10, v8 offset:0x081f
  ds_swizzle_b32    v11, v9 offset:0x081f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v8, v10
  v_add_f32_e32     v9, v9, v11
  ds_swizzle_b32    v10, v8 offset:0x041f
  ds_swizzle_b32    v11, v9 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v8, v10
  v_add_f32_e32     v9, v9, v11

  ; mean = sum / 128, var = max(sum2/128 - mean^2, 0), sd = sqrt(var)
  v_mul_f32_e32     v8, 0x3c000000, v8  ; mean (1/128 = 0x3c000000)
  v_mul_f32_e32     v9, 0x3c000000, v9  ; E[x^2]
  v_mul_f32_e32     v10, v8, v8
  v_sub_f32_e32     v9, v9, v10
  v_max_f32_e32     v9, 0, v9
  v_sqrt_f32_e32    v9, v9              ; sd
  v_mul_f32_e32     v10, 0x4009999a, v9 ; 2.15f * sd
  v_sub_f32_e32     v11, v8, v10        ; lo (zero)
  v_add_f32_e32     v12, v8, v10        ; hi
  v_sub_f32_e32     v12, v12, v11
  v_max_f32_e32     v12, 0, v12
  v_mul_f32_e32     v12, 0x3eaaaaab, v12 ; scale = (hi - lo) / 3.0f

  ; Round scale & zero through FP16 for exact CPU parity
  v_cvt_f16_f32_e32 v13, v12
  v_cvt_f16_f32_e32 v14, v11
  v_and_b32_e32     v13, 0xffff, v13
  v_and_b32_e32     v14, 0xffff, v14
  v_cvt_f32_f16_e32 v12, v13            ; r_scale
  v_cvt_f32_f16_e32 v11, v14            ; r_zero

  ; Lane 0 writes [h_scale | (h_zero << 16)] at dst + 0
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_and_saveexec_b32 s40, vcc_lo
  v_lshlrev_b32_e32 v15, 16, v14
  v_or_b32_e32      v15, v13, v15
  v_mov_b32_e32     v16, 0
  global_store_b32  v16, v15, s[12:13]
  s_mov_b32         exec_lo, s40

  ; inv_s = (r_scale > 1e-30f) ? 1.0f / r_scale : 0.0f
  v_rcp_f32_e32     v15, v12
  v_cmp_lt_f32_e32  vcc_lo, 0x0da24260, v12; 1e-30f
  v_cndmask_b32_e32 v15, 0, v15, vcc_lo

  ; Quantize 4 values -> clamp(round((v - r_zero) * inv_s), 0, 3) -> 1 byte
  v_sub_f32_e32     v4, v4, v11
  v_mul_f32_e32     v4, v4, v15
  v_rndne_f32_e32   v4, v4
  v_max_f32_e32     v4, 0, v4
  v_min_f32_e32     v4, 0x40400000, v4  ; 3.0f
  v_cvt_u32_f32_e32 v16, v4

  v_sub_f32_e32     v5, v5, v11
  v_mul_f32_e32     v5, v5, v15
  v_rndne_f32_e32   v5, v5
  v_max_f32_e32     v5, 0, v5
  v_min_f32_e32     v5, 0x40400000, v5
  v_cvt_u32_f32_e32 v17, v5
  v_lshlrev_b32_e32 v17, 2, v17
  v_or_b32_e32      v16, v16, v17

  v_sub_f32_e32     v6, v6, v11
  v_mul_f32_e32     v6, v6, v15
  v_rndne_f32_e32   v6, v6
  v_max_f32_e32     v6, 0, v6
  v_min_f32_e32     v6, 0x40400000, v6
  v_cvt_u32_f32_e32 v17, v6
  v_lshlrev_b32_e32 v17, 4, v17
  v_or_b32_e32      v16, v16, v17

  v_sub_f32_e32     v7, v7, v11
  v_mul_f32_e32     v7, v7, v15
  v_rndne_f32_e32   v7, v7
  v_max_f32_e32     v7, 0, v7
  v_min_f32_e32     v7, 0x40400000, v7
  v_cvt_u32_f32_e32 v17, v7
  v_lshlrev_b32_e32 v17, 6, v17
  v_or_b32_e32      v16, v16, v17

  v_add_nc_u32_e32  v18, 4, v0
  global_store_b8   v18, v16, s[12:13]

.Lsrkv_done:
  s_endpgm
.end_kernel
)ASM";

    // =============================================================================================
    // 2. dequant_kv_compress_f16 (WG = 32, grid = (DK/128, N_KV, H_KV))
    //    Dequantizes OSCAR2 / TQ2_QJL / TQ3_QJL block -> 128 FP16 values in contiguous scratch.
    //    LDS (1120 B):
    //      0x000..0x1ff : u[128] float
    //      0x200..0x3ff : s[128] float (QJL adjoint)
    //      0x400..0x41f : rot_m[4], jl_m[4]
    //      0x420..0x43f : c3[8] float
    // =============================================================================================
    out += R"ASM(
.kernel dequant_kv_compress_f16
  .workgroup_id x
  .workgroup_id y
  .workgroup_id z
  .vgprs 72
  .sgprs 64
  .lds 1152
  .kernarg_size 104

  s_load_b128 s[8:11],  s[0:1], 0x00    ; src_va(8:9), dst_va(10:11)
  s_load_b128 s[16:19], s[0:1], 0x10    ; src_nb1(16), src_nb2(17), dst_nb1(18), dst_nb2(19)
  s_load_b128 s[20:23], s[0:1], 0x20    ; mode(20), blk_bytes(21), is_key(22), pad0(23)
  s_load_b128 s[24:27], s[0:1], 0x30    ; rot_m[0..3]
  s_load_b128 s[28:31], s[0:1], 0x40    ; jl_m[0..3]
  s_load_b128 s[36:39], s[0:1], 0x50    ; exact_va(36:37), exact_map_va(38:39)
  s_load_b64  s[40:41], s[0:1], 0x60    ; exact_nb1(40), exact_nb2(41)
  s_waitcnt   lgkmcnt(0)

  ; dst_ptr = dst_va + s4*dst_nb2 + s3*dst_nb1 + s2*256 -> s[10:11]
  s_mul_i32    s32, s4, s19
  s_mul_hi_u32 s33, s4, s19
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_lshl_b32   s32, s2, 8
  s_lshr_b32   s33, s2, 24
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33

  ; Optional FP16 exact sink+recent bypass: if exact_map[s3] >= 0, copy exact row directly!
  s_or_b32     s32, s36, s37
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Ldqkv_no_exact
  s_or_b32     s32, s38, s39
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Ldqkv_no_exact
  s_lshl_b32   s32, s3, 2
  s_lshr_b32   s33, s3, 30
  s_add_u32    s38, s38, s32
  s_addc_u32   s39, s39, s33
  s_load_b32   s34, s[38:39], 0x0       ; exact slot
  s_waitcnt    lgkmcnt(0)
  s_cmp_lt_i32 s34, 0
  s_cbranch_scc1 .Ldqkv_no_exact
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s36, s36, s32
  s_addc_u32   s37, s37, s33
  s_mul_i32    s32, s34, s40
  s_mul_hi_u32 s33, s34, s40
  s_add_u32    s36, s36, s32
  s_addc_u32   s37, s37, s33
  s_lshl_b32   s32, s2, 8
  s_lshr_b32   s33, s2, 24
  s_add_u32    s36, s36, s32
  s_addc_u32   s37, s37, s33
  v_lshlrev_b32_e32 v13, 3, v0          ; 8*lane
  global_load_b64   v[10:11], v13, s[36:37]
  s_waitcnt         vmcnt(0)
  global_store_b64  v13, v[10:11], s[10:11]
  s_endpgm
.Ldqkv_no_exact:

  ; src_ptr = src_va + s4*src_nb2 + s3*src_nb1 + s2*blk_bytes -> s[8:9]
  s_mul_i32    s32, s4, s17
  s_mul_hi_u32 s33, s4, s17
  s_add_u32    s8, s8, s32
  s_addc_u32   s9, s9, s33
  s_mul_i32    s32, s3, s16
  s_mul_hi_u32 s33, s3, s16
  s_add_u32    s8, s8, s32
  s_addc_u32   s9, s9, s33
  s_mul_i32    s32, s2, s21
  s_mul_hi_u32 s33, s2, s21
  s_add_u32    s8, s8, s32
  s_addc_u32   s9, s9, s33

  s_load_b32   s34, s[8:9], 0x0         ; header [lo16 | hi16<<16]
  s_waitcnt    lgkmcnt(0)
  v_lshlrev_b32_e32 v1, 4, v0           ; 16*lane (4 floats LDS byte offset)

  ; Guard against uninitialized/poisoned KV cells (FP16 Inf/NaN exponent 0x7c00 in lo16 or hi16)
  s_and_b32    s35, s34, 0x7c00
  s_cmp_eq_u32 s35, 0x7c00
  s_cbranch_scc1 .Ldqkv_tq_zero
  s_and_b32    s35, s34, 0x7c000000
  s_cmp_eq_u32 s35, 0x7c000000
  s_cbranch_scc1 .Ldqkv_tq_zero

  s_cmp_eq_u32 s20, 0
  s_cbranch_scc0 .Ldqkv_tq

  ; --- OSCAR2 dequant ---
  s_and_b32    s35, s34, 0xffff
  s_lshr_b32   s36, s34, 16
  v_mov_b32_e32     v2, s35
  v_mov_b32_e32     v3, s36
  v_cvt_f32_f16_e32 v2, v2              ; scale
  v_cvt_f32_f16_e32 v3, v3              ; zero
  v_add_nc_u32_e32  v4, 4, v0
  global_load_u8    v5, v4, s[8:9]
  s_waitcnt         vmcnt(0)
  v_and_b32_e32     v6, 3, v5
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v6, v6, v2, v3
  v_lshrrev_b32_e32 v7, 2, v5
  v_and_b32_e32     v7, 3, v7
  v_cvt_f32_u32_e32 v7, v7
  v_fma_f32         v7, v7, v2, v3
  v_lshrrev_b32_e32 v8, 4, v5
  v_and_b32_e32     v8, 3, v8
  v_cvt_f32_u32_e32 v8, v8
  v_fma_f32         v8, v8, v2, v3
  v_lshrrev_b32_e32 v9, 6, v5
  v_and_b32_e32     v9, 3, v9
  v_cvt_f32_u32_e32 v9, v9
  v_fma_f32         v9, v9, v2, v3
  ds_store_b128     v1, v[6:9]
  s_waitcnt         lgkmcnt(0)

  ; FWHT-128 in LDS 0x000
  s_mov_b32 s42, 1
  s_mov_b32 s43, 0
.Ldqkv_ofw_s:
  s_sub_u32 s44, s42, 1
  s_mov_b32 s45, 0
.Ldqkv_ofw_p:
  v_add_nc_u32_e32  v2, s45, v0
  v_lshrrev_b32_e32 v3, s43, v2
  v_and_b32_e32     v10, s44, v2
  v_lshlrev_b32_e32 v3, s43, v3
  v_lshlrev_b32_e32 v3, 1, v3
  v_add_nc_u32_e32  v3, v3, v10
  v_add_nc_u32_e32  v10, s42, v3
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshlrev_b32_e32 v10, 2, v10
  ds_load_b32       v4, v3
  ds_load_b32       v5, v10
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v3, v6
  ds_store_b32      v10, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s45, s45, 32
  s_cmp_lt_u32      s45, 64
  s_cbranch_scc1    .Ldqkv_ofw_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ldqkv_ofw_s

  ds_load_b128      v[6:9], v1
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v6, 0x3db504f3, v6
  v_mul_f32_e32     v7, 0x3db504f3, v7
  v_mul_f32_e32     v8, 0x3db504f3, v8
  v_mul_f32_e32     v9, 0x3db504f3, v9
  s_branch          .Ldqkv_store_f16

  ; --- TQ2_QJL / TQ3_QJL dequant ---
.Ldqkv_tq:
  s_and_b32    s35, s34, 0xffff         ; norm_x_f16
  s_lshr_b32   s36, s34, 16             ; norm_r_f16
  v_mov_b32_e32     v2, s35
  v_cvt_f32_f16_e32 v2, v2              ; nx
  v_mov_b32_e32     v3, s36
  v_cvt_f32_f16_e32 v3, v3              ; nr
  v_cmp_eq_f32_e32  vcc_lo, 0, v2
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_cmp_eq_u32      vcc_lo, 0
  s_cbranch_scc0    .Ldqkv_tq_zero

  ; Populate LDS masks + c3 centroids
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_and_saveexec_b32 s40, vcc_lo
  v_mov_b32_e32 v10, 0x400
  v_mov_b32_e32 v11, s24
  ds_store_b32  v10, v11 offset:0
  v_mov_b32_e32 v11, s25
  ds_store_b32  v10, v11 offset:4
  v_mov_b32_e32 v11, s26
  ds_store_b32  v10, v11 offset:8
  v_mov_b32_e32 v11, s27
  ds_store_b32  v10, v11 offset:12
  v_mov_b32_e32 v11, s28
  ds_store_b32  v10, v11 offset:16
  v_mov_b32_e32 v11, s29
  ds_store_b32  v10, v11 offset:20
  v_mov_b32_e32 v11, s30
  ds_store_b32  v10, v11 offset:24
  v_mov_b32_e32 v11, s31
  ds_store_b32  v10, v11 offset:28
  v_mov_b32_e32 v11, 0xc009b99c
  ds_store_b32  v10, v11 offset:32
  v_mov_b32_e32 v11, 0xbfac0529
  ds_store_b32  v10, v11 offset:36
  v_mov_b32_e32 v11, 0xbf418987
  ds_store_b32  v10, v11 offset:40
  v_mov_b32_e32 v11, 0xbe7afb7f
  ds_store_b32  v10, v11 offset:44
  v_mov_b32_e32 v11, 0x3e7afb7f
  ds_store_b32  v10, v11 offset:48
  v_mov_b32_e32 v11, 0x3f418987
  ds_store_b32  v10, v11 offset:52
  v_mov_b32_e32 v11, 0x3fac0529
  ds_store_b32  v10, v11 offset:56
  v_mov_b32_e32 v11, 0x4009b99c
  ds_store_b32  v10, v11 offset:60
  ; c2[4] LUT at 0x440
  v_mov_b32_e32 v11, 0xbfc15564
  ds_store_b32  v10, v11 offset:64
  v_mov_b32_e32 v11, 0xbee7d373
  ds_store_b32  v10, v11 offset:68
  v_mov_b32_e32 v11, 0x3ee7d373
  ds_store_b32  v10, v11 offset:72
  v_mov_b32_e32 v11, 0x3fc15564
  ds_store_b32  v10, v11 offset:76
  s_mov_b32     exec_lo, s40
  s_waitcnt     lgkmcnt(0)

  v_mul_f32_e32 v12, 0x3db504f3, v2     ; nx * inv_sqrt128
  s_cmp_eq_u32  s20, 2
  s_cbranch_scc1 .Ldqkv_tq3

  ; TQ2_QJL unpack 4 centroids/lane via LDS LUT at 0x440
  v_add_nc_u32_e32  v4, 4, v0
  global_load_u8    v5, v4, s[8:9]
  s_waitcnt         vmcnt(0)
  v_and_b32_e32     v13, 3, v5
  v_lshlrev_b32_e32 v13, 2, v13
  v_add_nc_u32_e32  v13, 0x440, v13
  ds_load_b32       v6, v13
  v_lshrrev_b32_e32 v13, 2, v5
  v_and_b32_e32     v13, 3, v13
  v_lshlrev_b32_e32 v13, 2, v13
  v_add_nc_u32_e32  v13, 0x440, v13
  ds_load_b32       v7, v13
  v_lshrrev_b32_e32 v13, 4, v5
  v_and_b32_e32     v13, 3, v13
  v_lshlrev_b32_e32 v13, 2, v13
  v_add_nc_u32_e32  v13, 0x440, v13
  ds_load_b32       v8, v13
  v_lshrrev_b32_e32 v13, 6, v5
  v_and_b32_e32     v13, 3, v13
  v_lshlrev_b32_e32 v13, 2, v13
  v_add_nc_u32_e32  v13, 0x440, v13
  ds_load_b32       v9, v13
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v6, v12, v6
  v_mul_f32_e32     v7, v12, v7
  v_mul_f32_e32     v8, v12, v8
  v_mul_f32_e32     v9, v12, v9

  ds_store_b128     v1, v[6:9]
  s_mov_b32         s46, 36
  s_branch          .Ldqkv_qjl

.Ldqkv_tq3:
  ; TQ3_QJL unpack: grp = lane>>1, load 3 bytes at 4 + grp*3, select low/high 12 bits
  v_lshrrev_b32_e32 v4, 1, v0
  v_mul_lo_u32      v4, v4, 3
  v_add_nc_u32_e32  v4, 4, v4
  global_load_u8    v13, v4, s[8:9]
  global_load_u8    v14, v4, s[8:9] offset:1
  global_load_u8    v15, v4, s[8:9] offset:2
  s_waitcnt         vmcnt(0)
  v_lshlrev_b32_e32 v14, 8, v14
  v_lshlrev_b32_e32 v15, 16, v15
  v_or_b32_e32      v13, v13, v14
  v_or_b32_e32      v13, v13, v15
  v_and_b32_e32     v14, 1, v0
  v_mul_lo_u32      v14, v14, 12
  v_lshrrev_b32_e32 v13, v14, v13       ; 4 x 3-bit indices in low 12 bits
  ; Lookup 4 centroids from LDS 0x420
  v_and_b32_e32     v14, 7, v13
  v_lshlrev_b32_e32 v14, 2, v14
  v_add_nc_u32_e32  v14, 0x420, v14
  ds_load_b32       v6, v14
  v_lshrrev_b32_e32 v14, 3, v13
  v_and_b32_e32     v14, 7, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_add_nc_u32_e32  v14, 0x420, v14
  ds_load_b32       v7, v14
  v_lshrrev_b32_e32 v14, 6, v13
  v_and_b32_e32     v14, 7, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_add_nc_u32_e32  v14, 0x420, v14
  ds_load_b32       v8, v14
  v_lshrrev_b32_e32 v14, 9, v13
  v_and_b32_e32     v14, 7, v14
  v_lshlrev_b32_e32 v14, 2, v14
  v_add_nc_u32_e32  v14, 0x420, v14
  ds_load_b32       v9, v14
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v6, v12, v6
  v_mul_f32_e32     v7, v12, v7
  v_mul_f32_e32     v8, v12, v8
  v_mul_f32_e32     v9, v12, v9
  ds_store_b128     v1, v[6:9]
  s_mov_b32         s46, 52

.Ldqkv_qjl:
  s_waitcnt         lgkmcnt(0)
  ; Check nr != 0
  v_cmp_eq_f32_e32  vcc_lo, 0, v3
  s_cmp_eq_u32      vcc_lo, 0
  s_cbranch_scc0    .Ldqkv_unrot

  ; qjl_factor = is_key ? (sqrt(pi/2)/128 = 0x3c206c99) : (sqrt(2/pi)/128 = 0x3bcc422a)
  s_mov_b32         s47, 0x3bcc422a
  s_cmp_eq_u32      s22, 0
  s_cbranch_scc1    .Ldqkv_qf_v
  s_mov_b32         s47, 0x3c206c99
.Ldqkv_qf_v:
  v_mul_f32_e32     v13, v2, v3
  v_mul_f32_e32     v13, s47, v13       ; rs = nx * nr * qjl_factor
  v_xor_b32_e32     v14, 0x80000000, v13 ; -rs

  v_lshrrev_b32_e32 v4, 1, v0
  v_add_nc_u32_e32  v4, s46, v4
  global_load_u8    v5, v4, s[8:9]
  s_waitcnt         vmcnt(0)
  v_and_b32_e32     v15, 1, v0
  v_lshlrev_b32_e32 v15, 2, v15         ; 0 or 4
  v_lshrrev_b32_e32 v5, v15, v5

  v_and_b32_e32     v16, 1, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v6, v14, v13, vcc_lo
  v_and_b32_e32     v16, 2, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v7, v14, v13, vcc_lo
  v_and_b32_e32     v16, 4, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v8, v14, v13, vcc_lo
  v_and_b32_e32     v16, 8, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v16
  v_cndmask_b32_e32 v9, v14, v13, vcc_lo
  v_add_nc_u32_e32  v20, 0x200, v1
  ds_store_b128     v20, v[6:9]
  s_waitcnt         lgkmcnt(0)

  ; JL adjoint FWHT-128 in LDS 0x200
  s_mov_b32 s42, 1
  s_mov_b32 s43, 0
.Ldqkv_jla_s:
  s_sub_u32 s44, s42, 1
  s_mov_b32 s45, 0
.Ldqkv_jla_p:
  v_add_nc_u32_e32  v4, s45, v0
  v_lshrrev_b32_e32 v5, s43, v4
  v_and_b32_e32     v10, s44, v4
  v_lshlrev_b32_e32 v5, s43, v5
  v_lshlrev_b32_e32 v5, 1, v5
  v_add_nc_u32_e32  v5, v5, v10
  v_add_nc_u32_e32  v10, s42, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v10, 2, v10
  v_add_nc_u32_e32  v5, 0x200, v5
  v_add_nc_u32_e32  v10, 0x200, v10
  ds_load_b32       v6, v5
  ds_load_b32       v7, v10
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v5, v8
  ds_store_b32      v10, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s45, s45, 32
  s_cmp_lt_u32      s45, 64
  s_cbranch_scc1    .Ldqkv_jla_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ldqkv_jla_s

  ; Apply jl_m signs to s[0..127] and add to u[0..127]
  ds_load_b128      v[6:9], v20
  ds_load_b128      v[12:15], v1
  v_lshrrev_b32_e32 v4, 3, v0
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x410, v4
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v4, 7, v0
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshrrev_b32_e32 v5, v4, v5
  v_xor_b32_e32     v10, 0x80000000, v6
  v_and_b32_e32     v11, 1, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v6, v10, v6, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v7
  v_and_b32_e32     v11, 2, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v7, v10, v7, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v8
  v_and_b32_e32     v11, 4, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v8, v10, v8, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v9
  v_and_b32_e32     v11, 8, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v9, v10, v9, vcc_lo
  v_add_f32_e32     v6, v12, v6
  v_add_f32_e32     v7, v13, v7
  v_add_f32_e32     v8, v14, v8
  v_add_f32_e32     v9, v15, v9
  ds_store_b128     v1, v[6:9]
  s_waitcnt         lgkmcnt(0)

.Ldqkv_unrot:
  ; Unrotate FWHT-128 in LDS 0x000
  s_mov_b32 s42, 1
  s_mov_b32 s43, 0
.Ldqkv_ufw_s:
  s_sub_u32 s44, s42, 1
  s_mov_b32 s45, 0
.Ldqkv_ufw_p:
  v_add_nc_u32_e32  v4, s45, v0
  v_lshrrev_b32_e32 v5, s43, v4
  v_and_b32_e32     v10, s44, v4
  v_lshlrev_b32_e32 v5, s43, v5
  v_lshlrev_b32_e32 v5, 1, v5
  v_add_nc_u32_e32  v5, v5, v10
  v_add_nc_u32_e32  v10, s42, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v10, 2, v10
  ds_load_b32       v6, v5
  ds_load_b32       v7, v10
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v5, v8
  ds_store_b32      v10, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s45, s45, 32
  s_cmp_lt_u32      s45, 64
  s_cbranch_scc1    .Ldqkv_ufw_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ldqkv_ufw_s

  ds_load_b128      v[6:9], v1
  v_lshrrev_b32_e32 v4, 3, v0
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x400, v4
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v4, 7, v0
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshrrev_b32_e32 v5, v4, v5
  v_mul_f32_e32     v6, 0x3db504f3, v6
  v_mul_f32_e32     v7, 0x3db504f3, v7
  v_mul_f32_e32     v8, 0x3db504f3, v8
  v_mul_f32_e32     v9, 0x3db504f3, v9
  v_xor_b32_e32     v10, 0x80000000, v6
  v_and_b32_e32     v11, 1, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v6, v10, v6, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v7
  v_and_b32_e32     v11, 2, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v7, v10, v7, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v8
  v_and_b32_e32     v11, 4, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v8, v10, v8, vcc_lo
  v_xor_b32_e32     v10, 0x80000000, v9
  v_and_b32_e32     v11, 8, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v11
  v_cndmask_b32_e32 v9, v10, v9, vcc_lo
  s_branch          .Ldqkv_store_f16

.Ldqkv_tq_zero:
  v_mov_b32_e32     v6, 0
  v_mov_b32_e32     v7, 0
  v_mov_b32_e32     v8, 0
  v_mov_b32_e32     v9, 0

.Ldqkv_store_f16:
  ; Clamp finite FP32 to [-65504, +65504] before FP16 conversion so uninitialized masked KV cells never overflow to Inf!
  v_min_f32_e32     v6, 0x477fe000, v6
  v_max_f32_e32     v6, 0xc77fe000, v6
  v_min_f32_e32     v7, 0x477fe000, v7
  v_max_f32_e32     v7, 0xc77fe000, v7
  v_min_f32_e32     v8, 0x477fe000, v8
  v_max_f32_e32     v8, 0xc77fe000, v8
  v_min_f32_e32     v9, 0x477fe000, v9
  v_max_f32_e32     v9, 0xc77fe000, v9
  ; Pack v6,v7 -> v10 (2xFP16) and v8,v9 -> v11 (2xFP16), store 8B coalesced
  v_cvt_f16_f32_e32 v10, v6
  v_cvt_f16_f32_e32 v12, v7
  v_and_b32_e32     v10, 0xffff, v10
  v_lshlrev_b32_e32 v12, 16, v12
  v_or_b32_e32      v10, v10, v12
  v_cvt_f16_f32_e32 v11, v8
  v_cvt_f16_f32_e32 v12, v9
  v_and_b32_e32     v11, 0xffff, v11
  v_lshlrev_b32_e32 v12, 16, v12
  v_or_b32_e32      v11, v11, v12
  v_lshlrev_b32_e32 v13, 3, v0          ; 8*lane
  global_store_b64  v13, v[10:11], s[10:11]
  s_endpgm
.end_kernel
)ASM";

    // =============================================================================================
    // 3. fattn_ggml_oscar2_d128_f32 (WG = 256 = 8 Wave32s, grid = (H_Q, B, 1))
    //    Register-resident 4-token pipelined decode for GGML_OP_FLASH_ATTN_EXT (N_Q==1, DK==DV==128).
    //    In-LDS FWHT-128 for Q rotation & output unrotation, F16 mask fast-skip, optional sinks!
    //
    //    LDS (9280 B):
    //      0x0000..0x01ff : q_rot[128] float (512 B)
    //      0x0200..0x11ff : partial_acc_rot[8][128] float (4096 B)
    //      0x1200..0x121f : m_wave[8] float (32 B)
    //      0x1220..0x123f : l_wave[8] float (32 B)
    //      0x1240..0x143f : q_orig[128] float (512 B)
    //      0x1440..0x243f : partial_acc_exact[8][128] float (4096 B)
    // =============================================================================================
    out += R"ASM(
.kernel fattn_ggml_oscar2_d128_f32
  .workgroup_id x
  .workgroup_id y
  .vgprs 80
  .sgprs 96
  .lds 9280
  .kernarg_size 192

  s_load_b128 s[8:11],  s[0:1], 0x00    ; q_va(8:9), k_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10    ; v_va(12:13), mask_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x20    ; sinks_va(16:17), dst_va(18:19)
  s_load_b128 s[20:23], s[0:1], 0x30    ; N_KV(20), H_Q(21), gqa(22), scale_log2e(23)
  s_load_b128 s[24:27], s[0:1], 0x40    ; q_nb2(24), q_nb3(25), k_nb1(26), k_nb2(27)
  s_load_b128 s[28:31], s[0:1], 0x50    ; k_nb3(28), v_nb1(29), v_nb2(30), v_nb3(31)
  s_load_b128 s[32:35], s[0:1], 0x60    ; m_nb2(32), m_nb3(33), m_ne2(34), m_ne3(35)
  s_load_b128 s[36:39], s[0:1], 0x70    ; dst_nb1(36), dst_nb3(37), sinks_nb0(38), sinks_nb1(39)
  s_load_b64  s[40:41], s[0:1], 0x80    ; sinks_ne1(40), emap_nb1(41)
  s_load_b64  s[86:87], s[0:1], 0x88    ; k_exact_va(86:87)
  s_load_b64  s[88:89], s[0:1], 0x90    ; v_exact_va(88:89)
  s_load_b64  s[82:83], s[0:1], 0x98    ; exact_map_va(82:83)
  s_load_b64  s[84:85], s[0:1], 0xa0    ; k_ex_nb1(84), k_ex_nb2(85)
  s_load_b64  s[90:91], s[0:1], 0xa8    ; k_ex_nb3(90), v_ex_nb1(91)
  s_load_b64  s[92:93], s[0:1], 0xb0    ; v_ex_nb2(92), v_ex_nb3(93)
  s_load_b32  s94,      s[0:1], 0xb8    ; emap_ne1(94)
  s_waitcnt   lgkmcnt(0)

  ; Save emap_nb1 in s49 before s41 is reused for h_kv
  s_mov_b32 s49, s41
  ; Move k_ex_nb1(84), k_ex_nb2(85) out of s84/s85 -> s47=k_ex_nb2, s48=k_ex_nb3, s90=k_ex_nb1
  s_mov_b32 s48, s90
  s_mov_b32 s90, s84
  s_mov_b32 s47, s85
  ; s84 = has_exact = (k_exact_va != 0 && v_exact_va != 0 && exact_map_va != 0)
  s_mov_b32    s84, 0
  s_or_b32     s43, s86, s87
  s_cmp_eq_u32 s43, 0
  s_cbranch_scc1 .Lgosc_ex_init_dn
  s_or_b32     s43, s88, s89
  s_cmp_eq_u32 s43, 0
  s_cbranch_scc1 .Lgosc_ex_init_dn
  s_or_b32     s43, s82, s83
  s_cmp_eq_u32 s43, 0
  s_cbranch_scc1 .Lgosc_ex_init_dn
  s_mov_b32    s84, 1
.Lgosc_ex_init_dn:

  ; s2 = h_q, s3 = batch
  s_cmp_ge_u32 s2, s21
  s_cbranch_scc1 .Lgosc_done

  ; h_kv = h_q / gqa -> s41
  s_mov_b32 s41, 0
  s_mov_b32 s42, s2
.Lgosc_div:
  s_cmp_ge_u32 s42, s22
  s_cbranch_scc0 .Lgosc_div_dn
  s_sub_u32 s42, s42, s22
  s_add_u32 s41, s41, 1
  s_branch  .Lgosc_div
.Lgosc_div_dn:

  ; Advance Q -> q_va + h_q*q_nb2 + batch*q_nb3
  s_mul_i32    s43, s2, s24
  s_mul_hi_u32 s44, s2, s24
  s_add_u32    s8, s8, s43
  s_addc_u32   s9, s9, s44
  s_mul_i32    s43, s3, s25
  s_mul_hi_u32 s44, s3, s25
  s_add_u32    s8, s8, s43
  s_addc_u32   s9, s9, s44

  ; Advance K -> k_va + h_kv*k_nb2 + batch*k_nb3
  s_mul_i32    s43, s41, s27
  s_mul_hi_u32 s44, s41, s27
  s_add_u32    s10, s10, s43
  s_addc_u32   s11, s11, s44
  s_mul_i32    s43, s3, s28
  s_mul_hi_u32 s44, s3, s28
  s_add_u32    s10, s10, s43
  s_addc_u32   s11, s11, s44

  ; Advance V -> v_va + h_kv*v_nb2 + batch*v_nb3
  s_mul_i32    s43, s41, s30
  s_mul_hi_u32 s44, s41, s30
  s_add_u32    s12, s12, s43
  s_addc_u32   s13, s13, s44
  s_mul_i32    s43, s3, s31
  s_mul_hi_u32 s44, s3, s31
  s_add_u32    s12, s12, s43
  s_addc_u32   s13, s13, s44

  ; Advance dst -> dst_va + h_q*dst_nb1 + batch*dst_nb3
  s_mul_i32    s43, s2, s36
  s_mul_hi_u32 s44, s2, s36
  s_add_u32    s18, s18, s43
  s_addc_u32   s19, s19, s44
  s_mul_i32    s43, s3, s37
  s_mul_hi_u32 s44, s3, s37
  s_add_u32    s18, s18, s43
  s_addc_u32   s19, s19, s44

  ; Advance exact pointers if has_exact != 0
  s_cmp_eq_u32 s84, 0
  s_cbranch_scc1 .Lgosc_ex_adv_dn
  ; k_exact += h_kv*k_ex_nb2(s47) + batch*k_ex_nb3(s48)
  s_mul_i32    s43, s41, s47
  s_mul_hi_u32 s44, s41, s47
  s_add_u32    s86, s86, s43
  s_addc_u32   s87, s87, s44
  s_mul_i32    s43, s3, s48
  s_mul_hi_u32 s44, s3, s48
  s_add_u32    s86, s86, s43
  s_addc_u32   s87, s87, s44
  ; v_exact += h_kv*v_ex_nb2(s92) + batch*v_ex_nb3(s93)
  s_mul_i32    s43, s41, s92
  s_mul_hi_u32 s44, s41, s92
  s_add_u32    s88, s88, s43
  s_addc_u32   s89, s89, s44
  s_mul_i32    s43, s3, s93
  s_mul_hi_u32 s44, s3, s93
  s_add_u32    s88, s88, s43
  s_addc_u32   s89, s89, s44
  ; exact_map += (batch % emap_ne1(s94)) * emap_nb1(s49)
  s_mov_b32    s43, s3
.Lgosc_em_mod:
  s_cmp_ge_u32 s43, s94
  s_cbranch_scc0 .Lgosc_em_mod_dn
  s_sub_u32    s43, s43, s94
  s_branch     .Lgosc_em_mod
.Lgosc_em_mod_dn:
  s_mul_i32    s44, s43, s49
  s_mul_hi_u32 s42, s43, s49
  s_add_u32    s82, s82, s44
  s_addc_u32   s83, s83, s42
.Lgosc_ex_adv_dn:

  ; Advance mask if mask_va != 0 (s45 = has_mask)
  s_or_b32     s45, s14, s15
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lgosc_nomask
  s_mov_b32 s43, s2
.Lgosc_m2:
  s_cmp_ge_u32 s43, s34
  s_cbranch_scc0 .Lgosc_m2d
  s_sub_u32 s43, s43, s34
  s_branch  .Lgosc_m2
.Lgosc_m2d:
  s_mov_b32 s44, s3
.Lgosc_m3:
  s_cmp_ge_u32 s44, s35
  s_cbranch_scc0 .Lgosc_m3d
  s_sub_u32 s44, s44, s35
  s_branch  .Lgosc_m3
.Lgosc_m3d:
  s_mul_i32    s46, s43, s32
  s_mul_hi_u32 s47, s43, s32
  s_add_u32    s14, s14, s46
  s_addc_u32   s15, s15, s47
  s_mul_i32    s46, s44, s33
  s_mul_hi_u32 s47, s44, s33
  s_add_u32    s14, s14, s46
  s_addc_u32   s15, s15, s47
.Lgosc_nomask:

  ; Advance sinks if sinks_va != 0 (s46 = has_sinks)
  s_or_b32     s46, s16, s17
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Lgosc_nosink
  s_mov_b32 s44, s3
.Lgosc_s1:
  s_cmp_ge_u32 s44, s40
  s_cbranch_scc0 .Lgosc_s1d
  s_sub_u32 s44, s44, s40
  s_branch  .Lgosc_s1
.Lgosc_s1d:
  s_mul_i32    s47, s2, s38
  s_mul_hi_u32 s48, s2, s38
  s_add_u32    s16, s16, s47
  s_addc_u32   s17, s17, s48
  s_mul_i32    s47, s44, s39
  s_mul_hi_u32 s48, s44, s39
  s_add_u32    s16, s16, s47
  s_addc_u32   s17, s17, s48
.Lgosc_nosink:

  ; wave_id = v0 >> 5 -> s50, lane = v0 & 31 -> v1
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s50, v2
  v_and_b32_e32 v1, 31, v0
  s_waitcnt_depctr depctr_va_sdst(0)

  ; Wave 0 loads Q[0..127], saves q_orig to LDS 0x1240, and computes FWHT-128 -> LDS 0x000..0x1ff
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc0 .Lgosc_wait_q
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[8:9]
  s_waitcnt         vmcnt(0)
  ds_store_b128     v2, v[4:7]
  v_add_nc_u32_e32  v3, 0x1240, v2
  ds_store_b128     v3, v[4:7]
  s_waitcnt         lgkmcnt(0)

  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Lgosc_qfw_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Lgosc_qfw_p:
  v_add_nc_u32_e32  v3, s54, v1
  v_lshrrev_b32_e32 v4, s52, v3
  v_and_b32_e32     v5, s53, v3
  v_lshlrev_b32_e32 v4, s52, v4
  v_lshlrev_b32_e32 v4, 1, v4
  v_add_nc_u32_e32  v4, v4, v5
  v_add_nc_u32_e32  v5, s51, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 2, v5
  ds_load_b32       v6, v4
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v4, v8
  ds_store_b32      v5, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s54, s54, 32
  s_cmp_lt_u32      s54, 64
  s_cbranch_scc1    .Lgosc_qfw_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Lgosc_qfw_s

  ds_load_b128      v[4:7], v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v4, 0x3db504f3, v4
  v_mul_f32_e32     v5, 0x3db504f3, v5
  v_mul_f32_e32     v6, 0x3db504f3, v6
  v_mul_f32_e32     v7, 0x3db504f3, v7
  ds_store_b128     v2, v[4:7]
  s_waitcnt         lgkmcnt(0)

.Lgosc_wait_q:
  s_barrier

  ; Every wave loads its 4 q_rot elements into v16..v19 + computes q_sum = v20
  v_lshlrev_b32_e32 v2, 4, v1
  ds_load_b128      v[16:19], v2
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v20, v16, v17
  v_add_f32_e32     v20, v20, v18
  v_add_f32_e32     v20, v20, v19
  ; Wave32 reduce q_sum -> v20
  ds_swizzle_b32    v3, v20 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v20, v20, v3
  ds_swizzle_b32    v3, v20 offset:0x201f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v20, v20, v3
  ds_swizzle_b32    v3, v20 offset:0x101f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v20, v20, v3
  ds_swizzle_b32    v3, v20 offset:0x081f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v20, v20, v3
  ds_swizzle_b32    v3, v20 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v20, v20, v3
  v_readfirstlane_b32 s55, v20          ; q_sum scalar

  ; Wave-local online softmax state & 4+4 VGPR accumulators (v24..v27 rot, v28..v31 exact)
  s_mov_b32     s56, 0xff800000         ; m_max = -inf
  s_mov_b32     s57, 0                  ; l_sum = 0.0f
  s_mov_b32     s85, 0                  ; u4_rem = 0
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0

  ; Split-KV across 8 waves: chunk rounded up to multiple of 4 so t*2 is 8-byte aligned for s_load_b64!
  s_add_u32     s51, s20, 31
  s_lshr_b32    s51, s51, 5
  s_lshl_b32    s51, s51, 2             ; chunk = ceil(N_KV / 32) * 4
  s_mul_i32     s52, s50, s51           ; t = wave_id * chunk
  s_add_u32     s53, s52, s51           ; t_end
  s_min_u32     s53, s53, s20
  s_cmp_ge_u32  s52, s53
  s_cbranch_scc1 .Lgosc_kv_done

  ; Precompute running K/V pointers for token t -> s[60:61] (K), s[62:63] (V)
  s_mul_i32     s43, s52, s26
  s_mul_hi_u32  s44, s52, s26
  s_add_u32     s60, s10, s43
  s_addc_u32    s61, s11, s44
  s_mul_i32     s43, s52, s29
  s_mul_hi_u32  s44, s52, s29
  s_add_u32     s62, s12, s43
  s_addc_u32    s63, s13, s44

  ; Advance mask pointer to t*2 -> s[64:65], exact_map pointer to t*4 -> s[82:83]
  s_lshl_b32    s43, s52, 1
  s_lshr_b32    s44, s52, 31
  s_add_u32     s64, s14, s43
  s_addc_u32    s65, s15, s44
  s_lshl_b32    s43, s52, 2
  s_lshr_b32    s44, s52, 30
  s_add_u32     s82, s82, s43
  s_addc_u32    s83, s83, s44

  ; Precompute 2*k_nb1, 3*k_nb1, 4*k_nb1 -> v60, v61, s66; 2*v_nb1, 3*v_nb1, 4*v_nb1 -> v62, v63, s67
  v_add_nc_u32_e32 v58, 4, v1           ; 4 + lane (token 0 qs offset)
  v_add_nc_u32_e32 v59, s26, v58        ; k_nb1 + 4 + lane
  v_add_nc_u32_e32 v60, s26, v59        ; 2*k_nb1 + 4 + lane
  v_add_nc_u32_e32 v61, s26, v60        ; 3*k_nb1 + 4 + lane
  s_lshl_b32       s66, s26, 2          ; 4*k_nb1
  v_add_nc_u32_e32 v62, s29, v58        ; v_nb1 + 4 + lane
  v_add_nc_u32_e32 v63, s29, v62        ; 2*v_nb1 + 4 + lane
  v_add_nc_u32_e32 v64, s29, v63        ; 3*v_nb1 + 4 + lane
  s_lshl_b32       s67, s29, 2          ; 4*v_nb1

  ; 4-token unrolled main loop
  s_sub_u32     s54, s53, 3             ; t_u4_end = t_end - 3 (only if t_end >= 4)
  s_cmp_lt_u32  s53, 4
  s_cbranch_scc1 .Lgosc_tail_chk

.Lgosc_u4_lp:
  s_cmp_ge_u32  s52, s54
  s_cbranch_scc1 .Lgosc_tail_chk

  ; Fast exact_map check: if has_exact && any of 4 slots >= 0, run 4 scalar exact-aware steps!
  s_cmp_eq_u32  s84, 0
  s_cbranch_scc1 .Lgosc_u4_noex
  s_load_b128   s[92:95], s[82:83], 0x0
  s_waitcnt     lgkmcnt(0)
  s_and_b32     s43, s92, s93
  s_and_b32     s43, s43, s94
  s_and_b32     s43, s43, s95
  s_cmp_lt_i32  s43, 0
  s_cbranch_scc1 .Lgosc_u4_noex
  s_mov_b32     s85, 4
  s_branch      .Lgosc_t1_body
.Lgosc_u4_noex:

  ; Optional F16 mask load (4 consecutive FP16 values = 8 bytes!)
  s_cmp_eq_u32  s45, 0
  s_cbranch_scc1 .Lgosc_u4_nomask
  s_load_b64    s[72:73], s[64:65], 0x0
  s_waitcnt     lgkmcnt(0)
  ; Fast-skip if ALL 4 mask entries are -inf (0xfc00)!
  s_cmp_eq_u32  s72, 0xfc00fc00
  s_cbranch_scc0 .Lgosc_u4_mactive
  s_cmp_eq_u32  s73, 0xfc00fc00
  s_cbranch_scc1 .Lgosc_u4_skip
.Lgosc_u4_mactive:
  s_and_b32     s74, s72, 0xffff        ; m0_f16
  s_lshr_b32    s75, s72, 16            ; m1_f16
  s_and_b32     s76, s73, 0xffff        ; m2_f16
  s_lshr_b32    s77, s73, 16            ; m3_f16
  s_branch      .Lgosc_u4_load
.Lgosc_u4_nomask:
  s_mov_b32     s74, 0
  s_mov_b32     s75, 0
  s_mov_b32     s76, 0
  s_mov_b32     s77, 0

.Lgosc_u4_load:
  ; Issue all 4 K headers + 4 K qs + 4 V headers + 4 V qs in flight!
  s_load_b32    s68, s[60:61], 0x0      ; K0 hdr
  s_load_b32    s69, s[60:61], s26      ; K1 hdr
  s_lshl_b32    s43, s26, 1
  s_load_b32    s70, s[60:61], s43      ; K2 hdr
  s_add_u32     s43, s43, s26
  s_load_b32    s71, s[60:61], s43      ; K3 hdr

  s_load_b32    s78, s[62:63], 0x0      ; V0 hdr
  s_load_b32    s79, s[62:63], s29      ; V1 hdr
  s_lshl_b32    s43, s29, 1
  s_load_b32    s80, s[62:63], s43      ; V2 hdr
  s_add_u32     s43, s43, s29
  s_load_b32    s81, s[62:63], s43      ; V3 hdr

  global_load_u8 v32, v58, s[60:61]     ; K0 qs
  global_load_u8 v33, v59, s[60:61]     ; K1 qs
  global_load_u8 v34, v60, s[60:61]     ; K2 qs
  global_load_u8 v35, v61, s[60:61]     ; K3 qs
  global_load_u8 v36, v58, s[62:63]     ; V0 qs
  global_load_u8 v37, v62, s[62:63]     ; V1 qs
  global_load_u8 v38, v63, s[62:63]     ; V2 qs
  global_load_u8 v39, v64, s[62:63]     ; V3 qs

  s_waitcnt     vmcnt(4) lgkmcnt(0)     ; wait for K0..K3 qs + all headers

  ; Zero K/V headers for any -inf masked slot (prevents 0*NaN from uninitialized KV cells!)
  s_cmp_eq_u32  s74, 0xfc00
  s_cselect_b32 s68, 0, s68
  s_cselect_b32 s78, 0, s78
  s_cmp_eq_u32  s75, 0xfc00
  s_cselect_b32 s69, 0, s69
  s_cselect_b32 s79, 0, s79
  s_cmp_eq_u32  s76, 0xfc00
  s_cselect_b32 s70, 0, s70
  s_cselect_b32 s80, 0, s80
  s_cmp_eq_u32  s77, 0xfc00
  s_cselect_b32 s71, 0, s71
  s_cselect_b32 s81, 0, s81

  ; Dot K0..K3 in parallel (v40..v43)
  v_and_b32_e32     v4, 3, v32
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v40, v16, v4
  v_lshrrev_b32_e32 v4, 2, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v40, v17, v4, v40
  v_lshrrev_b32_e32 v4, 4, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v40, v18, v4, v40
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v40, v19, v4, v40

  v_and_b32_e32     v4, 3, v33
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v41, v16, v4
  v_lshrrev_b32_e32 v4, 2, v33
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v41, v17, v4, v41
  v_lshrrev_b32_e32 v4, 4, v33
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v41, v18, v4, v41
  v_lshrrev_b32_e32 v4, 6, v33
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v41, v19, v4, v41

  v_and_b32_e32     v4, 3, v34
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v42, v16, v4
  v_lshrrev_b32_e32 v4, 2, v34
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v42, v17, v4, v42
  v_lshrrev_b32_e32 v4, 4, v34
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v42, v18, v4, v42
  v_lshrrev_b32_e32 v4, 6, v34
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v42, v19, v4, v42

  v_and_b32_e32     v4, 3, v35
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v43, v16, v4
  v_lshrrev_b32_e32 v4, 2, v35
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v43, v17, v4, v43
  v_lshrrev_b32_e32 v4, 4, v35
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v43, v18, v4, v43
  v_lshrrev_b32_e32 v4, 6, v35
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v43, v19, v4, v43

  ; Pipelined 4-way swizzle reduce v40..v43
  ds_swizzle_b32 v4, v40 offset:0x401f
  ds_swizzle_b32 v5, v41 offset:0x401f
  ds_swizzle_b32 v6, v42 offset:0x401f
  ds_swizzle_b32 v7, v43 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  v_add_f32_e32  v41, v41, v5
  v_add_f32_e32  v42, v42, v6
  v_add_f32_e32  v43, v43, v7
  ds_swizzle_b32 v4, v40 offset:0x201f
  ds_swizzle_b32 v5, v41 offset:0x201f
  ds_swizzle_b32 v6, v42 offset:0x201f
  ds_swizzle_b32 v7, v43 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  v_add_f32_e32  v41, v41, v5
  v_add_f32_e32  v42, v42, v6
  v_add_f32_e32  v43, v43, v7
  ds_swizzle_b32 v4, v40 offset:0x101f
  ds_swizzle_b32 v5, v41 offset:0x101f
  ds_swizzle_b32 v6, v42 offset:0x101f
  ds_swizzle_b32 v7, v43 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  v_add_f32_e32  v41, v41, v5
  v_add_f32_e32  v42, v42, v6
  v_add_f32_e32  v43, v43, v7
  ds_swizzle_b32 v4, v40 offset:0x081f
  ds_swizzle_b32 v5, v41 offset:0x081f
  ds_swizzle_b32 v6, v42 offset:0x081f
  ds_swizzle_b32 v7, v43 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  v_add_f32_e32  v41, v41, v5
  v_add_f32_e32  v42, v42, v6
  v_add_f32_e32  v43, v43, v7
  ds_swizzle_b32 v4, v40 offset:0x041f
  ds_swizzle_b32 v5, v41 offset:0x041f
  ds_swizzle_b32 v6, v42 offset:0x041f
  ds_swizzle_b32 v7, v43 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  v_add_f32_e32  v41, v41, v5
  v_add_f32_e32  v42, v42, v6
  v_add_f32_e32  v43, v43, v7

  ; sc_i = (dot_i * ks_i + q_sum * kz_i) * scale_log2e + mask_i * LOG2E
  s_and_b32      s43, s68, 0xffff
  s_lshr_b32     s44, s68, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s55, v5
  v_fma_f32      v40, v40, v4, v5
  v_mul_f32_e32  v40, s23, v40
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v40, 0x3fb8aa3b, v6, v40

  s_and_b32      s43, s69, 0xffff
  s_lshr_b32     s44, s69, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s55, v5
  v_fma_f32      v41, v41, v4, v5
  v_mul_f32_e32  v41, s23, v41
  v_mov_b32_e32  v6, s75
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v41, 0x3fb8aa3b, v6, v41

  s_and_b32      s43, s70, 0xffff
  s_lshr_b32     s44, s70, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s55, v5
  v_fma_f32      v42, v42, v4, v5
  v_mul_f32_e32  v42, s23, v42
  v_mov_b32_e32  v6, s76
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v42, 0x3fb8aa3b, v6, v42

  s_and_b32      s43, s71, 0xffff
  s_lshr_b32     s44, s71, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s55, v5
  v_fma_f32      v43, v43, v4, v5
  v_mul_f32_e32  v43, s23, v43
  v_mov_b32_e32  v6, s77
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v43, 0x3fb8aa3b, v6, v43

  ; Wait for V0..V3 qs before accumulating
  s_waitcnt      vmcnt(0)

  ; sc_max -> v4; if all 4 masked (sc_max < -2^100), skip update!
  v_max_f32_e32  v4, v40, v41
  v_max_f32_e32  v5, v42, v43
  v_max_f32_e32  v4, v4, v5
  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v4
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Lgosc_u4_skip

  ; Batched online softmax update
  v_mov_b32_e32  v5, s56                ; m_old
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32      s43, s57, 0x7fffffff
  s_cmp_eq_u32   s43, 0
  s_cbranch_scc1 .Lgosc_u4_first
  v_max_f32_e32  v6, v5, v4             ; m_new
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Lgosc_u4_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7                 ; alpha
  v_mul_f32_e32  v24, v7, v24
  v_mul_f32_e32  v25, v7, v25
  v_mul_f32_e32  v26, v7, v26
  v_mul_f32_e32  v27, v7, v27
  v_mul_f32_e32  v28, v7, v28
  v_mul_f32_e32  v29, v7, v29
  v_mul_f32_e32  v30, v7, v30
  v_mul_f32_e32  v31, v7, v31
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Lgosc_u4_w
.Lgosc_u4_first:
  v_mov_b32_e32  v6, v4
  v_mov_b32_e32  v8, 0
  s_branch       .Lgosc_u4_w
.Lgosc_u4_nores:
  v_mov_b32_e32  v8, s57
.Lgosc_u4_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v40, v40, v6
  v_sub_f32_e32  v41, v41, v6
  v_sub_f32_e32  v42, v42, v6
  v_sub_f32_e32  v43, v43, v6
  v_exp_f32_e32  v40, v40
  v_exp_f32_e32  v41, v41
  v_exp_f32_e32  v42, v42
  v_exp_f32_e32  v43, v43
  v_add_f32_e32  v8, v8, v40
  v_add_f32_e32  v8, v8, v41
  v_add_f32_e32  v8, v8, v42
  v_add_f32_e32  v8, v8, v43
  v_readfirstlane_b32 s57, v8

  ; Accumulate V0..V3 into v24..v27
  ; V0 (s78, v36, w=v40)
  s_and_b32      s43, s78, 0xffff
  s_lshr_b32     s44, s78, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v40, v4            ; w0 * vs0
  v_mul_f32_e32  v5, v40, v5            ; w0 * vz0
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v36
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v36
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v36
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v36
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27

  ; V1 (s79, v37, w=v41)
  s_and_b32      s43, s79, 0xffff
  s_lshr_b32     s44, s79, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v41, v4
  v_mul_f32_e32  v5, v41, v5
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v37
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v37
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v37
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v37
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27

  ; V2 (s80, v38, w=v42)
  s_and_b32      s43, s80, 0xffff
  s_lshr_b32     s44, s80, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v42, v4
  v_mul_f32_e32  v5, v42, v5
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v38
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v38
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v38
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v38
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27

  ; V3 (s81, v39, w=v43)
  s_and_b32      s43, s81, 0xffff
  s_lshr_b32     s44, s81, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v43, v4
  v_mul_f32_e32  v5, v43, v5
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v39
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v39
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v39
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v39
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27

.Lgosc_u4_skip:
  s_add_u32     s60, s60, s66
  s_addc_u32    s61, s61, 0
  s_add_u32     s62, s62, s67
  s_addc_u32    s63, s63, 0
  s_add_u32     s64, s64, 8
  s_addc_u32    s65, s65, 0
  s_add_u32     s82, s82, 16
  s_addc_u32    s83, s83, 0
  s_add_u32     s52, s52, 4
  s_branch      .Lgosc_u4_lp

  ; 1-token exact-aware scalar loop (shared by tail and 4-token exact fallback)
.Lgosc_tail_chk:
  s_cmp_lt_u32  s52, s53
  s_cbranch_scc0 .Lgosc_kv_done

.Lgosc_t1_body:
  s_mov_b32     s74, 0
  s_cmp_eq_u32  s45, 0
  s_cbranch_scc1 .Lgosc_t1_exchk
  v_mov_b32_e32 v70, 0
  global_load_u16 v4, v70, s[64:65]
  s_waitcnt     vmcnt(0)
  v_readfirstlane_b32 s74, v4
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32  s74, 0xfc00
  s_cbranch_scc1 .Lgosc_t1_next

.Lgosc_t1_exchk:
  s_cmp_eq_u32  s84, 0
  s_cbranch_scc1 .Lgosc_t1_load
  s_load_b32    s92, s[82:83], 0x0      ; exact slot
  s_waitcnt     lgkmcnt(0)
  s_cmp_lt_i32  s92, 0
  s_cbranch_scc1 .Lgosc_t1_load

  ; Exact FP16 hit! Load k_exact[slot] and v_exact[slot] (8B/lane = 4 FP16s)
  s_mul_i32     s43, s92, s90           ; slot * k_ex_nb1
  s_mul_hi_u32  s44, s92, s90
  s_add_u32     s94, s86, s43
  s_addc_u32    s95, s87, s44
  v_lshlrev_b32_e32 v2, 3, v1           ; 8*lane
  global_load_b64   v[32:33], v2, s[94:95]
  s_mul_i32     s43, s92, s91           ; slot * v_ex_nb1
  s_mul_hi_u32  s44, s92, s91
  s_add_u32     s94, s88, s43
  s_addc_u32    s95, s89, s44
  global_load_b64   v[36:37], v2, s[94:95]
  v_lshlrev_b32_e32 v3, 4, v1
  v_add_nc_u32_e32  v3, 0x1240, v3      ; q_orig LDS
  ds_load_b128  v[4:7], v3
  s_waitcnt     vmcnt(1) lgkmcnt(0)

  v_and_b32_e32     v8, 0xffff, v32
  v_lshrrev_b32_e32 v9, 16, v32
  v_and_b32_e32     v10, 0xffff, v33
  v_lshrrev_b32_e32 v11, 16, v33
  v_cvt_f32_f16_e32 v8, v8
  v_cvt_f32_f16_e32 v9, v9
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_f16_e32 v11, v11
  v_mul_f32_e32     v40, v4, v8
  v_fma_f32         v40, v5, v9, v40
  v_fma_f32         v40, v6, v10, v40
  v_fma_f32         v40, v7, v11, v40

  ds_swizzle_b32 v4, v40 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4

  v_mul_f32_e32  v40, s23, v40
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v40, 0x3fb8aa3b, v6, v40
  s_waitcnt      vmcnt(0)

  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v40
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Lgosc_t1_next

  v_mov_b32_e32  v5, s56
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32      s43, s57, 0x7fffffff
  s_cmp_eq_u32   s43, 0
  s_cbranch_scc1 .Lgosc_ex_first
  v_max_f32_e32  v6, v5, v40
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Lgosc_ex_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7
  v_mul_f32_e32  v24, v7, v24
  v_mul_f32_e32  v25, v7, v25
  v_mul_f32_e32  v26, v7, v26
  v_mul_f32_e32  v27, v7, v27
  v_mul_f32_e32  v28, v7, v28
  v_mul_f32_e32  v29, v7, v29
  v_mul_f32_e32  v30, v7, v30
  v_mul_f32_e32  v31, v7, v31
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Lgosc_ex_w
.Lgosc_ex_first:
  v_mov_b32_e32  v6, v40
  v_mov_b32_e32  v8, 0
  s_branch       .Lgosc_ex_w
.Lgosc_ex_nores:
  v_mov_b32_e32  v8, s57
.Lgosc_ex_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v40, v40, v6
  v_exp_f32_e32  v40, v40
  v_add_f32_e32  v8, v8, v40
  v_readfirstlane_b32 s57, v8

  v_and_b32_e32     v8, 0xffff, v36
  v_lshrrev_b32_e32 v9, 16, v36
  v_and_b32_e32     v10, 0xffff, v37
  v_lshrrev_b32_e32 v11, 16, v37
  v_cvt_f32_f16_e32 v8, v8
  v_cvt_f32_f16_e32 v9, v9
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_f16_e32 v11, v11
  v_fma_f32         v28, v40, v8, v28
  v_fma_f32         v29, v40, v9, v29
  v_fma_f32         v30, v40, v10, v30
  v_fma_f32         v31, v40, v11, v31
  s_branch          .Lgosc_t1_next

.Lgosc_t1_load:
  s_load_b32    s68, s[60:61], 0x0
  s_load_b32    s78, s[62:63], 0x0
  global_load_u8 v32, v58, s[60:61]
  global_load_u8 v36, v58, s[62:63]
  s_waitcnt     vmcnt(1) lgkmcnt(0)

  v_and_b32_e32     v4, 3, v32
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v40, v16, v4
  v_lshrrev_b32_e32 v4, 2, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v40, v17, v4, v40
  v_lshrrev_b32_e32 v4, 4, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v40, v18, v4, v40
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v40, v19, v4, v40

  ds_swizzle_b32 v4, v40 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4
  ds_swizzle_b32 v4, v40 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v40, v40, v4

  s_and_b32      s43, s68, 0xffff
  s_lshr_b32     s44, s68, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s55, v5
  v_fma_f32      v40, v40, v4, v5
  v_mul_f32_e32  v40, s23, v40
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v40, 0x3fb8aa3b, v6, v40
  s_waitcnt      vmcnt(0)

  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v40
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Lgosc_t1_next

  v_mov_b32_e32  v5, s56
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32      s43, s57, 0x7fffffff
  s_cmp_eq_u32   s43, 0
  s_cbranch_scc1 .Lgosc_t1_first
  v_max_f32_e32  v6, v5, v40
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Lgosc_t1_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7
  v_mul_f32_e32  v24, v7, v24
  v_mul_f32_e32  v25, v7, v25
  v_mul_f32_e32  v26, v7, v26
  v_mul_f32_e32  v27, v7, v27
  v_mul_f32_e32  v28, v7, v28
  v_mul_f32_e32  v29, v7, v29
  v_mul_f32_e32  v30, v7, v30
  v_mul_f32_e32  v31, v7, v31
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Lgosc_t1_w
.Lgosc_t1_first:
  v_mov_b32_e32  v6, v40
  v_mov_b32_e32  v8, 0
  s_branch       .Lgosc_t1_w
.Lgosc_t1_nores:
  v_mov_b32_e32  v8, s57
.Lgosc_t1_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v40, v40, v6
  v_exp_f32_e32  v40, v40
  v_add_f32_e32  v8, v8, v40
  v_readfirstlane_b32 s57, v8

  s_and_b32      s43, s78, 0xffff
  s_lshr_b32     s44, s78, 16
  v_mov_b32_e32  v4, s43
  v_mov_b32_e32  v5, s44
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v40, v4
  v_mul_f32_e32  v5, v40, v5
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v36
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v36
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v36
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v36
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27

.Lgosc_t1_next:
  s_add_u32     s60, s60, s26
  s_addc_u32    s61, s61, 0
  s_add_u32     s62, s62, s29
  s_addc_u32    s63, s63, 0
  s_add_u32     s64, s64, 2
  s_addc_u32    s65, s65, 0
  s_add_u32     s82, s82, 4
  s_addc_u32    s83, s83, 0
  s_add_u32     s52, s52, 1
  s_cmp_eq_u32  s85, 0
  s_cbranch_scc1 .Lgosc_tail_chk
  s_sub_u32     s85, s85, 1
  s_cmp_eq_u32  s85, 0
  s_cbranch_scc1 .Lgosc_u4_lp
  s_branch      .Lgosc_t1_body

  ; Store each wave's (acc_rot[128], acc_exact[128], m_wave, l_wave) to LDS
.Lgosc_kv_done:
  s_lshl_b32    s43, s50, 9             ; wave_id * 512
  s_add_u32     s43, s43, 0x200
  v_lshlrev_b32_e32 v2, 4, v1
  v_add_nc_u32_e32  v2, s43, v2
  ds_store_b128 v2, v[24:27]
  v_add_nc_u32_e32  v2, 0x1240, v2      ; 0x200 + 0x1240 = 0x1440 (partial_acc_exact)
  ds_store_b128 v2, v[28:31]
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_saveexec_b32 s44, vcc_lo
  s_lshl_b32    s43, s50, 2
  v_mov_b32_e32 v3, s43
  v_add_nc_u32_e32 v3, 0x1200, v3
  v_mov_b32_e32 v4, s56
  ds_store_b32  v3, v4
  v_add_nc_u32_e32 v3, 0x20, v3
  v_mov_b32_e32 v4, s57
  ds_store_b32  v3, v4
  s_mov_b32     exec_lo, s44
  s_waitcnt     lgkmcnt(0)
  s_barrier

  ; Wave 0 merges 8 waves + optional sink + FWHT-128 unrotate + add acc_exact + global store
  s_cmp_eq_u32  s50, 0
  s_cbranch_scc0 .Lgosc_done

  ; Find m_glob across active waves (l_wave > 0)
  s_mov_b32     s56, 0xff800000         ; m_glob
  s_mov_b32     s57, 0                  ; l_glob
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_lshlrev_b32_e32 v2, 4, v1

  s_mov_b32     s51, 0
.Lgosc_mrg_max:
  s_lshl_b32    s43, s51, 2
  v_mov_b32_e32 v3, s43
  v_add_nc_u32_e32 v4, 0x1200, v3
  ds_load_b32   v5, v4                  ; mw
  v_add_nc_u32_e32 v4, 0x1220, v3
  ds_load_b32   v6, v4                  ; lw
  s_waitcnt     lgkmcnt(0)
  v_readfirstlane_b32 s44, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s44, s44, 0x7fffffff
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lgosc_mrg_max_n
  v_mov_b32_e32 v7, s56
  v_max_f32_e32 v7, v7, v5
  v_readfirstlane_b32 s56, v7
  s_waitcnt_depctr depctr_va_sdst(0)
.Lgosc_mrg_max_n:
  s_add_u32     s51, s51, 1
  s_cmp_lt_u32  s51, 8
  s_cbranch_scc1 .Lgosc_mrg_max

  ; Accumulate scaled wave partials (both rot and exact)
  s_mov_b32     s51, 0
.Lgosc_mrg_acc:
  s_lshl_b32    s43, s51, 2
  v_mov_b32_e32 v3, s43
  v_add_nc_u32_e32 v4, 0x1200, v3
  ds_load_b32   v5, v4                  ; mw
  v_add_nc_u32_e32 v4, 0x1220, v3
  ds_load_b32   v6, v4                  ; lw
  s_lshl_b32    s43, s51, 9
  s_add_u32     s43, s43, 0x200
  v_add_nc_u32_e32 v4, s43, v2
  ds_load_b128  v[8:11], v4
  v_add_nc_u32_e32 v4, 0x1240, v4
  ds_load_b128  v[12:15], v4
  s_waitcnt     lgkmcnt(0)
  v_readfirstlane_b32 s44, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s44, s44, 0x7fffffff
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lgosc_mrg_acc_n
  v_subrev_f32_e32  v5, s56, v5
  v_exp_f32_e32 v5, v5                  ; alpha_w
  v_fma_f32     v24, v5, v8, v24
  v_fma_f32     v25, v5, v9, v25
  v_fma_f32     v26, v5, v10, v26
  v_fma_f32     v27, v5, v11, v27
  v_fma_f32     v28, v5, v12, v28
  v_fma_f32     v29, v5, v13, v29
  v_fma_f32     v30, v5, v14, v30
  v_fma_f32     v31, v5, v15, v31
  v_mov_b32_e32 v7, s57
  v_fma_f32     v7, v5, v6, v7
  v_readfirstlane_b32 s57, v7
  s_waitcnt_depctr depctr_va_sdst(0)
.Lgosc_mrg_acc_n:
  s_add_u32     s51, s51, 1
  s_cmp_lt_u32  s51, 8
  s_cbranch_scc1 .Lgosc_mrg_acc

  ; Optional attention sink (s46 != 0): fold sink logit into (m_glob, l_glob)
  v_mov_b32_e32 v12, 0x3f800000                ; scale_old = 1.0
  s_cmp_eq_u32  s46, 0
  s_cbranch_scc1 .Lgosc_sink_dn
  s_load_b32    s47, s[16:17], 0x0      ; sink_f32
  s_waitcnt     lgkmcnt(0)
  v_mov_b32_e32 v5, s47
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5      ; s_log2e
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s44, s57, 0x7fffffff
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lgosc_sink_only
  v_mov_b32_e32 v6, s56
  v_max_f32_e32 v7, v6, v5              ; m_new
  v_sub_f32_e32 v12, v6, v7
  v_exp_f32_e32 v12, v12                ; scale_old
  v_sub_f32_e32 v8, v5, v7
  v_exp_f32_e32 v8, v8                  ; exp2(s - m_new)
  v_mov_b32_e32 v9, s57
  v_fma_f32     v9, v9, v12, v8
  v_readfirstlane_b32 s57, v9
  s_branch      .Lgosc_sink_dn
.Lgosc_sink_only:
  s_mov_b32     s57, 0x3f800000         ; l_glob = 1.0 (acc = 0)
.Lgosc_sink_dn:

  ; Store merged acc_rot to LDS 0x000 and run FWHT-128 unrotation!
  ds_store_b128 v2, v[24:27]
  s_waitcnt     lgkmcnt(0)

  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Lgosc_vfw_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Lgosc_vfw_p:
  v_add_nc_u32_e32  v3, s54, v1
  v_lshrrev_b32_e32 v4, s52, v3
  v_and_b32_e32     v5, s53, v3
  v_lshlrev_b32_e32 v4, s52, v4
  v_lshlrev_b32_e32 v4, 1, v4
  v_add_nc_u32_e32  v4, v4, v5
  v_add_nc_u32_e32  v5, s51, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 2, v5
  ds_load_b32       v6, v4
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v4, v8
  ds_store_b32      v5, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s54, s54, 32
  s_cmp_lt_u32      s54, 64
  s_cbranch_scc1    .Lgosc_vfw_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Lgosc_vfw_s

  ; final_inv_l = (l_glob > 0) ? (scale_old / l_glob) : 0
  ; out = (unrot(acc_rot) * inv_sqrt128 + acc_exact) * final_inv_l
  v_mov_b32_e32 v13, s57
  v_rcp_f32_e32 v15, v13
  v_mul_f32_e32 v15, v12, v15           ; final_inv_l
  v_cmp_lt_f32_e32  vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, 0, v15, vcc_lo
  v_mul_f32_e32 v14, 0x3db504f3, v15    ; final_inv_l * inv_sqrt128

  ds_load_b128  v[24:27], v2
  s_waitcnt     lgkmcnt(0)
  v_mul_f32_e32 v24, v14, v24
  v_mul_f32_e32 v25, v14, v25
  v_mul_f32_e32 v26, v14, v26
  v_mul_f32_e32 v27, v14, v27
  v_fma_f32     v24, v15, v28, v24
  v_fma_f32     v25, v15, v29, v25
  v_fma_f32     v26, v15, v30, v26
  v_fma_f32     v27, v15, v31, v27
  global_store_b128 v2, v[24:27], s[18:19]

.Lgosc_done:
  s_endpgm
.end_kernel
)ASM";

    // =============================================================================================
    // 4. fattn_ggml_tq_qjl_d128_f32 (WG = 256 = 8 Wave32s, grid = (H_Q, B, 1))
    //    Unified 2-token pipelined decode for GGML_OP_FLASH_ATTN_EXT (N_Q==1, DK==DV==128):
    //      - Fast c2[4] & c3[8] LDS LUTs (zero 10-insn v_cmp/v_cndmask chains!)
    //      - Mixed K/V: k_mode in {0=OSCAR2, 1=TQ2_QJL, 2=TQ3_QJL}
    //                   v_mode in {0=OSCAR2, 1=TQ2_QJL, 2=TQ3_QJL, 3=F16}
    //      - F16 mask fast-skip, optional attention sinks, & FP16 exact sink+recent bypass!
    //
    //    LDS (13568 B):
    //      0x0000..0x0fff : partial_acc_rot[8][128] float (4096 B)
    //      0x1000..0x1fff : partial_acc_jl[8][128]  float (4096 B; holds q_jl during setup)
    //      0x2000..0x201f : m_wave[8] float (32 B)
    //      0x2020..0x203f : l_wave[8] float (32 B)
    //      0x2040..0x205f : rot_m[4], jl_m[4] (32 B)
    //      0x2060..0x207f : c3[8] float (32 B)
    //      0x2080..0x208f : c2[4] float (16 B)
    //      0x20a0..0x229f : q_rot[128] float (512 B)
    //      0x22a0..0x249f : q_orig[128] float (512 B)
    //      0x24a0..0x349f : partial_acc_exact[8][128] float (4096 B)
    // =============================================================================================
    out += R"ASM(
.kernel fattn_ggml_tq_qjl_d128_f32
  .workgroup_id x
  .workgroup_id y
  .vgprs 80
  .sgprs 96
  .lds 13568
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
  s_cbranch_scc1 .Lgtq_done

  ; wave_id = v0 >> 5 -> s50, lane = v0 & 31 -> v1
  v_lshrrev_b32_e32 v2, 5, v0
  v_readfirstlane_b32 s50, v2
  v_and_b32_e32 v1, 31, v0
  s_waitcnt_depctr depctr_va_sdst(0)

  ; Wave 0 lane 0 writes rot_m, jl_m, c3[8], c2[4] to LDS 0x2040..0x208f right away so s[84:91] are freed!
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc0 .Lgtq_tbl_dn
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_saveexec_b32 s51, vcc_lo
  v_mov_b32_e32 v2, 0x2040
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
  ; c3[8] at 0x2060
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
  ; c2[4] at 0x2080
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
.Lgtq_tbl_dn:

  ; Now load exact bypass kernargs into s[76:94] (all pairs 2-reg aligned!)
  s_load_b64  s[80:81], s[0:1], 0xb0    ; k_exact_va(80:81)
  s_load_b64  s[82:83], s[0:1], 0xb8    ; v_exact_va(82:83)
  s_load_b64  s[76:77], s[0:1], 0xc0    ; exact_map_va(76:77)
  s_load_b64  s[84:85], s[0:1], 0xc8    ; k_ex_nb1(84), k_ex_nb2(85)
  s_load_b64  s[88:89], s[0:1], 0xd0    ; k_ex_nb3(88), v_ex_nb1(89)
  s_load_b64  s[92:93], s[0:1], 0xd8    ; v_ex_nb2(92), v_ex_nb3(93)
  s_load_b32  s94,      s[0:1], 0xe0    ; emap_ne1(94)
  s_waitcnt   lgkmcnt(0)

  ; h_kv = h_q / gqa -> s44
  s_mov_b32 s44, 0
  s_mov_b32 s45, s2
.Lgtq_div:
  s_cmp_ge_u32 s45, s22
  s_cbranch_scc0 .Lgtq_div_dn
  s_sub_u32 s45, s45, s22
  s_add_u32 s44, s44, 1
  s_branch  .Lgtq_div
.Lgtq_div_dn:

  ; has_exact -> s78; save k_ex_nb1(84), v_ex_nb1(85) after advancing k_exact/v_exact/emap
  s_mov_b32    s78, 0
  s_or_b32     s46, s80, s81
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Lgtq_ex_dn
  s_or_b32     s46, s82, s83
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Lgtq_ex_dn
  s_or_b32     s46, s76, s77
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Lgtq_ex_dn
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
.Lgtq_em_mod:
  s_cmp_ge_u32 s46, s94
  s_cbranch_scc0 .Lgtq_em_mod_dn
  s_sub_u32    s46, s46, s94
  s_branch     .Lgtq_em_mod
.Lgtq_em_mod_dn:
  s_mul_i32    s47, s46, s41
  s_mul_hi_u32 s48, s46, s41
  s_add_u32    s76, s76, s47
  s_addc_u32   s77, s77, s48
.Lgtq_ex_dn:
  s_mov_b32    s85, s89                 ; s85 = v_ex_nb1 (s84 already = k_ex_nb1)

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

  ; Advance mask if mask_va != 0 (s45 = has_mask)
  s_or_b32     s45, s14, s15
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lgtq_nomask
  s_mov_b32 s46, s2
.Lgtq_m2:
  s_cmp_ge_u32 s46, s34
  s_cbranch_scc0 .Lgtq_m2d
  s_sub_u32 s46, s46, s34
  s_branch  .Lgtq_m2
.Lgtq_m2d:
  s_mov_b32 s47, s3
.Lgtq_m3:
  s_cmp_ge_u32 s47, s35
  s_cbranch_scc0 .Lgtq_m3d
  s_sub_u32 s47, s47, s35
  s_branch  .Lgtq_m3
.Lgtq_m3d:
  s_mul_i32    s48, s46, s32
  s_mul_hi_u32 s49, s46, s32
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_mul_i32    s48, s47, s33
  s_mul_hi_u32 s49, s47, s33
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
.Lgtq_nomask:

  ; Advance sinks if sinks_va != 0 (s46 = has_sinks)
  s_or_b32     s46, s16, s17
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 .Lgtq_nosink
  s_mov_b32 s47, s3
.Lgtq_s1:
  s_cmp_ge_u32 s47, s40
  s_cbranch_scc0 .Lgtq_s1d
  s_sub_u32 s47, s47, s40
  s_branch  .Lgtq_s1
.Lgtq_s1d:
  s_mul_i32    s48, s2, s38
  s_mul_hi_u32 s49, s2, s38
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
  s_mul_i32    s48, s47, s39
  s_mul_hi_u32 s49, s47, s39
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
.Lgtq_nosink:

  ; Wave 0 loads Q[0..127] -> saves q_orig to LDS 0x22a0, computes q_rot (0x20a0) & q_jl (0x1000)
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc0 .Lgtq_wait_q

  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7], v2, s[8:9]
  v_lshrrev_b32_e32 v3, 3, v1
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v3, 0x2040, v3
  ds_load_b32       v8, v3
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_add_nc_u32_e32  v12, 0x22a0, v2
  ds_store_b128     v12, v[4:7]
  s_cmp_eq_u32      s42, 0
  s_cbranch_scc1    .Lgtq_q_store_rot
  v_and_b32_e32     v3, 7, v1
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshrrev_b32_e32 v8, v3, v8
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
.Lgtq_q_store_rot:
  v_add_nc_u32_e32  v11, 0x20a0, v2
  ds_store_b128     v11, v[4:7]
  s_waitcnt         lgkmcnt(0)

  ; FWHT-128 on LDS 0x20a0 -> q_rot
  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Lgtq_qfw_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Lgtq_qfw_p:
  v_add_nc_u32_e32  v3, s54, v1
  v_lshrrev_b32_e32 v4, s52, v3
  v_and_b32_e32     v5, s53, v3
  v_lshlrev_b32_e32 v4, s52, v4
  v_lshlrev_b32_e32 v4, 1, v4
  v_add_nc_u32_e32  v4, v4, v5
  v_add_nc_u32_e32  v5, s51, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v4, 0x20a0, v4
  v_add_nc_u32_e32  v5, 0x20a0, v5
  ds_load_b32       v6, v4
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v4, v8
  ds_store_b32      v5, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s54, s54, 32
  s_cmp_lt_u32      s54, 64
  s_cbranch_scc1    .Lgtq_qfw_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Lgtq_qfw_s

  ds_load_b128      v[4:7], v11
  v_lshrrev_b32_e32 v3, 3, v1
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v3, 0x2050, v3
  ds_load_b32       v8, v3
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v4, 0x3db504f3, v4
  v_mul_f32_e32     v5, 0x3db504f3, v5
  v_mul_f32_e32     v6, 0x3db504f3, v6
  v_mul_f32_e32     v7, 0x3db504f3, v7
  ds_store_b128     v11, v[4:7]
  s_waitcnt         lgkmcnt(0)
  s_cmp_eq_u32      s42, 0
  s_cbranch_scc1    .Lgtq_wait_q

  v_and_b32_e32     v3, 7, v1
  v_lshlrev_b32_e32 v3, 2, v3
  v_lshrrev_b32_e32 v8, v3, v8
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
  v_add_nc_u32_e32  v12, 0x1000, v2
  ds_store_b128     v12, v[4:7]
  s_waitcnt         lgkmcnt(0)

  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Lgtq_jfw_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Lgtq_jfw_p:
  v_add_nc_u32_e32  v3, s54, v1
  v_lshrrev_b32_e32 v4, s52, v3
  v_and_b32_e32     v5, s53, v3
  v_lshlrev_b32_e32 v4, s52, v4
  v_lshlrev_b32_e32 v4, 1, v4
  v_add_nc_u32_e32  v4, v4, v5
  v_add_nc_u32_e32  v5, s51, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v4, 0x1000, v4
  v_add_nc_u32_e32  v5, 0x1000, v5
  ds_load_b32       v6, v4
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v8, v6, v7
  v_sub_f32_e32     v9, v6, v7
  ds_store_b32      v4, v8
  ds_store_b32      v5, v9
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s54, s54, 32
  s_cmp_lt_u32      s54, 64
  s_cbranch_scc1    .Lgtq_jfw_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Lgtq_jfw_s

.Lgtq_wait_q:
  s_barrier

  v_lshlrev_b32_e32 v2, 4, v1
  v_add_nc_u32_e32  v3, 0x20a0, v2
  ds_load_b128      v[16:19], v3
  v_add_nc_u32_e32  v3, 0x1000, v2
  ds_load_b128      v[20:23], v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v16, v17
  v_add_f32_e32     v4, v4, v18
  v_add_f32_e32     v4, v4, v19
  ds_swizzle_b32    v5, v4 offset:0x401f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v5
  ds_swizzle_b32    v5, v4 offset:0x201f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v5
  ds_swizzle_b32    v5, v4 offset:0x101f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v5
  ds_swizzle_b32    v5, v4 offset:0x081f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v5
  ds_swizzle_b32    v5, v4 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v5
  v_readfirstlane_b32 s86, v4
  s_barrier

  s_mov_b32     s56, 0xff800000
  s_mov_b32     s57, 0
  s_mov_b32     s79, 0
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_mov_b32_e32 v66, 0
  v_mov_b32_e32 v67, 0
  v_mov_b32_e32 v68, 0
  v_mov_b32_e32 v69, 0

  v_add_nc_u32_e32  v54, 4, v1
  v_lshrrev_b32_e32 v55, 1, v1
  v_mul_lo_u32      v55, v55, 3
  v_add_nc_u32_e32  v55, 4, v55
  v_and_b32_e32     v71, 3, v55
  v_and_b32_e32     v55, 0xfffffffc, v55
  v_and_b32_e32     v56, 1, v1
  v_mul_lo_u32      v56, v56, 12
  v_and_b32_e32     v57, 1, v1
  v_lshlrev_b32_e32 v57, 2, v57

  s_mov_b32         s58, 36
  s_cmp_eq_u32      s42, 2
  s_cselect_b32     s58, 52, s58
  v_lshrrev_b32_e32 v58, 1, v1
  v_add_nc_u32_e32  v58, s58, v58

  s_mov_b32         s59, 36
  s_cmp_eq_u32      s43, 2
  s_cselect_b32     s59, 52, s59
  v_lshrrev_b32_e32 v59, 1, v1
  v_add_nc_u32_e32  v59, s59, v59

  s_add_u32     s51, s20, 15
  s_lshr_b32    s51, s51, 4
  s_lshl_b32    s51, s51, 1
  s_mul_i32     s52, s50, s51
  s_add_u32     s53, s52, s51
  s_min_u32     s53, s53, s20
  s_cmp_ge_u32  s52, s53
  s_cbranch_scc1 .Lgtq_kv_done

  s_mul_i32     s47, s52, s26
  s_mul_hi_u32  s48, s52, s26
  s_add_u32     s60, s10, s47
  s_addc_u32    s61, s11, s48
  s_mul_i32     s47, s52, s29
  s_mul_hi_u32  s48, s52, s29
  s_add_u32     s62, s12, s47
  s_addc_u32    s63, s13, s48
  s_lshl_b32    s47, s52, 1
  s_lshr_b32    s48, s52, 31
  s_add_u32     s64, s14, s47
  s_addc_u32    s65, s15, s48
  s_lshl_b32    s47, s52, 2
  s_lshr_b32    s48, s52, 30
  s_add_u32     s76, s76, s47
  s_addc_u32    s77, s77, s48

  v_add_nc_u32_e32 v60, s26, v54
  v_add_nc_u32_e32 v61, s26, v55
  v_add_nc_u32_e32 v62, s26, v58
  v_add_nc_u32_e32 v63, s29, v54
  v_add_nc_u32_e32 v64, s29, v55
  v_add_nc_u32_e32 v65, s29, v59
  s_lshl_b32       s66, s26, 1
  s_lshl_b32       s67, s29, 1

  s_cmp_eq_u32  s43, 3
  s_cbranch_scc1 .Lgtq_t1_lp
  s_sub_u32     s54, s53, 1
  s_cmp_lt_u32  s53, 2
  s_cbranch_scc1 .Lgtq_t1_lp

.Lgtq_u2_lp:
  s_cmp_ge_u32  s52, s54
  s_cbranch_scc1 .Lgtq_t1_lp

  s_cmp_eq_u32  s78, 0
  s_cbranch_scc1 .Lgtq_u2_noex
  s_load_b64    s[88:89], s[76:77], 0x0
  s_waitcnt     lgkmcnt(0)
  s_and_b32     s47, s88, s89
  s_cmp_lt_i32  s47, 0
  s_cbranch_scc1 .Lgtq_u2_noex
  s_mov_b32     s79, 2
  s_branch      .Lgtq_t1_body
.Lgtq_u2_noex:

  s_cmp_eq_u32  s45, 0
  s_cbranch_scc1 .Lgtq_u2_nomask
  s_load_b32    s72, s[64:65], 0x0
  s_waitcnt     lgkmcnt(0)
  s_cmp_eq_u32  s72, 0xfc00fc00
  s_cbranch_scc1 .Lgtq_u2_skip
  s_and_b32     s74, s72, 0xffff
  s_lshr_b32    s75, s72, 16
  s_branch      .Lgtq_u2_hdrs
.Lgtq_u2_nomask:
  s_mov_b32     s74, 0
  s_mov_b32     s75, 0

.Lgtq_u2_hdrs:
  s_load_b32    s68, s[60:61], 0x0
  s_load_b32    s69, s[60:61], s26
  s_load_b32    s70, s[62:63], 0x0
  s_load_b32    s71, s[62:63], s29

  s_cmp_eq_u32  s42, 0
  s_cbranch_scc1 .Lgtq_u2_no_kqjl_ld
  global_load_u8 v40, v58, s[60:61]
  global_load_u8 v41, v62, s[60:61]
.Lgtq_u2_no_kqjl_ld:
  s_cmp_eq_u32  s43, 0
  s_cbranch_scc1 .Lgtq_u2_no_vqjl_ld
  global_load_u8 v42, v59, s[62:63]
  global_load_u8 v43, v65, s[62:63]
.Lgtq_u2_no_vqjl_ld:

  s_cmp_eq_u32  s42, 2
  s_cbranch_scc1 .Lgtq_u2_k3
  global_load_u8 v32, v54, s[60:61]
  global_load_u8 v33, v60, s[60:61]
  s_branch      .Lgtq_u2_vload
.Lgtq_u2_k3:
  global_load_b32 v32, v55, s[60:61]
  global_load_b32 v34, v55, s[60:61] offset:4
  global_load_b32 v33, v61, s[60:61]
  global_load_b32 v36, v61, s[60:61] offset:4

.Lgtq_u2_vload:
  s_cmp_eq_u32  s43, 2
  s_cbranch_scc1 .Lgtq_u2_v3
  global_load_u8 v44, v54, s[62:63]
  global_load_u8 v45, v63, s[62:63]
  s_branch      .Lgtq_u2_kdot
.Lgtq_u2_v3:
  global_load_b32 v44, v55, s[62:63]
  global_load_b32 v46, v55, s[62:63] offset:4
  global_load_b32 v45, v64, s[62:63]
  global_load_b32 v48, v64, s[62:63] offset:4

.Lgtq_u2_kdot:
  s_waitcnt     vmcnt(0) lgkmcnt(0)

  s_cmp_eq_u32  s74, 0xfc00
  s_cselect_b32 s68, 0, s68
  s_cselect_b32 s70, 0, s70
  s_cmp_eq_u32  s75, 0xfc00
  s_cselect_b32 s69, 0, s69
  s_cselect_b32 s71, 0, s71

  s_cmp_eq_u32  s42, 0
  s_cbranch_scc1 .Lgtq_u2_kosc
  s_cmp_eq_u32  s42, 2
  s_cbranch_scc1 .Lgtq_u2_kd3

  ; K0/K1 TQ2 fast LDS LUT at 0x2080!
  v_and_b32_e32     v4, 3, v32
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v32
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v32
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v50, v16, v6
  v_fma_f32         v50, v17, v7, v50
  v_fma_f32         v50, v18, v8, v50
  v_fma_f32         v50, v19, v9, v50

  v_and_b32_e32     v4, 3, v33
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v33
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v33
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v33
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v51, v16, v6
  v_fma_f32         v51, v17, v7, v51
  v_fma_f32         v51, v18, v8, v51
  v_fma_f32         v51, v19, v9, v51
  s_branch          .Lgtq_u2_kqjl

.Lgtq_u2_kosc:
  v_and_b32_e32     v4, 3, v32
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v50, v16, v4
  v_lshrrev_b32_e32 v4, 2, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v50, v17, v4, v50
  v_lshrrev_b32_e32 v4, 4, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v50, v18, v4, v50
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v50, v19, v4, v50

  v_and_b32_e32     v4, 3, v33
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v51, v16, v4
  v_lshrrev_b32_e32 v4, 2, v33
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v51, v17, v4, v51
  v_lshrrev_b32_e32 v4, 4, v33
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v51, v18, v4, v51
  v_lshrrev_b32_e32 v4, 6, v33
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v51, v19, v4, v51
  s_branch          .Lgtq_u2_red

.Lgtq_u2_kd3:
  v_alignbyte_b32   v32, v34, v32, v71
  v_lshrrev_b32_e32 v32, v56, v32
  v_alignbyte_b32   v33, v36, v33, v71
  v_lshrrev_b32_e32 v33, v56, v33

  v_and_b32_e32     v4, 7, v32
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v32
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v32
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v50, v16, v6
  v_fma_f32         v50, v17, v7, v50
  v_fma_f32         v50, v18, v8, v50
  v_fma_f32         v50, v19, v9, v50

  v_and_b32_e32     v4, 7, v33
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v33
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v33
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v33
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v51, v16, v6
  v_fma_f32         v51, v17, v7, v51
  v_fma_f32         v51, v18, v8, v51
  v_fma_f32         v51, v19, v9, v51

.Lgtq_u2_kqjl:
  s_and_b32      s47, s68, 0xffff
  s_lshr_b32     s48, s68, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v6, 0x3db504f3, v4
  v_mul_f32_e32  v50, v50, v6
  v_lshrrev_b32_e32 v7, v57, v40
  v_xor_b32_e32  v8, 0x80000000, v20
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v20, vcc_lo
  v_xor_b32_e32  v8, 0x80000000, v21
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v21, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v22
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v22, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v23
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v23, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_mul_f32_e32  v5, v4, v5
  v_mul_f32_e32  v5, 0x3c206c99, v5
  v_fma_f32      v50, v5, v10, v50

  s_and_b32      s47, s69, 0xffff
  s_lshr_b32     s48, s69, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v6, 0x3db504f3, v4
  v_mul_f32_e32  v51, v51, v6
  v_lshrrev_b32_e32 v7, v57, v41
  v_xor_b32_e32  v8, 0x80000000, v20
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v20, vcc_lo
  v_xor_b32_e32  v8, 0x80000000, v21
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v21, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v22
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v22, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v23
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v23, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_mul_f32_e32  v5, v4, v5
  v_mul_f32_e32  v5, 0x3c206c99, v5
  v_fma_f32      v51, v5, v10, v51

.Lgtq_u2_red:
  ds_swizzle_b32 v4, v50 offset:0x401f
  ds_swizzle_b32 v5, v51 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  v_add_f32_e32  v51, v51, v5
  ds_swizzle_b32 v4, v50 offset:0x201f
  ds_swizzle_b32 v5, v51 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  v_add_f32_e32  v51, v51, v5
  ds_swizzle_b32 v4, v50 offset:0x101f
  ds_swizzle_b32 v5, v51 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  v_add_f32_e32  v51, v51, v5
  ds_swizzle_b32 v4, v50 offset:0x081f
  ds_swizzle_b32 v5, v51 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  v_add_f32_e32  v51, v51, v5
  ds_swizzle_b32 v4, v50 offset:0x041f
  ds_swizzle_b32 v5, v51 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  v_add_f32_e32  v51, v51, v5

  s_cmp_eq_u32   s42, 0
  s_cbranch_scc0 .Lgtq_u2_sc
  s_and_b32      s47, s68, 0xffff
  s_lshr_b32     s48, s68, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s86, v5
  v_fma_f32      v50, v50, v4, v5
  s_and_b32      s47, s69, 0xffff
  s_lshr_b32     s48, s69, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s86, v5
  v_fma_f32      v51, v51, v4, v5

.Lgtq_u2_sc:
  v_mul_f32_e32  v50, s23, v50
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v50, 0x3fb8aa3b, v6, v50

  v_mul_f32_e32  v51, s23, v51
  v_mov_b32_e32  v6, s75
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v51, 0x3fb8aa3b, v6, v51

  v_max_f32_e32  v4, v50, v51
  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v4
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Lgtq_u2_skip

  v_mov_b32_e32  v5, s56
  s_and_b32      s47, s57, 0x7fffffff
  s_cmp_eq_u32   s47, 0
  s_cbranch_scc1 .Lgtq_u2_first
  v_max_f32_e32  v6, v5, v4
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Lgtq_u2_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7
  v_mul_f32_e32  v24, v7, v24
  v_mul_f32_e32  v25, v7, v25
  v_mul_f32_e32  v26, v7, v26
  v_mul_f32_e32  v27, v7, v27
  v_mul_f32_e32  v28, v7, v28
  v_mul_f32_e32  v29, v7, v29
  v_mul_f32_e32  v30, v7, v30
  v_mul_f32_e32  v31, v7, v31
  v_mul_f32_e32  v66, v7, v66
  v_mul_f32_e32  v67, v7, v67
  v_mul_f32_e32  v68, v7, v68
  v_mul_f32_e32  v69, v7, v69
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Lgtq_u2_w
.Lgtq_u2_first:
  v_mov_b32_e32  v6, v4
  v_mov_b32_e32  v8, 0
  s_branch       .Lgtq_u2_w
.Lgtq_u2_nores:
  v_mov_b32_e32  v8, s57
.Lgtq_u2_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v50, v50, v6
  v_sub_f32_e32  v51, v51, v6
  v_exp_f32_e32  v50, v50
  v_exp_f32_e32  v51, v51
  v_add_f32_e32  v8, v8, v50
  v_add_f32_e32  v8, v8, v51
  v_readfirstlane_b32 s57, v8

  s_cmp_eq_u32   s43, 0
  s_cbranch_scc1 .Lgtq_u2_vosc

  s_and_b32      s47, s70, 0xffff
  s_lshr_b32     s48, s70, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v50, v4
  v_mul_f32_e32  v12, 0x3db504f3, v4
  v_mul_f32_e32  v13, v4, v5
  v_mul_f32_e32  v13, 0x3bcc422a, v13

  s_and_b32      s47, s71, 0xffff
  s_lshr_b32     s48, s71, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v51, v4
  v_mul_f32_e32  v14, 0x3db504f3, v4
  v_mul_f32_e32  v15, v4, v5
  v_mul_f32_e32  v15, 0x3bcc422a, v15

  v_lshrrev_b32_e32 v7, v57, v42
  v_xor_b32_e32  v8, 0x80000000, v13
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v28, v28, v10
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v29, v29, v10
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v30, v30, v10
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v31, v31, v10

  v_lshrrev_b32_e32 v7, v57, v43
  v_xor_b32_e32  v8, 0x80000000, v15
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v28, v28, v10
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v29, v29, v10
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v30, v30, v10
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v15, vcc_lo
  v_add_f32_e32  v31, v31, v10

  s_cmp_eq_u32  s43, 2
  s_cbranch_scc1 .Lgtq_u2_va3

  v_and_b32_e32     v4, 3, v44
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v44
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v44
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v44
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v24, v12, v6, v24
  v_fma_f32         v25, v12, v7, v25
  v_fma_f32         v26, v12, v8, v26
  v_fma_f32         v27, v12, v9, v27

  v_and_b32_e32     v4, 3, v45
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v45
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v45
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v45
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v24, v14, v6, v24
  v_fma_f32         v25, v14, v7, v25
  v_fma_f32         v26, v14, v8, v26
  v_fma_f32         v27, v14, v9, v27
  s_branch          .Lgtq_u2_skip

.Lgtq_u2_vosc:
  s_and_b32      s47, s70, 0xffff
  s_lshr_b32     s48, s70, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v50, v4
  v_mul_f32_e32  v5, v50, v5
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v44
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v44
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v44
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v44
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27

  s_and_b32      s47, s71, 0xffff
  s_lshr_b32     s48, s71, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v51, v4
  v_mul_f32_e32  v5, v51, v5
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v45
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v45
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v45
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v45
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27
  s_branch          .Lgtq_u2_skip

.Lgtq_u2_va3:
  v_alignbyte_b32   v44, v46, v44, v71
  v_lshrrev_b32_e32 v44, v56, v44
  v_alignbyte_b32   v45, v48, v45, v71
  v_lshrrev_b32_e32 v45, v56, v45

  v_and_b32_e32     v4, 7, v44
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v44
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v44
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v44
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v24, v12, v6, v24
  v_fma_f32         v25, v12, v7, v25
  v_fma_f32         v26, v12, v8, v26
  v_fma_f32         v27, v12, v9, v27

  v_and_b32_e32     v4, 7, v45
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v45
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v45
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v45
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v24, v14, v6, v24
  v_fma_f32         v25, v14, v7, v25
  v_fma_f32         v26, v14, v8, v26
  v_fma_f32         v27, v14, v9, v27

.Lgtq_u2_skip:
  s_add_u32     s60, s60, s66
  s_addc_u32    s61, s61, 0
  s_add_u32     s62, s62, s67
  s_addc_u32    s63, s63, 0
  s_add_u32     s64, s64, 4
  s_addc_u32    s65, s65, 0
  s_add_u32     s76, s76, 8
  s_addc_u32    s77, s77, 0
  s_add_u32     s52, s52, 2
  s_branch      .Lgtq_u2_lp

  ; 1-token exact-aware scalar loop (tail, v_mode==3 F16, and 2-token exact fallback)
.Lgtq_t1_lp:
  s_cmp_lt_u32  s52, s53
  s_cbranch_scc0 .Lgtq_kv_done

.Lgtq_t1_body:
  s_mov_b32     s74, 0
  s_cmp_eq_u32  s45, 0
  s_cbranch_scc1 .Lgtq_t1_exchk
  v_mov_b32_e32 v70, 0
  global_load_u16 v4, v70, s[64:65]
  s_waitcnt     vmcnt(0)
  v_readfirstlane_b32 s74, v4
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32  s74, 0xfc00
  s_cbranch_scc1 .Lgtq_t1_next

.Lgtq_t1_exchk:
  s_cmp_eq_u32  s78, 0
  s_cbranch_scc1 .Lgtq_t1_hdrs
  s_load_b32    s92, s[76:77], 0x0
  s_waitcnt     lgkmcnt(0)
  s_cmp_lt_i32  s92, 0
  s_cbranch_scc1 .Lgtq_t1_hdrs

  s_mul_i32     s47, s92, s84
  s_mul_hi_u32  s48, s92, s84
  s_add_u32     s90, s80, s47
  s_addc_u32    s91, s81, s48
  v_lshlrev_b32_e32 v2, 3, v1
  global_load_b64   v[32:33], v2, s[90:91]
  s_mul_i32     s47, s92, s85
  s_mul_hi_u32  s48, s92, s85
  s_add_u32     s90, s82, s47
  s_addc_u32    s91, s83, s48
  global_load_b64   v[44:45], v2, s[90:91]
  v_lshlrev_b32_e32 v3, 4, v1
  v_add_nc_u32_e32  v3, 0x22a0, v3
  ds_load_b128  v[4:7], v3
  s_waitcnt     vmcnt(1) lgkmcnt(0)

  v_and_b32_e32     v8, 0xffff, v32
  v_lshrrev_b32_e32 v9, 16, v32
  v_and_b32_e32     v10, 0xffff, v33
  v_lshrrev_b32_e32 v11, 16, v33
  v_cvt_f32_f16_e32 v8, v8
  v_cvt_f32_f16_e32 v9, v9
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_f16_e32 v11, v11
  v_mul_f32_e32     v50, v4, v8
  v_fma_f32         v50, v5, v9, v50
  v_fma_f32         v50, v6, v10, v50
  v_fma_f32         v50, v7, v11, v50

  ds_swizzle_b32 v4, v50 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4

  v_mul_f32_e32  v50, s23, v50
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v50, 0x3fb8aa3b, v6, v50
  s_waitcnt      vmcnt(0)

  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v50
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Lgtq_t1_next

  v_mov_b32_e32  v5, s56
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32      s47, s57, 0x7fffffff
  s_cmp_eq_u32   s47, 0
  s_cbranch_scc1 .Lgtq_ex_first
  v_max_f32_e32  v6, v5, v50
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Lgtq_ex_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7
  v_mul_f32_e32  v24, v7, v24
  v_mul_f32_e32  v25, v7, v25
  v_mul_f32_e32  v26, v7, v26
  v_mul_f32_e32  v27, v7, v27
  v_mul_f32_e32  v28, v7, v28
  v_mul_f32_e32  v29, v7, v29
  v_mul_f32_e32  v30, v7, v30
  v_mul_f32_e32  v31, v7, v31
  v_mul_f32_e32  v66, v7, v66
  v_mul_f32_e32  v67, v7, v67
  v_mul_f32_e32  v68, v7, v68
  v_mul_f32_e32  v69, v7, v69
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Lgtq_ex_w
.Lgtq_ex_first:
  v_mov_b32_e32  v6, v50
  v_mov_b32_e32  v8, 0
  s_branch       .Lgtq_ex_w
.Lgtq_ex_nores:
  v_mov_b32_e32  v8, s57
.Lgtq_ex_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v50, v50, v6
  v_exp_f32_e32  v50, v50
  v_add_f32_e32  v8, v8, v50
  v_readfirstlane_b32 s57, v8

  v_and_b32_e32     v8, 0xffff, v44
  v_lshrrev_b32_e32 v9, 16, v44
  v_and_b32_e32     v10, 0xffff, v45
  v_lshrrev_b32_e32 v11, 16, v45
  v_cvt_f32_f16_e32 v8, v8
  v_cvt_f32_f16_e32 v9, v9
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_f16_e32 v11, v11
  v_fma_f32         v66, v50, v8, v66
  v_fma_f32         v67, v50, v9, v67
  v_fma_f32         v68, v50, v10, v68
  v_fma_f32         v69, v50, v11, v69
  s_branch          .Lgtq_t1_next

.Lgtq_t1_hdrs:
  s_load_b32    s68, s[60:61], 0x0
  s_cmp_eq_u32  s42, 0
  s_cbranch_scc1 .Lgtq_t1_no_kqjl_ld
  global_load_u8 v40, v58, s[60:61]
.Lgtq_t1_no_kqjl_ld:
  s_cmp_eq_u32  s42, 2
  s_cbranch_scc1 .Lgtq_t1_k3
  global_load_u8 v32, v54, s[60:61]
  s_branch      .Lgtq_t1_vl
.Lgtq_t1_k3:
  global_load_b32 v32, v55, s[60:61]
  global_load_b32 v34, v55, s[60:61] offset:4

.Lgtq_t1_vl:
  s_cmp_eq_u32  s43, 3
  s_cbranch_scc1 .Lgtq_t1_vf16_ld
  s_load_b32    s70, s[62:63], 0x0
  s_cmp_eq_u32  s43, 0
  s_cbranch_scc1 .Lgtq_t1_v2b_ld
  global_load_u8 v42, v59, s[62:63]
  s_cmp_eq_u32  s43, 2
  s_cbranch_scc1 .Lgtq_t1_v3
.Lgtq_t1_v2b_ld:
  global_load_u8 v44, v54, s[62:63]
  s_branch      .Lgtq_t1_kd
.Lgtq_t1_v3:
  global_load_b32 v44, v55, s[62:63]
  global_load_b32 v46, v55, s[62:63] offset:4
  s_branch      .Lgtq_t1_kd
.Lgtq_t1_vf16_ld:
  v_lshlrev_b32_e32 v2, 3, v1
  global_load_b64   v[44:45], v2, s[62:63]

.Lgtq_t1_kd:
  s_waitcnt     vmcnt(0) lgkmcnt(0)
  s_cmp_eq_u32  s42, 0
  s_cbranch_scc1 .Lgtq_t1_kosc
  s_cmp_eq_u32  s42, 2
  s_cbranch_scc1 .Lgtq_t1_kd3

  v_and_b32_e32     v4, 3, v32
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v32
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v32
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v50, v16, v6
  v_fma_f32         v50, v17, v7, v50
  v_fma_f32         v50, v18, v8, v50
  v_fma_f32         v50, v19, v9, v50
  s_branch          .Lgtq_t1_kqjl

.Lgtq_t1_kosc:
  v_and_b32_e32     v4, 3, v32
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v50, v16, v4
  v_lshrrev_b32_e32 v4, 2, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v50, v17, v4, v50
  v_lshrrev_b32_e32 v4, 4, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v50, v18, v4, v50
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 3, v4
  v_cvt_f32_u32_e32 v4, v4
  v_fma_f32         v50, v19, v4, v50
  s_branch          .Lgtq_t1_red

.Lgtq_t1_kd3:
  v_alignbyte_b32   v32, v34, v32, v71
  v_lshrrev_b32_e32 v32, v56, v32
  v_and_b32_e32     v4, 7, v32
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v32
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v32
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v32
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v50, v16, v6
  v_fma_f32         v50, v17, v7, v50
  v_fma_f32         v50, v18, v8, v50
  v_fma_f32         v50, v19, v9, v50

.Lgtq_t1_kqjl:
  s_and_b32      s47, s68, 0xffff
  s_lshr_b32     s48, s68, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v6, 0x3db504f3, v4
  v_mul_f32_e32  v50, v50, v6
  v_lshrrev_b32_e32 v7, v57, v40
  v_xor_b32_e32  v8, 0x80000000, v20
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v20, vcc_lo
  v_xor_b32_e32  v8, 0x80000000, v21
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v21, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v22
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v22, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_xor_b32_e32  v8, 0x80000000, v23
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v11, v8, v23, vcc_lo
  v_add_f32_e32  v10, v10, v11
  v_mul_f32_e32  v5, v4, v5
  v_mul_f32_e32  v5, 0x3c206c99, v5
  v_fma_f32      v50, v5, v10, v50

.Lgtq_t1_red:
  ds_swizzle_b32 v4, v50 offset:0x401f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x201f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x101f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x081f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4
  ds_swizzle_b32 v4, v50 offset:0x041f
  s_waitcnt      lgkmcnt(0)
  v_add_f32_e32  v50, v50, v4

  s_cmp_eq_u32   s42, 0
  s_cbranch_scc0 .Lgtq_t1_sc
  s_and_b32      s47, s68, 0xffff
  s_lshr_b32     s48, s68, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v5, s86, v5
  v_fma_f32      v50, v50, v4, v5

.Lgtq_t1_sc:
  v_mul_f32_e32  v50, s23, v50
  v_mov_b32_e32  v6, s74
  v_cvt_f32_f16_e32 v6, v6
  v_fma_f32      v50, 0x3fb8aa3b, v6, v50

  v_cmp_gt_f32_e32  vcc_lo, 0xf1000000, v50
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_cmp_eq_u32     vcc_lo, 0
  s_cbranch_scc0 .Lgtq_t1_next

  v_mov_b32_e32  v5, s56
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32      s47, s57, 0x7fffffff
  s_cmp_eq_u32   s47, 0
  s_cbranch_scc1 .Lgtq_t1_first
  v_max_f32_e32  v6, v5, v50
  v_cmp_lt_f32_e32 vcc_lo, v5, v6
  s_cbranch_vccz .Lgtq_t1_nores
  v_sub_f32_e32  v7, v5, v6
  v_exp_f32_e32  v7, v7
  v_mul_f32_e32  v24, v7, v24
  v_mul_f32_e32  v25, v7, v25
  v_mul_f32_e32  v26, v7, v26
  v_mul_f32_e32  v27, v7, v27
  v_mul_f32_e32  v28, v7, v28
  v_mul_f32_e32  v29, v7, v29
  v_mul_f32_e32  v30, v7, v30
  v_mul_f32_e32  v31, v7, v31
  v_mul_f32_e32  v66, v7, v66
  v_mul_f32_e32  v67, v7, v67
  v_mul_f32_e32  v68, v7, v68
  v_mul_f32_e32  v69, v7, v69
  v_mov_b32_e32  v8, s57
  v_mul_f32_e32  v8, v8, v7
  s_branch       .Lgtq_t1_w
.Lgtq_t1_first:
  v_mov_b32_e32  v6, v50
  v_mov_b32_e32  v8, 0
  s_branch       .Lgtq_t1_w
.Lgtq_t1_nores:
  v_mov_b32_e32  v8, s57
.Lgtq_t1_w:
  v_readfirstlane_b32 s56, v6
  v_sub_f32_e32  v50, v50, v6
  v_exp_f32_e32  v50, v50
  v_add_f32_e32  v8, v8, v50
  v_readfirstlane_b32 s57, v8

  s_cmp_eq_u32   s43, 3
  s_cbranch_scc1 .Lgtq_t1_vf16_acc
  s_cmp_eq_u32   s43, 0
  s_cbranch_scc1 .Lgtq_t1_vosc

  s_and_b32      s47, s70, 0xffff
  s_lshr_b32     s48, s70, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v50, v4
  v_mul_f32_e32  v12, 0x3db504f3, v4
  v_mul_f32_e32  v13, v4, v5
  v_mul_f32_e32  v13, 0x3bcc422a, v13

  v_lshrrev_b32_e32 v7, v57, v42
  v_xor_b32_e32  v8, 0x80000000, v13
  v_and_b32_e32  v9, 1, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v28, v28, v10
  v_and_b32_e32  v9, 2, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v29, v29, v10
  v_and_b32_e32  v9, 4, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v30, v30, v10
  v_and_b32_e32  v9, 8, v7
  v_cmp_ne_u32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v10, v8, v13, vcc_lo
  v_add_f32_e32  v31, v31, v10

  s_cmp_eq_u32  s43, 2
  s_cbranch_scc1 .Lgtq_t1_va3

  v_and_b32_e32     v4, 3, v44
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 2, v44
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 4, v44
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 6, v44
  v_and_b32_e32     v4, 3, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2080, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v24, v12, v6, v24
  v_fma_f32         v25, v12, v7, v25
  v_fma_f32         v26, v12, v8, v26
  v_fma_f32         v27, v12, v9, v27
  s_branch          .Lgtq_t1_next

.Lgtq_t1_vf16_acc:
  v_and_b32_e32     v8, 0xffff, v44
  v_lshrrev_b32_e32 v9, 16, v44
  v_and_b32_e32     v10, 0xffff, v45
  v_lshrrev_b32_e32 v11, 16, v45
  v_cvt_f32_f16_e32 v8, v8
  v_cvt_f32_f16_e32 v9, v9
  v_cvt_f32_f16_e32 v10, v10
  v_cvt_f32_f16_e32 v11, v11
  v_fma_f32         v66, v50, v8, v66
  v_fma_f32         v67, v50, v9, v67
  v_fma_f32         v68, v50, v10, v68
  v_fma_f32         v69, v50, v11, v69
  s_branch          .Lgtq_t1_next

.Lgtq_t1_vosc:
  s_and_b32      s47, s70, 0xffff
  s_lshr_b32     s48, s70, 16
  v_mov_b32_e32  v4, s47
  v_mov_b32_e32  v5, s48
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v5, v5
  v_mul_f32_e32  v4, v50, v4
  v_mul_f32_e32  v5, v50, v5
  v_add_f32_e32  v24, v24, v5
  v_add_f32_e32  v25, v25, v5
  v_add_f32_e32  v26, v26, v5
  v_add_f32_e32  v27, v27, v5
  v_and_b32_e32     v6, 3, v44
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v24, v4, v6, v24
  v_lshrrev_b32_e32 v6, 2, v44
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v25, v4, v6, v25
  v_lshrrev_b32_e32 v6, 4, v44
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v26, v4, v6, v26
  v_lshrrev_b32_e32 v6, 6, v44
  v_and_b32_e32     v6, 3, v6
  v_cvt_f32_u32_e32 v6, v6
  v_fma_f32         v27, v4, v6, v27
  s_branch          .Lgtq_t1_next

.Lgtq_t1_va3:
  v_alignbyte_b32   v44, v46, v44, v71
  v_lshrrev_b32_e32 v44, v56, v44
  v_and_b32_e32     v4, 7, v44
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v4, 3, v44
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v7, v4
  v_lshrrev_b32_e32 v4, 6, v44
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v8, v4
  v_lshrrev_b32_e32 v4, 9, v44
  v_and_b32_e32     v4, 7, v4
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2060, v4
  ds_load_b32       v9, v4
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v24, v12, v6, v24
  v_fma_f32         v25, v12, v7, v25
  v_fma_f32         v26, v12, v8, v26
  v_fma_f32         v27, v12, v9, v27

.Lgtq_t1_next:
  s_add_u32     s60, s60, s26
  s_addc_u32    s61, s61, 0
  s_add_u32     s62, s62, s29
  s_addc_u32    s63, s63, 0
  s_add_u32     s64, s64, 2
  s_addc_u32    s65, s65, 0
  s_add_u32     s76, s76, 4
  s_addc_u32    s77, s77, 0
  s_add_u32     s52, s52, 1
  s_cmp_eq_u32  s79, 0
  s_cbranch_scc1 .Lgtq_t1_lp
  s_sub_u32     s79, s79, 1
  s_cmp_eq_u32  s79, 0
  s_cbranch_scc1 .Lgtq_u2_lp
  s_branch      .Lgtq_t1_body

.Lgtq_kv_done:
  s_lshl_b32    s47, s50, 9
  v_lshlrev_b32_e32 v2, 4, v1
  v_add_nc_u32_e32  v3, s47, v2
  ds_store_b128 v3, v[24:27]
  v_add_nc_u32_e32  v4, 0x1000, v3
  ds_store_b128 v4, v[28:31]
  v_add_nc_u32_e32  v4, 0x24a0, v3
  ds_store_b128 v4, v[66:69]
  v_cmp_eq_u32_e32 vcc_lo, 0, v1
  s_and_saveexec_b32 s48, vcc_lo
  s_lshl_b32    s47, s50, 2
  v_mov_b32_e32 v4, s47
  v_add_nc_u32_e32 v4, 0x2000, v4
  v_mov_b32_e32 v5, s56
  ds_store_b32  v4, v5
  v_add_nc_u32_e32 v4, 0x20, v4
  v_mov_b32_e32 v5, s57
  ds_store_b32  v4, v5
  s_mov_b32     exec_lo, s48
  s_waitcnt     lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32  s50, 0
  s_cbranch_scc0 .Lgtq_done

  s_mov_b32     s56, 0xff800000
  s_mov_b32     s57, 0
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_mov_b32_e32 v66, 0
  v_mov_b32_e32 v67, 0
  v_mov_b32_e32 v68, 0
  v_mov_b32_e32 v69, 0

  s_mov_b32     s51, 0
.Lgtq_mrg_max:
  s_lshl_b32    s47, s51, 2
  v_mov_b32_e32 v3, s47
  v_add_nc_u32_e32 v4, 0x2000, v3
  ds_load_b32   v5, v4
  v_add_nc_u32_e32 v4, 0x2020, v3
  ds_load_b32   v6, v4
  s_waitcnt     lgkmcnt(0)
  v_readfirstlane_b32 s48, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s48, s48, 0x7fffffff
  s_cmp_eq_u32  s48, 0
  s_cbranch_scc1 .Lgtq_mrg_max_n
  v_mov_b32_e32 v7, s56
  v_max_f32_e32 v7, v7, v5
  v_readfirstlane_b32 s56, v7
  s_waitcnt_depctr depctr_va_sdst(0)
.Lgtq_mrg_max_n:
  s_add_u32     s51, s51, 1
  s_cmp_lt_u32  s51, 8
  s_cbranch_scc1 .Lgtq_mrg_max

  s_mov_b32     s51, 0
.Lgtq_mrg_acc:
  s_lshl_b32    s47, s51, 2
  v_mov_b32_e32 v3, s47
  v_add_nc_u32_e32 v4, 0x2000, v3
  ds_load_b32   v5, v4
  v_add_nc_u32_e32 v4, 0x2020, v3
  ds_load_b32   v6, v4
  s_lshl_b32    s47, s51, 9
  v_add_nc_u32_e32 v4, s47, v2
  ds_load_b128  v[8:11], v4
  v_add_nc_u32_e32 v3, 0x1000, v4
  ds_load_b128  v[12:15], v3
  v_add_nc_u32_e32 v3, 0x24a0, v4
  ds_load_b128  v[32:35], v3
  s_waitcnt     lgkmcnt(0)
  v_readfirstlane_b32 s48, v6
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s48, s48, 0x7fffffff
  s_cmp_eq_u32  s48, 0
  s_cbranch_scc1 .Lgtq_mrg_acc_n
  v_subrev_f32_e32  v5, s56, v5
  v_exp_f32_e32 v5, v5
  v_fma_f32     v24, v5, v8, v24
  v_fma_f32     v25, v5, v9, v25
  v_fma_f32     v26, v5, v10, v26
  v_fma_f32     v27, v5, v11, v27
  v_fma_f32     v28, v5, v12, v28
  v_fma_f32     v29, v5, v13, v29
  v_fma_f32     v30, v5, v14, v30
  v_fma_f32     v31, v5, v15, v31
  v_fma_f32     v66, v5, v32, v66
  v_fma_f32     v67, v5, v33, v67
  v_fma_f32     v68, v5, v34, v68
  v_fma_f32     v69, v5, v35, v69
  v_mov_b32_e32 v7, s57
  v_fma_f32     v7, v5, v6, v7
  v_readfirstlane_b32 s57, v7
  s_waitcnt_depctr depctr_va_sdst(0)
.Lgtq_mrg_acc_n:
  s_add_u32     s51, s51, 1
  s_cmp_lt_u32  s51, 8
  s_cbranch_scc1 .Lgtq_mrg_acc

  v_mov_b32_e32 v16, 0x3f800000
  s_cmp_eq_u32  s46, 0
  s_cbranch_scc1 .Lgtq_sink_dn
  s_load_b32    s47, s[16:17], 0x0
  s_waitcnt     lgkmcnt(0)
  v_mov_b32_e32 v5, s47
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  s_waitcnt_depctr depctr_va_sdst(0)
  s_and_b32     s48, s57, 0x7fffffff
  s_cmp_eq_u32  s48, 0
  s_cbranch_scc1 .Lgtq_sink_only
  v_mov_b32_e32 v6, s56
  v_max_f32_e32 v7, v6, v5
  v_sub_f32_e32 v16, v6, v7
  v_exp_f32_e32 v16, v16
  v_sub_f32_e32 v8, v5, v7
  v_exp_f32_e32 v8, v8
  v_mov_b32_e32 v9, s57
  v_fma_f32     v9, v9, v16, v8
  v_readfirstlane_b32 s57, v9
  s_branch      .Lgtq_sink_dn
.Lgtq_sink_only:
  s_mov_b32     s57, 0x3f800000
.Lgtq_sink_dn:

  v_mov_b32_e32     v13, s57
  v_rcp_f32_e32     v15, v13
  v_mul_f32_e32     v15, v16, v15
  v_cmp_lt_f32_e32  vcc_lo, 0, v13
  v_cndmask_b32_e32 v15, 0, v15, vcc_lo

  s_cmp_eq_u32  s43, 3
  s_cbranch_scc0 .Lgtq_unrot_v
  v_mul_f32_e32 v24, v15, v66
  v_mul_f32_e32 v25, v15, v67
  v_mul_f32_e32 v26, v15, v68
  v_mul_f32_e32 v27, v15, v69
  global_store_b128 v2, v[24:27], s[18:19]
  s_branch      .Lgtq_done

.Lgtq_unrot_v:
  ds_store_b128 v2, v[24:27]
  v_add_nc_u32_e32 v3, 0x1000, v2
  ds_store_b128 v3, v[28:31]
  s_waitcnt     lgkmcnt(0)

  s_cmp_eq_u32  s43, 0
  s_cbranch_scc1 .Lgtq_do_vfw

  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Lgtq_jla_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Lgtq_jla_p:
  v_add_nc_u32_e32  v4, s54, v1
  v_lshrrev_b32_e32 v5, s52, v4
  v_and_b32_e32     v6, s53, v4
  v_lshlrev_b32_e32 v5, s52, v5
  v_lshlrev_b32_e32 v5, 1, v5
  v_add_nc_u32_e32  v5, v5, v6
  v_add_nc_u32_e32  v6, s51, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v6, 2, v6
  v_add_nc_u32_e32  v5, 0x1000, v5
  v_add_nc_u32_e32  v6, 0x1000, v6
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
  s_cbranch_scc1    .Lgtq_jla_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Lgtq_jla_s

  ds_load_b128      v[24:27], v2
  ds_load_b128      v[28:31], v3
  v_lshrrev_b32_e32 v4, 3, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2050, v4
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v4, 7, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshrrev_b32_e32 v5, v4, v5
  v_xor_b32_e32     v6, 0x80000000, v28
  v_and_b32_e32     v7, 1, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v28, v6, v28, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v29
  v_and_b32_e32     v7, 2, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v29, v6, v29, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v30
  v_and_b32_e32     v7, 4, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v30, v6, v30, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v31
  v_and_b32_e32     v7, 8, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v31, v6, v31, vcc_lo
  v_add_f32_e32     v24, v24, v28
  v_add_f32_e32     v25, v25, v29
  v_add_f32_e32     v26, v26, v30
  v_add_f32_e32     v27, v27, v31
  ds_store_b128     v2, v[24:27]
  s_waitcnt         lgkmcnt(0)

.Lgtq_do_vfw:
  s_mov_b32 s51, 1
  s_mov_b32 s52, 0
.Lgtq_vfw_s:
  s_sub_u32 s53, s51, 1
  s_mov_b32 s54, 0
.Lgtq_vfw_p:
  v_add_nc_u32_e32  v4, s54, v1
  v_lshrrev_b32_e32 v5, s52, v4
  v_and_b32_e32     v6, s53, v4
  v_lshlrev_b32_e32 v5, s52, v5
  v_lshlrev_b32_e32 v5, 1, v5
  v_add_nc_u32_e32  v5, v5, v6
  v_add_nc_u32_e32  v6, s51, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_lshlrev_b32_e32 v6, 2, v6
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
  s_cbranch_scc1    .Lgtq_vfw_p
  s_lshl_b32        s51, s51, 1
  s_add_u32         s52, s52, 1
  s_cmp_lt_u32      s51, 128
  s_cbranch_scc1    .Lgtq_vfw_s

  v_mul_f32_e32     v14, 0x3db504f3, v15
  ds_load_b128      v[24:27], v2
  v_lshrrev_b32_e32 v4, 3, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2040, v4
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v24, v14, v24
  v_mul_f32_e32     v25, v14, v25
  v_mul_f32_e32     v26, v14, v26
  v_mul_f32_e32     v27, v14, v27
  s_cmp_eq_u32      s43, 0
  s_cbranch_scc1    .Lgtq_add_exact
  v_and_b32_e32     v4, 7, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshrrev_b32_e32 v5, v4, v5
  v_xor_b32_e32     v6, 0x80000000, v24
  v_and_b32_e32     v7, 1, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v24, v6, v24, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v25
  v_and_b32_e32     v7, 2, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v25, v6, v25, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v26
  v_and_b32_e32     v7, 4, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v26, v6, v26, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v27
  v_and_b32_e32     v7, 8, v5
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v27, v6, v27, vcc_lo
.Lgtq_add_exact:
  v_fma_f32         v24, v15, v66, v24
  v_fma_f32         v25, v15, v67, v25
  v_fma_f32         v26, v15, v68, v26
  v_fma_f32         v27, v15, v69, v27
  global_store_b128 v2, v[24:27], s[18:19]

.Lgtq_done:
  s_endpgm
.end_kernel
)ASM";

    return out;
}

} // namespace ggml_kiln
