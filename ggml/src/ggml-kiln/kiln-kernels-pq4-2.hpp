#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace ggml_kiln {

// ============================================================================
// PQ4_2: Pre-Scaled Octo-16 INT8 Gaussian Lloyd-Max + Rademacher FWHT-128
//   QK=256 (2 x 128 rotated halves), 144 B/superblock = 4.50 bpw (16B-aligned)
//   Supports native GFX1151 (RDNA3.5) and GFX12 (RDNA4) Wave32 kernels.
// ============================================================================

// Initialize the 128-byte PQ4_2_MAG_LUT_U32[16][2] constant table into LDS at `lds_off`.
// Zero global memory traffic; executed once per workgroup in kernel prologue.
// Clobbers: v_a, v0..v3, s_tmp, vcc_lo.
inline void emit_pq4_2_init_lut_lds(std::string & s, const std::string & pfx,
                                    int v_tid, int v_a, int v0, int s_tmp,
                                    int lds_off, bool need_barrier) {
    static const uint32_t kLut[32] = {
        0x03020101u, 0x08060504u, 0x08060301u, 0x17120E0Bu,
        0x0C080502u, 0x231A1510u, 0x100B0702u, 0x2F231B15u,
        0x130D0803u, 0x36292019u, 0x160F0903u, 0x3E2F251Du,
        0x17100A03u, 0x4232271Eu, 0x18110A03u, 0x46352920u,
        0x1A120B04u, 0x4A382B22u, 0x1B130B04u, 0x4E3B2E24u,
        0x1E150C04u, 0x55413227u, 0x20170E05u, 0x5D47372Bu,
        0x23180F05u, 0x654C3B2Eu, 0x261A1005u, 0x6D524032u,
        0x281C1106u, 0x74584435u, 0x2B1E1206u, 0x7C5E4939u,
    };
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n"
        "  s_and_saveexec_b32 s%d, vcc_lo\n"
        "  s_cbranch_execz %s_lut_dn\n"
        "  v_mov_b32_e32 v%d, 0\n",
        v_tid, s_tmp, pfx.c_str(), v_a);
    s += buf;
    for (int g = 0; g < 8; ++g) {
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  ds_store_b128 v%d, v[%d:%d] offset:%d\n",
            v0,     kLut[g * 4 + 0],
            v0 + 1, kLut[g * 4 + 1],
            v0 + 2, kLut[g * 4 + 2],
            v0 + 3, kLut[g * 4 + 3],
            v_a, v0, v0 + 3, lds_off + g * 16);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "%s_lut_dn:\n"
        "  s_mov_b32 exec_lo, s%d\n"
        "  s_waitcnt lgkmcnt(0)\n%s",
        pfx.c_str(), s_tmp, need_barrier ? "  s_barrier\n" : "");
    s += buf;
}

// Carry-free full-rate SWAR unpack: 4 nibbles in low-4 bits of each byte of v_nib -> 4 signed int8_t in v_out.
// Uses s_m7=0x07070707, s_m1=0x01010101, v_lut0/v_lut1 (8 positive magnitudes >= 1).
// Clobbers: v_t0, v_t1 (must be distinct from v_nib, v_lut0, v_lut1). v_out may equal v_nib or v_t0.
inline void emit_pq4_2_unpack_4w(std::string & s, int v_nib, int v_lut0, int v_lut1,
                                 int s_m7, int s_m1, int v_out, int v_t0, int v_t1) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_lshlrev_b32_e32 v%d, 8, v%d\n"
        "  v_sub_nc_u32_e32  v%d, v%d, v%d\n"
        "  v_xor_b32_e32     v%d, v%d, v%d\n"
        "  v_add_nc_u32_e32  v%d, v%d, v%d\n",
        v_t0, s_m7, v_nib,
        v_t1, v_nib,
        v_t1, s_m1, v_t1,
        v_out, v_lut1, v_lut0, v_t0,
        v_t0, v_t1,
        v_t0, v_t0, v_t1,
        v_out, v_out, v_t0,
        v_out, v_out, v_t1);
    s += buf;
}

// 1. get_rows_pq4_2_f32: ka_get_rows_t (wg=32, gx=ne0/128, gy=ne1, gz=ne2, lds=128 B)
//    Each wave32 dequantizes one 128-element rotated half of block_pq4_2 (sb = wg_x >> 1, half = wg_x & 1).
inline void append_get_rows_pq4_2_f32(std::string & s) {
    s += R"ASM(
.kernel get_rows_pq4_2_f32
  .workgroup_id x y z
  .vgprs 24
  .sgprs 32
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_mov_b32   s30, s4                     ; save wg_z before loading src0_va into s[4:5]
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0_va(4:5), src1_va(6:7)
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst_va(8:9), ne0(10), nb01(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb10(12), nb1(13), src_type(14), nb02(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb11(16), nb2(17), pad(18:19)
  s_waitcnt lgkmcnt(0)
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lgrpq42", 0, 10, 11, 20, 0, false);
    s += R"ASM(
  ; Load row_idx = *(int32_t*)(src1_va + wg_z*nb11 + wg_y*nb10)
  s_mul_i32    s20, s30, s16
  s_mul_hi_u32 s21, s30, s16
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_mul_i32    s20, s3, s12
  s_mul_hi_u32 s21, s3, s12
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_load_b32   s22, s[6:7], 0x0           ; row_idx
  s_waitcnt lgkmcnt(0)

  ; src0_half = src0_va + wg_z*nb02 + row_idx*nb01 + (wg_x>>1)*144
  s_mul_i32    s20, s30, s15
  s_mul_hi_u32 s21, s30, s15
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21
  s_mul_i32    s20, s22, s11
  s_mul_hi_u32 s21, s22, s11
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21
  s_lshr_b32   s23, s2, 1                 ; sb = wg_x >> 1
  s_and_b32    s24, s2, 1                 ; half = wg_x & 1
  s_mul_i32    s20, s23, 144
  s_mul_hi_u32 s21, s23, 144
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21

  ; dst_half = dst_va + wg_z*nb2 + wg_y*nb1 + wg_x*512
  s_mul_i32    s20, s30, s17
  s_mul_hi_u32 s21, s30, s17
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
  s_mul_i32    s20, s3, s13
  s_mul_hi_u32 s21, s3, s13
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
  s_lshl_b32   s20, s2, 9
  s_lshr_b32   s21, s2, 23
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21

  ; Load d[half] -> s25, sc[half] -> s26
  s_lshl_b32   s20, s24, 2                ; half * 4
  s_load_b32   s25, s[4:5], s20           ; d[half]
  s_add_u32    s21, s20, 8
  s_load_b32   s26, s[4:5], s21           ; sc[half]
  ; Lane l = 4*sub + q4 owns contiguous elements 4*l + 0..3:
  ;   qs_off = 16 + half*64 + sub*8 + (q4 & 1)*4; shift = (q4 & 2) ? 4 : 0
  s_lshl_b32   s27, s24, 6                ; half * 64
  s_add_u32    s27, s27, 16               ; 16 + half * 64
  v_lshrrev_b32_e32 v10, 2, v0            ; sub (0..7)
  v_and_b32_e32     v11, 1, v0            ; q4 & 1
  v_lshlrev_b32_e32 v12, 3, v10           ; sub * 8
  v_lshlrev_b32_e32 v11, 2, v11           ; (q4 & 1) * 4
  v_add_nc_u32_e32  v12, v12, v11
  v_add_nc_u32_e32  v12, s27, v12
  global_load_b32   v13, v12, s[4:5]
  s_waitcnt lgkmcnt(0)

  ; Lookup micro-block LUT from LDS[sc_idx * 8]
  v_lshlrev_b32_e32 v10, 2, v10           ; sub * 4
  v_mov_b32_e32     v14, s26
  v_lshrrev_b32_e32 v14, v10, v14
  v_and_b32_e32     v14, 15, v14          ; sc_idx
  v_lshlrev_b32_e32 v14, 3, v14           ; sc_idx * 8
  ds_load_b64       v[15:16], v14 offset:0
  s_mov_b32         s28, 0x07070707
  s_mov_b32         s29, 0x01010101
  s_waitcnt vmcnt(0) lgkmcnt(0)

  ; Select low or high nibble per lane: shift = (lane & 2) << 1 (0 or 4)
  v_and_b32_e32     v11, 2, v0
  v_lshlrev_b32_e32 v11, 1, v11
  v_lshrrev_b32_e32 v13, v11, v13
)ASM";
    emit_pq4_2_unpack_4w(s, 13, 15, 16, 28, 29, 17, 18, 19);
    s += R"ASM(
  ; Sign-extend 4 int8 bytes from v17 -> FP32 * d[half] in v[1:4]
  v_bfe_i32         v1, v17, 0,  8
  v_bfe_i32         v2, v17, 8,  8
  v_bfe_i32         v3, v17, 16, 8
  v_bfe_i32         v4, v17, 24, 8
  v_cvt_f32_i32_e32 v1, v1
  v_cvt_f32_i32_e32 v2, v2
  v_cvt_f32_i32_e32 v3, v3
  v_cvt_f32_i32_e32 v4, v4
  v_mul_f32_e32     v1, s25, v1
  v_mul_f32_e32     v2, s25, v2
  v_mul_f32_e32     v3, s25, v3
  v_mul_f32_e32     v4, s25, v4

  ; Contiguous Wave32 FWHT-128: Stage 1 (s=1) & Stage 2 (s=2) in-register
  v_add_f32_e32 v10, v1, v2
  v_sub_f32_e32 v11, v1, v2
  v_add_f32_e32 v12, v3, v4
  v_sub_f32_e32 v13, v3, v4
  v_add_f32_e32 v1,  v10, v12
  v_add_f32_e32 v2,  v11, v13
  v_sub_f32_e32 v3,  v10, v12
  v_sub_f32_e32 v4,  v11, v13
)ASM";
    static const int kStride[5] = { 1, 2, 4, 8, 16 };
    static const char * kSw[5]  = { "0x041f", "0x081f", "0x101f", "0x201f", "0x401f" };
    for (int st = 0; st < 5; ++st) {
        char b[1024];
        std::snprintf(b, sizeof(b),
            "  v_and_b32_e32 v14, %d, v0\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v14\n"
            "  ds_swizzle_b32 v10, v1 offset:%s\n"
            "  ds_swizzle_b32 v11, v2 offset:%s\n"
            "  ds_swizzle_b32 v12, v3 offset:%s\n"
            "  ds_swizzle_b32 v13, v4 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v14, v1, v10\n  v_sub_f32_e32 v1, v10, v1\n  v_cndmask_b32_e32 v1, v1, v14, vcc_lo\n"
            "  v_add_f32_e32 v14, v2, v11\n  v_sub_f32_e32 v2, v11, v2\n  v_cndmask_b32_e32 v2, v2, v14, vcc_lo\n"
            "  v_add_f32_e32 v14, v3, v12\n  v_sub_f32_e32 v3, v12, v3\n  v_cndmask_b32_e32 v3, v3, v14, vcc_lo\n"
            "  v_add_f32_e32 v14, v4, v13\n  v_sub_f32_e32 v4, v13, v4\n  v_cndmask_b32_e32 v4, v4, v14, vcc_lo\n",
            kStride[st], kSw[st], kSw[st], kSw[st], kSw[st]);
        s += b;
    }
    s += R"ASM(
  ; Scale by 1/sqrt(128) = 0x3db504f3, then apply inverse Rademacher D (PQ4_2_SGN_CONTIG_0..3)
  v_mul_f32_e32     v1, 0x3db504f3, v1
  v_mul_f32_e32     v2, 0x3db504f3, v2
  v_mul_f32_e32     v3, 0x3db504f3, v3
  v_mul_f32_e32     v4, 0x3db504f3, v4
  v_mov_b32_e32     v11, 0x80000000
  s_mov_b32         vcc_lo, 0x8d76bad0
  v_cndmask_b32_e32 v10, 0, v11, vcc_lo
  v_xor_b32_e32     v1, v10, v1
  s_mov_b32         vcc_lo, 0xb0917f30
  v_cndmask_b32_e32 v10, 0, v11, vcc_lo
  v_xor_b32_e32     v2, v10, v2
  s_mov_b32         vcc_lo, 0xa65a9ccd
  v_cndmask_b32_e32 v10, 0, v11, vcc_lo
  v_xor_b32_e32     v3, v10, v3
  s_mov_b32         vcc_lo, 0x9ae890ad
  v_cndmask_b32_e32 v10, 0, v11, vcc_lo
  v_xor_b32_e32     v4, v10, v4

  v_lshlrev_b32_e32 v12, 4, v0
  global_store_b128 v12, v[1:4], s[8:9]
  s_endpgm
.end_kernel
)ASM";
}

// Helper: 1-row dot product for 16 elements (1 micro-block/lane => 512 elements across Wave32).
// Inputs: v[16:19] = 16 contiguous int8 x_q8r bytes, v20 = dx (FP32),
//         v[q0:q0+1] = 8 bytes qs, v[dreg] = FP32 d[h], v[screg] = u32 sc[h], v5 = sub*4,
//         s60=0x0f0f0f0f, s61=0x07070707, s62=0x01010101. Clobbers v[50:56].
inline void emit_pq4_2_q8_row(std::string & s, int q0, int dreg, int screg, int dst_acc) {
    char b[512];
    std::snprintf(b, sizeof(b),
        "  v_lshrrev_b32_e32 v50, v5, v%d\n"
        "  v_and_b32_e32     v50, 15, v50\n"
        "  v_lshlrev_b32_e32 v50, 3,  v50\n"
        "  ds_load_b64       v[51:52], v50 offset:0\n"
        "  v_mov_b32_e32     v53, 0\n"
        "  s_waitcnt lgkmcnt(0)\n",
        screg);
    s += b;
    // Word 0: low nibbles of q0 -> dot with v16
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v54, s60, v%d\n", q0);
    s += b;
    emit_pq4_2_unpack_4w(s, 54, 51, 52, 61, 62, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v16, v53 neg_lo:[1,1,0]\n";
    // Word 1: low nibbles of q0+1 -> dot with v17
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v54, s60, v%d\n", q0 + 1);
    s += b;
    emit_pq4_2_unpack_4w(s, 54, 51, 52, 61, 62, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v17, v53 neg_lo:[1,1,0]\n";
    // Word 2: high nibbles of q0 -> dot with v18
    std::snprintf(b, sizeof(b), "  v_lshrrev_b32_e32 v54, 4, v%d\n  v_and_b32_e32 v54, s60, v54\n", q0);
    s += b;
    emit_pq4_2_unpack_4w(s, 54, 51, 52, 61, 62, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v18, v53 neg_lo:[1,1,0]\n";
    // Word 3: high nibbles of q0+1 -> dot with v19
    std::snprintf(b, sizeof(b), "  v_lshrrev_b32_e32 v54, 4, v%d\n  v_and_b32_e32 v54, s60, v54\n", q0 + 1);
    s += b;
    emit_pq4_2_unpack_4w(s, 54, 51, 52, 61, 62, 54, 55, 56);
    std::snprintf(b, sizeof(b),
        "  v_dot4_i32_iu8    v53, v54, v19, v53 neg_lo:[1,1,0]\n"
        "  v_cvt_f32_i32_e32 v53, v53\n"
        "  v_mul_f32_e32     v53, v53, v20\n"
        "  v_fmac_f32_e32    v%d, v53, v%d\n",
        dst_acc, dreg);
    s += b;
}

// Shared double-buffered 2-row/wave body for PQ4_2 decode (mul_mat_w32_pq4_2_q8_r2 & mul_mat_id_w32_pq4_2_q8_r2).
// Expects: s[8:9]=row0 ptr, s[10:11]=row1 ptr, s[34:35]=x_q8r ptr, s[30:31]=dst ptr,
//          s16=K_sb (K/256), s17=N, s28=r0, v0=lane(0..31). Uses LDS 0..127 (PQ4_2_MAG_LUT).
inline void emit_pq4_2_q8_r2_body(std::string & s, const std::string & pfx) {
    emit_pq4_2_init_lut_lds(s, pfx, 0, 50, 51, 58, 0, false);

    auto emit_load_x = [&]() {
        s += "  global_load_b128 v[16:19], v9, s[34:35]\n"
             "  global_load_b32  v20,      v8, s[34:35] offset:128\n";
    };
    auto emit_load_w = [&](int base) {
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b64 v[%d:%d], v7, s[8:9]\n"
            "  global_load_b32 v%d,      v6, s[8:9]\n"
            "  global_load_b32 v%d,      v6, s[8:9] offset:8\n"
            "  global_load_b64 v[%d:%d], v7, s[10:11]\n"
            "  global_load_b32 v%d,      v6, s[10:11]\n"
            "  global_load_b32 v%d,      v6, s[10:11] offset:8\n",
            base,     base + 1, base + 2, base + 3,
            base + 4, base + 5, base + 6, base + 7);
        s += b;
    };

    s +=
        "  v_mov_b32_e32 v1, 0\n"
        "  v_mov_b32_e32 v2, 0\n"
        "  v_lshrrev_b32_e32 v3,  3, v0\n"        // half_id (0..3)
        "  v_and_b32_e32     v4,  7, v0\n"        // sub (0..7)
        "  v_lshlrev_b32_e32 v5,  2, v4\n"        // sub * 4 (sc bit shift)
        "  v_lshrrev_b32_e32 v10, 1, v3\n"        // sb (0..1)
        "  v_and_b32_e32     v11, 1, v3\n"        // h (0..1)
        "  v_mul_lo_u32      v6,  v10, 144\n"     // sb * 144
        "  v_lshlrev_b32_e32 v12, 2, v11\n"       // h * 4
        "  v_add_nc_u32_e32  v6,  v6, v12\n"      // d_off = sb*144 + h*4 (sc_off = +8)
        "  v_mul_lo_u32      v7,  v10, 144\n"
        "  v_lshlrev_b32_e32 v12, 6, v11\n"       // h * 64
        "  v_add_nc_u32_e32  v7,  v7, v12\n"
        "  v_lshlrev_b32_e32 v12, 3, v4\n"        // sub * 8
        "  v_add_nc_u32_e32  v7,  v7, v12\n"
        "  v_add_nc_u32_e32  v7,  16, v7\n"       // qs_off = sb*144 + 16 + h*64 + sub*8
        "  v_mul_lo_u32      v8,  v3, 144\n"      // x_meta_off = half_id * 144 (dx @ +128)
        "  v_lshlrev_b32_e32 v9,  4, v4\n"        // sub * 16
        "  v_add_nc_u32_e32  v9,  v8, v9\n"       // x_off = half_id*144 + sub*16
        "  s_mov_b32 s60, 0x0f0f0f0f\n"
        "  s_mov_b32 s61, 0x07070707\n"
        "  s_mov_b32 s62, 0x01010101\n"
        "  s_lshr_b32 s56, s16, 1\n"              // n_pairs = K_sb / 2 (512 elems/step)
        "  s_and_b32  s57, s16, 1\n"              // tail_sb = K_sb & 1
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    // Prologue: load pair 0 into A (v[24:31]) and prefetch pair 1 into B (v[32:39])
    emit_load_x();
    emit_load_w(24);
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_A\n"
        "  s_add_u32  s8,  s8,  288\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 288\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 576\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(32);

    s += pfx + "lp:\n"
        "  s_waitcnt vmcnt(6)\n";
    emit_pq4_2_q8_row(s, 24, 26, 27, 1);
    emit_pq4_2_q8_row(s, 28, 30, 31, 2);
    emit_load_x();
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_B\n"
        "  s_add_u32  s8,  s8,  288\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 288\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 576\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(24);
    s += "  s_waitcnt vmcnt(6)\n";
    emit_pq4_2_q8_row(s, 32, 34, 35, 1);
    emit_pq4_2_q8_row(s, 36, 38, 39, 2);
    emit_load_x();
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_A\n"
        "  s_add_u32  s8,  s8,  288\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 288\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 576\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(32);
    s += "  s_branch " + pfx + "lp\n";

    s += pfx + "last_A:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row(s, 24, 26, 27, 1);
    emit_pq4_2_q8_row(s, 28, 30, 31, 2);
    s +=
        "  s_add_u32  s8,  s8,  288\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 288\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 576\n"
        "  s_addc_u32 s35, s35, 0\n"
        "  s_branch " + pfx + "tail\n";

    s += pfx + "last_B:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row(s, 32, 34, 35, 1);
    emit_pq4_2_q8_row(s, 36, 38, 39, 2);
    s +=
        "  s_add_u32  s8,  s8,  288\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 288\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 576\n"
        "  s_addc_u32 s35, s35, 0\n";

    // Optional odd tail superblock (sb == 0 only, lanes 0..15 active)
    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  v_and_b32_e32     v11, 1, v3\n"
        "  v_lshlrev_b32_e32 v6,  2, v11\n"       // h * 4 (sb=0)
        "  v_lshlrev_b32_e32 v7,  6, v11\n"       // h * 64
        "  v_lshlrev_b32_e32 v12, 3, v4\n"
        "  v_add_nc_u32_e32  v7,  v7, v12\n"
        "  v_add_nc_u32_e32  v7,  16, v7\n"
        "  v_mul_lo_u32      v8,  v11, 144\n"
        "  v_lshlrev_b32_e32 v9,  4, v4\n"
        "  v_add_nc_u32_e32  v9,  v8, v9\n";
    emit_load_x();
    emit_load_w(24);
    s +=
        "  s_waitcnt vmcnt(0)\n"
        "  v_mov_b32_e32 v40, 0\n"
        "  v_mov_b32_e32 v41, 0\n";
    emit_pq4_2_q8_row(s, 24, 26, 27, 40);
    emit_pq4_2_q8_row(s, 28, 30, 31, 41);
    s +=
        "  v_cmp_gt_u32_e32 vcc_lo, 16, v0\n"
        "  v_cndmask_b32_e32 v40, 0, v40, vcc_lo\n"
        "  v_cndmask_b32_e32 v41, 0, v41, vcc_lo\n"
        "  v_add_f32_e32 v1, v1, v40\n"
        "  v_add_f32_e32 v2, v2, v41\n";

    // Wave32 reduction + 2-row store
    s += pfx + "reduce:\n";
    static const char * kRedSw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char rb[256];
        std::snprintf(rb, sizeof(rb),
            "  ds_swizzle_b32 v50, v1 offset:%s\n"
            "  ds_swizzle_b32 v51, v2 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v50\n"
            "  v_add_f32_e32 v2, v2, v51\n",
            kRedSw[st], kRedSw[st]);
        s += rb;
    }
    s +=
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
        "  s_and_saveexec_b32 s58, vcc_lo\n"
        "  s_cbranch_execz " + pfx + "exit\n"
        "  v_mov_b32_e32 v12, 0\n"
        "  global_store_b32 v12, v1, s[30:31]\n"
        "  s_add_u32 s29, s28, 1\n"
        "  s_cmp_lt_u32 s29, s17\n"
        "  s_cbranch_scc0 " + pfx + "exit\n"
        "  global_store_b32 v12, v2, s[30:31] offset:4\n"
        + pfx + "exit:\n"
        "  s_endpgm\n";
}

// 2. mul_mat_w32_pq4_2_q8_r2: ka_mul_mat_t (wg=32, gx=div_ceil(N,2), gy=M, gz=ne2*ne3, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_r2
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b128 s[12:15], s[0:1], 0x10      ; dst, K_sb (K/256), N
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb01, nb11, nb1, nb02
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb12, nb2, ne2, pad
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s15
  s_cbranch_scc1 .Lpq42r2_early_exit

  ; Batch offset: wg_z (s4)
  s_mul_i32    s24, s4, s19
  s_mul_hi_u32 s25, s4, s19
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s4, s20
  s_mul_hi_u32 s25, s4, s20
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25
  s_mul_i32    s24, s4, s21
  s_mul_hi_u32 s25, s4, s21
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  ; x_ptr = src1 + wg_y * nb11 -> s[34:35]
  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
  s_add_u32    s34, s10, s24
  s_addc_u32   s35, s11, s25

  ; dst_ptr = dst + wg_y * nb1 + r0 * 4 -> s[30:31]
  s_mul_i32    s24, s3, s18
  s_mul_hi_u32 s25, s3, s18
  s_add_u32    s30, s12, s24
  s_addc_u32   s31, s13, s25
  s_lshl_b32   s24, s28, 2
  s_lshr_b32   s25, s28, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  ; row0_ptr = src0 + r0 * nb01 -> s[8:9]; row1_ptr = src0 + min(r0+1, N-1) * nb01 -> s[10:11]
  s_sub_u32    s26, s15, 1
  s_add_u32    s27, s28, 1
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s16
  s_mul_hi_u32 s25, s27, s16
  s_add_u32    s10, s8, s24
  s_addc_u32   s11, s9, s25
  s_mul_i32    s24, s28, s16
  s_mul_hi_u32 s25, s28, s16
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mov_b32    s16, s14                   ; K_sb
  s_mov_b32    s17, s15                   ; N
)ASM";
    emit_pq4_2_q8_r2_body(s, ".Lpq42r2_");
    s += R"ASM(.Lpq42r2_early_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 3. mul_mat_id_w32_pq4_2_q8_r2: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,2), gy=n_used, gz=n_tok, lds=128 B)
inline void append_mul_mat_id_w32_pq4_2_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_pq4_2_q8_r2
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_sb(K/256), N, n_expert, n_x(|skip_zero)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpq42id_early_exit

  ; dst_ptr = dst + wg_z*dst_nb2 + wg_y*dst_nb1 + r0*4 -> s[30:31]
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

  ; Load expert_id = *(int32_t*)(ids + wg_z*ids_nb1 + wg_y*ids_nb0)
  s_mul_i32    s32, s4, s25
  s_mul_hi_u32 s33, s4, s25
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
  s_load_b32   s36, s[12:13], 0x0
  s_waitcnt lgkmcnt(0)

  s_and_b32    s37, s19, 0x7fffffff       ; real n_x
  s_cmp_ge_u32 s36, s18
  s_cbranch_scc0 .Lpq42id_eok
  ; Invalid expert: zero dst[0..1]
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lpq42id_early_exit
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v12, 0
  global_store_b32 v12, v1, s[30:31]
  s_add_u32 s29, s28, 1
  s_cmp_lt_u32 s29, s17
  s_cbranch_scc0 .Lpq42id_early_exit
  global_store_b32 v12, v1, s[30:31] offset:4
  s_endpgm

.Lpq42id_eok:
  ; x_ptr = src1 + wg_z*nb12 + (n_x > 1 ? wg_y*nb11 : 0) -> s[34:35]
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_cmp_gt_u32 s37, 1
  s_cbranch_scc0 .Lpq42id_xok
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lpq42id_xok:
  ; src0_exp = src0 + expert_id * nb02
  s_mul_i32    s32, s36, s21
  s_mul_hi_u32 s33, s36, s21
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  s_sub_u32    s38, s17, 1
  s_add_u32    s39, s28, 1
  s_min_u32    s39, s39, s38
  s_mul_i32    s32, s39, s20
  s_mul_hi_u32 s33, s39, s20
  s_add_u32    s10, s8, s32
  s_addc_u32   s11, s9, s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33
)ASM";
    emit_pq4_2_q8_r2_body(s, ".Lpq42id_");
    s += R"ASM(.Lpq42id_early_exit:
  s_endpgm
.end_kernel
)ASM";
}

// Shared 64x32 PQ4_2 INT8 WMMA K-loop (GFX11 4-VGPR & GFX12 2-VGPR, wg=128, 128 elems/iter, zero neg8q).
// LDS layout (14592 B):
//   0..9215     : sh_W[64][144 B]
//   9216..13823 : sh_X[32][144 B]
//   13824..14079: sh_d[64] (FP32)
//   14080..14207: sh_dx[32] (FP32)
//   14208..14335: sh_lut[16][8] (128 B PQ4_2_MAG_LUT)
//   14336..14463: sh_pairs[32] (MoE)
// Inputs:
//   v[0:15]=FP32 acc, v[57:58]=w_row_ptr, v[59:60]=x_row_ptr,
//   v61=lr*144 + lh*64 (sh_W wr), v62=9216 + xr*144 + xl*32 (sh_X wr),
//   v63=w_rd (sh_W rd, +half*8 on GFX12), v64=x0_rd (sh_X rd, +half*8 on GFX12),
//   v65=d_rd (n_local*4), v66=dx_rd (half*4 on GFX11, half*32 on GFX12),
//   v67=lh*32 (qs byte off in half), v68=xl*32 (x byte off in half),
//   v69=lr*4 (sh_d wr), v70=xr*4 (sh_dx wr), v71=lh*16 (sc bit shift 0 or 16),
//   s48=0, s49=K_blk (K/128), s56=0x0f0f0f0f, s57=0x07070707, s58=0x01010101,
//   s60=w_valid, s61=w_dr_valid, s62=x_valid, s63=x_d_valid.
// Clobbers: v[16:55], v[72:91], s[50:55], s66.
inline void emit_pq4_2_iu8_64x32_kloop(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false) {
    char buf[4096];
    std::snprintf(buf, sizeof(buf),
        "%s_kloop:\n"
        "  s_cmp_lt_u32 s48, s49\n"
        "  s_cbranch_scc0 %s\n"
        "  s_lshr_b32 s52, s48, 1\n"               // sb = half_blk >> 1
        "  s_and_b32  s53, s48, 1\n"               // b  = half_blk & 1
        "  s_mul_i32  s54, s52, 144\n"             // sb * 144
        "  s_lshl_b32 s51, s53, 2\n"
        "  s_add_u32  s51, s54, s51\n"             // d_off = sb*144 + b*4 (sc_off = +8)
        "  s_lshl_b32 s55, s53, 6\n"
        "  s_add_u32  s55, s54, s55\n"
        "  s_add_u32  s55, s55, 16\n"              // qs_half_base = sb*144 + 16 + b*64
        "  s_mul_i32  s66, s48, 144\n"             // x_blk_off = half_blk * 144
        "  v_mov_b32_e32 v72, 0\n  v_mov_b32_e32 v73, 0\n  v_mov_b32_e32 v74, 0\n  v_mov_b32_e32 v75, 0\n"
        "  v_mov_b32_e32 v76, 0\n  v_mov_b32_e32 v77, 0\n  v_mov_b32_e32 v78, 0\n  v_mov_b32_e32 v79, 0\n"
        "  v_mov_b32_e32 v80, 0\n  v_mov_b32_e32 v81, 0\n"
        "  s_and_saveexec_b32 s50, s60\n"
        "  s_cbranch_execz %s_wld_sk\n"
        "  v_add_nc_u32_e32 v38, s55, v67\n"
        "  v_add_co_u32     v36, vcc_lo, v57, v38\n"
        "  v_add_co_ci_u32_e32 v37, vcc_lo, 0, v58, vcc_lo\n"
        "  global_load_b128 v[72:75], v[36:37], off offset:0\n"
        "  global_load_b128 v[76:79], v[36:37], off offset:16\n"
        "  v_add_co_u32     v36, vcc_lo, s51, v57\n"
        "  v_add_co_ci_u32_e32 v37, vcc_lo, 0, v58, vcc_lo\n"
        "  global_load_b32  v80, v[36:37], off offset:8\n"
        "%s_wld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_and_saveexec_b32 s50, s61\n"
        "  s_cbranch_execz %s_dld_sk\n"
        "  v_add_co_u32     v36, vcc_lo, s51, v57\n"
        "  v_add_co_ci_u32_e32 v37, vcc_lo, 0, v58, vcc_lo\n"
        "  global_load_b32  v81, v[36:37], off offset:0\n"
        "%s_dld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  v_mov_b32_e32 v82, 0\n  v_mov_b32_e32 v83, 0\n  v_mov_b32_e32 v84, 0\n  v_mov_b32_e32 v85, 0\n"
        "  v_mov_b32_e32 v86, 0\n  v_mov_b32_e32 v87, 0\n  v_mov_b32_e32 v88, 0\n  v_mov_b32_e32 v89, 0\n"
        "  v_mov_b32_e32 v90, 0\n"
        "  s_and_saveexec_b32 s50, s62\n"
        "  s_cbranch_execz %s_xld_sk\n"
        "  v_add_nc_u32_e32 v38, s66, v68\n"
        "  v_add_co_u32     v36, vcc_lo, v59, v38\n"
        "  v_add_co_ci_u32_e32 v37, vcc_lo, 0, v60, vcc_lo\n"
        "  global_load_b128 v[82:85], v[36:37], off offset:0\n"
        "  global_load_b128 v[86:89], v[36:37], off offset:16\n"
        "%s_xld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_and_saveexec_b32 s50, s63\n"
        "  s_cbranch_execz %s_xdld_sk\n"
        "  v_add_co_u32     v36, vcc_lo, s66, v59\n"
        "  v_add_co_ci_u32_e32 v37, vcc_lo, 0, v60, vcc_lo\n"
        "  global_load_b32  v90, v[36:37], off offset:128\n"
        "%s_xdld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_waitcnt vmcnt(0)\n"
        "  s_barrier\n"
        "  ds_store_b128 v62, v[82:85] offset:0\n"
        "  ds_store_b128 v62, v[86:89] offset:16\n"
        "  s_and_saveexec_b32 s50, s61\n"
        "  ds_store_b32 v69, v81 offset:13824\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_and_saveexec_b32 s50, s63\n"
        "  ds_store_b32 v70, v90 offset:14080\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  v_lshrrev_b32_e32 v80, v71, v80\n",
        pfx, done_label, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx);
    s += buf;

    // Unpack 4 contiguous 16-elem micro-blocks (64 weights) via LDS LUT -> 4 contiguous ds_store_b128!
    for (int m = 0; m < 4; ++m) {
        const int q_lo = 72 + m * 2;
        const int q_hi = 73 + m * 2;
        std::snprintf(buf, sizeof(buf),
            "  v_bfe_u32         v40, v80, %d, 4\n"
            "  v_lshlrev_b32_e32 v40, 3, v40\n"
            "  ds_load_b64       v[42:43], v40 offset:14208\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_and_b32_e32     v44, s56, v%d\n"
            "  v_and_b32_e32     v45, s56, v%d\n"
            "  v_lshrrev_b32_e32 v46, 4,   v%d\n"
            "  v_and_b32_e32     v46, s56, v46\n"
            "  v_lshrrev_b32_e32 v47, 4,   v%d\n"
            "  v_and_b32_e32     v47, s56, v47\n",
            m * 4, q_lo, q_hi, q_lo, q_hi);
        s += buf;
        emit_pq4_2_unpack_4w(s, 44, 42, 43, 57, 58, 44, 48, 49);
        emit_pq4_2_unpack_4w(s, 45, 42, 43, 57, 58, 45, 48, 49);
        emit_pq4_2_unpack_4w(s, 46, 42, 43, 57, 58, 46, 48, 49);
        emit_pq4_2_unpack_4w(s, 47, 42, 43, 57, 58, 47, 48, 49);
        std::snprintf(buf, sizeof(buf), "  ds_store_b128 v61, v[44:47] offset:%d\n", m * 16);
        s += buf;
    }

    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n";
    for (int i = 16; i < 32; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }
    for (int kk = 0; kk < 8; ++kk) {
        const int off = kk * 16;
        if (is_gfx12) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b64 v[32:33], v63 offset:%d\n"
                "  ds_load_b64 v[36:37], v64 offset:%d\n"
                "  ds_load_b64 v[40:41], v64 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[36:37], v[32:33], v[16:23] neg_lo:[1,1,0]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_i32_16x16x16_iu8 v[24:31], v[40:41], v[32:33], v[24:31] neg_lo:[1,1,0]\n",
                off, off, 2304 + off);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[32:35], v63 offset:%d\n"
                "  ds_load_b128 v[36:39], v64 offset:%d\n"
                "  ds_load_b128 v[40:43], v64 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[36:39], v[32:35], v[16:23] neg_lo:[1,1,0]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_i32_16x16x16_iu8 v[24:31], v[40:43], v[32:35], v[24:31] neg_lo:[1,1,0]\n",
                off, off, 2304 + off);
        }
        s += buf;
    }

    // FP32 epilogue: zero neg8q, zero FP16 convert!
    s += "  ds_load_b32 v38, v65 offset:13824\n";
    for (int h = 0; h < 2; ++h) {
        for (int r = 0; r < 8; ++r) {
            const int idx    = h * 8 + r;
            const int dx_off = 14080 + (h * 16 + (is_gfx12 ? r : r * 2)) * 4;
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b32       v39, v66 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_cvt_f32_i32_e32 v40, v%d\n"
                "  v_mul_f32_e32     v40, v40, v39\n"
                "  v_fmac_f32_e32    v%d, v38, v40\n",
                dx_off, 16 + idx, idx);
            s += buf;
        }
    }
    std::snprintf(buf, sizeof(buf),
        "  s_add_u32 s48, s48, 1\n"
        "  s_branch %s_kloop\n",
        pfx);
    s += buf;
}

// 4. mul_mat_wmma_64x32_pq4_2_iu8: ka_mul_mat_id_t (dense n_expert==0 or MoE n_expert>0, wg=128, lds=14592 B)
inline void append_mul_mat_wmma_64x32_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_wmma_64x32_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 96
  .sgprs 76
  .lds 14592
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v56, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks32), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert(0=dense), n_x(M if dense)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2w64_exit

  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lp2w64_dense_hdr

  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2w64_exit
  s_min_u32    s47, s47, 32
  s_branch .Lp2w64_hdr_dn

.Lp2w64_dense_hdr:
  s_mov_b32    s46, 0
  s_lshl_b32   s49, s4, 5                 ; tok_base = wg_z * 32
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lp2w64_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 32

.Lp2w64_hdr_dn:
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2w64", 56, 32, 33, 50, 14208, false);
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2w64_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v56
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lp2w64_dense_pairs
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  s_branch .Lp2w64_pairs_st
.Lp2w64_dense_pairs:
  v_add_nc_u32_e32  v34, s49, v56
  v_lshlrev_b32_e32 v34, 8, v34
.Lp2w64_pairs_st:
  ds_store_b32      v32, v34 offset:14336
.Lp2w64_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lp2w64_exp_ok
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lp2w64_exit
  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2w64_exp_ok
  s_mov_b32    s22, 0
.Lp2w64_exp_ok:
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s58, 0x01010101
  s_lshr_b32 s49, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v32, 1, v56           ; lr (0..63)
  v_and_b32_e32     v33, 1, v56           ; lh (0..1)
  v_add_nc_u32_e32  v34, s28, v32
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v57, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s9, v36, vcc_lo
  v_mul_lo_u32      v61, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33           ; lh * 64
  v_add_nc_u32_e32  v61, v61, v35
  v_lshlrev_b32_e32 v67, 5, v33           ; lh * 32
  v_lshlrev_b32_e32 v69, 2, v32           ; lr * 4
  v_lshlrev_b32_e32 v71, 4, v33           ; lh * 16

  v_lshrrev_b32_e32 v32, 2, v56           ; xr (0..31)
  v_and_b32_e32     v33, 3, v56           ; xl (0..3)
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

  v_mov_b32_e32 v59, s10
  v_mov_b32_e32 v60, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lp2w64_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:14336
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8, v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s22
  v_mul_hi_u32      v39, v37, s22
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
.Lp2w64_xptr_dn:
  s_mov_b32 exec_lo, s50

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
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_64x32_kloop(s, ".Lp2w64", ".Lp2w64_store", is_gfx12);
    s += R"ASM(.Lp2w64_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s28, v40
  v_bfe_u32         v41, v56, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2w64_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lp2w64_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc   = h * 8 + r;
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            char sb[1024];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lp2w64_sk_%d\n"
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
                "  global_store_b32  v[49:50], v%d, off\n"
                ".Lp2w64_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc);
            s += sb;
        }
    }
    s += R"ASM(.Lp2w64_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 5. mul_mat_id_wsum_wmma_64x32_pq4_2_iu8: ka_mul_mat_id_t (MoE weighted-sum, wg=128, lds=14592 B)
inline void append_mul_mat_id_wsum_wmma_64x32_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_64x32_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 96
  .sgprs 76
  .lds 14592
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v56, v0
  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 6
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2ws64_exit

  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2ws64_exit
  s_min_u32    s47, s47, 32
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lp2ws64_exit
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2ws64", 56, 32, 33, 50, 14208, false);
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2ws64_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v56
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:14336
.Lp2ws64_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2ws64_exp_ok
  s_mov_b32    s22, 0
.Lp2ws64_exp_ok:
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s58, 0x01010101
  s_lshr_b32 s49, s16, 7
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v32, 1, v56
  v_and_b32_e32     v33, 1, v56
  v_add_nc_u32_e32  v34, s28, v32
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v57, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s9, v36, vcc_lo
  v_mul_lo_u32      v61, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v61, v61, v35
  v_lshlrev_b32_e32 v67, 5, v33
  v_lshlrev_b32_e32 v69, 2, v32
  v_lshlrev_b32_e32 v71, 4, v33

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

  v_mov_b32_e32 v59, s10
  v_mov_b32_e32 v60, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lp2ws64_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:14336
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8, v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s22
  v_mul_hi_u32      v39, v37, s22
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
.Lp2ws64_xptr_dn:
  s_mov_b32 exec_lo, s50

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
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_64x32_kloop(s, ".Lp2ws64", ".Lp2ws64_store", is_gfx12);
    s += R"ASM(.Lp2ws64_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s28, v40
  v_bfe_u32         v41, v56, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2ws64_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lp2ws64_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc   = h * 8 + r;
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            char sb[1536];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lp2ws64_sk_%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:14336\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  v_mul_lo_u32      v47, v45, s26\n"
                "  v_mul_hi_u32      v48, v45, s26\n"
                "  v_add_co_u32      v49, vcc_lo, s24, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s25, v48, vcc_lo\n"
                "  v_lshlrev_b32_e32 v47, 2, v46\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_load_b32   v52, v[49:50], off\n"
                "  v_mul_lo_u32      v47, v45, s27\n"
                "  v_mul_hi_u32      v48, v45, s27\n"
                "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_mul_f32_e32     v52, v%d, v52\n"
                "  global_atomic_add_f32 v[49:50], v52, off\n"
                ".Lp2ws64_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc);
            s += sb;
        }
    }
    s += R"ASM(.Lp2ws64_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 6. mul_mat_id_glu_wmma_32x32_pq4_2_iu8: ka_mul_mat_id_glu_t (96 B, wg=128, lds=14592 B)
inline void append_mul_mat_id_glu_wmma_32x32_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_wmma_32x32_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 96
  .sgprs 76
  .lds 14592
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  v_mov_b32_e32 v56, v0
  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128r), ids_va[14:15](tasks32)
  s_load_b128 s[16:19], s[0:1], 0x20      ; dst_va[16:17], K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), dst_nb1(30), dst_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 5                 ; n_base = wg_x * 32
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lp2g32_exit

  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2g32_exit
  s_min_u32    s47, s47, 32
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lp2g32_exit
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2g32", 56, 32, 33, 50, 14208, false);
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2g32_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v56
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:14336
.Lp2g32_pairs_dn:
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
  s_cbranch_scc1 .Lp2g32_nx_ok
  s_mov_b32    s26, 0
.Lp2g32_nx_ok:
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s58, 0x01010101
  s_lshr_b32 s49, s18, 7
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v32, 1, v56
  v_and_b32_e32     v33, 1, v56
  v_and_b32_e32     v38, 31, v32
  v_add_nc_u32_e32  v34, s32, v38
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64
  v_mul_lo_u32      v35, v34, s22
  v_mul_hi_u32      v36, v34, s22
  v_add_co_u32      v57, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s9, v36, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, 32, v32
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2g32_wptr_dn
  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v57, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v58, vcc_lo, s11, v36, vcc_lo
.Lp2g32_wptr_dn:
  s_mov_b32 exec_lo, s50
  v_mul_lo_u32      v61, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v61, v61, v35
  v_lshlrev_b32_e32 v67, 5, v33
  v_lshlrev_b32_e32 v69, 2, v32
  v_lshlrev_b32_e32 v71, 4, v33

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

  v_mov_b32_e32 v59, s12
  v_mov_b32_e32 v60, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lp2g32_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:14336
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8, v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s27
  v_mul_hi_u32      v39, v36, s27
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s26
  v_mul_hi_u32      v39, v37, s26
  v_add_co_u32      v59, vcc_lo, v59, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, v60, v39, vcc_lo
.Lp2g32_xptr_dn:
  s_mov_b32 exec_lo, s50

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
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_64x32_kloop(s, ".Lp2g32", ".Lp2g32_epi", is_gfx12);
    s += R"ASM(.Lp2g32_epi:
  s_barrier
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v39, 5,  v56
  v_readfirstlane_b32 s52, v39
  v_and_b32_e32     v38, 1,  v39
  v_lshlrev_b32_e32 v38, 4,  v38
  v_add_nc_u32_e32  v38, v38, v40
  v_bfe_u32         v41, v56, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v54, 7, v38
  v_lshlrev_b32_e32 v55, 2, v41
  v_add_nc_u32_e32  v54, v54, v55
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc0 .Lp2g32_up_wait
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lp2g32_up_wait\n";
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int off = (h * 16 + (is_gfx12 ? r : r * 2)) * 4;
            char ub[96];
            std::snprintf(ub, sizeof(ub), "  ds_store_b32 v54, v%d offset:%d\n", acc, off);
            s += ub;
        }
    }
    s += R"ASM(.Lp2g32_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc1 .Lp2g32_exit
  v_add_nc_u32_e32  v40, s32, v38
  v_cmp_gt_u32_e32  vcc_lo, s19, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2g32_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lp2g32_exit\n";
        for (int r = 0; r < 8; ++r) {
            const int acc    = h * 8 + r;
            const int t_off  = h * 16 + (is_gfx12 ? r : r * 2);
            const int up_off = t_off * 4;
            char sb[1536];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lp2g32_sk_%d\n"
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
                ".Lp2g32_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, up_off, acc, acc, acc);
            s += sb;
        }
    }
    s += R"ASM(.Lp2g32_exit:
  s_endpgm
.end_kernel
)ASM";
}

// Shared 128x64 PQ4_2 INT8 WMMA K-loop (GFX11 4-VGPR & GFX12 2-VGPR, wg=256, 128 elems/iter, zero neg8q).
// LDS layout (28928 B):
//   0..18431    : sh_W[128][144 B]
//   18432..27647: sh_X[64][144 B]
//   27648..28159: sh_d[128] (FP32)
//   28160..28415: sh_dx[64] (FP32)
//   28416..28543: sh_lut[16][8] (128 B PQ4_2_MAG_LUT)
//   28672..28927: sh_pairs[64] (MoE)
// Persistent VGPRs (NEVER clobbered):
//   v[0:31]=FP32 acc, v80=tid, v[81:82]=w_row_ptr, v[83:84]=x_row_ptr,
//   v85=sh_W wr (lr*144 + lh*64), v86=sh_X wr (18432 + xr*144 + xl*32),
//   v87=lh*32 (qs off in half), v88=lr*4 (sh_d wr), v89=xr*4 (sh_dx wr), v90=lh*16 (sc shift),
//   v91=w0_rd (+half*8 on GFX12), v92=x0_rd (+half*8 on GFX12),
//   v93=d0_rd (n_local0*4), v94=dx0_rd ((w_m*32 + (is_gfx12?half*8:half))*4), v95=xl*32.
// Persistent SGPRs:
//   s46=K_blk (K/128), s48=0 (blk), s56=0x0f0f0f0f, s57=0x07070707, s66=0x01010101,
//   s60=w_valid, s61=w_dr_valid, s62=x_valid, s63=x_d_valid.
// Clobbers: v[32:79], v[96:124], s[50:55], s67.
inline void emit_pq4_2_iu8_128x64_kloop(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false) {
    char buf[4096];
    std::snprintf(buf, sizeof(buf),
        "%s_kloop:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_lshr_b32 s52, s48, 1\n"
        "  s_and_b32  s53, s48, 1\n"
        "  s_mul_i32  s54, s52, 144\n"
        "  s_lshl_b32 s51, s53, 2\n"
        "  s_add_u32  s51, s54, s51\n"             // d_off = sb*144 + b*4 (sc_off = +8)
        "  s_lshl_b32 s55, s53, 6\n"
        "  s_add_u32  s55, s54, s55\n"
        "  s_add_u32  s55, s55, 16\n"              // qs_half_base
        "  s_mul_i32  s67, s48, 144\n"             // x_blk_off
        "  v_mov_b32_e32 v96, 0\n  v_mov_b32_e32 v97, 0\n  v_mov_b32_e32 v98, 0\n  v_mov_b32_e32 v99, 0\n"
        "  v_mov_b32_e32 v100, 0\n v_mov_b32_e32 v101, 0\n v_mov_b32_e32 v102, 0\n v_mov_b32_e32 v103, 0\n"
        "  v_mov_b32_e32 v104, 0\n v_mov_b32_e32 v105, 0\n"
        "  s_and_saveexec_b32 s50, s60\n"
        "  s_cbranch_execz %s_wld_sk\n"
        "  v_add_nc_u32_e32 v66, s55, v87\n"
        "  v_add_co_u32     v64, vcc_lo, v81, v66\n"
        "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
        "  global_load_b128 v[96:99],   v[64:65], off offset:0\n"
        "  global_load_b128 v[100:103], v[64:65], off offset:16\n"
        "  v_add_co_u32     v64, vcc_lo, s51, v81\n"
        "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
        "  global_load_b32  v104, v[64:65], off offset:8\n"
        "%s_wld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_and_saveexec_b32 s50, s61\n"
        "  s_cbranch_execz %s_dld_sk\n"
        "  v_add_co_u32     v64, vcc_lo, s51, v81\n"
        "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
        "  global_load_b32  v105, v[64:65], off offset:0\n"
        "%s_dld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  v_mov_b32_e32 v106, 0\n v_mov_b32_e32 v107, 0\n v_mov_b32_e32 v108, 0\n v_mov_b32_e32 v109, 0\n"
        "  v_mov_b32_e32 v110, 0\n v_mov_b32_e32 v111, 0\n v_mov_b32_e32 v112, 0\n v_mov_b32_e32 v113, 0\n"
        "  v_mov_b32_e32 v114, 0\n"
        "  s_and_saveexec_b32 s50, s62\n"
        "  s_cbranch_execz %s_xld_sk\n"
        "  v_add_nc_u32_e32 v66, s67, v95\n"
        "  v_add_co_u32     v64, vcc_lo, v83, v66\n"
        "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
        "  global_load_b128 v[106:109], v[64:65], off offset:0\n"
        "  global_load_b128 v[110:113], v[64:65], off offset:16\n"
        "%s_xld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_and_saveexec_b32 s50, s63\n"
        "  s_cbranch_execz %s_xdld_sk\n"
        "  v_add_co_u32     v64, vcc_lo, s67, v83\n"
        "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
        "  global_load_b32  v114, v[64:65], off offset:128\n"
        "%s_xdld_sk:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_waitcnt vmcnt(0)\n"
        "  s_barrier\n"
        "  ds_store_b128 v86, v[106:109] offset:0\n"
        "  ds_store_b128 v86, v[110:113] offset:16\n"
        "  s_and_saveexec_b32 s50, s61\n"
        "  ds_store_b32 v88, v105 offset:27648\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  s_and_saveexec_b32 s50, s63\n"
        "  ds_store_b32 v89, v114 offset:28160\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  v_lshrrev_b32_e32 v104, v90, v104\n",
        pfx, done_label, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx);
    s += buf;

    for (int m = 0; m < 4; ++m) {
        const int q_lo = 96 + m * 2;
        const int q_hi = 97 + m * 2;
        std::snprintf(buf, sizeof(buf),
            "  v_bfe_u32         v64, v104, %d, 4\n"
            "  v_lshlrev_b32_e32 v64, 3, v64\n"
            "  ds_load_b64       v[66:67], v64 offset:28416\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_and_b32_e32     v68, s56, v%d\n"
            "  v_and_b32_e32     v69, s56, v%d\n"
            "  v_lshrrev_b32_e32 v70, 4,   v%d\n"
            "  v_and_b32_e32     v70, s56, v70\n"
            "  v_lshrrev_b32_e32 v71, 4,   v%d\n"
            "  v_and_b32_e32     v71, s56, v71\n",
            m * 4, q_lo, q_hi, q_lo, q_hi);
        s += buf;
        emit_pq4_2_unpack_4w(s, 68, 66, 67, 57, 66, 68, 72, 73);
        emit_pq4_2_unpack_4w(s, 69, 66, 67, 57, 66, 69, 72, 73);
        emit_pq4_2_unpack_4w(s, 70, 66, 67, 57, 66, 70, 72, 73);
        emit_pq4_2_unpack_4w(s, 71, 66, 67, 57, 66, 71, 72, 73);
        std::snprintf(buf, sizeof(buf), "  ds_store_b128 v85, v[68:71] offset:%d\n", m * 16);
        s += buf;
    }

    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n";
    for (int i = 32; i < 64; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }
    for (int kk = 0; kk < 8; ++kk) {
        const int off = kk * 16;
        if (is_gfx12) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b64 v[64:65], v91 offset:%d\n"
                "  ds_load_b64 v[68:69], v91 offset:%d\n"
                "  ds_load_b64 v[72:73], v92 offset:%d\n"
                "  ds_load_b64 v[76:77], v92 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[72:73], v[64:65], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[72:73], v[68:69], v[48:55] neg_lo:[1,1,0]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[76:77], v[64:65], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[76:77], v[68:69], v[56:63] neg_lo:[1,1,0]\n",
                off, 2304 + off, off, 2304 + off);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[64:67], v91 offset:%d\n"
                "  ds_load_b128 v[68:71], v91 offset:%d\n"
                "  ds_load_b128 v[72:75], v92 offset:%d\n"
                "  ds_load_b128 v[76:79], v92 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[72:75], v[64:67], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[72:75], v[68:71], v[48:55] neg_lo:[1,1,0]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[76:79], v[64:67], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[76:79], v[68:71], v[56:63] neg_lo:[1,1,0]\n",
                off, 2304 + off, off, 2304 + off);
        }
        s += buf;
    }

    // FP32 epilogue: d0, d1 -> v[64:65]; dx[0..15] -> v[96:111] (v80..v95 untouched!)
    s += "  ds_load_b32 v64, v93 offset:27648\n"
         "  ds_load_b32 v65, v93 offset:27712\n";
    for (int mh = 0; mh < 2; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int dx_off = 28160 + (mh * 16 + (is_gfx12 ? r : r * 2)) * 4;
            std::snprintf(buf, sizeof(buf), "  ds_load_b32 v%d, v94 offset:%d\n", 96 + mh * 8 + r, dx_off);
            s += buf;
        }
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    for (int nh = 0; nh < 2; ++nh) {
        const int vd = 64 + nh;
        for (int mh = 0; mh < 2; ++mh) {
            for (int r = 0; r < 8; ++r) {
                const int idx = nh * 16 + mh * 8 + r;
                const int vdx = 96 + mh * 8 + r;
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f32_i32_e32 v112, v%d\n"
                    "  v_mul_f32_e32     v112, v112, v%d\n"
                    "  v_fmac_f32_e32    v%d, v%d, v112\n",
                    32 + idx, vdx, idx, vd);
                s += buf;
            }
        }
    }
    std::snprintf(buf, sizeof(buf),
        "  s_add_u32 s48, s48, 1\n"
        "  s_branch %s_kloop\n",
        pfx);
    s += buf;
}

// 7. mul_mat_wmma_128x64_pq4_2_iu8: ka_mul_mat_id_t (dense prefill, wg=256, lds=28928 B)
inline void append_mul_mat_wmma_128x64_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_wmma_128x64_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 76
  .lds 28928
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(0), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert(0), M
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2w128_exit
  s_lshl_b32   s49, s4, 6                 ; tok_base = wg_z * 64
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lp2w128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 64
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2w128", 80, 32, 33, 50, 28416, true);
    s += R"ASM(
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v32, 1, v80           ; lr (0..127)
  v_and_b32_e32     v33, 1, v80           ; lh (0..1)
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
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35
  v_lshlrev_b32_e32 v87, 5, v33
  v_lshlrev_b32_e32 v88, 2, v32
  v_lshlrev_b32_e32 v90, 4, v33

  v_lshrrev_b32_e32 v32, 2, v80           ; xr (0..63)
  v_and_b32_e32     v33, 3, v80           ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v95, 5, v33
  v_add_nc_u32_e32  v86, v86, v95
  v_add_nc_u32_e32  v86, 18432, v86
  v_lshlrev_b32_e32 v89, 2, v32

  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s23
  v_mul_hi_u32      v37, v35, s23
  v_add_co_u32      v83, vcc_lo, s10, v36
  v_add_co_ci_u32_e32 v84, vcc_lo, s11, v37, vcc_lo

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
             "  v_add_nc_u32_e32  v92, v92, v38\n";
    }
    s += "  v_add_nc_u32_e32  v39, v35, v38\n"
         "  v_lshlrev_b32_e32 v94, 2,   v39\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2w128", ".Lp2w128_store", is_gfx12);
    s += R"ASM(.Lp2w128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2w128_exit
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_and_b32_e32     v98, 3,  v98
  v_lshlrev_b32_e32 v98, 5,  v98
  v_add_nc_u32_e32  v97, v98, v97
  v_add_nc_u32_e32  v95, s28, v97
  v_bfe_u32         v96, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96\n";
    }
    s += "  s_add_u32 s52, s49, s58\n";
    for (int nh = 0; nh < 2; ++nh) {
        char nb[384];
        std::snprintf(nb, sizeof(nb),
            "  v_add_nc_u32_e32 v97, %d, v95\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v97\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2w128_nh_%d\n"
            "  v_lshlrev_b32_e32 v98, 2, v97\n",
            nh * 16, nh);
        s += nb;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char ms[96];
                std::snprintf(ms, sizeof(ms), "  s_cmp_le_u32 s59, 16\n  s_cbranch_scc1 .Lp2w128_nh_%d\n", nh);
                s += ms;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc   = nh * 16 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sb[768];
                std::snprintf(sb, sizeof(sb),
                    "  v_add_nc_u32_e32 v99, %d, v96\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v99\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lp2w128_st_%d\n"
                    "  v_add_nc_u32_e32 v100, s52, v99\n"
                    "  v_mul_lo_u32     v101, v100, s27\n"
                    "  v_mul_hi_u32     v102, v100, s27\n"
                    "  v_add_co_u32     v103, vcc_lo, s14, v101\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo\n"
                    "  v_add_co_u32     v103, vcc_lo, v103, v98\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo\n"
                    "  global_store_b32 v[103:104], v%d, off\n"
                    ".Lp2w128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc);
                s += sb;
            }
        }
        char ne[64];
        std::snprintf(ne, sizeof(ne), ".Lp2w128_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += ne;
    }
    s += R"ASM(.Lp2w128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 8. mul_mat_id_wsum_wmma_128x64_pq4_2_iu8: ka_mul_mat_id_t (MoE tasks64 weighted-sum, wg=256, lds=28928 B)
inline void append_mul_mat_id_wsum_wmma_128x64_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_128x64_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 76
  .lds 28928
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2ws128_exit

  s_mul_i32    s48, s4, 264
  s_mul_hi_u32 s49, s4, 264
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2ws128_exit
  s_min_u32    s47, s47, 64
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lp2ws128_exit
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2ws128", 80, 32, 33, 50, 28416, false);
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2ws128_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:28672
.Lp2ws128_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2ws128_exp_ok
  s_mov_b32    s22, 0
.Lp2ws128_exp_ok:
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s16, 7
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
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
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35
  v_lshlrev_b32_e32 v87, 5, v33
  v_lshlrev_b32_e32 v88, 2, v32
  v_lshlrev_b32_e32 v90, 4, v33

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
  v_lshlrev_b32_e32 v89, 2, v32

  v_mov_b32_e32 v83, s10
  v_mov_b32_e32 v84, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lp2ws128_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:28672
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8, v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s22
  v_mul_hi_u32      v39, v37, s22
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
.Lp2ws128_xptr_dn:
  s_mov_b32 exec_lo, s50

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
             "  v_add_nc_u32_e32  v92, v92, v38\n";
    }
    s += "  v_add_nc_u32_e32  v39, v35, v38\n"
         "  v_lshlrev_b32_e32 v94, 2,   v39\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2ws128", ".Lp2ws128_store", is_gfx12);
    s += R"ASM(.Lp2ws128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2ws128_exit
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_and_b32_e32     v98, 3,  v98
  v_lshlrev_b32_e32 v98, 5,  v98
  v_add_nc_u32_e32  v97, v98, v97
  v_add_nc_u32_e32  v95, s28, v97
  v_bfe_u32         v96, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96\n";
    }
    for (int nh = 0; nh < 2; ++nh) {
        char nb[384];
        std::snprintf(nb, sizeof(nb),
            "  v_add_nc_u32_e32 v97, %d, v95\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v97\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2ws128_nh_%d\n"
            "  v_lshlrev_b32_e32 v98, 2, v97\n",
            nh * 16, nh);
        s += nb;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char ms[96];
                std::snprintf(ms, sizeof(ms), "  s_cmp_le_u32 s59, 16\n  s_cbranch_scc1 .Lp2ws128_nh_%d\n", nh);
                s += ms;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc   = nh * 16 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sb[1536];
                std::snprintf(sb, sizeof(sb),
                    "  v_add_nc_u32_e32 v99, %d, v96\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v99\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lp2ws128_st_%d\n"
                    "  v_add_nc_u32_e32 v100, s58, v99\n"
                    "  v_lshlrev_b32_e32 v100, 2, v100\n"
                    "  ds_load_b32      v100, v100 offset:28672\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_lshrrev_b32_e32 v101, 8, v100\n"
                    "  v_and_b32_e32     v102, 255, v100\n"
                    "  v_mul_lo_u32      v103, v101, s26\n"
                    "  v_mul_hi_u32      v104, v101, s26\n"
                    "  v_add_co_u32      v105, vcc_lo, s24, v103\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, s25, v104, vcc_lo\n"
                    "  v_lshlrev_b32_e32 v103, 2, v102\n"
                    "  v_add_co_u32      v105, vcc_lo, v105, v103\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                    "  global_load_b32   v107, v[105:106], off\n"
                    "  v_mul_lo_u32      v103, v101, s27\n"
                    "  v_mul_hi_u32      v104, v101, s27\n"
                    "  v_add_co_u32      v105, vcc_lo, s14, v103\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                    "  v_add_co_u32      v105, vcc_lo, v105, v98\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "  v_mul_f32_e32     v107, v%d, v107\n"
                    "  global_atomic_add_f32 v[105:106], v107, off\n"
                    ".Lp2ws128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc);
                s += sb;
            }
        }
        char ne[64];
        std::snprintf(ne, sizeof(ne), ".Lp2ws128_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += ne;
    }
    s += R"ASM(.Lp2ws128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 9. mul_mat_id_glu_wmma_64x64_pq4_2_iu8: ka_mul_mat_id_glu_t (96 B, MoE tasks64, wg=256, lds=28928 B)
inline void append_mul_mat_id_glu_wmma_64x64_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_wmma_64x64_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 76
  .lds 28928
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x00
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_load_b128 s[28:31], s[0:1], 0x50
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 6
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lp2g64_exit

  s_mul_i32    s48, s4, 264
  s_mul_hi_u32 s49, s4, 264
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2g64_exit
  s_min_u32    s47, s47, 64
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lp2g64_exit
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2g64", 80, 32, 33, 50, 28416, false);
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2g64_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:28672
.Lp2g64_pairs_dn:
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
  s_cbranch_scc1 .Lp2g64_nx_ok
  s_mov_b32    s26, 0
.Lp2g64_nx_ok:
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s18, 7
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v32, 1, v80
  v_and_b32_e32     v33, 1, v80
  v_and_b32_e32     v38, 63, v32
  v_add_nc_u32_e32  v34, s32, v38
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64
  v_mul_lo_u32      v35, v34, s22
  v_mul_hi_u32      v36, v34, s22
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, 64, v32
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2g64_wptr_dn
  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v81, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s11, v36, vcc_lo
.Lp2g64_wptr_dn:
  s_mov_b32 exec_lo, s50
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35
  v_lshlrev_b32_e32 v87, 5, v33
  v_lshlrev_b32_e32 v88, 2, v32
  v_lshlrev_b32_e32 v90, 4, v33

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
  v_lshlrev_b32_e32 v89, 2, v32

  v_mov_b32_e32 v83, s12
  v_mov_b32_e32 v84, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lp2g64_xptr_dn
  v_lshlrev_b32_e32 v35, 2, v32
  ds_load_b32       v35, v35 offset:28672
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v36, 8, v35
  v_and_b32_e32     v37, 255, v35
  v_mul_lo_u32      v38, v36, s27
  v_mul_hi_u32      v39, v36, s27
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
  v_mul_lo_u32      v38, v37, s26
  v_mul_hi_u32      v39, v37, s26
  v_add_co_u32      v83, vcc_lo, v83, v38
  v_add_co_ci_u32_e32 v84, vcc_lo, v84, v39, vcc_lo
.Lp2g64_xptr_dn:
  s_mov_b32 exec_lo, s50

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
             "  v_add_nc_u32_e32  v92, v92, v38\n";
    }
    s += "  v_add_nc_u32_e32  v39, v35, v38\n"
         "  v_lshlrev_b32_e32 v94, 2,   v39\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2g64", ".Lp2g64_epi", is_gfx12);
    s += R"ASM(.Lp2g64_epi:
  s_barrier
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_and_b32_e32     v99, 3,  v98
  v_readfirstlane_b32 s52, v99
  v_and_b32_e32     v99, 1,  v99
  v_lshlrev_b32_e32 v99, 5,  v99
  v_add_nc_u32_e32  v99, v99, v97
  v_bfe_u32         v96, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96\n";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v105, 8, v99
  v_add_nc_u32_e32  v106, s58, v96
  v_lshlrev_b32_e32 v106, 2, v106
  v_add_nc_u32_e32  v105, v105, v106
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc0 .Lp2g64_up_wait
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2g64_up_wait
)ASM";
    for (int nh = 0; nh < 2; ++nh) {
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char ms[96];
                std::snprintf(ms, sizeof(ms), "  s_cmp_le_u32 s59, 16\n  s_cbranch_scc1 .Lp2g64_up_nh_%d\n", nh);
                s += ms;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 16 + mh * 8 + r;
                const int off = nh * 4096 + (mh * 16 + (is_gfx12 ? r : r * 2)) * 4;
                char ub[96];
                std::snprintf(ub, sizeof(ub), "  ds_store_b32 v105, v%d offset:%d\n", acc, off);
                s += ub;
            }
        }
        char ne[64];
        std::snprintf(ne, sizeof(ne), ".Lp2g64_up_nh_%d:\n", nh);
        s += ne;
    }
    s += R"ASM(.Lp2g64_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc1 .Lp2g64_exit
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2g64_exit
  v_add_nc_u32_e32 v95, s32, v99
)ASM";
    for (int nh = 0; nh < 2; ++nh) {
        char nb[384];
        std::snprintf(nb, sizeof(nb),
            "  v_add_nc_u32_e32 v97, %d, v95\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s19, v97\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2g64_nh_%d\n"
            "  v_lshlrev_b32_e32 v98, 2, v97\n",
            nh * 16, nh);
        s += nb;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char ms[96];
                std::snprintf(ms, sizeof(ms), "  s_cmp_le_u32 s59, 16\n  s_cbranch_scc1 .Lp2g64_nh_%d\n", nh);
                s += ms;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc    = nh * 16 + mh * 8 + r;
                const int t_off  = mh * 16 + (is_gfx12 ? r : r * 2);
                const int up_off = nh * 4096 + t_off * 4;
                char sb[1536];
                std::snprintf(sb, sizeof(sb),
                    "  v_add_nc_u32_e32 v99, %d, v96\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v99\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lp2g64_st_%d\n"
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
                    ".Lp2g64_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, up_off, acc, acc, acc);
                s += sb;
            }
        }
        char ne[64];
        std::snprintf(ne, sizeof(ne), ".Lp2g64_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += ne;
    }
    s += R"ASM(.Lp2g64_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_pq4_2_kernels(std::string & s, bool is_gfx12 = false) {
    append_get_rows_pq4_2_f32(s);
    append_mul_mat_w32_pq4_2_q8_r2(s);
    append_mul_mat_id_w32_pq4_2_q8_r2(s);
    append_mul_mat_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_32x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_64x64_pq4_2_iu8(s, is_gfx12);
}

} // namespace ggml_kiln
