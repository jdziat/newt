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

// Helper: strided Wave32 Rademacher D + normalized 128-point FWHT.
// Lane l (0..31) holds r0=x[l], r1=x[l+32], r2=x[l+64], r3=x[l+96].
// Clobbers: t0..t4, vcc_lo.
inline void emit_pq4_2_fwht128_wave32(std::string & s,
                                      int r0, int r1, int r2, int r3,
                                      int t0, int t1, int t2, int t3, int t4,
                                      int lane_reg = 0) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "  v_mov_b32_e32 v%d, 0x80000000\n"
        "  s_mov_b32 vcc_lo, 0xd5a3cc0c\n"
        "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
        "  v_xor_b32_e32 v%d, v%d, v%d\n"
        "  s_mov_b32 vcc_lo, 0xd23f7632\n"
        "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
        "  v_xor_b32_e32 v%d, v%d, v%d\n"
        "  s_mov_b32 vcc_lo, 0xad97c152\n"
        "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
        "  v_xor_b32_e32 v%d, v%d, v%d\n"
        "  s_mov_b32 vcc_lo, 0xf06a95c1\n"
        "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n"
        "  v_xor_b32_e32 v%d, v%d, v%d\n",
        t1,
        t0, t1, r0, t0, r0,
        t0, t1, r1, t0, r1,
        t0, t1, r2, t0, r2,
        t0, t1, r3, t0, r3);
    s += buf;

    static const int kStride[5] = { 1, 2, 4, 8, 16 };
    static const char * kSw[5]  = { "0x041f", "0x081f", "0x101f", "0x201f", "0x401f" };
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

// Helper: quantize strided rotated Wave32 values v[r0..r3] into q8_pq128r in LDS (144 B, no neg8q).
// Uses s[sc0..sc0+4] = {0x7fffffff, 0x3c010204, 0x42fe0000, -127, 127}, clobbers v[t0..t0+7], s_tmp.
inline void emit_pq4_2_q8_store_lds(std::string & s, int r0, int r1, int r2, int r3,
                                    int v_lds_base, int t0, int s_tmp, int sc0 = 60) {
    char b[2048];
    std::snprintf(b, sizeof(b),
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
        t0, sc0, r0, t0+1, sc0, r1, t0, t0, t0+1, t0+1, sc0, r2, t0, t0, t0+1, t0+1, sc0, r3, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+2, sc0+1, t0,
        t0+3, t0,
        t0+3, sc0+2, t0+3,
        t0, t0+3, t0+3);
    s += b;
    const int rr[4] = { r0, r1, r2, r3 };
    for (int k = 0; k < 4; ++k) {
        std::snprintf(b, sizeof(b),
            "  v_mul_f32_e32 v%d, v%d, v%d\n"
            "  v_rndne_f32_e32 v%d, v%d\n"
            "  v_cvt_i32_f32_e32 v%d, v%d\n"
            "  v_min_i32_e32 v%d, s%d, v%d\n"
            "  v_max_i32_e32 v%d, s%d, v%d\n"
            "  ds_store_b8 v%d, v%d offset:%d\n",
            t0+4+k, rr[k], t0+3, t0+4+k, t0+4+k, t0+4+k, t0+4+k, t0+4+k, sc0+4, t0+4+k, t0+4+k, sc0+3, t0+4+k,
            v_lds_base, t0+4+k, k * 32);
        s += b;
    }
    std::snprintf(b, sizeof(b),
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
        "  s_and_saveexec_b32 s%d, vcc_lo\n"
        "  ds_store_b32 v%d, v%d offset:128\n"
        "  s_mov_b32 exec_lo, s%d\n",
        s_tmp, v_lds_base, t0+2, s_tmp);
    s += b;
}

// Helper: contiguous Wave32 Rademacher D + FWHT-128 + quantize to q8_pq128r + coalesced global store.
// Lane l (0..31) holds r0=x[4l+0]..r3=x[4l+3]; stores qs at s_base+v_off and d at s_base+v_off+128.
// Clobbers: r0..r3, v[t0..t0+5], s[sc0..sc0+4].
inline void emit_pq4_2_fwht128_q8_contig(std::string & s,
                                         int r0, int r1, int r2, int r3,
                                         int t0, int v_off, int lane_reg,
                                         int s_base, int sc0) {
    char b[4096];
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
        "  v_xor_b32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n",
        t0+1,
        t0, t0+1, r0, t0, r0,
        t0, t0+1, r1, t0, r1,
        t0, t0+1, r2, t0, r2,
        t0, t0+1, r3, t0, r3,
        t0, r0, r1, t0+1, r0, r1, t0+2, r2, r3, t0+3, r2, r3,
        r0, t0, t0+2, r1, t0+1, t0+3, r2, t0, t0+2, r3, t0+1, t0+3);
    s += b;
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
        t0+4, sc0+1, t0,
        t0+1, t0,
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
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n"
        "  s_and_saveexec_b32 s%d, vcc_lo\n"
        "  global_store_b32 v%d, v%d, s[%d:%d] offset:128\n"
        "  s_mov_b32 exec_lo, s%d\n",
        t0, r0, t0+1, r1, t0, t0+1, t0,
        t0+1, r2, t0, t0+1, t0,
        t0+1, r3, t0, t0+1, t0,
        v_off, t0, s_base, s_base+1,
        lane_reg, sc0,
        v_off, t0+4, s_base, s_base+1,
        sc0);
    s += b;
}

// Helper: 1-row dot product for 16 elements (1 micro-block/lane = 512 elements across Wave32).
// Inputs: v[16:19] = 16 contiguous int8 x_q8r bytes, v20 = dx (FP32),
//         v[q0:q0+1] = 8 bytes qs, v[dreg] = FP32 d[h], v[screg] = u32 sc[h], v5 = sub*4,
//         s60=0x0f0f0f0f, s61=0x07070707, s62=0x01010101. Clobbers v[50:56].
inline void emit_pq4_2_q8_row(std::string & s, int q0, int dreg, int screg, int dst_acc, int lut_lds_off = 0) {
    char b[512];
    std::snprintf(b, sizeof(b),
        "  v_lshrrev_b32_e32 v50, v5, v%d\n"
        "  v_and_b32_e32     v50, 15, v50\n"
        "  v_lshlrev_b32_e32 v50, 3,  v50\n"
        "  ds_load_b64       v[51:52], v50 offset:%d\n"
        "  v_mov_b32_e32     v53, 0\n"
        "  s_waitcnt lgkmcnt(0)\n",
        screg, lut_lds_off);
    s += b;
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v54, s60, v%d\n", q0);
    s += b;
    emit_pq4_2_unpack_4w(s, 54, 51, 52, 61, 62, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v16, v53 neg_lo:[1,1,0]\n";
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v54, s60, v%d\n", q0 + 1);
    s += b;
    emit_pq4_2_unpack_4w(s, 54, 51, 52, 61, 62, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v17, v53 neg_lo:[1,1,0]\n";
    std::snprintf(b, sizeof(b), "  v_lshrrev_b32_e32 v54, 4, v%d\n  v_and_b32_e32 v54, s60, v54\n", q0);
    s += b;
    emit_pq4_2_unpack_4w(s, 54, 51, 52, 61, 62, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v18, v53 neg_lo:[1,1,0]\n";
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

// Helper: 1-row dot product for 32 elements (2 adjacent micro-blocks/lane in the same half).
// Inputs: v[16:19]=sub0 x_q8r, v[20:23]=sub1 x_q8r, v24=dx (FP32),
//         v[q0:q0+3]=16 contiguous qs bytes, v[dreg]=FP32 d[h], v[screg]=u32 sc[h],
//         v[v_sh8]=sub_pair*8 (0,8,16,24), s[s_m0f]=0x0f0f0f0f, s[s_m07]=0x07070707, s[s_m01]=0x01010101.
// Clobbers v[t0..t0+7] (8 VGPRs).
inline void emit_pq4_2_q8_row32(std::string & s, int q0, int dreg, int screg, int dst_acc,
                                int v_sh8, int lut_lds_off, int t0 = 50,
                                int s_m0f = 60, int s_m07 = 61, int s_m01 = 62) {
    char b[512];
    std::snprintf(b, sizeof(b),
        "  v_lshrrev_b32_e32 v%d, v%d, v%d\n"
        "  v_and_b32_e32     v%d, 15, v%d\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  v_bfe_u32         v%d, v%d, 4, 4\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  v_mov_b32_e32     v%d, 0\n"
        "  s_waitcnt lgkmcnt(1)\n",
        t0, v_sh8, screg,
        t0+1, t0,
        t0+1, t0+1,
        t0+2, t0+3, t0+1, lut_lds_off,
        t0+1, t0,
        t0+1, t0+1,
        t0+4, t0+5, t0+1, lut_lds_off,
        t0);
    s += b;
    // Micro-block 0: q0, q0+1 against v[16:19] using LUT v[t0+2:t0+3]
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, s_m0f, q0);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+2, t0+3, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b), "  v_dot4_i32_iu8 v%d, v%d, v16, v%d neg_lo:[1,1,0]\n", t0, t0+1, t0);
    s += b;
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, s_m0f, q0+1);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+2, t0+3, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b), "  v_dot4_i32_iu8 v%d, v%d, v17, v%d neg_lo:[1,1,0]\n", t0, t0+1, t0);
    s += b;
    std::snprintf(b, sizeof(b), "  v_lshrrev_b32_e32 v%d, 4, v%d\n  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, q0, t0+1, s_m0f, t0+1);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+2, t0+3, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b), "  v_dot4_i32_iu8 v%d, v%d, v18, v%d neg_lo:[1,1,0]\n", t0, t0+1, t0);
    s += b;
    std::snprintf(b, sizeof(b), "  v_lshrrev_b32_e32 v%d, 4, v%d\n  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, q0+1, t0+1, s_m0f, t0+1);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+2, t0+3, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b), "  v_dot4_i32_iu8 v%d, v%d, v19, v%d neg_lo:[1,1,0]\n  s_waitcnt lgkmcnt(0)\n", t0, t0+1, t0);
    s += b;
    // Micro-block 1: q0+2, q0+3 against v[20:23] using LUT v[t0+4:t0+5]
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, s_m0f, q0+2);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+4, t0+5, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b), "  v_dot4_i32_iu8 v%d, v%d, v20, v%d neg_lo:[1,1,0]\n", t0, t0+1, t0);
    s += b;
    std::snprintf(b, sizeof(b), "  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, s_m0f, q0+3);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+4, t0+5, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b), "  v_dot4_i32_iu8 v%d, v%d, v21, v%d neg_lo:[1,1,0]\n", t0, t0+1, t0);
    s += b;
    std::snprintf(b, sizeof(b), "  v_lshrrev_b32_e32 v%d, 4, v%d\n  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, q0+2, t0+1, s_m0f, t0+1);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+4, t0+5, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b), "  v_dot4_i32_iu8 v%d, v%d, v22, v%d neg_lo:[1,1,0]\n", t0, t0+1, t0);
    s += b;
    std::snprintf(b, sizeof(b), "  v_lshrrev_b32_e32 v%d, 4, v%d\n  v_and_b32_e32 v%d, s%d, v%d\n", t0+1, q0+3, t0+1, s_m0f, t0+1);
    s += b;
    emit_pq4_2_unpack_4w(s, t0+1, t0+4, t0+5, s_m07, s_m01, t0+1, t0+6, t0+7);
    std::snprintf(b, sizeof(b),
        "  v_dot4_i32_iu8    v%d, v%d, v23, v%d neg_lo:[1,1,0]\n"
        "  v_cvt_f32_i32_e32 v%d, v%d\n"
        "  v_mul_f32_e32     v%d, v%d, v24\n"
        "  v_fmac_f32_e32    v%d, v%d, v%d\n",
        t0, t0+1, t0, t0, t0, t0, t0, dst_acc, t0, dreg);
    s += b;
}

// Shared double-buffered 2-row/wave body for PQ4_2 decode.
// Expects: s[8:9]=row0 ptr, s[10:11]=row1 ptr, s[34:35]=x_q8r ptr, s[30:31]=dst ptr,
//          s16=K_sb (K/256), s17=N, s28=r0, s23=scale_bits (if has_scale_silu), v0=lane(0..31).
// Uses LDS 0..127 (PQ4_2_MAG_LUT).
inline void emit_pq4_2_q8_r2_body(std::string & s, const std::string & pfx,
                                  bool is_glu = false, bool has_scale_silu = false,
                                  bool init_lut = false) {
    if (init_lut) {
        emit_pq4_2_init_lut_lds(s, pfx, 0, 50, 51, 58, 0, false);
    }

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
        "  v_lshrrev_b32_e32 v3,  3, v0\n"
        "  v_and_b32_e32     v4,  7, v0\n"
        "  v_lshlrev_b32_e32 v5,  2, v4\n"
        "  v_lshrrev_b32_e32 v10, 1, v3\n"
        "  v_and_b32_e32     v11, 1, v3\n"
        "  v_mul_lo_u32      v6,  v10, 144\n"
        "  v_lshlrev_b32_e32 v12, 2, v11\n"
        "  v_add_nc_u32_e32  v6,  v6, v12\n"
        "  v_mul_lo_u32      v7,  v10, 144\n"
        "  v_lshlrev_b32_e32 v12, 6, v11\n"
        "  v_add_nc_u32_e32  v7,  v7, v12\n"
        "  v_lshlrev_b32_e32 v12, 3, v4\n"
        "  v_add_nc_u32_e32  v7,  v7, v12\n"
        "  v_add_nc_u32_e32  v7,  16, v7\n"
        "  v_mul_lo_u32      v8,  v3, 144\n"
        "  v_lshlrev_b32_e32 v9,  4, v4\n"
        "  v_add_nc_u32_e32  v9,  v8, v9\n"
        "  s_mov_b32 s60, 0x0f0f0f0f\n"
        "  s_mov_b32 s61, 0x07070707\n"
        "  s_mov_b32 s62, 0x01010101\n"
        "  s_lshr_b32 s56, s16, 1\n"
        "  s_and_b32  s57, s16, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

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

    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  v_and_b32_e32     v11, 1, v3\n"
        "  v_lshlrev_b32_e32 v6,  2, v11\n"
        "  v_lshlrev_b32_e32 v7,  6, v11\n"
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
        "  v_mov_b32_e32 v12, 0\n";
    if (is_glu) {
        s +=
            "  v_mul_f32_e32 v50, 0xbfb8aa3b, v1\n"
            "  v_exp_f32_e32 v50, v50\n"
            "  v_add_f32_e32 v50, 0x3f800000, v50\n"
            "  v_rcp_f32_e32 v50, v50\n"
            "  v_mul_f32_e32 v1,  v1, v50\n"
            "  v_mul_f32_e32 v1,  v1, v2\n"
            "  global_store_b32 v12, v1, s[30:31]\n";
    } else {
        if (has_scale_silu) {
            s +=
                "  s_cmp_eq_u32 s23, 0\n"
                "  s_cbranch_scc1 " + pfx + "nosilu\n"
                "  v_mul_f32_e32 v1,  s23, v1\n"
                "  v_mul_f32_e32 v2,  s23, v2\n"
                "  v_mul_f32_e32 v50, 0xbfb8aa3b, v1\n"
                "  v_mul_f32_e32 v51, 0xbfb8aa3b, v2\n"
                "  v_exp_f32_e32 v50, v50\n"
                "  v_exp_f32_e32 v51, v51\n"
                "  v_add_f32_e32 v50, 0x3f800000, v50\n"
                "  v_add_f32_e32 v51, 0x3f800000, v51\n"
                "  v_rcp_f32_e32 v50, v50\n"
                "  v_rcp_f32_e32 v51, v51\n"
                "  v_mul_f32_e32 v1,  v1, v50\n"
                "  v_mul_f32_e32 v2,  v2, v51\n"
                + pfx + "nosilu:\n";
        }
        s +=
            "  s_add_u32 s29, s28, 1\n"
            "  s_cmp_lt_u32 s29, s17\n"
            "  s_cbranch_scc0 " + pfx + "st1\n"
            "  global_store_b64 v12, v[1:2], s[30:31]\n"
            "  s_branch " + pfx + "exit\n"
            + pfx + "st1:\n"
            "  global_store_b32 v12, v1, s[30:31]\n";
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n";
}

// 2. mul_mat_w32_pq4_2_q8_r2: ka_mul_mat_vec4_t (wg=128, 8 rows/WG, gx=div_ceil(N,8), gy=M, gz=ne2, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_r2
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb (K/256), N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lpq42r2", 0, 50, 51, 58, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 3                 ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpq42r2_exit

  ; Batch offset: wg_z (s4)
  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lpq42r2_noz
  s_mul_i32    s24, s4, s41
  s_mul_hi_u32 s25, s4, s41
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25
  s_mul_i32    s24, s4, s42
  s_mul_hi_u32 s25, s4, s42
  s_add_u32    s14, s14, s24
  s_addc_u32   s15, s15, s25
  s_mov_b32    s26, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lpq42r2_zdone
  s_mov_b32    s26, 0
  s_mov_b32    s27, s4
.Lpq42r2_zdiv:
  s_cmp_ge_u32 s27, s43
  s_cbranch_scc0 .Lpq42r2_zdone
  s_sub_u32    s27, s27, s43
  s_add_u32    s26, s26, 1
  s_branch .Lpq42r2_zdiv
.Lpq42r2_zdone:
  s_mul_i32    s24, s26, s40
  s_mul_hi_u32 s25, s26, s40
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
.Lpq42r2_noz:

  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s34, s10, s24
  s_addc_u32   s35, s11, s25

  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s28, 2
  s_lshr_b32   s25, s28, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  s_sub_u32    s26, s17, 1
  s_add_u32    s27, s28, 1
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s10, s8, s24
  s_addc_u32   s11, s9, s25
  s_mul_i32    s24, s28, s20
  s_mul_hi_u32 s25, s28, s20
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
)ASM";
    emit_pq4_2_q8_r2_body(s, ".Lpq42r2_", false, false, false);
    s += ".end_kernel\n";
}

// 2b. mul_mat_w32_pq4_2_q8_r2_w1: ka_mul_mat_vec4_t (wg=32, 2 rows/WG, optional scale+silu via pad, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_r2_w1(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_r2_w1
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, scale_bits(23)
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpq42r2w1_exit

  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s34, s10, s24
  s_addc_u32   s35, s11, s25

  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s30, s14, s24
  s_addc_u32   s31, s15, s25
  s_lshl_b32   s24, s28, 2
  s_lshr_b32   s25, s28, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  s_sub_u32    s26, s17, 1
  s_add_u32    s27, s28, 1
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s10, s8, s24
  s_addc_u32   s11, s9, s25
  s_mul_i32    s24, s28, s20
  s_mul_hi_u32 s25, s28, s20
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
)ASM";
    emit_pq4_2_q8_r2_body(s, ".Lpq42r2w1_", false, true, true);
    s += ".end_kernel\n";
}

// 2c. mul_mat_qkv3_pq4_2_q8_r2: ka_mul_mat_qkv3_t (wg=128, gx=g0+g1+g2, K_blk=K/256, lds=128 B)
inline void append_mul_mat_qkv3_pq4_2_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv3_pq4_2_q8_r2
  .workgroup_id x
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2qkv3", 0, 50, 51, 58, 0, true);
    s += R"ASM(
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
  s_cbranch_scc1 .Lp2qkv3_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lp2qkv3_sel1
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s21
  s_sub_u32  s28,      s2, s25
  s_branch   .Lp2qkv3_go
.Lp2qkv3_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[12:13]
  s_mov_b32  s17,      s19
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv3_go
.Lp2qkv3_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s20
  s_sub_u32  s28,      s2, s24

.Lp2qkv3_go:
  s_mov_b32    s16, s18
  s_mov_b32    s20, s22
  s_lshl_b32   s28, s28, 3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv3_exit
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
    emit_pq4_2_q8_r2_body(s, ".Lp2qkv3_", false, false, false);
    s += ".end_kernel\n";
}

// 2d. mul_mat_qkv4_pq4_2_q8_r2: ka_mul_mat_qkv4_t (wg=128, gx=g0+g1+g2+g3, K_blk=K/256, lds=128 B)
inline void append_mul_mat_qkv4_pq4_2_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv4_pq4_2_q8_r2
  .workgroup_id x
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[4:7],   s[0:1], 0x00
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
  s_load_b128 s[36:39], s[0:1], 0x50
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2qkv4", 0, 50, 51, 58, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_mov_b64  s[34:35], s[12:13]
  s_add_u32  s24, s23, 7
  s_lshr_b32 s24, s24, 3
  s_add_u32  s25, s36, 7
  s_lshr_b32 s25, s25, 3
  s_add_u32  s25, s24, s25
  s_add_u32  s26, s37, 7
  s_lshr_b32 s26, s26, 3
  s_add_u32  s26, s25, s26

  s_cmp_lt_u32 s2, s24
  s_cbranch_scc1 .Lp2qkv4_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lp2qkv4_sel1
  s_cmp_lt_u32 s2, s26
  s_cbranch_scc1 .Lp2qkv4_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[30:31], s[20:21]
  s_mov_b32  s17,      s38
  s_sub_u32  s28,      s2, s26
  s_branch   .Lp2qkv4_go
.Lp2qkv4_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s23
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv4_go
.Lp2qkv4_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s36
  s_sub_u32  s28,      s2, s24
  s_branch   .Lp2qkv4_go
.Lp2qkv4_sel2:
  s_mov_b64  s[30:31], s[18:19]
  s_mov_b32  s17,      s37
  s_sub_u32  s28,      s2, s25

.Lp2qkv4_go:
  s_mov_b32    s16, s22
  s_mov_b32    s20, s39
  s_lshl_b32   s28, s28, 3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv4_exit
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
    emit_pq4_2_q8_r2_body(s, ".Lp2qkv4_", false, false, false);
    s += ".end_kernel\n";
}

// 2e. mul_mat_glu_pq4_2_q8: ka_mul_mat_glu_t (wg=128, gx=div_ceil(N,4), gy=M, K=K/256, lds=128 B)
inline void append_mul_mat_glu_pq4_2_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_glu_pq4_2_q8
  .workgroup_id x y
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va, up_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_sb, N, nb_g1, nb_u1
  s_load_b64  s[20:21], s[0:1], 0x30      ; nb11, nb1
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2glu", 0, 50, 51, 58, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2glu_exit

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
    emit_pq4_2_q8_r2_body(s, ".Lp2glu_", true, false, false);
    s += ".end_kernel\n";
}

// 2f. mul_mat_vec1_pq4_2_q8: ka_mul_mat_vec4_t (wg=128, gx=N, gy=M, K=K/256, optional scale+silu via pad, lds=144 B)
inline void append_mul_mat_vec1_pq4_2_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_pq4_2_q8
  .workgroup_id x y z
  .vgprs 64
  .sgprs 80
  .lds 144
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb (K/256), N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, scale_bits(23)
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2v1", 0, 50, 51, 58, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v2, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lp2v1_exit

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

  ; Each wave starts at sb_cur = wave * 2, strides by 8 superblocks (2048 elems: w+=1152, x+=2304)
  s_lshl_b32   s68, s29, 1
  s_mul_i32    s32, s68, 144
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  0
  s_mul_i32    s32, s68, 288
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, 0

  v_mov_b32_e32     v1, 0
  v_lshrrev_b32_e32 v3,  3, v0            ; half_id (0..3)
  v_and_b32_e32     v4,  7, v0            ; sub (0..7)
  v_lshlrev_b32_e32 v5,  2, v4            ; sub * 4
  v_lshrrev_b32_e32 v10, 1, v3            ; sb (0..1)
  v_and_b32_e32     v11, 1, v3            ; h (0..1)
  v_mul_lo_u32      v6,  v10, 144
  v_lshlrev_b32_e32 v12, 2, v11
  v_add_nc_u32_e32  v6,  v6, v12          ; d_off (sc_off = +8)
  v_mul_lo_u32      v7,  v10, 144
  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v7, v12
  v_lshlrev_b32_e32 v12, 3, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7           ; qs_off
  v_mul_lo_u32      v8,  v3, 144
  v_lshlrev_b32_e32 v9,  4, v4
  v_add_nc_u32_e32  v9,  v8, v9           ; x_off
  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101

  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2v1_tail

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  global_load_b64  v[24:25], v7, s[8:9]
  global_load_b32  v26,      v6, s[8:9]
  global_load_b32  v27,      v6, s[8:9] offset:8
  s_waitcnt vmcnt(0)

.Lp2v1_loop:
  s_add_u32 s68, s68, 8
  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2v1_epi_A
  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
  global_load_b64  v[32:33], v7, s[8:9]
  global_load_b32  v34,      v6, s[8:9]
  global_load_b32  v35,      v6, s[8:9] offset:8
)ASM";
    emit_pq4_2_q8_row(s, 24, 26, 27, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)

  s_add_u32 s68, s68, 8
  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2v1_epi_B
  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
  global_load_b64  v[24:25], v7, s[8:9]
  global_load_b32  v26,      v6, s[8:9]
  global_load_b32  v27,      v6, s[8:9] offset:8
)ASM";
    emit_pq4_2_q8_row(s, 32, 34, 35, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)
  s_branch .Lp2v1_loop

.Lp2v1_epi_A:
)ASM";
    emit_pq4_2_q8_row(s, 24, 26, 27, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
  s_branch .Lp2v1_tail

.Lp2v1_epi_B:
)ASM";
    emit_pq4_2_q8_row(s, 32, 34, 35, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0

.Lp2v1_tail:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lp2v1_reduce
  v_and_b32_e32     v11, 1, v3
  v_lshlrev_b32_e32 v6,  2, v11
  v_lshlrev_b32_e32 v7,  6, v11
  v_lshlrev_b32_e32 v12, 3, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
  v_mul_lo_u32      v8,  v11, 144
  v_lshlrev_b32_e32 v9,  4, v4
  v_add_nc_u32_e32  v9,  v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  global_load_b64  v[24:25], v7, s[8:9]
  global_load_b32  v26,      v6, s[8:9]
  global_load_b32  v27,      v6, s[8:9] offset:8
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v40, 0
)ASM";
    emit_pq4_2_q8_row(s, 24, 26, 27, 40);
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  v_cndmask_b32_e32 v40, 0, v40, vcc_lo
  v_add_f32_e32 v1, v1, v40

.Lp2v1_reduce:
  ds_swizzle_b32 v50, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v50
  ds_swizzle_b32 v50, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v50
  ds_swizzle_b32 v50, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v50
  ds_swizzle_b32 v50, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v50
  ds_swizzle_b32 v50, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v50

  v_lshlrev_b32_e32 v2, 2, v2
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  ds_store_b32 v2, v1 offset:128
  s_mov_b32 exec_lo, s40
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lp2v1_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lp2v1_exit
  v_mov_b32_e32 v12, 0
  ds_load_b128 v[50:53], v12 offset:128
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v50, v50, v51
  v_add_f32_e32 v52, v52, v53
  v_add_f32_e32 v50, v50, v52
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lp2v1_st
  v_mul_f32_e32 v50, s23, v50
  v_mul_f32_e32 v51, 0xbfb8aa3b, v50
  v_exp_f32_e32 v51, v51
  v_add_f32_e32 v51, 0x3f800000, v51
  v_rcp_f32_e32 v51, v51
  v_mul_f32_e32 v50, v50, v51
.Lp2v1_st:
  global_store_b32 v12, v50, s[30:31]
.Lp2v1_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 2g. mul_mat_w32_pq4_2_k512_r4_lds: ka_mul_mat_vec4_t (wg=128, K=512, 8 rows/wave=32 rows/WG, lds=704 B)
//     Inline H_128*D FWHT overlapped with 3-pair DRAM prefetch; LDS 0..575=x_q8r[4], 576..703=LUT.
inline void append_mul_mat_w32_pq4_2_k512_r4_lds(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_k512_r4_lds
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 704
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(F32)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb(2), N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11(F32), nb1, pad
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2k5", 0, 50, 51, 42, 576, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s40, s29, 9                ; wave * 512 bytes
  s_add_u32    s34, s34, s40
  s_addc_u32   s35, s35, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v44, v2, s[34:35]
  global_load_b32 v45, v2, s[34:35] offset:128
  global_load_b32 v46, v2, s[34:35] offset:256
  global_load_b32 v47, v2, s[34:35] offset:384

  s_lshl_b32   s28, s2,  5                ; wg_x * 32
  s_lshl_b32   s32, s29, 3                ; wave * 8
  s_add_u32    s28, s28, s32              ; r0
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
  s_add_u32    s8,  s8,  s32              ; pair 0
  s_addc_u32   s9,  s9,  s33
  s_lshl_b32   s32, s20, 1
  s_add_u32    s10, s8,  s32              ; pair 1
  s_addc_u32   s11, s9,  0
  s_add_u32    s70, s10, s32              ; pair 2
  s_addc_u32   s71, s11, 0
  s_add_u32    s72, s70, s32              ; pair 3
  s_addc_u32   s73, s71, 0

  ; Lane mapping: row_half=lane>>4 (0..1), blk_half=(lane>>2)&3 (0..3), sub_pair=lane&3 (0..3)
  v_lshrrev_b32_e32 v14, 2, v0
  v_and_b32_e32     v13, 3, v0            ; sub_pair (0..3)
  v_and_b32_e32     v11, 3, v14           ; blk_half (0..3)
  v_lshrrev_b32_e32 v12, 2, v14           ; row_half (0..1)
  v_lshlrev_b32_e32 v7,  3, v13           ; sub_pair * 8 (sc shift)
  v_lshrrev_b32_e32 v15, 1, v11           ; sb (0..1)
  v_and_b32_e32     v25, 1, v11           ; h (0..1)
  v_mul_lo_u32      v69, v15, 144         ; sb * 144
  v_mul_lo_u32      v12, v12, s20         ; row_half * nb01
  v_add_nc_u32_e32  v69, v69, v12
  v_lshlrev_b32_e32 v70, 6, v25           ; h * 64
  v_add_nc_u32_e32  v70, v69, v70
  v_lshlrev_b32_e32 v12, 4, v13           ; sub_pair * 16
  v_add_nc_u32_e32  v70, v70, v12
  v_add_nc_u32_e32  v70, 16, v70          ; qs_off (16B-aligned!)
  v_lshlrev_b32_e32 v12, 2, v25           ; h * 4
  v_add_nc_u32_e32  v69, v69, v12         ; d_off (sc_off = +8)

  s_waitcnt vmcnt(0)
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2k5_skip_w1
  global_load_b128 v[26:29], v70, s[8:9]
  global_load_b32  v30,      v69, s[8:9]
  global_load_b32  v31,      v69, s[8:9] offset:8
  global_load_b128 v[32:35], v70, s[10:11]
  global_load_b32  v36,      v69, s[10:11]
  global_load_b32  v37,      v69, s[10:11] offset:8
  global_load_b128 v[38:41], v70, s[70:71]
  global_load_b32  v42,      v69, s[70:71]
  global_load_b32  v43,      v69, s[70:71] offset:8
.Lp2k5_skip_w1:
)ASM";
    emit_pq4_2_fwht128_wave32(s, 44, 45, 46, 47, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 144
  v_add_nc_u32_e32 v68, s41, v0
)ASM";
    emit_pq4_2_q8_store_lds(s, 44, 45, 46, 47, 68, 50, 42, 60);
    s += R"ASM(
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2k5_skip_w2
  global_load_b128 v[44:47], v70, s[72:73]
  global_load_b32  v48,      v69, s[72:73]
  global_load_b32  v49,      v69, s[72:73] offset:8
.Lp2k5_skip_w2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2k5_exit

  v_mul_lo_u32      v8, v11, 144
  v_lshlrev_b32_e32 v9, 5,   v13          ; sub_pair * 32
  v_add_nc_u32_e32  v9, v8,  v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(9)
)ASM";
    emit_pq4_2_q8_row32(s, 26, 30, 31, 1, 7, 576);
    s += "  s_waitcnt vmcnt(6)\n";
    emit_pq4_2_q8_row32(s, 32, 36, 37, 2, 7, 576);
    s += "  s_waitcnt vmcnt(3)\n";
    emit_pq4_2_q8_row32(s, 38, 42, 43, 3, 7, 576);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32(s, 44, 48, 49, 4, 7, 576);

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
  s_cbranch_execz .Lp2k5_exit
  v_mov_b32_e32 v14, 0
  global_store_b128 v14, v[32:35], s[30:31]
  global_store_b128 v14, v[36:39], s[30:31] offset:16
.Lp2k5_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 2h. hc_up_gate_mean_pq4_2_q8: ka_hc_up_gate_mean_t (wg=128, K=256, 16 cols/WG, lds=416 B)
//     LDS 0..287=lo_q8r[2], 288..415=PQ4_2_MAG_LUT.
inline void append_hc_up_gate_mean_pq4_2_q8(std::string & s) {
    s += R"ASM(
.kernel hc_up_gate_mean_pq4_2_q8
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 416
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va, lo_f32_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, w_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd, nb01, lo_nb1, xn_nb1
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1, w_nb1
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2hcu", 0, 50, 51, 42, 288, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lp2hcu_skip_lold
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
.Lp2hcu_skip_lold:

  s_lshl_b32   s28, s2,  4
  s_lshl_b32   s36, s29, 2
  s_add_u32    s28, s28, s36
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33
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
  s_add_u32    s10, s8,  s17
  s_addc_u32   s11, s9,  0
  s_add_u32    s48, s10, s17
  s_addc_u32   s49, s11, 0
  s_add_u32    s50, s48, s17
  s_addc_u32   s51, s49, 0

  s_mul_i32         s38, s16, s17
  v_lshrrev_b32_e32 v59, 3, v0            ; stream c (0..3)
  v_and_b32_e32     v60, 7, v0            ; q (0..7)
  v_lshrrev_b32_e32 v61, 2, v60           ; h (0..1)
  v_and_b32_e32     v62, 3, v60           ; sub_pair (0..3)
  v_lshlrev_b32_e32 v64, 3, v62           ; sub_pair * 8 (sc shift)
  v_mul_lo_u32      v65, v59, s38         ; c * n_embd * nb01
  v_lshlrev_b32_e32 v63, 6, v61           ; h * 64
  v_add_nc_u32_e32  v58, v65, v63
  v_lshlrev_b32_e32 v63, 4, v62           ; sub_pair * 16
  v_add_nc_u32_e32  v58, v58, v63
  v_add_nc_u32_e32  v58, 16,  v58         ; qs_off
  v_lshlrev_b32_e32 v63, 2, v61           ; h * 4
  v_add_nc_u32_e32  v65, v65, v63         ; d_off (sc_off = +8)
  v_lshlrev_b32_e32 v61, 2, v59           ; c * 4 for w_vec
  s_lshl_b32        s39, s16, 2
  v_mul_lo_u32      v62, v59, s39         ; c * n_embd * 4 for xn

  s_waitcnt vmcnt(0)
  global_load_b128 v[32:35], v58, s[8:9]
  global_load_b32  v36,      v65, s[8:9]
  global_load_b32  v37,      v65, s[8:9] offset:8
  global_load_b128 v[38:41], v58, s[10:11]
  global_load_b32  v42,      v65, s[10:11]
  global_load_b32  v43,      v65, s[10:11] offset:8
  global_load_b128 v[44:47], v58, s[48:49]
  global_load_b32  v48,      v65, s[48:49]
  global_load_b32  v49,      v65, s[48:49] offset:8
  global_load_b128 v[26:29], v62, s[22:23]
  global_load_b32  v30,      v61, s[44:45]

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lp2hcu_after_q
)ASM";
    emit_pq4_2_fwht128_wave32(s, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 144
  v_add_nc_u32_e32 v7, s41, v0
)ASM";
    emit_pq4_2_q8_store_lds(s, 3, 4, 5, 6, 7, 8, 42, 60);
    s += R"ASM(  s_waitcnt lgkmcnt(0)
.Lp2hcu_after_q:
  s_barrier

  v_lshrrev_b32_e32 v8, 2, v60            ; h (0..1)
  v_and_b32_e32     v9, 3, v60            ; sub_pair (0..3)
  v_mul_lo_u32      v8, v8, 144
  v_lshlrev_b32_e32 v9, 5,  v9
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(8)
)ASM";
    emit_pq4_2_q8_row32(s, 32, 36, 37, 1, 64, 288, 50);
    s += R"ASM(  global_load_b128 v[32:35], v58, s[50:51]
  global_load_b32  v36,      v65, s[50:51]
  global_load_b32  v37,      v65, s[50:51] offset:8
  s_waitcnt vmcnt(8)
)ASM";
    emit_pq4_2_q8_row32(s, 38, 42, 43, 2, 64, 288, 50);
    s += "  s_waitcnt vmcnt(5)\n";
    emit_pq4_2_q8_row32(s, 44, 48, 49, 3, 64, 288, 50);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32(s, 32, 36, 37, 4, 64, 288, 50);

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
    s += R"ASM(  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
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
  s_cbranch_execz .Lp2hcu_exit
  v_mov_b32_e32 v32, 0
  global_store_b128 v32, v[1:4], s[30:31]
.Lp2hcu_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 2i. hc_up_gate_mean_pq4_2_q8_q8out: ka_hc_up_gate_mean_t (wg=512, K=256, 128 cols/WG, lds=1024 B)
//     LDS 0..287=lo_q8r[2], 288..415=LUT, 512..1023=128 F32 outputs; Wave 0 emits q8_pq128r, Wave 1 emits q8_1_fast.
inline void append_hc_up_gate_mean_pq4_2_q8_q8out(std::string & s) {
    auto emit_stream_acc = [&](int q0, int dreg, int screg, int s_w, int v_xn, bool first) {
        char sb[1024];
        s += "  v_mov_b32_e32 v2, 0\n";
        emit_pq4_2_q8_row32(s, q0, dreg, screg, 2, 64, 288, 50, 74, 75, 76);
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
.kernel hc_up_gate_mean_pq4_2_q8_q8out
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 1024
  .kernarg_size 96
  .max_workgroup_size 512
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b64  s[30:31], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x28
  s_load_b64  s[20:21], s[0:1], 0x38
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2hcuf", 0, 50, 51, 42, 288, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lp2hcuf_skip_lold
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
.Lp2hcuf_skip_lold:

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[56:59], s[44:45], 0x0

  s_lshl_b32   s28, s2,  7
  s_lshl_b32   s36, s29, 3
  s_add_u32    s28, s28, s36

  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33
  s_lshl_b32   s39, s16, 2
  s_add_u32    s62, s22, s39
  s_addc_u32   s63, s23, 0
  s_add_u32    s64, s62, s39
  s_addc_u32   s65, s63, 0
  s_add_u32    s66, s64, s39
  s_addc_u32   s67, s65, 0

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

  v_lshrrev_b32_e32 v59, 3, v0            ; rl (0..3)
  v_and_b32_e32     v60, 7, v0            ; q (0..7)
  v_lshrrev_b32_e32 v61, 2, v60           ; h (0..1)
  v_and_b32_e32     v62, 3, v60           ; sub_pair (0..3)
  v_lshlrev_b32_e32 v64, 3, v62           ; sub_pair * 8
  v_mul_lo_u32      v69, v59, s17         ; rl * nb01 (144)
  v_lshlrev_b32_e32 v63, 6, v61           ; h * 64
  v_add_nc_u32_e32  v58, v69, v63
  v_lshlrev_b32_e32 v63, 4, v62           ; sub_pair * 16
  v_add_nc_u32_e32  v58, v58, v63
  v_add_nc_u32_e32  v58, 16,  v58         ; qs_off
  v_lshlrev_b32_e32 v63, 2, v61           ; h * 4
  v_add_nc_u32_e32  v69, v69, v63         ; d_off (sc_off = +8)
  v_lshlrev_b32_e32 v62, 2, v59           ; rl * 4

  s_waitcnt vmcnt(0)
  global_load_b32  v26, v62, s[22:23]
  global_load_b32  v27, v62, s[62:63]
  global_load_b32  v28, v62, s[64:65]
  global_load_b32  v29, v62, s[66:67]
  global_load_b128 v[32:35], v58, s[8:9]
  global_load_b32  v36,      v69, s[8:9]
  global_load_b32  v37,      v69, s[8:9] offset:8
  global_load_b128 v[38:41], v58, s[10:11]
  global_load_b32  v42,      v69, s[10:11]
  global_load_b32  v43,      v69, s[10:11] offset:8
  global_load_b128 v[44:47], v58, s[48:49]
  global_load_b32  v48,      v69, s[48:49]
  global_load_b32  v49,      v69, s[48:49] offset:8

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lp2hcuf_after_q
)ASM";
    emit_pq4_2_fwht128_wave32(s, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0);
    s += R"ASM(
  s_mov_b32 s74, 0x7fffffff
  s_mov_b32 s75, 0x3c010204
  s_mov_b32 s76, 0x42fe0000
  s_mov_b32 s77, -127
  s_mov_b32 s78, 127
  s_mul_i32 s41, s29, 144
  v_add_nc_u32_e32 v7, s41, v0
)ASM";
    emit_pq4_2_q8_store_lds(s, 3, 4, 5, 6, 7, 8, 42, 74);
    s += R"ASM(  s_waitcnt lgkmcnt(0)
.Lp2hcuf_after_q:
  s_barrier

  v_lshrrev_b32_e32 v8, 2, v60
  v_and_b32_e32     v9, 3, v60
  v_mul_lo_u32      v8, v8, 144
  v_lshlrev_b32_e32 v9, 5,  v9
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s74, 0x0f0f0f0f
  s_mov_b32 s75, 0x07070707
  s_mov_b32 s76, 0x01010101
  s_lshl_b32 s46, s17, 2
  s_lshl_b32 s47, s29, 5
  v_mov_b32_e32 v68, s47
  s_waitcnt lgkmcnt(0)

  ; Pass 0: j0..j3
  s_waitcnt vmcnt(6)
)ASM";
    emit_stream_acc(32, 36, 37, 56, 26, true);
    s += R"ASM(  global_load_b128 v[32:35], v58, s[50:51]
  global_load_b32  v36,      v69, s[50:51]
  global_load_b32  v37,      v69, s[50:51] offset:8
  s_waitcnt vmcnt(6)
)ASM";
    emit_stream_acc(38, 42, 43, 57, 27, false);
    s += R"ASM(  s_add_u32  s8,  s8,  s46
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s46
  s_addc_u32 s11, s11, 0
  s_add_u32  s48, s48, s46
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, s46
  s_addc_u32 s51, s51, 0
  global_load_b128 v[38:41], v58, s[8:9]
  global_load_b32  v42,      v69, s[8:9]
  global_load_b32  v43,      v69, s[8:9] offset:8
  s_waitcnt vmcnt(6)
)ASM";
    emit_stream_acc(44, 48, 49, 58, 28, false);
    s += R"ASM(  global_load_b128 v[44:47], v58, s[10:11]
  global_load_b32  v48,      v69, s[10:11]
  global_load_b32  v49,      v69, s[10:11] offset:8
  s_waitcnt vmcnt(6)
)ASM";
    emit_stream_acc(32, 36, 37, 59, 29, false);
    s += R"ASM(  global_load_b32  v26, v62, s[22:23] offset:16
  global_load_b32  v27, v62, s[62:63] offset:16
  global_load_b32  v28, v62, s[64:65] offset:16
  global_load_b32  v29, v62, s[66:67] offset:16
  global_load_b128 v[32:35], v58, s[48:49]
  global_load_b32  v36,      v69, s[48:49]
  global_load_b32  v37,      v69, s[48:49] offset:8

  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31]
  v_add_nc_u32_e32 v3, v68, v62
  ds_store_b32 v3, v1 offset:512
  s_mov_b32 exec_lo, s42

  ; Pass 1: j4..j7
  s_waitcnt vmcnt(3)
)ASM";
    emit_stream_acc(38, 42, 43, 56, 26, true);
    s += R"ASM(  global_load_b128 v[38:41], v58, s[50:51]
  global_load_b32  v42,      v69, s[50:51]
  global_load_b32  v43,      v69, s[50:51] offset:8
)ASM";
    emit_stream_acc(44, 48, 49, 57, 27, false);
    s += "  s_waitcnt vmcnt(3)\n";
    emit_stream_acc(32, 36, 37, 58, 28, false);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_stream_acc(38, 42, 43, 59, 29, false);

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
  s_cbranch_scc1 .Lp2hcuf_exit
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lp2hcuf_w0
  s_cmp_eq_u32 s29, 1
  s_cbranch_scc0 .Lp2hcuf_exit

  s_load_b64   s[46:47], s[0:1], 0x50
  s_load_b32   s52,      s[0:1], 0x58
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2hcuf_exit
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
  s_branch .Lp2hcuf_exit

.Lp2hcuf_w0:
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
    emit_pq4_2_fwht128_q8_contig(s, 4, 5, 6, 7, 16, 12, 0, 46, 54);
    s += R"ASM(.Lp2hcuf_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 3. mul_mat_id_w32_pq4_2_q8_r2: ka_mul_mat_id_t (wg=128, 8 rows/WG, gx=div_ceil(N,8), gy=n_used, gz=n_tok, lds=128 B)
inline void append_mul_mat_id_w32_pq4_2_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_pq4_2_q8_r2
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 128
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lpq42id", 0, 50, 51, 58, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lpq42id_exit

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

  s_and_b32    s37, s19, 0x7fffffff
  s_cmp_ge_u32 s36, s18
  s_cbranch_scc0 .Lpq42id_eok
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s38, vcc_lo
  s_cbranch_execz .Lpq42id_exit
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v12, 0
  global_store_b32 v12, v1, s[30:31]
  s_add_u32 s29, s28, 1
  s_cmp_lt_u32 s29, s17
  s_cbranch_scc0 .Lpq42id_exit
  global_store_b32 v12, v1, s[30:31] offset:4
  s_endpgm

.Lpq42id_eok:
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
    emit_pq4_2_q8_r2_body(s, ".Lpq42id_", false, false, false);
    s += ".end_kernel\n";
}

// 3b. mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2: ka_mul_mat_id_glu_q4k_bias_se_t (wg=128, gx=div_ceil(N,4), gy=n_used, lds=128 B)
inline void append_mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2
  .workgroup_id x y
  .vgprs 64
  .sgprs 80
  .lds 128
  .kernarg_size 144
  .max_workgroup_size 128
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va, up_va
  s_load_b64  s[34:35], s[0:1], 0x10      ; src1_q8_pq128r_va
  s_load_b64  s[36:37], s[0:1], 0x18      ; ids_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b64  s[32:33], s[0:1], 0x28      ; gbias_va
  s_load_b128 s[48:51], s[0:1], 0x30      ; ubias_va, seids_va
  s_load_b128 s[52:55], s[0:1], 0x40      ; se_gate_va, se_up_va
  s_load_b128 s[16:19], s[0:1], 0x50      ; K_sb, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x60      ; nb01, nb02, nb11, ids_nb0
  s_load_b128 s[24:27], s[0:1], 0x70      ; dst_nb1, dst_nb2, bias_nb1, n_se_flags
  s_load_b64  s[40:41], s[0:1], 0x80      ; se_nb1, se_nb2
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2idglu", 0, 50, 51, 58, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v15, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v15
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idglu_exit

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
  s_cbranch_scc0 .Lp2idglu_nox
  s_mul_i32    s46, s3, s22
  s_mul_hi_u32 s47, s3, s22
  s_add_u32    s34, s34, s46
  s_addc_u32   s35, s35, s47
.Lp2idglu_nox:

  s_mul_i32    s46, s3, s23
  s_load_b32   s39, s[36:37], s46
  s_waitcnt    lgkmcnt(0)
  s_cmp_ge_u32 s39, s18
  s_cbranch_scc1 .Lp2idglu_zero
  s_and_b32    s45, s27, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lp2idglu_se_gen
  s_load_b128  s[56:59], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s44, 0
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lp2idglu_se_hit
  s_mov_b32    s44, 1
  s_cmp_eq_u32 s57, s39
  s_cbranch_scc1 .Lp2idglu_se_hit
  s_mov_b32    s44, 2
  s_cmp_eq_u32 s58, s39
  s_cbranch_scc1 .Lp2idglu_se_hit
  s_mov_b32    s44, 3
  s_cmp_eq_u32 s59, s39
  s_cbranch_scc1 .Lp2idglu_se_hit
  s_branch .Lp2idglu_base
.Lp2idglu_se_gen:
  s_mov_b32    s44, 0
.Lp2idglu_se_lp0:
  s_cmp_lt_u32 s44, s45
  s_cbranch_scc0 .Lp2idglu_base
  s_lshl_b32   s46, s44, 2
  s_load_b32   s56, s[50:51], s46
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lp2idglu_se_hit
  s_add_u32    s44, s44, 1
  s_branch .Lp2idglu_se_lp0

.Lp2idglu_se_hit:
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
  s_branch     .Lp2idglu_body

.Lp2idglu_base:
  s_or_b32     s44, s32, s33
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2idglu_nobias
  s_mov_b32    s44, 1
  s_mul_i32    s46, s39, s26
  s_mul_hi_u32 s47, s39, s26
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lp2idglu_f16off
  s_lshl_b32   s46, s28, 2
  s_lshr_b32   s47, s28, 30
  s_branch .Lp2idglu_boff_done
.Lp2idglu_f16off:
  s_lshl_b32   s46, s28, 1
  s_lshr_b32   s47, s28, 31
.Lp2idglu_boff_done:
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47
.Lp2idglu_nobias:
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

.Lp2idglu_body:
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v3,  3, v0
  v_and_b32_e32     v4,  7, v0
  v_lshlrev_b32_e32 v5,  2, v4
  v_lshrrev_b32_e32 v10, 1, v3
  v_and_b32_e32     v11, 1, v3
  v_mul_lo_u32      v6,  v10, 144
  v_lshlrev_b32_e32 v12, 2, v11
  v_add_nc_u32_e32  v6,  v6, v12
  v_mul_lo_u32      v7,  v10, 144
  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v7, v12
  v_lshlrev_b32_e32 v12, 3, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
  v_mul_lo_u32      v8,  v3, 144
  v_lshlrev_b32_e32 v9,  4, v4
  v_add_nc_u32_e32  v9,  v8, v9
  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  s_lshr_b32 s68, s16, 1
  s_and_b32  s69, s16, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_tail

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  global_load_b64  v[24:25], v7, s[8:9]
  global_load_b32  v26,      v6, s[8:9]
  global_load_b32  v27,      v6, s[8:9] offset:8
  global_load_b64  v[28:29], v7, s[10:11]
  global_load_b32  v30,      v6, s[10:11]
  global_load_b32  v31,      v6, s[10:11] offset:8
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_last_A
  s_add_u32  s8,  s8,  288
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 288
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 576
  s_addc_u32 s35, s35, 0
  global_load_b64  v[32:33], v7, s[8:9]
  global_load_b32  v34,      v6, s[8:9]
  global_load_b32  v35,      v6, s[8:9] offset:8
  global_load_b64  v[36:37], v7, s[10:11]
  global_load_b32  v38,      v6, s[10:11]
  global_load_b32  v39,      v6, s[10:11] offset:8

.Lp2idglu_lp:
  s_waitcnt vmcnt(6)
)ASM";
    emit_pq4_2_q8_row(s, 24, 26, 27, 1);
    emit_pq4_2_q8_row(s, 28, 30, 31, 2);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_last_B
  s_add_u32  s8,  s8,  288
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 288
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 576
  s_addc_u32 s35, s35, 0
  global_load_b64  v[24:25], v7, s[8:9]
  global_load_b32  v26,      v6, s[8:9]
  global_load_b32  v27,      v6, s[8:9] offset:8
  global_load_b64  v[28:29], v7, s[10:11]
  global_load_b32  v30,      v6, s[10:11]
  global_load_b32  v31,      v6, s[10:11] offset:8
  s_waitcnt vmcnt(6)
)ASM";
    emit_pq4_2_q8_row(s, 32, 34, 35, 1);
    emit_pq4_2_q8_row(s, 36, 38, 39, 2);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_last_A
  s_add_u32  s8,  s8,  288
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 288
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 576
  s_addc_u32 s35, s35, 0
  global_load_b64  v[32:33], v7, s[8:9]
  global_load_b32  v34,      v6, s[8:9]
  global_load_b32  v35,      v6, s[8:9] offset:8
  global_load_b64  v[36:37], v7, s[10:11]
  global_load_b32  v38,      v6, s[10:11]
  global_load_b32  v39,      v6, s[10:11] offset:8
  s_branch .Lp2idglu_lp

.Lp2idglu_last_A:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_2_q8_row(s, 24, 26, 27, 1);
    emit_pq4_2_q8_row(s, 28, 30, 31, 2);
    s += R"ASM(  s_add_u32  s8,  s8,  288
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 288
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 576
  s_addc_u32 s35, s35, 0
  s_branch .Lp2idglu_tail

.Lp2idglu_last_B:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_2_q8_row(s, 32, 34, 35, 1);
    emit_pq4_2_q8_row(s, 36, 38, 39, 2);
    s += R"ASM(  s_add_u32  s8,  s8,  288
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 288
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 576
  s_addc_u32 s35, s35, 0

.Lp2idglu_tail:
  s_cmp_eq_u32 s69, 0
  s_cbranch_scc1 .Lp2idglu_reduce
  v_and_b32_e32     v11, 1, v3
  v_lshlrev_b32_e32 v6,  2, v11
  v_lshlrev_b32_e32 v7,  6, v11
  v_lshlrev_b32_e32 v12, 3, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
  v_mul_lo_u32      v8,  v11, 144
  v_lshlrev_b32_e32 v9,  4, v4
  v_add_nc_u32_e32  v9,  v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  global_load_b64  v[24:25], v7, s[8:9]
  global_load_b32  v26,      v6, s[8:9]
  global_load_b32  v27,      v6, s[8:9] offset:8
  global_load_b64  v[28:29], v7, s[10:11]
  global_load_b32  v30,      v6, s[10:11]
  global_load_b32  v31,      v6, s[10:11] offset:8
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v41, 0
)ASM";
    emit_pq4_2_q8_row(s, 24, 26, 27, 40);
    emit_pq4_2_q8_row(s, 28, 30, 31, 41);
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  v_cndmask_b32_e32 v40, 0, v40, vcc_lo
  v_cndmask_b32_e32 v41, 0, v41, vcc_lo
  v_add_f32_e32 v1, v1, v40
  v_add_f32_e32 v2, v2, v41

.Lp2idglu_reduce:
)ASM";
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
  s_cbranch_execz .Lp2idglu_exit
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2idglu_silu
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lp2idglu_f16b
  global_load_b32 v32, v14, s[32:33]
  global_load_b32 v34, v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v34
  s_branch .Lp2idglu_silu
.Lp2idglu_f16b:
  global_load_u16 v32, v14, s[32:33]
  global_load_u16 v34, v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v34, v34
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v34
.Lp2idglu_silu:
  v_mul_f32_e32 v32, 0xbfb8aa3b, v1
  v_exp_f32_e32 v32, v32
  v_add_f32_e32 v32, 0x3f800000, v32
  v_rcp_f32_e32 v32, v32
  v_mul_f32_e32 v1, v1, v32
  v_mul_f32_e32 v1, v1, v2
  global_store_b32 v14, v1, s[30:31]
  s_branch .Lp2idglu_exit
.Lp2idglu_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lp2idglu_exit
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v1, 0
  global_store_b32 v14, v1, s[30:31]
.Lp2idglu_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 3c. mul_mat_id_w32_pq4_2_k512_r8_lds: ka_mul_mat_id_q4k_bias_se_t (wg=128, K=512, 32 rows/WG, lds=704 B)
//     Inline H_128*D FWHT overlapped with 3-pair DRAM prefetch; LDS 0..575=x_q8r[4], 576..703=LUT.
inline void append_mul_mat_id_w32_pq4_2_k512_r8_lds(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_pq4_2_k512_r8_lds
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 704
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(F32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_sb(2), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11(F32), nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; bias_va, seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; bias_nb1, seslot_nb0, seslot_nb1, n_se_flags
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2idk5", 0, 50, 51, 42, 576, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lp2idk5_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lp2idk5_nox:
  s_lshl_b32   s40, s29, 9
  s_add_u32    s34, s34, s40
  s_addc_u32   s35, s35, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v44, v2, s[34:35]
  global_load_b32 v45, v2, s[34:35] offset:128
  global_load_b32 v46, v2, s[34:35] offset:256
  global_load_b32 v47, v2, s[34:35] offset:384
  s_mul_i32       s41, s29, 144
  v_add_nc_u32_e32 v68, s41, v0

  s_lshl_b32   s28, s2,  5
  s_lshl_b32   s32, s29, 3
  s_add_u32    s28, s28, s32

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s24
  s_load_b32   s29, s[12:13], s32
  s_waitcnt    lgkmcnt(0)
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lp2idk5_zero
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lp2idk5_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lp2idk5_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lp2idk5_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lp2idk5_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lp2idk5_se_hit
  s_branch .Lp2idk5_base
.Lp2idk5_se_gen:
  s_mov_b32    s42, 0
.Lp2idk5_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lp2idk5_base
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lp2idk5_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lp2idk5_se_lp0

.Lp2idk5_se_hit:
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
  s_branch     .Lp2idk5_ptrs

.Lp2idk5_base:
  s_or_b32     s44, s48, s49
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2idk5_nobias
  s_mov_b32    s44, 1
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lp2idk5_f16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lp2idk5_boff_done
.Lp2idk5_f16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lp2idk5_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
.Lp2idk5_nobias:
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

.Lp2idk5_ptrs:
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
  v_lshlrev_b32_e32 v7,  3, v13
  v_lshrrev_b32_e32 v15, 1, v11
  v_and_b32_e32     v25, 1, v11
  v_mul_lo_u32      v69, v15, 144
  v_mul_lo_u32      v12, v12, s20
  v_add_nc_u32_e32  v69, v69, v12
  v_lshlrev_b32_e32 v70, 6, v25
  v_add_nc_u32_e32  v70, v69, v70
  v_lshlrev_b32_e32 v12, 4, v13
  v_add_nc_u32_e32  v70, v70, v12
  v_add_nc_u32_e32  v70, 16, v70
  v_lshlrev_b32_e32 v12, 2, v25
  v_add_nc_u32_e32  v69, v69, v12

  s_waitcnt vmcnt(0)
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idk5_skip_w1
  global_load_b128 v[26:29], v70, s[8:9]
  global_load_b32  v30,      v69, s[8:9]
  global_load_b32  v31,      v69, s[8:9] offset:8
  global_load_b128 v[32:35], v70, s[10:11]
  global_load_b32  v36,      v69, s[10:11]
  global_load_b32  v37,      v69, s[10:11] offset:8
  global_load_b128 v[38:41], v70, s[70:71]
  global_load_b32  v42,      v69, s[70:71]
  global_load_b32  v43,      v69, s[70:71] offset:8
.Lp2idk5_skip_w1:
)ASM";
    emit_pq4_2_fwht128_wave32(s, 44, 45, 46, 47, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
)ASM";
    emit_pq4_2_q8_store_lds(s, 44, 45, 46, 47, 68, 50, 42, 60);
    s += R"ASM(
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idk5_skip_w2
  global_load_b128 v[44:47], v70, s[72:73]
  global_load_b32  v48,      v69, s[72:73]
  global_load_b32  v49,      v69, s[72:73] offset:8
.Lp2idk5_skip_w2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idk5_exit

  v_mul_lo_u32      v8, v11, 144
  v_lshlrev_b32_e32 v9, 5,   v13
  v_add_nc_u32_e32  v9, v8,  v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(9)
)ASM";
    emit_pq4_2_q8_row32(s, 26, 30, 31, 1, 7, 576);
    s += "  s_waitcnt vmcnt(6)\n";
    emit_pq4_2_q8_row32(s, 32, 36, 37, 2, 7, 576);
    s += "  s_waitcnt vmcnt(3)\n";
    emit_pq4_2_q8_row32(s, 38, 42, 43, 3, 7, 576);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32(s, 44, 48, 49, 4, 7, 576);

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
  s_cbranch_execz .Lp2idk5_exit
  v_mov_b32_e32 v14, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lp2idk5_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lp2idk5_f16b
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
  s_branch .Lp2idk5_st
.Lp2idk5_f16b:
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
.Lp2idk5_st:
  global_store_b128 v14, v[32:35], s[30:31]
  global_store_b128 v14, v[36:39], s[30:31] offset:16
  s_branch .Lp2idk5_exit
.Lp2idk5_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lp2idk5_exit
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_branch .Lp2idk5_st
.Lp2idk5_exit:
  s_endpgm
.end_kernel
)ASM";
}

// ============================================================================
// Shared 1-wave (wg=32), 2-row x up-to-8-tokens PQ4_2 x Q8_PQ128R DP4A body.
// Uses VGPRs v0..v56 (.vgprs 64), SGPRs s0..s75 (.sgprs 80), LDS 0..127 (LUT).
// Expects: v0=lane(0..31), s[8:9]=row0_va, s[10:11]=row1_va, s[14:15]=dst_va(+r0*4),
//          s16=K_sb(K/256), s17=N, s26=dst_nb1, s27=dst_nb2(MoE), s28=r0, s29=count(1..8),
//          s[32:47]=x_ptr[0..7], s[48:55]=pairs[0..7](MoE).
// ============================================================================
inline void emit_pq4_2_q8_m8_body(std::string & s, const std::string & pfx, bool is_moe) {
    emit_pq4_2_init_lut_lds(s, pfx, 0, 47, 48, 58, 0, false);

    auto emit_load_x = [&](int buf_base, int tok) {
        const int sp = 32 + tok * 2;
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v23, s[%d:%d]\n"
            "  global_load_b32  v%d,      v22, s[%d:%d] offset:128\n",
            buf_base, buf_base + 3, sp, sp + 1,
            buf_base + 4, sp, sp + 1);
        s += b;
    };
    auto emit_load_w = [&]() {
        s +=
            "  global_load_b64 v[35:36], v21, s[8:9]\n"
            "  global_load_b32 v39,      v20, s[8:9]\n"
            "  global_load_b32 v45,      v20, s[8:9] offset:8\n"
            "  global_load_b64 v[40:41], v21, s[10:11]\n"
            "  global_load_b32 v44,      v20, s[10:11]\n"
            "  global_load_b32 v46,      v20, s[10:11] offset:8\n";
    };
    auto emit_unpack_w = [&]() {
        s +=
            "  v_lshrrev_b32_e32 v45, v19, v45\n"
            "  v_and_b32_e32     v45, 15,  v45\n"
            "  v_lshlrev_b32_e32 v45, 3,   v45\n"
            "  ds_load_b64       v[47:48], v45 offset:0\n"
            "  v_lshrrev_b32_e32 v46, v19, v46\n"
            "  v_and_b32_e32     v46, 15,  v46\n"
            "  v_lshlrev_b32_e32 v46, 3,   v46\n"
            "  ds_load_b64       v[49:50], v46 offset:0\n"
            "  v_lshrrev_b32_e32 v37, 4,   v35\n"
            "  v_and_b32_e32     v37, s60, v37\n"
            "  v_lshrrev_b32_e32 v38, 4,   v36\n"
            "  v_and_b32_e32     v38, s60, v38\n"
            "  v_and_b32_e32     v35, s60, v35\n"
            "  v_and_b32_e32     v36, s60, v36\n"
            "  v_lshrrev_b32_e32 v42, 4,   v40\n"
            "  v_and_b32_e32     v42, s60, v42\n"
            "  v_lshrrev_b32_e32 v43, 4,   v41\n"
            "  v_and_b32_e32     v43, s60, v43\n"
            "  v_and_b32_e32     v40, s60, v40\n"
            "  v_and_b32_e32     v41, s60, v41\n"
            "  s_waitcnt lgkmcnt(1)\n";
        emit_pq4_2_unpack_4w(s, 35, 47, 48, 61, 72, 35, 51, 52);
        emit_pq4_2_unpack_4w(s, 36, 47, 48, 61, 72, 36, 51, 52);
        emit_pq4_2_unpack_4w(s, 37, 47, 48, 61, 72, 37, 51, 52);
        emit_pq4_2_unpack_4w(s, 38, 47, 48, 61, 72, 38, 51, 52);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_pq4_2_unpack_4w(s, 40, 49, 50, 61, 72, 40, 51, 52);
        emit_pq4_2_unpack_4w(s, 41, 49, 50, 61, 72, 41, 51, 52);
        emit_pq4_2_unpack_4w(s, 42, 49, 50, 61, 72, 42, 51, 52);
        emit_pq4_2_unpack_4w(s, 43, 49, 50, 61, 72, 43, 51, 52);
    };
    auto emit_dot_tok = [&](int buf_base, int tok) {
        const int x0 = buf_base;
        const int xd = buf_base + 4;
        const int a0 = 1 + tok;
        const int a1 = 9 + tok;
        char b[1536];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v53, 0\n"
            "  v_mov_b32_e32 v54, 0\n"
            "  v_dot4_i32_iu8 v53, v35, v%d, v53 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v54, v40, v%d, v54 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v53, v36, v%d, v53 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v54, v41, v%d, v54 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v53, v37, v%d, v53 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v54, v42, v%d, v54 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v53, v38, v%d, v53 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v54, v43, v%d, v54 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v53, v53\n"
            "  v_cvt_f32_i32_e32 v54, v54\n"
            "  v_mul_f32_e32     v53, v53, v%d\n"
            "  v_mul_f32_e32     v54, v54, v%d\n"
            "  v_fmac_f32_e32    v%d, v53, v39\n"
            "  v_fmac_f32_e32    v%d, v54, v44\n",
            x0 + 0, x0 + 0, x0 + 1, x0 + 1, x0 + 2, x0 + 2, x0 + 3, x0 + 3,
            xd, xd, a0, a1);
        s += b;
    };
    auto emit_tok_loop = [&](const std::string & tag) {
        for (int t = 0; t < 8; ++t) {
            const int cur_buf = (t & 1) ? 30 : 25;
            const int nxt_buf = (t & 1) ? 25 : 30;
            if (t < 7) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_gt_u32 s29, %d\n"
                    "  s_cbranch_scc0 %s%s_w0_%d\n",
                    t + 1, pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_load_x(nxt_buf, t + 1);
                std::snprintf(tb, sizeof(tb),
                    "  s_waitcnt vmcnt(2)\n"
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
        "  v_mov_b32_e32     v24, 0\n"
        "  v_lshrrev_b32_e32 v17, 3, v0\n"         // half_id (0..3)
        "  v_and_b32_e32     v18, 7, v0\n"         // sub (0..7)
        "  v_lshlrev_b32_e32 v19, 2, v18\n"        // sub * 4
        "  v_lshrrev_b32_e32 v47, 1, v17\n"        // sb (0..1)
        "  v_and_b32_e32     v48, 1, v17\n"        // h (0..1)
        "  v_mul_lo_u32      v20, v47, 144\n"
        "  v_lshlrev_b32_e32 v49, 2, v48\n"
        "  v_add_nc_u32_e32  v20, v20, v49\n"      // d_off
        "  v_mul_lo_u32      v21, v47, 144\n"
        "  v_lshlrev_b32_e32 v49, 6, v48\n"
        "  v_add_nc_u32_e32  v21, v21, v49\n"
        "  v_lshlrev_b32_e32 v49, 3, v18\n"
        "  v_add_nc_u32_e32  v21, v21, v49\n"
        "  v_add_nc_u32_e32  v21, 16, v21\n"       // qs_off
        "  v_mul_lo_u32      v22, v17, 144\n"      // x_meta_off
        "  v_lshlrev_b32_e32 v23, 4, v18\n"
        "  v_add_nc_u32_e32  v23, v22, v23\n"      // x_off
        "  s_mov_b32 s60, 0x0f0f0f0f\n"
        "  s_mov_b32 s61, 0x07070707\n"
        "  s_mov_b32 s72, 0x01010101\n"
        "  s_lshr_b32 s56, s16, 1\n"               // n_pairs = K_sb / 2
        "  s_and_b32  s57, s16, 1\n"               // tail_sb = K_sb & 1
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    s += pfx + "lp:\n";
    emit_load_w();
    emit_load_x(25, 0);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_unpack_w();
    emit_tok_loop("m");
    s +=
        "  v_add_nc_u32_e32 v20, 288, v20\n"
        "  v_add_nc_u32_e32 v21, 288, v21\n"
        "  v_add_nc_u32_e32 v22, 576, v22\n"
        "  v_add_nc_u32_e32 v23, 576, v23\n"
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_gt_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "lp\n";

    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_lshr_b32 s58, s16, 1\n"
        "  s_lshl_b32 s58, s58, 1\n"               // base_sb = K_sb & ~1
        "  s_mul_i32  s59, s58, 144\n"             // base_sb * 144 (w byte off)
        "  s_mul_i32  s58, s58, 288\n"             // base_sb * 288 (x byte off)
        "  v_and_b32_e32     v48, 1, v17\n"        // h (0..1)
        "  v_lshlrev_b32_e32 v20, 2, v48\n"
        "  v_add_nc_u32_e32  v20, s59, v20\n"
        "  v_lshlrev_b32_e32 v21, 6, v48\n"
        "  v_lshlrev_b32_e32 v49, 3, v18\n"
        "  v_add_nc_u32_e32  v21, v21, v49\n"
        "  v_add_nc_u32_e32  v21, 16, v21\n"
        "  v_add_nc_u32_e32  v21, s59, v21\n"
        "  v_mul_lo_u32      v22, v48, 144\n"
        "  v_add_nc_u32_e32  v22, s58, v22\n"
        "  v_lshlrev_b32_e32 v23, 4, v18\n"
        "  v_add_nc_u32_e32  v23, v22, v23\n";
    emit_load_w();
    emit_load_x(25, 0);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_unpack_w();
    s +=
        "  v_cmp_gt_u32_e32 vcc_lo, 16, v0\n"
        "  v_cndmask_b32_e32 v39, 0, v39, vcc_lo\n"
        "  v_cndmask_b32_e32 v44, 0, v44, vcc_lo\n";
    emit_tok_loop("t");

    s += pfx + "reduce:\n";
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
                "  ds_swizzle_b32 v55, v%d offset:%s\n"
                "  ds_swizzle_b32 v56, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v55\n"
                "  v_add_f32_e32 v%d, v%d, v56\n",
                a0, kSw[st], a1, kSw[st], a0, a0, a1, a1);
            s += sb;
        }
        if (is_moe) {
            const int pr = 48 + t;
            char db[512];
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
        char stb[1024];
        std::snprintf(stb, sizeof(stb),
            "  v_mov_b32_e32 v55, v%d\n"
            "  v_mov_b32_e32 v56, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s66, vcc_lo\n"
            "  s_cbranch_execz %sst_dn_%d\n"
            "  s_add_u32 s64, s28, 1\n"
            "  s_cmp_lt_u32 s64, s17\n"
            "  s_cbranch_scc0 %sst1_%d\n"
            "  global_store_b64 v24, v[55:56], s[62:63]\n"
            "  s_branch %sst_dn_%d\n"
            "%sst1_%d:\n"
            "  global_store_b32 v24, v55, s[62:63]\n"
            "%sst_dn_%d:\n"
            "  s_mov_b32 exec_lo, s66\n",
            a0, a1, pfx.c_str(), t, pfx.c_str(), t, pfx.c_str(), t,
            pfx.c_str(), t, pfx.c_str(), t);
        s += stb;
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}

// 3d. mul_mat_w32_pq4_2_q8_m8: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=div_ceil(M,8), gz=B, K=K/256, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_m8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_m8
  .workgroup_id x y z
  .vgprs 64
  .sgprs 80
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, dst_nb1, M
  s_load_b128 s[68:71], s[0:1], 0x30      ; nb02, nb12, dst_nb2, r2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2m8_exit
  s_lshl_b32   s30, s3, 3
  s_cmp_ge_u32 s30, s23
  s_cbranch_scc1 .Lp2m8_exit
  s_sub_u32    s29, s23, s30
  s_min_u32    s29, s29, 8
  s_mov_b32    s26, s22

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lp2m8_noz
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
  s_cbranch_scc1 .Lp2m8_zdone
  s_mov_b32    s64, 0
  s_mov_b32    s65, s4
.Lp2m8_zdiv:
  s_cmp_ge_u32 s65, s71
  s_cbranch_scc0 .Lp2m8_zdone
  s_sub_u32    s65, s65, s71
  s_add_u32    s64, s64, 1
  s_branch .Lp2m8_zdiv
.Lp2m8_zdone:
  s_mul_i32    s62, s64, s68
  s_mul_hi_u32 s63, s64, s68
  s_add_u32    s8,  s8,  s62
  s_addc_u32   s9,  s9,  s63
.Lp2m8_noz:

  s_mul_i32    s62, s30, s26
  s_mul_hi_u32 s63, s30, s26
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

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
            "  s_cbranch_scc0 .Lp2m8_xc_%d\n"
            "  s_add_u32    s%d, s%d, s21\n"
            "  s_addc_u32   s%d, s%d, 0\n"
            "  s_branch .Lp2m8_xd_%d\n"
            ".Lp2m8_xc_%d:\n"
            "  s_mov_b32 s%d, s32\n"
            "  s_mov_b32 s%d, s33\n"
            ".Lp2m8_xd_%d:\n",
            t, t, sp, sp - 2, sp + 1, sp - 1, t, t, sp, sp + 1, t);
        s += xb;
    }
    s += R"ASM(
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
    emit_pq4_2_q8_m8_body(s, ".Lp2m8_", false);
}

// 3e. mul_mat_qkv4_pq4_2_q8_m8: ka_mul_mat_qkv4_m8_t (wg=32, gx=g0+g1+g2+g3, gy=div_ceil(M,8), K_blk=K/256, lds=128 B)
inline void append_mul_mat_qkv4_pq4_2_q8_m8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv4_pq4_2_q8_m8
  .workgroup_id x y
  .vgprs 64
  .sgprs 80
  .lds 128
  .kernarg_size 128
  .max_workgroup_size 32
  .arg by_value 0 128

  s_load_b128 s[4:7],   s[0:1], 0x00
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
  s_load_b128 s[52:55], s[0:1], 0x50
  s_load_b128 s[56:59], s[0:1], 0x60
  s_load_b64  s[60:61], s[0:1], 0x70
  s_waitcnt lgkmcnt(0)

  s_add_u32  s64, s23, 1
  s_lshr_b32 s64, s64, 1
  s_add_u32  s65, s52, 1
  s_lshr_b32 s65, s65, 1
  s_add_u32  s65, s64, s65
  s_add_u32  s66, s53, 1
  s_lshr_b32 s66, s66, 1
  s_add_u32  s66, s65, s66

  s_cmp_lt_u32 s2, s64
  s_cbranch_scc1 .Lp2qkv4m8_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lp2qkv4m8_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lp2qkv4m8_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s26,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lp2qkv4m8_go
.Lp2qkv4m8_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s26,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv4m8_go
.Lp2qkv4m8_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s26,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lp2qkv4m8_go
.Lp2qkv4m8_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s26,      s60
  s_sub_u32  s28,      s2, s65

.Lp2qkv4m8_go:
  s_mov_b32    s16, s22
  s_mov_b32    s20, s55
  s_mov_b32    s21, s56
  s_mov_b32    s23, s57
  s_lshl_b32   s28, s28, 1
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv4m8_exit
  s_lshl_b32   s30, s3, 3
  s_cmp_ge_u32 s30, s23
  s_cbranch_scc1 .Lp2qkv4m8_exit
  s_sub_u32    s29, s23, s30
  s_min_u32    s29, s29, 8

  s_mul_i32    s62, s30, s26
  s_mul_hi_u32 s63, s30, s26
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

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
            "  s_cbranch_scc0 .Lp2qkv4m8_xc_%d\n"
            "  s_add_u32    s%d, s%d, s21\n"
            "  s_addc_u32   s%d, s%d, 0\n"
            "  s_branch .Lp2qkv4m8_xd_%d\n"
            ".Lp2qkv4m8_xc_%d:\n"
            "  s_mov_b32 s%d, s32\n"
            "  s_mov_b32 s%d, s33\n"
            ".Lp2qkv4m8_xd_%d:\n",
            t, t, sp, sp - 2, sp + 1, sp - 1, t, t, sp, sp + 1, t);
        s += xb;
    }
    s += R"ASM(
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
    emit_pq4_2_q8_m8_body(s, ".Lp2qkv4m8_", false);
}

// 3f. mul_mat_id_t8_pq4_2_q8: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks8, K=K/256, lds=128 B)
inline void append_mul_mat_id_t8_pq4_2_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_t8_pq4_2_q8
  .workgroup_id x y z
  .vgprs 64
  .sgprs 80
  .lds 128
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idt8_exit

  s_mul_i32    s62, s4, 40
  s_mul_hi_u32 s63, s4, 40
  s_add_u32    s12, s12, s62
  s_addc_u32   s13, s13, s63
  s_load_b64   s[30:31], s[12:13], 0x0
  s_load_b128  s[48:51], s[12:13], 0x8
  s_load_b128  s[52:55], s[12:13], 0x18
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lp2idt8_exit
  s_min_u32    s29, s31, 8

  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  s_cmp_ge_u32 s30, s18
  s_cbranch_scc0 .Lp2idt8_exp_ok
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v55, 0
  v_mov_b32_e32 v56, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s66, vcc_lo
  s_cbranch_execz .Lp2idt8_exit
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int pr = 48 + t;
        char zb[512];
        if (t > 0) {
            std::snprintf(zb, sizeof(zb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lp2idt8_exit\n", t);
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
            "  s_cbranch_scc0 .Lp2idt8_z1_%d\n"
            "  global_store_b64 v24, v[55:56], s[62:63]\n"
            "  s_branch .Lp2idt8_zd_%d\n"
            ".Lp2idt8_z1_%d:\n"
            "  global_store_b32 v24, v55, s[62:63]\n"
            ".Lp2idt8_zd_%d:\n",
            pr, pr, t, t, t, t);
        s += zb;
    }
    s += R"ASM(
  s_branch .Lp2idt8_exit
.Lp2idt8_exp_ok:
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2idt8_hasx
  s_mov_b32    s22, 0
.Lp2idt8_hasx:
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
                "  s_cbranch_scc0 .Lp2idt8_xc_%d\n"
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
                "  s_branch .Lp2idt8_xd_%d\n"
                ".Lp2idt8_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lp2idt8_xd_%d:\n",
                t, t, pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1, t, t, sp, sp + 1, t);
        }
        s += xb;
    }
    s += R"ASM(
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
    emit_pq4_2_q8_m8_body(s, ".Lp2idt8_", true);
}

// ============================================================================
// Shared 1-wave (wg=32), 2-row x up-to-16-tokens PQ4_2 x Q8_PQ128R DP4A body.
// Uses VGPRs v0..v70 (.vgprs 72), SGPRs s0..s79 (.sgprs 80), LDS 0..127 (LUT).
// ============================================================================
inline void emit_pq4_2_q8_m16_body(std::string & s, const std::string & pfx, bool is_moe) {
    emit_pq4_2_init_lut_lds(s, pfx, 0, 63, 64, 75, 0, false);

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
            "  global_load_b128 v[%d:%d], v39, s[32:33]\n"
            "  global_load_b32  v%d,      v38, s[32:33] offset:128\n",
            buf_base, buf_base + 3, buf_base + 4);
        s += b;
    };
    auto emit_load_w = [&]() {
        s +=
            "  global_load_b64 v[51:52], v37, s[8:9]\n"
            "  global_load_b32 v55,      v36, s[8:9]\n"
            "  global_load_b32 v61,      v36, s[8:9] offset:8\n"
            "  global_load_b64 v[56:57], v37, s[10:11]\n"
            "  global_load_b32 v60,      v36, s[10:11]\n"
            "  global_load_b32 v62,      v36, s[10:11] offset:8\n";
    };
    auto emit_unpack_w = [&]() {
        s +=
            "  v_lshrrev_b32_e32 v61, v35, v61\n"
            "  v_and_b32_e32     v61, 15,  v61\n"
            "  v_lshlrev_b32_e32 v61, 3,   v61\n"
            "  ds_load_b64       v[63:64], v61 offset:0\n"
            "  v_lshrrev_b32_e32 v62, v35, v62\n"
            "  v_and_b32_e32     v62, 15,  v62\n"
            "  v_lshlrev_b32_e32 v62, 3,   v62\n"
            "  ds_load_b64       v[65:66], v62 offset:0\n"
            "  v_lshrrev_b32_e32 v53, 4,   v51\n"
            "  v_and_b32_e32     v53, s74, v53\n"
            "  v_lshrrev_b32_e32 v54, 4,   v52\n"
            "  v_and_b32_e32     v54, s74, v54\n"
            "  v_and_b32_e32     v51, s74, v51\n"
            "  v_and_b32_e32     v52, s74, v52\n"
            "  v_lshrrev_b32_e32 v58, 4,   v56\n"
            "  v_and_b32_e32     v58, s74, v58\n"
            "  v_lshrrev_b32_e32 v59, 4,   v57\n"
            "  v_and_b32_e32     v59, s74, v59\n"
            "  v_and_b32_e32     v56, s74, v56\n"
            "  v_and_b32_e32     v57, s74, v57\n"
            "  s_waitcnt lgkmcnt(1)\n";
        emit_pq4_2_unpack_4w(s, 51, 63, 64, 73, 77, 51, 67, 68);
        emit_pq4_2_unpack_4w(s, 52, 63, 64, 73, 77, 52, 67, 68);
        emit_pq4_2_unpack_4w(s, 53, 63, 64, 73, 77, 53, 67, 68);
        emit_pq4_2_unpack_4w(s, 54, 63, 64, 73, 77, 54, 67, 68);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_pq4_2_unpack_4w(s, 56, 65, 66, 73, 77, 56, 67, 68);
        emit_pq4_2_unpack_4w(s, 57, 65, 66, 73, 77, 57, 67, 68);
        emit_pq4_2_unpack_4w(s, 58, 65, 66, 73, 77, 58, 67, 68);
        emit_pq4_2_unpack_4w(s, 59, 65, 66, 73, 77, 59, 67, 68);
    };
    auto emit_dot_tok = [&](int buf_base, int tok) {
        const int x0 = buf_base;
        const int xd = buf_base + 4;
        const int a0 = 1 + tok;
        const int a1 = 17 + tok;
        char b[1536];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v69, 0\n"
            "  v_mov_b32_e32 v70, 0\n"
            "  v_dot4_i32_iu8 v69, v51, v%d, v69 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v70, v56, v%d, v70 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v69, v52, v%d, v69 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v70, v57, v%d, v70 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v69, v53, v%d, v69 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v70, v58, v%d, v70 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v69, v54, v%d, v69 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v70, v59, v%d, v70 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v69, v69\n"
            "  v_cvt_f32_i32_e32 v70, v70\n"
            "  v_mul_f32_e32     v69, v69, v%d\n"
            "  v_mul_f32_e32     v70, v70, v%d\n"
            "  v_fmac_f32_e32    v%d, v69, v55\n"
            "  v_fmac_f32_e32    v%d, v70, v60\n",
            x0 + 0, x0 + 0, x0 + 1, x0 + 1, x0 + 2, x0 + 2, x0 + 3, x0 + 3,
            xd, xd, a0, a1);
        s += b;
    };
    auto emit_tok_loop = [&](const std::string & tag) {
        for (int t = 0; t < 16; ++t) {
            const int cur_buf = (t & 1) ? 46 : 41;
            const int nxt_buf = (t & 1) ? 41 : 46;
            if (t < 15) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_gt_u32 s29, %d\n"
                    "  s_cbranch_scc0 %s%s_w0_%d\n",
                    t + 1, pfx.c_str(), tag.c_str(), t);
                s += tb;
                emit_load_x(nxt_buf, t + 1);
                std::snprintf(tb, sizeof(tb),
                    "  s_waitcnt vmcnt(2)\n"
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
        "  v_mov_b32_e32     v40, 0\n"
        "  v_lshrrev_b32_e32 v33, 3, v0\n"
        "  v_and_b32_e32     v34, 7, v0\n"
        "  v_lshlrev_b32_e32 v35, 2, v34\n"
        "  v_lshrrev_b32_e32 v63, 1, v33\n"
        "  v_and_b32_e32     v64, 1, v33\n"
        "  v_mul_lo_u32      v36, v63, 144\n"
        "  v_lshlrev_b32_e32 v65, 2, v64\n"
        "  v_add_nc_u32_e32  v36, v36, v65\n"
        "  v_mul_lo_u32      v37, v63, 144\n"
        "  v_lshlrev_b32_e32 v65, 6, v64\n"
        "  v_add_nc_u32_e32  v37, v37, v65\n"
        "  v_lshlrev_b32_e32 v65, 3, v34\n"
        "  v_add_nc_u32_e32  v37, v37, v65\n"
        "  v_add_nc_u32_e32  v37, 16, v37\n"
        "  v_mul_lo_u32      v38, v33, 144\n"
        "  v_lshlrev_b32_e32 v39, 4, v34\n"
        "  v_add_nc_u32_e32  v39, v38, v39\n"
        "  s_mov_b32 s73, 0x07070707\n"
        "  s_mov_b32 s74, 0x0f0f0f0f\n"
        "  s_mov_b32 s77, 0x01010101\n"
        "  s_lshr_b32 s70, s16, 1\n"
        "  s_and_b32  s71, s16, 1\n"
        "  s_cmp_eq_u32 s70, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    s += pfx + "lp:\n";
    emit_load_w();
    emit_load_x(41, 0);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_unpack_w();
    emit_tok_loop("m");
    s +=
        "  v_add_nc_u32_e32 v36, 288, v36\n"
        "  v_add_nc_u32_e32 v37, 288, v37\n"
        "  v_add_nc_u32_e32 v38, 576, v38\n"
        "  v_add_nc_u32_e32 v39, 576, v39\n"
        "  s_sub_u32 s70, s70, 1\n"
        "  s_cmp_gt_u32 s70, 0\n"
        "  s_cbranch_scc1 " + pfx + "lp\n";

    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s71, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_lshr_b32 s72, s16, 1\n"
        "  s_lshl_b32 s72, s72, 1\n"
        "  s_mul_i32  s75, s72, 144\n"
        "  s_mul_i32  s72, s72, 288\n"
        "  v_and_b32_e32     v64, 1, v33\n"
        "  v_lshlrev_b32_e32 v36, 2, v64\n"
        "  v_add_nc_u32_e32  v36, s75, v36\n"
        "  v_lshlrev_b32_e32 v37, 6, v64\n"
        "  v_lshlrev_b32_e32 v65, 3, v34\n"
        "  v_add_nc_u32_e32  v37, v37, v65\n"
        "  v_add_nc_u32_e32  v37, 16, v37\n"
        "  v_add_nc_u32_e32  v37, s75, v37\n"
        "  v_mul_lo_u32      v38, v64, 144\n"
        "  v_add_nc_u32_e32  v38, s72, v38\n"
        "  v_lshlrev_b32_e32 v39, 4, v34\n"
        "  v_add_nc_u32_e32  v39, v38, v39\n";
    emit_load_w();
    emit_load_x(41, 0);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_unpack_w();
    s +=
        "  v_cmp_gt_u32_e32 vcc_lo, 16, v0\n"
        "  v_cndmask_b32_e32 v55, 0, v55, vcc_lo\n"
        "  v_cndmask_b32_e32 v60, 0, v60, vcc_lo\n";
    emit_tok_loop("t");

    s += pfx + "reduce:\n";
    static const char * kSw[5] = { "0x201f", "0x101f", "0x081f", "0x041f", "0x401f" };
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
        for (int st = 0; st < 5; ++st) {
            char sb[256];
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v69, v%d offset:%s\n"
                "  ds_swizzle_b32 v70, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v69\n"
                "  v_add_f32_e32 v%d, v%d, v70\n",
                a0, kSw[st], a1, kSw[st], a0, a0, a1, a1);
            s += sb;
        }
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
            "  v_mov_b32_e32 v69, v%d\n"
            "  v_mov_b32_e32 v70, v%d\n"
            "  global_store_b64 v40, v[69:70], s[66:67]\n"
            "  s_branch %sst_dn_%d\n"
            "%sst_1_%d:\n"
            "  global_store_b32 v40, v%d, s[66:67]\n"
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

// 3g. mul_mat_w32_pq4_2_q8_m16: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=div_ceil(M,16), gz=B, K=K/256, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_m16(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_m16
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  s_load_b128 s[68:71], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2m16_exit
  s_lshl_b32   s30, s3, 4
  s_cmp_ge_u32 s30, s23
  s_cbranch_scc1 .Lp2m16_exit
  s_sub_u32    s29, s23, s30
  s_min_u32    s29, s29, 16
  s_mov_b32    s26, s22

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lp2m16_noz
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
  s_cbranch_scc1 .Lp2m16_zdone
  s_mov_b32    s64, 0
  s_mov_b32    s65, s4
.Lp2m16_zdiv:
  s_cmp_ge_u32 s65, s71
  s_cbranch_scc0 .Lp2m16_zdone
  s_sub_u32    s65, s65, s71
  s_add_u32    s64, s64, 1
  s_branch .Lp2m16_zdiv
.Lp2m16_zdone:
  s_mul_i32    s66, s64, s68
  s_mul_hi_u32 s67, s64, s68
  s_add_u32    s8,  s8,  s66
  s_addc_u32   s9,  s9,  s67
.Lp2m16_noz:

  s_mul_i32    s64, s30, s26
  s_mul_hi_u32 s65, s30, s26
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65
  s_lshl_b32   s64, s28, 2
  s_lshr_b32   s65, s28, 30
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65

  s_mul_i32    s64, s30, s21
  s_mul_hi_u32 s65, s30, s21
  s_add_u32    s34, s10, s64
  s_addc_u32   s35, s11, s65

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
    emit_pq4_2_q8_m16_body(s, ".Lp2m16_", false);
}

// 3h. mul_mat_id_t16_pq4_2_q8: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks16, K=K/256, lds=128 B)
inline void append_mul_mat_id_t16_pq4_2_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_t16_pq4_2_q8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 128
  .kernarg_size 80
  .max_workgroup_size 32
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idt16_exit

  s_mul_i32    s64, s4, 72
  s_mul_hi_u32 s65, s4, 72
  s_add_u32    s12, s12, s64
  s_addc_u32   s13, s13, s65
  s_load_b64   s[30:31], s[12:13], 0x0
  s_load_b128  s[48:51], s[12:13], 0x8
  s_load_b128  s[52:55], s[12:13], 0x18
  s_load_b128  s[56:59], s[12:13], 0x28
  s_load_b128  s[60:63], s[12:13], 0x38
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lp2idt16_exit
  s_min_u32    s29, s31, 16

  s_lshl_b32   s64, s28, 2
  s_lshr_b32   s65, s28, 30
  s_add_u32    s14, s14, s64
  s_addc_u32   s15, s15, s65

  s_cmp_ge_u32 s30, s18
  s_cbranch_scc0 .Lp2idt16_exp_ok
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v69, 0
  v_mov_b32_e32 v70, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s75, vcc_lo
  s_cbranch_execz .Lp2idt16_exit
)ASM";
    for (int t = 0; t < 16; ++t) {
        const int pr = 48 + t;
        char zb[1024];
        if (t > 0) {
            std::snprintf(zb, sizeof(zb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lp2idt16_exit\n", t);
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
            "  s_cbranch_scc0 .Lp2idt16_z1_%d\n"
            "  global_store_b64 v40, v[69:70], s[66:67]\n"
            "  s_branch .Lp2idt16_zd_%d\n"
            ".Lp2idt16_z1_%d:\n"
            "  global_store_b32 v40, v69, s[66:67]\n"
            ".Lp2idt16_zd_%d:\n",
            pr, pr, t, t, t, t);
        s += zb;
    }
    s += R"ASM(
  s_branch .Lp2idt16_exit
.Lp2idt16_exp_ok:
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2idt16_hasx
  s_mov_b32    s22, 0
.Lp2idt16_hasx:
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
    emit_pq4_2_q8_m16_body(s, ".Lp2idt16_", true);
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

    // Unpack 4 contiguous 16-elem micro-blocks (64 weights) via LDS LUT into 4 contiguous ds_store_b128 stores.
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
// Persistent VGPRs (preserved across loop iterations):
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

    // FP32 epilogue: d0, d1 in v[64:65]; dx[0..15] in v[96:111] (v80..v95 untouched)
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

// 10. mul_mat_qkv4_wmma_64x32_pq4_2_iu8: ka_mul_mat_qkv4_m8_t (wg=128, GFX11 & GFX12, optional Split-K, lds=14592 B)
inline void append_mul_mat_qkv4_wmma_64x32_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_wmma_64x32_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 96
  .sgprs 80
  .lds 14592
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_mov_b32     s67, s4                   ; save wg_z (k_split)
  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[4:7],   s[0:1], 0x00      ; wq, wk
  s_load_b128 s[8:11],  s[0:1], 0x10      ; wvc, wvd
  s_load_b128 s[12:15], s[0:1], 0x20      ; x(q8_pq128r), dstq
  s_load_b128 s[16:19], s[0:1], 0x30      ; dstk, dstvc
  s_load_b128 s[20:23], s[0:1], 0x40      ; dstvd, K_blk|(k_per_split<<16), nq
  s_load_b128 s[52:55], s[0:1], 0x50      ; nk, nvc, nvd, nb01
  s_load_b128 s[56:59], s[0:1], 0x60      ; nb11, M, dstq_nb1, dstk_nb1
  s_load_b64  s[60:61], s[0:1], 0x70      ; dstvc_nb1, dstvd_nb1
  s_waitcnt lgkmcnt(0)

  s_add_u32  s64, s23, 63
  s_lshr_b32 s64, s64, 6
  s_add_u32  s65, s52, 63
  s_lshr_b32 s65, s65, 6
  s_add_u32  s65, s64, s65
  s_add_u32  s66, s53, 63
  s_lshr_b32 s66, s66, 6
  s_add_u32  s66, s65, s66

  s_cmp_lt_u32 s2, s64
  s_cbranch_scc1 .Lp2qkv64_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lp2qkv64_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lp2qkv64_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s27,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lp2qkv64_go
.Lp2qkv64_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s27,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv64_go
.Lp2qkv64_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s27,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lp2qkv64_go
.Lp2qkv64_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s27,      s60
  s_sub_u32  s28,      s2, s65

.Lp2qkv64_go:
  s_mov_b64    s[10:11], s[12:13]
  s_lshr_b32   s68, s22, 16               ; k_per_split
  s_and_b32    s49, s22, 0xffff           ; K_blk (K / 128)
  s_mov_b32    s20, s55
  s_mov_b32    s23, s56
  s_mov_b32    s19, s57
  s_lshl_b32   s28, s28, 6
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv64_exit

  s_lshl_b32   s46, s3, 5
  s_cmp_ge_u32 s46, s19
  s_cbranch_scc1 .Lp2qkv64_exit
  s_sub_u32    s47, s19, s46
  s_min_u32    s47, s47, 32

  s_mov_b32    s48, 0
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2qkv64_kset
  s_mul_i32    s48, s67, s68
  s_cmp_ge_u32 s48, s49
  s_cbranch_scc1 .Lp2qkv64_exit
  s_add_u32    s50, s48, s68
  s_min_u32    s49, s49, s50
.Lp2qkv64_kset:
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2qkv64", 56, 32, 33, 50, 14208, true);
    s += R"ASM(
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s58, 0x01010101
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

  v_add_nc_u32_e32  v36, s46, v32
  v_mul_lo_u32      v38, v36, s23
  v_mul_hi_u32      v39, v36, s23
  v_add_co_u32      v59, vcc_lo, s10, v38
  v_add_co_ci_u32_e32 v60, vcc_lo, s11, v39, vcc_lo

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
    emit_pq4_2_iu8_64x32_kloop(s, ".Lp2qkv64", ".Lp2qkv64_store", is_gfx12);
    s += R"ASM(.Lp2qkv64_store:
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
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2qkv64_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lp2qkv64_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc   = h * 8 + r;
            const int t_off = is_gfx12 ? (h * 16 + r) : (h * 16 + r * 2);
            char sbuf[1024];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lp2qkv64_st_sk_%d\n"
                "  v_add_nc_u32_e32 v45, s46, v43\n"
                "  v_mul_lo_u32     v47, v45, s27\n"
                "  v_mul_hi_u32     v48, v45, s27\n"
                "  v_add_co_u32     v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_add_co_u32     v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  s_cmp_eq_u32 s68, 0\n"
                "  s_cbranch_scc1 .Lp2qkv64_st_wr_%d\n"
                "  global_atomic_add_f32 v[49:50], v%d, off\n"
                "  s_branch .Lp2qkv64_st_sk_%d\n"
                ".Lp2qkv64_st_wr_%d:\n"
                "  global_store_b32 v[49:50], v%d, off\n"
                ".Lp2qkv64_st_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(.Lp2qkv64_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 11. mul_mat_qkv4_wmma_128x64_pq4_2_iu8: ka_mul_mat_qkv4_m8_t (wg=256, GFX11 & GFX12, optional Split-K, lds=28928 B)
inline void append_mul_mat_qkv4_wmma_128x64_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_wmma_128x64_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 128
  .sgprs 80
  .lds 28928
  .kernarg_size 128
  .max_workgroup_size 256
  .arg by_value 0 128

  s_mov_b32     s70, s4                   ; save wg_z (k_split)
  v_mov_b32_e32 v80, v0                   ; save tid (0..255)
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

  s_cmp_lt_u32 s2, s64
  s_cbranch_scc1 .Lp2qkv128_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lp2qkv128_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lp2qkv128_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s27,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lp2qkv128_go
.Lp2qkv128_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s27,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv128_go
.Lp2qkv128_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s27,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lp2qkv128_go
.Lp2qkv128_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s27,      s60
  s_sub_u32  s28,      s2, s65

.Lp2qkv128_go:
  s_mov_b64    s[10:11], s[12:13]
  s_lshr_b32   s71, s22, 16               ; k_per_split
  s_and_b32    s46, s22, 0xffff           ; K_blk (K / 128)
  s_mov_b32    s20, s55
  s_mov_b32    s23, s56
  s_mov_b32    s19, s57
  s_lshl_b32   s28, s28, 7
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv128_exit

  s_lshl_b32   s49, s3, 6
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lp2qkv128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 64

  s_mov_b32    s48, 0
  s_cmp_eq_u32 s71, 0
  s_cbranch_scc1 .Lp2qkv128_kset
  s_mul_i32    s48, s70, s71
  s_cmp_ge_u32 s48, s46
  s_cbranch_scc1 .Lp2qkv128_exit
  s_add_u32    s50, s48, s71
  s_min_u32    s46, s46, s50
.Lp2qkv128_kset:
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2qkv128", 80, 32, 33, 50, 28416, true);
    s += R"ASM(
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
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
  s_add_u32         s72, s49, s58         ; m_base_wave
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
         "  v_lshlrev_b32_e32 v94, 2,   v39\n";
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2qkv128", ".Lp2qkv128_store", is_gfx12);
    s += R"ASM(.Lp2qkv128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2qkv128_exit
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
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v97, %d, v95\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v97\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2qkv128_nh_sk_%d\n"
            "  v_lshlrev_b32_e32 v98, 2, v97\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lp2qkv128_nh_sk_%d\n",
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
                    "  s_cbranch_execz .Lp2qkv128_st_%d\n"
                    "  v_add_nc_u32_e32 v100, s72, v99\n"
                    "  v_mul_lo_u32     v101, v100, s27\n"
                    "  v_mul_hi_u32     v102, v100, s27\n"
                    "  v_add_co_u32     v103, vcc_lo, s14, v101\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo\n"
                    "  v_add_co_u32     v103, vcc_lo, v103, v98\n"
                    "  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo\n"
                    "  s_cmp_eq_u32 s71, 0\n"
                    "  s_cbranch_scc1 .Lp2qkv128_wr_%d\n"
                    "  global_atomic_add_f32 v[103:104], v%d, off\n"
                    "  s_branch .Lp2qkv128_st_%d\n"
                    ".Lp2qkv128_wr_%d:\n"
                    "  global_store_b32 v[103:104], v%d, off\n"
                    ".Lp2qkv128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc, acc, acc, acc, acc);
                s += sbuf;
            }
        }
        char nend[96];
        std::snprintf(nend, sizeof(nend),
            ".Lp2qkv128_nh_sk_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            nh);
        s += nend;
    }
    s += R"ASM(.Lp2qkv128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 12. hc_up_pre_wmma_128x64_pq4_2_iu8: ka_hc_up_pre_pq4_wmma_t (wg=256, GFX11 & GFX12, optional q8_pq128r emit, lds=28928 B)
inline void append_hc_up_pre_wmma_128x64_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel hc_up_pre_wmma_128x64_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 160
  .sgprs 80
  .lds 28928
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_va, lo_va(q8_pq128r)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_va, K, n_embd
  s_load_b128 s[20:23], s[0:1], 0x30      ; nt, w_nb1, lo_nb1, xn_nb1
  s_load_b128 s[24:27], s[0:1], 0x40      ; xn_nb2, dst_nb1, q8_nb1, scale
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7
  s_cmp_ge_u32 s28, s19
  s_cbranch_scc1 .Lp2hcu128_exit

  s_lshl_b32   s49, s4, 6
  s_cmp_ge_u32 s49, s20
  s_cbranch_scc1 .Lp2hcu128_exit
  s_sub_u32    s47, s20, s49
  s_min_u32    s47, s47, 64
)ASM";
    emit_pq4_2_init_lut_lds(s, ".Lp2hcu128", 80, 32, 33, 50, 28416, true);
    s += R"ASM(
  s_mov_b32  s56, 0x0f0f0f0f
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128

  s_mul_i32    s68, s19, s21
  s_mul_hi_u32 s69, s19, s21

  v_lshrrev_b32_e32 v32, 1, v80
  v_and_b32_e32     v33, 1, v80
  v_add_nc_u32_e32  v34, s28, v32
  v_cmp_gt_u32_e32  vcc_lo, s19, v34
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s64, vcc_lo
  s_and_b32         s61, s60, s64
  v_mul_lo_u32      v35, v34, s21
  v_mul_hi_u32      v36, v34, s21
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

  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s22
  v_mul_hi_u32      v37, v35, s22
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
  s_add_u32         s71, s49, s58         ; m_base_wave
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
         "  v_lshlrev_b32_e32 v94, 2,   v39\n";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", 128 + i);
        s += zb;
    }
    s += "  s_mov_b32 s70, 0\n"
         ".Lp2hcu128_sloop:\n";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2hcu128", ".Lp2hcu128_acc", is_gfx12);
    s += R"ASM(.Lp2hcu128_acc:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2hcu128_nexts
  s_mul_i32    s50, s70, s23
  s_mul_hi_u32 s51, s70, s23
  s_add_u32    s72, s12, s50
  s_addc_u32   s73, s13, s51

  v_and_b32_e32     v96, 15, v80
  v_lshrrev_b32_e32 v97, 5,  v80
  v_and_b32_e32     v97, 3,  v97
  v_lshlrev_b32_e32 v97, 5,  v97
  v_add_nc_u32_e32  v96, v97, v96
  v_add_nc_u32_e32  v97, s28, v96
  v_bfe_u32         v98, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v98, 3, v98\n";
    }
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v99, %d, v97\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s19, v99\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2hcu128_nh_sk_%d\n"
            "  v_lshlrev_b32_e32 v100, 2, v99\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lp2hcu128_nh_sk_%d\n",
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
                    "  s_cbranch_execz .Lp2hcu128_xld_%d_%d_%d\n"
                    "  v_add_nc_u32_e32 v102, s71, v101\n"
                    "  v_mul_lo_u32     v103, v102, s24\n"
                    "  v_mul_hi_u32     v104, v102, s24\n"
                    "  v_add_co_u32     v105, vcc_lo, s72, v103\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, s73, v104, vcc_lo\n"
                    "  v_add_co_u32     v105, vcc_lo, v105, v100\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                    "  global_load_b32  v%d, v[105:106], off\n"
                    ".Lp2hcu128_xld_%d_%d_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    32 + r, t_off, nh, mh, r, 32 + r, nh, mh, r);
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
                char fbuf[96];
                std::snprintf(fbuf, sizeof(fbuf),
                    "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                    128 + acc, 32 + r, acc);
                s += fbuf;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lp2hcu128_nh_sk_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += nend;
    }

    s += R"ASM(.Lp2hcu128_nexts:
  v_add_co_u32        v81, vcc_lo, s68, v81
  v_add_co_ci_u32_e32 v82, vcc_lo, s69, v82, vcc_lo
  s_add_u32           s70, s70, 1
  s_cmp_lt_u32        s70, 4
  s_cbranch_scc0      .Lp2hcu128_epi
  s_barrier
  s_branch            .Lp2hcu128_sloop

.Lp2hcu128_epi:
)ASM";
    for (int i = 0; i < 32; ++i) {
        char mb[64];
        std::snprintf(mb, sizeof(mb), "  v_mul_f32_e32 v%d, s27, v%d\n", 128 + i, 128 + i);
        s += mb;
    }
    s += R"ASM(  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2hcu128_q8chk
  v_and_b32_e32     v96, 15, v80
  v_lshrrev_b32_e32 v97, 5,  v80
  v_and_b32_e32     v97, 3,  v97
  v_lshlrev_b32_e32 v97, 5,  v97
  v_add_nc_u32_e32  v96, v97, v96
  v_add_nc_u32_e32  v97, s28, v96
  v_bfe_u32         v98, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v98, 3, v98\n";
    }
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v99, %d, v97\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s19, v99\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2hcu128_st_nh_%d\n"
            "  v_lshlrev_b32_e32 v100, 2, v99\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, 16\n"
                    "  s_cbranch_scc1 .Lp2hcu128_st_nh_%d\n",
                    nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc   = nh * 16 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sbuf[1024];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_add_nc_u32_e32 v101, %d, v98\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v101\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lp2hcu128_st_%d\n"
                    "  v_add_nc_u32_e32 v102, s71, v101\n"
                    "  v_mul_lo_u32     v103, v102, s25\n"
                    "  v_mul_hi_u32     v104, v102, s25\n"
                    "  v_add_co_u32     v105, vcc_lo, s14, v103\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                    "  v_add_co_u32     v105, vcc_lo, v105, v100\n"
                    "  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo\n"
                    "  global_store_b32 v[105:106], v%d, off\n"
                    ".Lp2hcu128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, 128 + acc, acc);
                s += sbuf;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lp2hcu128_st_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += nend;
    }

    s += R"ASM(.Lp2hcu128_q8chk:
  s_or_b32 s50, s16, s17
  s_cmp_eq_u32 s50, 0
  s_cbranch_scc1 .Lp2hcu128_exit

  s_barrier
  s_mul_i32    s50, s2, 144
  s_mul_hi_u32 s51, s2, 144
  s_add_u32    s16, s16, s50
  s_addc_u32   s17, s17, s51

  v_lshrrev_b32_e32 v99,  5,  v80
  v_readfirstlane_b32 s72, v99
  s_lshr_b32        s73, s72, 2
  v_and_b32_e32     v100, 31, v80
  v_lshlrev_b32_e32 v101, 2,  v100
  v_lshlrev_b32_e32 v102, 4,  v100
  v_and_b32_e32     v96, 15, v80
  v_and_b32_e32     v97, 3,  v99
  v_lshlrev_b32_e32 v97, 5,  v97
  v_add_nc_u32_e32  v96, v97, v96
  v_bfe_u32         v98, v80, 4, 1
)ASM";
    s += is_gfx12 ? "  v_lshlrev_b32_e32 v103, 12, v98\n"
                  : "  v_lshlrev_b32_e32 v103, 9, v98\n";
    s += R"ASM(  v_lshlrev_b32_e32 v104, 2, v96
  v_add_nc_u32_e32  v103, v103, v104
)ASM";
    for (int mhalf = 0; mhalf < 2; ++mhalf) {
        char mb[1024];
        std::snprintf(mb, sizeof(mb),
            "  s_cmp_eq_u32 s73, %d\n"
            "  s_cbranch_scc0 .Lp2hcu128_q8w_%d\n",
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
            ".Lp2hcu128_q8w_%d:\n"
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
                "  s_cbranch_scc0 .Lp2hcu128_q8r_%d_%d\n"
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
            emit_pq4_2_fwht128_q8_contig(s, 4, 5, 6, 7, 12, 101, 100, 76, 50);
            std::snprintf(mb, sizeof(mb), ".Lp2hcu128_q8r_%d_%d:\n", mhalf, tr);
            s += mb;
        }
        if (mhalf == 0) {
            s += "  s_barrier\n";
        }
    }
    s += R"ASM(.Lp2hcu128_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_pq4_2_kernels(std::string & s, bool is_gfx12 = false) {
    append_get_rows_pq4_2_f32(s);
    append_mul_mat_w32_pq4_2_q8_r2(s);
    append_mul_mat_w32_pq4_2_q8_r2_w1(s);
    append_mul_mat_qkv3_pq4_2_q8_r2(s);
    append_mul_mat_qkv4_pq4_2_q8_r2(s);
    append_mul_mat_glu_pq4_2_q8(s);
    append_mul_mat_vec1_pq4_2_q8(s);
    append_mul_mat_w32_pq4_2_k512_r4_lds(s);
    append_hc_up_gate_mean_pq4_2_q8(s);
    append_hc_up_gate_mean_pq4_2_q8_q8out(s);
    append_mul_mat_id_w32_pq4_2_q8_r2(s);
    append_mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2(s);
    append_mul_mat_id_w32_pq4_2_k512_r8_lds(s);
    append_mul_mat_w32_pq4_2_q8_m8(s);
    append_mul_mat_qkv4_pq4_2_q8_m8(s);
    append_mul_mat_id_t8_pq4_2_q8(s);
    append_mul_mat_w32_pq4_2_q8_m16(s);
    append_mul_mat_id_t16_pq4_2_q8(s);
    append_mul_mat_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_32x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_64x64_pq4_2_iu8(s, is_gfx12);
    append_hc_up_pre_wmma_128x64_pq4_2_iu8(s, is_gfx12);
}

} // namespace ggml_kiln
