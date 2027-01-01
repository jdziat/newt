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

// Parallel 4-wave LUT init (wg >= 128): waves 0..3 each write 2x ds_store_b128 (32 B) in parallel!
// Clobbers: v_a, v0..v0+3, s_tmp, s_tmp2, vcc_lo.
inline void emit_pq4_2_init_lut_lds_w4(std::string & s, const std::string & pfx,
                                       int v_tid, int v_a, int v0, int s_tmp, int s_tmp2,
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
    const char * p = pfx.c_str();
    char buf[768];
    std::snprintf(buf, sizeof(buf),
        "  v_and_b32_e32      v%d, 31, v%d\n"
        "  v_cmp_eq_u32_e32   vcc_lo, 0, v%d\n"
        "  s_and_saveexec_b32 s%d, vcc_lo\n"
        "  s_cbranch_execz    %s_lut_dn\n"
        "  v_lshrrev_b32_e32  v%d, 5, v%d\n"
        "  v_readfirstlane_b32 s%d, v%d\n"
        "  s_waitcnt_depctr   depctr_va_sdst(0)\n"
        "  s_cmp_lt_u32       s%d, 4\n"
        "  s_cbranch_scc0     %s_lut_dn\n"
        "  v_mov_b32_e32      v%d, 0\n"
        "  s_bitcmp1_b32      s%d, 1\n"
        "  s_cbranch_scc1     %s_lut_h1\n"
        "  s_bitcmp1_b32      s%d, 0\n"
        "  s_cbranch_scc1     %s_lut_w1\n",
        v_a, v_tid, v_a, s_tmp, p,
        v_a, v_tid, s_tmp2, v_a, s_tmp2, p, v_a,
        s_tmp2, p, s_tmp2, p);
    s += buf;
    auto emit_w = [&](int w, bool jump_dn) {
        for (int k = 0; k < 2; ++k) {
            const int g = w * 2 + k;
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
        if (jump_dn) {
            std::snprintf(buf, sizeof(buf), "  s_branch %s_lut_dn\n", p);
            s += buf;
        }
    };
    emit_w(0, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_w1:\n", p); s += buf;
    emit_w(1, true);
    std::snprintf(buf, sizeof(buf),
        "%s_lut_h1:\n"
        "  s_bitcmp1_b32 s%d, 0\n"
        "  s_cbranch_scc1 %s_lut_w3\n", p, s_tmp2, p);
    s += buf;
    emit_w(2, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_w3:\n", p); s += buf;
    emit_w(3, false);
    std::snprintf(buf, sizeof(buf),
        "%s_lut_dn:\n"
        "  s_mov_b32 exec_lo, s%d\n"
        "  s_waitcnt lgkmcnt(0)\n%s",
        p, s_tmp, need_barrier ? "  s_barrier\n" : "");
    s += buf;
}

// Parallel 8-wave LUT init (wg >= 256): waves 0..7 each write 1x ds_store_b128 (16 B) in parallel!
// Clobbers: v_a, v0..v0+3, s_tmp, s_tmp2, vcc_lo.
inline void emit_pq4_2_init_lut_lds_w8(std::string & s, const std::string & pfx,
                                       int v_tid, int v_a, int v0, int s_tmp, int s_tmp2,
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
    const char * p = pfx.c_str();
    char buf[768];
    std::snprintf(buf, sizeof(buf),
        "  v_and_b32_e32      v%d, 31, v%d\n"
        "  v_cmp_eq_u32_e32   vcc_lo, 0, v%d\n"
        "  s_and_saveexec_b32 s%d, vcc_lo\n"
        "  s_cbranch_execz    %s_lut_dn\n"
        "  v_lshrrev_b32_e32  v%d, 5, v%d\n"
        "  v_readfirstlane_b32 s%d, v%d\n"
        "  s_waitcnt_depctr   depctr_va_sdst(0)\n"
        "  s_cmp_lt_u32       s%d, 8\n"
        "  s_cbranch_scc0     %s_lut_dn\n"
        "  v_mov_b32_e32      v%d, 0\n"
        "  s_bitcmp1_b32      s%d, 2\n"
        "  s_cbranch_scc1     %s_lut_u4\n"
        "  s_bitcmp1_b32      s%d, 1\n"
        "  s_cbranch_scc1     %s_lut_u2\n"
        "  s_bitcmp1_b32      s%d, 0\n"
        "  s_cbranch_scc1     %s_lut_w1\n",
        v_a, v_tid, v_a, s_tmp, p,
        v_a, v_tid, s_tmp2, v_a, s_tmp2, p, v_a,
        s_tmp2, p, s_tmp2, p, s_tmp2, p);
    s += buf;
    auto emit_g = [&](int g, bool jump_dn) {
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  v_mov_b32_e32 v%d, 0x%08x\n"
            "  ds_store_b128 v%d, v[%d:%d] offset:%d\n%s",
            v0,     kLut[g * 4 + 0],
            v0 + 1, kLut[g * 4 + 1],
            v0 + 2, kLut[g * 4 + 2],
            v0 + 3, kLut[g * 4 + 3],
            v_a, v0, v0 + 3, lds_off + g * 16,
            jump_dn ? (std::string("  s_branch ") + p + "_lut_dn\n").c_str() : "");
        s += buf;
    };
    emit_g(0, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_w1:\n", p); s += buf;
    emit_g(1, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_u2:\n  s_bitcmp1_b32 s%d, 0\n  s_cbranch_scc1 %s_lut_w3\n", p, s_tmp2, p); s += buf;
    emit_g(2, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_w3:\n", p); s += buf;
    emit_g(3, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_u4:\n  s_bitcmp1_b32 s%d, 1\n  s_cbranch_scc1 %s_lut_u6\n  s_bitcmp1_b32 s%d, 0\n  s_cbranch_scc1 %s_lut_w5\n", p, s_tmp2, p, s_tmp2, p); s += buf;
    emit_g(4, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_w5:\n", p); s += buf;
    emit_g(5, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_u6:\n  s_bitcmp1_b32 s%d, 0\n  s_cbranch_scc1 %s_lut_w7\n", p, s_tmp2, p); s += buf;
    emit_g(6, true);
    std::snprintf(buf, sizeof(buf), "%s_lut_w7:\n", p); s += buf;
    emit_g(7, false);
    std::snprintf(buf, sizeof(buf),
        "%s_lut_dn:\n"
        "  s_mov_b32 exec_lo, s%d\n"
        "  s_waitcnt lgkmcnt(0)\n%s",
        p, s_tmp, need_barrier ? "  s_barrier\n" : "");
    s += buf;
}

// Carry-free full-rate SWAR unpack (low nibbles, 6 ops with v_xad_u32, zero pre-mask needed):
//   low 4 bits of each byte of v_q -> 4 signed int8_t in v_out.
// Uses s_m7=0x07070707, s_m1=0x01010101, s_ff00=0x0000FF00, v_lut0/v_lut1 (magnitudes >= 1).
// Clobbers: v_t0, v_t1 (must be distinct from v_q, v_lut0, v_lut1, v_out). v_out may equal v_q.
inline void emit_pq4_2_unpack_4w(std::string & s, int v_q, int v_lut0, int v_lut1,
                                 int s_m7, int s_m1, int s_ff00,
                                 int v_out, int v_t0, int v_t1) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n",
        v_t0, s_m7, v_q,
        v_t1, v_q,
        v_t1, s_m1, v_t1,
        v_out, v_lut1, v_lut0, v_t0,
        v_t0, s_ff00, v_t1,
        v_out, v_out, v_t0, v_t1);
    s += buf;
}

// Carry-free full-rate SWAR unpack (high nibbles, 7 ops with v_xad_u32, zero pre-mask, independent >>4 and >>7):
//   high 4 bits of each byte of v_q -> 4 signed int8_t in v_out (non-destructive on v_q).
inline void emit_pq4_2_unpack_4w_hi(std::string & s, int v_q, int v_lut0, int v_lut1,
                                    int s_m7, int s_m1, int s_ff00,
                                    int v_out, int v_t0, int v_t1) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n",
        v_t0, v_q,
        v_t1, v_q,
        v_t0, s_m7, v_t0,
        v_t1, s_m1, v_t1,
        v_out, v_lut1, v_lut0, v_t0,
        v_t0, s_ff00, v_t1,
        v_out, v_out, v_t0, v_t1);
    s += buf;
}

// 2-wide interleaved SWAR unpack of 16 weights (8 packed bytes in q_lo, q_hi -> 4 signed int8x4 words, 26 ops with v_xad_u32).
// Non-destructive on q_lo, q_hi; hides VALU RAW latency with 4 scratch VGPRs t0..t3.
inline void emit_pq4_2_unpack_16w(std::string & s, int q_lo, int q_hi, int lut0, int lut1,
                                  int s_m7, int s_m1, int s_ff00,
                                  int o0, int o1, int o2, int o3,
                                  int t0, int t1, int t2, int t3) {
    char buf[1536];
    std::snprintf(buf, sizeof(buf),
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n",
        t0, s_m7, q_lo, t2, s_m7, q_hi,
        t1, q_lo, t3, q_hi,
        t1, s_m1, t1, t3, s_m1, t3,
        o0, lut1, lut0, t0, o1, lut1, lut0, t2,
        t0, s_ff00, t1, t2, s_ff00, t3,
        o0, o0, t0, t1, o1, o1, t2, t3,
        t0, q_lo, t2, q_hi,
        t1, q_lo, t3, q_hi,
        t0, s_m7, t0, t2, s_m7, t2,
        t1, s_m1, t1, t3, s_m1, t3,
        o2, lut1, lut0, t0, o3, lut1, lut0, t2,
        t0, s_ff00, t1, t2, s_ff00, t3,
        o2, o2, t0, t1, o3, o3, t2, t3);
    s += buf;
}

// 2-wide interleaved SWAR unpack of 16 weights IN-PLACE (hi first into o2,o3 then lo into o0,o1; safe when o0==q_lo, o1==q_hi).
inline void emit_pq4_2_unpack_16w_inplace(std::string & s, int q_lo, int q_hi, int lut0, int lut1,
                                          int s_m7, int s_m1, int s_ff00,
                                          int o0, int o1, int o2, int o3,
                                          int t0, int t1, int t2, int t3) {
    char buf[1536];
    std::snprintf(buf, sizeof(buf),
        "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
        "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_and_b32_e32     v%d, s%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, v%d, v%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_perm_b32        v%d, 0, s%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n"
        "  v_xad_u32         v%d, v%d, v%d, v%d\n",
        t0, q_lo, t2, q_hi,
        t1, q_lo, t3, q_hi,
        t0, s_m7, t0, t2, s_m7, t2,
        t1, s_m1, t1, t3, s_m1, t3,
        o2, lut1, lut0, t0, o3, lut1, lut0, t2,
        t0, s_ff00, t1, t2, s_ff00, t3,
        o2, o2, t0, t1, o3, o3, t2, t3,
        t0, s_m7, q_lo, t2, s_m7, q_hi,
        t1, q_lo, t3, q_hi,
        t1, s_m1, t1, t3, s_m1, t3,
        o0, lut1, lut0, t0, o1, lut1, lut0, t2,
        t0, s_ff00, t1, t2, s_ff00, t3,
        o0, o0, t0, t1, o1, o1, t2, t3);
    s += buf;
}

// Full-rate shift-add * 144 = (v_src << 7) + (v_src << 4) (replaces quarter-rate v_mul_lo_u32).
inline void emit_pq4_2_mul144(std::string & s, int v_dst, int v_src, int v_tmp) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
        "  v_lshlrev_b32_e32 v%d, 4, v%d\n"
        "  v_lshlrev_b32_e32 v%d, 7, v%d\n"
        "  v_add_nc_u32_e32  v%d, v%d, v%d\n",
        v_tmp, v_src, v_dst, v_src, v_dst, v_dst, v_tmp);
    s += buf;
}

inline const char * pq4_2_nt_hint(bool is_gfx12) {
    static const bool gfx12_no_nt = (std::getenv("GGML_KILN_GFX12_NO_NT") != nullptr);
    return is_gfx12 ? (gfx12_no_nt ? "" : " th:TH_LOAD_NT") : " slc";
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
  s_mov_b32         s30, 0x0000ff00
  s_waitcnt vmcnt(0) lgkmcnt(0)

  ; Select low or high nibble per lane: shift = (lane & 2) << 1 (0 or 4)
  v_and_b32_e32     v11, 2, v0
  v_lshlrev_b32_e32 v11, 1, v11
  v_lshrrev_b32_e32 v13, v11, v13
)ASM";
    emit_pq4_2_unpack_4w(s, 13, 15, 16, 28, 29, 30, 17, 18, 19);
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
    static const char * kDpp[4] = {
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_xmask:4 row_mask:0xf bank_mask:0xf",
        "row_xmask:8 row_mask:0xf bank_mask:0xf",
    };
    for (int st = 0; st < 5; ++st) {
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32 v%d, %d, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n",
            t4, kStride[st], lane_reg, t4);
        s += buf;
        if (st < 4) {
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_dpp v%d, v%d %s\n"
                "  v_mov_b32_dpp v%d, v%d %s\n"
                "  v_mov_b32_dpp v%d, v%d %s\n"
                "  v_mov_b32_dpp v%d, v%d %s\n",
                t0, r0, kDpp[st], t1, r1, kDpp[st], t2, r2, kDpp[st], t3, r3, kDpp[st]);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n",
                t0, r0, kSw[st], t1, r1, kSw[st], t2, r2, kSw[st], t3, r3, kSw[st]);
        }
        s += buf;
        std::snprintf(buf, sizeof(buf),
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
        "  v_max_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_max_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_max_f32_dpp v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf\n"
        "  v_max_f32_dpp v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  v_mul_f32_e32 v%d, s%d, v%d\n"
        "  v_rcp_f32_e32 v%d, v%d\n"
        "  v_mul_f32_e32 v%d, s%d, v%d\n"
        "  v_cmp_lt_f32_e32 vcc_lo, 0, v%d\n"
        "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n",
        t0, sc0, r0, t0+1, sc0, r1, t0, t0, t0+1, t0+1, sc0, r2, t0, t0, t0+1, t0+1, sc0, r3, t0, t0, t0+1,
        t0, t0, t0,
        t0, t0, t0,
        t0, t0, t0,
        t0, t0, t0,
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
    static const char * kDpp[4] = {
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_xmask:4 row_mask:0xf bank_mask:0xf",
        "row_xmask:8 row_mask:0xf bank_mask:0xf",
    };
    for (int st = 0; st < 5; ++st) {
        std::snprintf(b, sizeof(b),
            "  v_and_b32_e32 v%d, %d, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n",
            t0+4, kStride[st], lane_reg, t0+4);
        s += b;
        if (st < 4) {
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
        "  v_max_f32_dpp v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf\n"
        "  v_max_f32_dpp v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf\n"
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
// Inputs: v[16:19]=16 contiguous int8 x_q8r bytes, v20=dx (FP32),
//         v[q0:q0+1]=8B qs, v[hdr0:hdr0+3]={d0,d1,sc0,sc1} in lanes 0 & 16, v5=sub*4,
//         s60=0x0000FF00, s61=0x07070707, s62=0x01010101. Clobbers v[48:56].
inline void emit_pq4_2_q8_row(std::string & s, int q0, int hdr0, int dst_acc, int lut_lds_off = 0) {
    char b[768];
    std::snprintf(b, sizeof(b),
        "  ds_swizzle_b32    v48, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v49, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v50, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v51, v%d offset:0x0010\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mov_b32         vcc_lo, 0xff00ff00\n"
        "  v_cndmask_b32_e32 v48, v48, v49, vcc_lo\n"
        "  v_cndmask_b32_e32 v49, v50, v51, vcc_lo\n"
        "  v_lshrrev_b32_e32 v50, v5, v49\n"
        "  v_and_b32_e32     v50, 15, v50\n"
        "  v_lshlrev_b32_e32 v50, 3,  v50\n"
        "  ds_load_b64       v[51:52], v50 offset:%d\n"
        "  v_mov_b32_e32     v53, 0\n"
        "  s_waitcnt lgkmcnt(0)\n",
        hdr0, hdr0 + 1, hdr0 + 2, hdr0 + 3, lut_lds_off);
    s += b;
    emit_pq4_2_unpack_4w(s, q0, 51, 52, 61, 62, 60, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v16, v53 neg_lo:[1,1,0]\n";
    emit_pq4_2_unpack_4w(s, q0 + 1, 51, 52, 61, 62, 60, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v17, v53 neg_lo:[1,1,0]\n";
    emit_pq4_2_unpack_4w_hi(s, q0, 51, 52, 61, 62, 60, 54, 55, 56);
    s += "  v_dot4_i32_iu8 v53, v54, v18, v53 neg_lo:[1,1,0]\n";
    emit_pq4_2_unpack_4w_hi(s, q0 + 1, 51, 52, 61, 62, 60, 54, 55, 56);
    std::snprintf(b, sizeof(b),
        "  v_dot4_i32_iu8    v53, v54, v19, v53 neg_lo:[1,1,0]\n"
        "  v_cvt_f32_i32_e32 v53, v53\n"
        "  v_mul_f32_e32     v53, v53, v20\n"
        "  v_fmac_f32_e32    v%d, v53, v48\n",
        dst_acc);
    s += b;
}

// Helper: paired 2-row dot product for 16 elements/lane (overlaps header swizzles + both LUT loads!).
// Inputs: v[16:19]=x_q8r, v20=dx, v[qA:qA+1]/v[hA:hA+3]=row0, v[qB:qB+1]/v[hB:hB+3]=row1, v5=sub*4,
//         s60=0x0000FF00, s61=0x07070707, s62=0x01010101. Clobbers v[48:62].
inline void emit_pq4_2_q8_row2(std::string & s, int qA, int hA, int accA,
                               int qB, int hB, int accB, int lut_lds_off = 0) {
    char b[1024];
    std::snprintf(b, sizeof(b),
        "  ds_swizzle_b32    v48, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v49, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v50, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v51, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v52, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v53, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v54, v%d offset:0x0010\n"
        "  ds_swizzle_b32    v55, v%d offset:0x0010\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mov_b32         vcc_lo, 0xff00ff00\n"
        "  v_cndmask_b32_e32 v48, v48, v49, vcc_lo\n"
        "  v_cndmask_b32_e32 v49, v50, v51, vcc_lo\n"
        "  v_cndmask_b32_e32 v52, v52, v53, vcc_lo\n"
        "  v_cndmask_b32_e32 v53, v54, v55, vcc_lo\n"
        "  v_lshrrev_b32_e32 v50, v5, v49\n"
        "  v_lshrrev_b32_e32 v51, v5, v53\n"
        "  v_and_b32_e32     v50, 15, v50\n"
        "  v_and_b32_e32     v51, 15, v51\n"
        "  v_lshlrev_b32_e32 v50, 3,  v50\n"
        "  v_lshlrev_b32_e32 v51, 3,  v51\n"
        "  ds_load_b64       v[54:55], v50 offset:%d\n"
        "  ds_load_b64       v[56:57], v51 offset:%d\n"
        "  v_mov_b32_e32     v58, 0\n"
        "  v_mov_b32_e32     v59, 0\n"
        "  s_waitcnt lgkmcnt(0)\n",
        hA, hA + 1, hA + 2, hA + 3,
        hB, hB + 1, hB + 2, hB + 3,
        lut_lds_off, lut_lds_off);
    s += b;
    auto emit_pair_lo = [&](int qa, int qb, int vx) {
        char pb[1024];
        std::snprintf(pb, sizeof(pb),
            "  v_and_b32_e32     v61, s61, v%d\n"
            "  v_and_b32_e32     v49, s61, v%d\n"
            "  v_lshrrev_b32_e32 v62, 3,   v%d\n"
            "  v_lshrrev_b32_e32 v50, 3,   v%d\n"
            "  v_and_b32_e32     v62, s62, v62\n"
            "  v_and_b32_e32     v50, s62, v50\n"
            "  v_perm_b32        v60, v55, v54, v61\n"
            "  v_perm_b32        v53, v57, v56, v49\n"
            "  v_perm_b32        v61, 0,   s60, v62\n"
            "  v_perm_b32        v49, 0,   s60, v50\n"
            "  v_xad_u32         v60, v60, v61, v62\n"
            "  v_xad_u32         v53, v53, v49, v50\n"
            "  v_dot4_i32_iu8    v58, v60, v%d, v58 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v59, v53, v%d, v59 neg_lo:[1,1,0]\n",
            qa, qb, qa, qb, vx, vx);
        s += pb;
    };
    auto emit_pair_hi = [&](int qa, int qb, int vx) {
        char pb[1024];
        std::snprintf(pb, sizeof(pb),
            "  v_lshrrev_b32_e32 v61, 4,   v%d\n"
            "  v_lshrrev_b32_e32 v49, 4,   v%d\n"
            "  v_lshrrev_b32_e32 v62, 7,   v%d\n"
            "  v_lshrrev_b32_e32 v50, 7,   v%d\n"
            "  v_and_b32_e32     v61, s61, v61\n"
            "  v_and_b32_e32     v49, s61, v49\n"
            "  v_and_b32_e32     v62, s62, v62\n"
            "  v_and_b32_e32     v50, s62, v50\n"
            "  v_perm_b32        v60, v55, v54, v61\n"
            "  v_perm_b32        v53, v57, v56, v49\n"
            "  v_perm_b32        v61, 0,   s60, v62\n"
            "  v_perm_b32        v49, 0,   s60, v50\n"
            "  v_xad_u32         v60, v60, v61, v62\n"
            "  v_xad_u32         v53, v53, v49, v50\n"
            "  v_dot4_i32_iu8    v58, v60, v%d, v58 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v59, v53, v%d, v59 neg_lo:[1,1,0]\n",
            qa, qb, qa, qb, vx, vx);
        s += pb;
    };
    emit_pair_lo(qA,     qB,     16);
    emit_pair_lo(qA + 1, qB + 1, 17);
    emit_pair_hi(qA,     qB,     18);
    emit_pair_hi(qA + 1, qB + 1, 19);
    std::snprintf(b, sizeof(b),
        "  v_cvt_f32_i32_e32 v58, v58\n"
        "  v_cvt_f32_i32_e32 v59, v59\n"
        "  v_mul_f32_e32     v58, v58, v20\n"
        "  v_mul_f32_e32     v59, v59, v20\n"
        "  v_fmac_f32_e32    v%d, v58, v48\n"
        "  v_fmac_f32_e32    v%d, v59, v52\n",
        accA, accB);
    s += b;
}

// Helper: 1-row dot product for 32 elements (2 adjacent micro-blocks/lane in the same half).
// Inputs: v[16:19]=sub0 x_q8r, v[20:23]=sub1 x_q8r, v24=dx (FP32),
//         v[q0:q0+3]=16 contiguous qs bytes, v[hdr0:hdr0+3]={d0,d1,sc0,sc1} in lanes 0,8,16,24,
//         v[v_sh8]=sub_pair*8 (0,8,16,24), s[s_ff00]=0x0000FF00, s[s_m07]=0x07070707, s[s_m01]=0x01010101.
// Clobbers v[t0..t0+9] (10 VGPRs) plus optional v[sa], v[sb] (if >= 0, enables 2-wide v_xad_u32 saving 16 VALU ops).
inline void emit_pq4_2_q8_row32(std::string & s, int q0, int hdr0, int dst_acc,
                                int v_sh8, int lut_lds_off, int t0 = 58,
                                int s_ff00 = 60, int s_m07 = 61, int s_m01 = 62,
                                int sa = -1, int sb = -1) {
    char b[1280];
    std::snprintf(b, sizeof(b),
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mov_b32         vcc_lo, 0xf0f0f0f0\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_lshrrev_b32_e32 v%d, v%d, v%d\n"
        "  v_and_b32_e32     v%d, 15, v%d\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  v_bfe_u32         v%d, v%d, 4, 4\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  v_mov_b32_e32     v%d, 0\n",
        t0, hdr0, t0 + 1, hdr0 + 1, t0 + 2, hdr0 + 2, t0 + 3, hdr0 + 3,
        t0 + 8, t0, t0 + 1,
        t0 + 9, t0 + 2, t0 + 3,
        t0, v_sh8, t0 + 9,
        t0 + 1, t0,
        t0 + 1, t0 + 1,
        t0 + 2, t0 + 3, t0 + 1, lut_lds_off,
        t0 + 1, t0,
        t0 + 1, t0 + 1,
        t0 + 4, t0 + 5, t0 + 1, lut_lds_off,
        t0);
    s += b;
    auto emit_pair_dot = [&](int qA, int qB, int lut0, int lut1, int xA, int xB, bool is_hi, bool pre_wait_lgkm0 = false) {
        const int dA = t0 + 1, dB = t0 + 9, ta = t0 + 6, tb = t0 + 7;
        char pb[1280];
        if (sa >= 0 && sb >= 0) {
            if (!is_hi) {
                std::snprintf(pb, sizeof(pb),
                    "  v_and_b32_e32     v%d, s%d, v%d\n"
                    "  v_and_b32_e32     v%d, s%d, v%d\n"
                    "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
                    "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
                    "  v_and_b32_e32     v%d, s%d, v%d\n"
                    "  v_and_b32_e32     v%d, s%d, v%d\n%s"
                    "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                    "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                    "  v_perm_b32        v%d, 0, s%d, v%d\n"
                    "  v_perm_b32        v%d, 0, s%d, v%d\n"
                    "  v_xad_u32         v%d, v%d, v%d, v%d\n"
                    "  v_xad_u32         v%d, v%d, v%d, v%d\n"
                    "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n"
                    "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n",
                    ta, s_m07, qA, tb, s_m07, qB,
                    sa, qA, sb, qB,
                    sa, s_m01, sa, sb, s_m01, sb,
                    pre_wait_lgkm0 ? "  s_waitcnt lgkmcnt(0)\n" : "",
                    dA, lut1, lut0, ta, dB, lut1, lut0, tb,
                    ta, s_ff00, sa, tb, s_ff00, sb,
                    dA, dA, ta, sa, dB, dB, tb, sb,
                    t0, dA, xA, t0, t0, dB, xB, t0);
            } else {
                std::snprintf(pb, sizeof(pb),
                    "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
                    "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
                    "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
                    "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
                    "  v_and_b32_e32     v%d, s%d, v%d\n"
                    "  v_and_b32_e32     v%d, s%d, v%d\n"
                    "  v_and_b32_e32     v%d, s%d, v%d\n"
                    "  v_and_b32_e32     v%d, s%d, v%d\n"
                    "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                    "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                    "  v_perm_b32        v%d, 0, s%d, v%d\n"
                    "  v_perm_b32        v%d, 0, s%d, v%d\n"
                    "  v_xad_u32         v%d, v%d, v%d, v%d\n"
                    "  v_xad_u32         v%d, v%d, v%d, v%d\n"
                    "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n"
                    "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n",
                    ta, qA, tb, qB,
                    sa, qA, sb, qB,
                    ta, s_m07, ta, tb, s_m07, tb,
                    sa, s_m01, sa, sb, s_m01, sb,
                    dA, lut1, lut0, ta, dB, lut1, lut0, tb,
                    ta, s_ff00, sa, tb, s_ff00, sb,
                    dA, dA, ta, sa, dB, dB, tb, sb,
                    t0, dA, xA, t0, t0, dB, xB, t0);
            }
        } else if (!is_hi) {
            std::snprintf(pb, sizeof(pb),
                "  v_and_b32_e32     v%d, s%d, v%d\n"
                "  v_and_b32_e32     v%d, s%d, v%d\n%s"
                "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 3, v%d\n"
                "  v_and_b32_e32     v%d, s%d, v%d\n"
                "  v_and_b32_e32     v%d, s%d, v%d\n"
                "  v_sub_nc_u32_e32  v%d, v%d, v%d\n"
                "  v_sub_nc_u32_e32  v%d, v%d, v%d\n"
                "  v_perm_b32        v%d, 0, s%d, v%d\n"
                "  v_perm_b32        v%d, 0, s%d, v%d\n"
                "  v_xor_b32_e32     v%d, v%d, v%d\n"
                "  v_xor_b32_e32     v%d, v%d, v%d\n"
                "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n",
                ta, s_m07, qA, tb, s_m07, qB,
                pre_wait_lgkm0 ? "  s_waitcnt lgkmcnt(0)\n" : "",
                dA, lut1, lut0, ta, dB, lut1, lut0, tb,
                ta, qA, tb, qB,
                ta, s_m01, ta, tb, s_m01, tb,
                dA, dA, ta, dB, dB, tb,
                ta, s_ff00, ta, tb, s_ff00, tb,
                dA, dA, ta, dB, dB, tb,
                t0, dA, xA, t0, t0, dB, xB, t0);
        } else {
            std::snprintf(pb, sizeof(pb),
                "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 4, v%d\n"
                "  v_and_b32_e32     v%d, s%d, v%d\n"
                "  v_and_b32_e32     v%d, s%d, v%d\n"
                "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                "  v_perm_b32        v%d, v%d, v%d, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
                "  v_lshrrev_b32_e32 v%d, 7, v%d\n"
                "  v_and_b32_e32     v%d, s%d, v%d\n"
                "  v_and_b32_e32     v%d, s%d, v%d\n"
                "  v_sub_nc_u32_e32  v%d, v%d, v%d\n"
                "  v_sub_nc_u32_e32  v%d, v%d, v%d\n"
                "  v_perm_b32        v%d, 0, s%d, v%d\n"
                "  v_perm_b32        v%d, 0, s%d, v%d\n"
                "  v_xor_b32_e32     v%d, v%d, v%d\n"
                "  v_xor_b32_e32     v%d, v%d, v%d\n"
                "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n"
                "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n",
                ta, qA, tb, qB,
                ta, s_m07, ta, tb, s_m07, tb,
                dA, lut1, lut0, ta, dB, lut1, lut0, tb,
                ta, qA, tb, qB,
                ta, s_m01, ta, tb, s_m01, tb,
                dA, dA, ta, dB, dB, tb,
                ta, s_ff00, ta, tb, s_ff00, tb,
                dA, dA, ta, dB, dB, tb,
                t0, dA, xA, t0, t0, dB, xB, t0);
        }
        s += pb;
    };
    // 2-wide interleaved Micro-block 0 + Micro-block 1 (LUT loads hidden behind initial mask/shift VALU)
    emit_pair_dot(q0,     q0 + 1, t0 + 2, t0 + 3, 16, 17, false, true);
    emit_pair_dot(q0,     q0 + 1, t0 + 2, t0 + 3, 18, 19, true,  false);
    emit_pair_dot(q0 + 2, q0 + 3, t0 + 4, t0 + 5, 20, 21, false, false);
    emit_pair_dot(q0 + 2, q0 + 3, t0 + 4, t0 + 5, 22, 23, true,  false);
    std::snprintf(b, sizeof(b),
        "  v_cvt_f32_i32_e32 v%d, v%d\n"
        "  v_mul_f32_e32     v%d, v%d, v24\n"
        "  v_fmac_f32_e32    v%d, v%d, v%d\n",
        t0, t0, t0, t0, dst_acc, t0, t0 + 8);
    s += b;
}

// Helper: paired 2-row dot product for 32 elements/lane (= 1,024 elements/Wave32, 4 superblocks/step!).
// Overlaps ALL 8 header ds_swizzles + ALL 4 LUT ds_load_b64 + 2-wide interleaved v_xad_u32 & v_dot4_i32_iu8!
// Inputs: v[x0..x0+3]=sub0 x_q8r, v[x0+4..x0+7]=sub1 x_q8r, v[x0+8]=dx (FP32),
//         v[qA..qA+3]/v[hA..hA+3]=rowA, v[qB..qB+3]/v[hB..hB+3]=rowB,
//         v[v_sh8]=sub_pair*8 (0,8,16,24), s[s_ff00]=0x0000FF00, s[s_m07]=0x07070707, s[s_m01]=0x01010101.
// Clobbers v[t0..t0+17] (18 scratch VGPRs).
inline void emit_pq4_2_q8_row32_pair(std::string & s, int qA, int hA, int accA,
                                     int qB, int hB, int accB, int x0,
                                     int v_sh8, int lut_lds_off, int t0 = 66,
                                     int s_ff00 = 60, int s_m07 = 61, int s_m01 = 62) {
    char b[2048];
    std::snprintf(b, sizeof(b),
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  ds_swizzle_b32    v%d, v%d offset:0x0018\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_mov_b32         vcc_lo, 0xf0f0f0f0\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
        "  v_lshrrev_b32_e32 v%d, v%d, v%d\n"
        "  v_lshrrev_b32_e32 v%d, v%d, v%d\n"
        "  v_mov_b32_e32     v%d, v%d\n"
        "  v_mov_b32_e32     v%d, v%d\n"
        "  v_and_b32_e32     v%d, 15, v%d\n"
        "  v_and_b32_e32     v%d, 15, v%d\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  v_bfe_u32         v%d, v%d, 4, 4\n"
        "  v_bfe_u32         v%d, v%d, 4, 4\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  v_lshlrev_b32_e32 v%d, 3,  v%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  ds_load_b64       v[%d:%d], v%d offset:%d\n"
        "  v_mov_b32_e32     v%d, 0\n"
        "  v_mov_b32_e32     v%d, 0\n",
        t0, hA, t0 + 1, hA + 1, t0 + 2, hA + 2, t0 + 3, hA + 3,
        t0 + 4, hB, t0 + 5, hB + 1, t0 + 6, hB + 2, t0 + 7, hB + 3,
        t0 + 12, t0, t0 + 1,
        t0 + 14, t0 + 2, t0 + 3,
        t0 + 13, t0 + 4, t0 + 5,
        t0 + 15, t0 + 6, t0 + 7,
        t0 + 14, v_sh8, t0 + 14,
        t0 + 15, v_sh8, t0 + 15,
        t0 + 2, t0 + 12,
        t0 + 3, t0 + 13,
        t0 + 12, t0 + 14,
        t0 + 13, t0 + 15,
        t0 + 12, t0 + 12,
        t0 + 13, t0 + 13,
        t0 + 4, t0 + 5, t0 + 12, lut_lds_off,
        t0 + 6, t0 + 7, t0 + 13, lut_lds_off,
        t0 + 16, t0 + 14,
        t0 + 17, t0 + 15,
        t0 + 16, t0 + 16,
        t0 + 17, t0 + 17,
        t0 + 8,  t0 + 9,  t0 + 16, lut_lds_off,
        t0 + 10, t0 + 11, t0 + 17, lut_lds_off,
        t0, t0 + 1);
    s += b;
    const int oA = t0 + 12, oB = t0 + 13, mA = t0 + 14, mB = t0 + 15, sA = t0 + 16, sB = t0 + 17;
    auto emit_2row_lo = [&](int qa, int qb, int lA0, int lB0, int vx, bool wait_lgkm0 = false) {
        char pb[1024];
        std::snprintf(pb, sizeof(pb),
            "  v_and_b32_e32     v%d, s%d, v%d\n"
            "  v_and_b32_e32     v%d, s%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, 3,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 3,   v%d\n"
            "  v_and_b32_e32     v%d, s%d, v%d\n"
            "  v_and_b32_e32     v%d, s%d, v%d\n%s"
            "  v_perm_b32        v%d, v%d, v%d, v%d\n"
            "  v_perm_b32        v%d, v%d, v%d, v%d\n"
            "  v_perm_b32        v%d, 0,   s%d, v%d\n"
            "  v_perm_b32        v%d, 0,   s%d, v%d\n"
            "  v_xad_u32         v%d, v%d, v%d, v%d\n"
            "  v_xad_u32         v%d, v%d, v%d, v%d\n"
            "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n",
            mA, s_m07, qa, mB, s_m07, qb,
            sA, qa, sB, qb,
            sA, s_m01, sA, sB, s_m01, sB,
            wait_lgkm0 ? "  s_waitcnt lgkmcnt(0)\n" : "",
            oA, lA0 + 1, lA0, mA, oB, lB0 + 1, lB0, mB,
            mA, s_ff00, sA, mB, s_ff00, sB,
            oA, oA, mA, sA, oB, oB, mB, sB,
            t0, oA, vx, t0, t0 + 1, oB, vx, t0 + 1);
        s += pb;
    };
    auto emit_2row_hi = [&](int qa, int qb, int lA0, int lB0, int vx) {
        char pb[1024];
        std::snprintf(pb, sizeof(pb),
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 7,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 7,   v%d\n"
            "  v_and_b32_e32     v%d, s%d, v%d\n"
            "  v_and_b32_e32     v%d, s%d, v%d\n"
            "  v_and_b32_e32     v%d, s%d, v%d\n"
            "  v_and_b32_e32     v%d, s%d, v%d\n"
            "  v_perm_b32        v%d, v%d, v%d, v%d\n"
            "  v_perm_b32        v%d, v%d, v%d, v%d\n"
            "  v_perm_b32        v%d, 0,   s%d, v%d\n"
            "  v_perm_b32        v%d, 0,   s%d, v%d\n"
            "  v_xad_u32         v%d, v%d, v%d, v%d\n"
            "  v_xad_u32         v%d, v%d, v%d, v%d\n"
            "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8    v%d, v%d, v%d, v%d neg_lo:[1,1,0]\n",
            mA, qa, mB, qb,
            sA, qa, sB, qb,
            mA, s_m07, mA, mB, s_m07, mB,
            sA, s_m01, sA, sB, s_m01, sB,
            oA, lA0 + 1, lA0, mA, oB, lB0 + 1, lB0, mB,
            mA, s_ff00, sA, mB, s_ff00, sB,
            oA, oA, mA, sA, oB, oB, mB, sB,
            t0, oA, vx, t0, t0 + 1, oB, vx, t0 + 1);
        s += pb;
    };
    // Sub0 + Sub1 (all 4 LUT ds_load_b64 hidden behind initial 6 mask/shift VALU ops!)
    emit_2row_lo(qA + 0, qB + 0, t0 + 4, t0 + 6, x0 + 0, true);
    emit_2row_lo(qA + 1, qB + 1, t0 + 4, t0 + 6, x0 + 1, false);
    emit_2row_hi(qA + 0, qB + 0, t0 + 4, t0 + 6, x0 + 2);
    emit_2row_hi(qA + 1, qB + 1, t0 + 4, t0 + 6, x0 + 3);
    emit_2row_lo(qA + 2, qB + 2, t0 + 8, t0 + 10, x0 + 4, false);
    emit_2row_lo(qA + 3, qB + 3, t0 + 8, t0 + 10, x0 + 5, false);
    emit_2row_hi(qA + 2, qB + 2, t0 + 8, t0 + 10, x0 + 6);
    emit_2row_hi(qA + 3, qB + 3, t0 + 8, t0 + 10, x0 + 7);
    std::snprintf(b, sizeof(b),
        "  v_cvt_f32_i32_e32 v%d, v%d\n"
        "  v_cvt_f32_i32_e32 v%d, v%d\n"
        "  v_mul_f32_e32     v%d, v%d, v%d\n"
        "  v_mul_f32_e32     v%d, v%d, v%d\n"
        "  v_fmac_f32_e32    v%d, v%d, v%d\n"
        "  v_fmac_f32_e32    v%d, v%d, v%d\n",
        t0, t0, t0 + 1, t0 + 1,
        t0, t0, x0 + 8, t0 + 1, t0 + 1, x0 + 8,
        accA, t0, t0 + 2, accB, t0 + 1, t0 + 3);
    s += b;
}

// Shared double-buffered 2-row/wave body for PQ4_2 decode (1,024 elem/iter = 4 superblocks/step!).
// Uses global_load_b128 for W, double-buffered X (zero L2 X-stall!), and paired 2-wide v_xad_u32!
// Expects: s[8:9]=row0 ptr, s[10:11]=row1 ptr, s[34:35]=x_q8r ptr, s[30:31]=dst ptr,
//          s16=K_sb (K/256), s17=N, s28=r0, s23=scale_bits (if has_scale_silu), v0=lane(0..31).
// Uses VGPRs v0..v83 (.vgprs 88), SGPRs s0..s63 (.sgprs 64), LDS 0..127 (PQ4_2_MAG_LUT).
inline void emit_pq4_2_q8_r2_body(std::string & s, const std::string & pfx,
                                  bool is_glu = false, bool has_scale_silu = false,
                                  bool init_lut = false, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);

    auto emit_load_x = [&](int x0) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
            "  global_load_b128 v[%d:%d], v9, s[34:35] offset:16\n"
            "  global_load_b32  v%d,      v8, s[34:35] offset:128\n",
            x0, x0 + 3, x0 + 4, x0 + 7, x0 + 8);
        s += b;
    };
    auto emit_load_w = [&](int qA, int qB, int hA, int hB) {
        char b[512];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v7, s[8:9]%s\n"
            "  global_load_b128 v[%d:%d], v7, s[10:11]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[%d:%d], v6, s[8:9]%s\n"
            "  global_load_b128 v[%d:%d], v6, s[10:11]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            qA, qA + 3, nt,
            qB, qB + 3, nt,
            hA, hA + 3, nt,
            hB, hB + 3, nt);
        s += b;
    };

    s +=
        "  v_mov_b32_e32 v1, 0\n"
        "  v_mov_b32_e32 v2, 0\n"
        "  v_lshrrev_b32_e32 v3,  2, v0\n"      // blk_half (0..7)
        "  v_and_b32_e32     v4,  3, v0\n"      // sub_pair (0..3)
        "  v_lshlrev_b32_e32 v5,  3, v4\n"      // sub_pair * 8 (sc shift)
        "  v_lshrrev_b32_e32 v10, 1, v3\n"      // sb (0..3)
        "  v_and_b32_e32     v11, 1, v3\n";     // h (0..1)
    emit_pq4_2_mul144(s, 6, 10, 12);
    s +=
        "  v_lshlrev_b32_e32 v12, 6, v11\n"
        "  v_add_nc_u32_e32  v7,  v6, v12\n"
        "  v_lshlrev_b32_e32 v12, 4, v4\n"
        "  v_add_nc_u32_e32  v7,  v7, v12\n"
        "  v_add_nc_u32_e32  v7,  16, v7\n";    // qs_off (16B-aligned)
    emit_pq4_2_mul144(s, 8, 3, 12);
    s +=
        "  v_lshlrev_b32_e32 v9,  5, v4\n"
        "  v_add_nc_u32_e32  v9,  v8, v9\n"     // x_off (32B per sub_pair)
        "  s_mov_b32 s60, 0x0000ff00\n"
        "  s_mov_b32 s61, 0x07070707\n"
        "  s_mov_b32 s62, 0x01010101\n"
        "  s_mov_b32 s63, 0x01010101\n"
        "  s_lshr_b32 s56, s16, 2\n"            // K_sb / 4
        "  s_and_b32  s57, s16, 3\n"            // K_sb & 3
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    emit_load_x(16);
    emit_load_w(34, 38, 42, 46);
    if (init_lut) {
        emit_pq4_2_init_lut_lds(s, pfx + "lut", 0, 66, 67, 58, 0, false);
    }
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_A\n"
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_x(25);
    emit_load_w(50, 54, 58, 62);

    s += pfx + "lp:\n"
        "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 16, 5, 0, 66);
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_B\n"
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_x(16);
    emit_load_w(34, 38, 42, 46);
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 1, 54, 62, 2, 25, 5, 0, 66);
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_A\n"
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_x(25);
    emit_load_w(50, 54, 58, 62);
    s += "  s_branch " + pfx + "lp\n";

    s += pfx + "last_A:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 16, 5, 0, 66);
    s +=
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n"
        "  s_branch " + pfx + "tail\n";

    s += pfx + "last_B:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 1, 54, 62, 2, 25, 5, 0, 66);
    s +=
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";

    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_sub_u32         s58, s57, 1\n"
        "  v_min_u32_e32     v10, s58, v10\n";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s +=
        "  v_lshlrev_b32_e32 v12, 6, v11\n"
        "  v_add_nc_u32_e32  v7,  v6, v12\n"
        "  v_lshlrev_b32_e32 v12, 4, v4\n"
        "  v_add_nc_u32_e32  v7,  v7, v12\n"
        "  v_add_nc_u32_e32  v7,  16, v7\n"
        "  v_lshl_or_b32     v12, v10, 1, v11\n";
    emit_pq4_2_mul144(s, 8, 12, 13);
    s +=
        "  v_lshlrev_b32_e32 v9,  5, v4\n"
        "  v_add_nc_u32_e32  v9,  v8, v9\n";
    emit_load_x(16);
    emit_load_w(34, 38, 42, 46);
    if (init_lut) {
        s += "  s_cmp_lt_u32 s16, 4\n"
             "  s_cbranch_scc0 " + pfx + "tlut_dn\n";
        emit_pq4_2_init_lut_lds(s, pfx + "tlut", 0, 66, 67, 58, 0, false);
        s += pfx + "tlut_dn:\n";
    }
    s +=
        "  s_waitcnt vmcnt(0)\n"
        "  v_mov_b32_e32 v50, 0\n"
        "  v_mov_b32_e32 v51, 0\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 50, 38, 46, 51, 16, 5, 0, 66);
    s +=
        "  s_lshl_b32        s58, s57, 3\n"
        "  v_cmp_gt_u32_e32  vcc_lo, s58, v0\n"
        "  v_cndmask_b32_e32 v50, 0, v50, vcc_lo\n"
        "  v_cndmask_b32_e32 v51, 0, v51, vcc_lo\n"
        "  v_add_f32_e32 v1, v1, v50\n"
        "  v_add_f32_e32 v2, v2, v51\n";

    s += pfx + "reduce:\n"
        "  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 row_half_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf\n"
        "  v_add_f32_dpp v2, v2, v2 row_mirror row_mask:0xf bank_mask:0xf\n"
        "  ds_swizzle_b32 v50, v1 offset:0x401f\n"
        "  ds_swizzle_b32 v51, v2 offset:0x401f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_f32_e32 v1, v1, v50\n"
        "  v_add_f32_e32 v2, v2, v51\n";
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
            "  s_branch " + pfx + "altchk\n"
            + pfx + "st1:\n"
            "  global_store_b32 v12, v1, s[30:31]\n"
            + pfx + "altchk:\n";
        if (has_scale_silu) {
            s +=
                "  s_cmp_eq_u32 s23, 0\n"
                "  s_cbranch_scc1 " + pfx + "exit\n"
                "  s_or_b32 s24, s42, s43\n"
                "  s_cmp_eq_u32 s24, 0\n"
                "  s_cbranch_scc1 " + pfx + "exit\n"
                "  s_lshl_b32 s24, s17, 2\n"
                "  s_mul_i32  s25, s3, s24\n"
                "  s_lshl_b32 s24, s28, 2\n"
                "  s_add_u32  s24, s24, s25\n"
                "  s_add_u32  s42, s42, s24\n"
                "  s_addc_u32 s43, s43, 0\n"
                "  s_cmp_lt_u32 s29, s17\n"
                "  s_cbranch_scc0 " + pfx + "alt1\n"
                "  global_store_b64 v12, v[1:2], s[42:43]\n"
                "  s_branch " + pfx + "exit\n"
                + pfx + "alt1:\n"
                "  global_store_b32 v12, v1, s[42:43]\n";
        }
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n";
}

// 2. mul_mat_w32_pq4_2_q8_r2: ka_mul_mat_vec4_t (wg=128, 8 rows/WG, gx=div_ceil(N,8), gy=M, gz=ne2, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_r2(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_r2
  .workgroup_id x y z
  .vgprs 88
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lpq42r2", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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
    emit_pq4_2_q8_r2_body(s, ".Lpq42r2_", false, false, false, is_gfx12);
    s += ".end_kernel\n";
}

// 2a2. mul_mat_w32_pq4_2_q8_r4_nt: ka_mul_mat_vec4_t (wg=128, 16 rows/WG, 4 rows/wave, slc, gx=div_ceil(N,16), gy=M, gz=1, lds=128 B)
//      1,024 elem/iter (global_load_b128) + double-buffered X + paired 2-wide v_xad_u32 at .vgprs 88 (max occupancy!).
inline void append_mul_mat_w32_pq4_2_q8_r4_nt(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_load_x = [&](int x0) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
            "  global_load_b128 v[%d:%d], v9, s[34:35] offset:16\n"
            "  global_load_b32  v%d,      v8, s[34:35] offset:128\n",
            x0, x0 + 3, x0 + 4, x0 + 7, x0 + 8);
        s += b;
    };
    auto emit_load_w01 = [&]() {
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[34:37], v7, s[8:9]%s\n"
            "  global_load_b128 v[38:41], v7, s[10:11]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[42:45], v6, s[8:9]%s\n"
            "  global_load_b128 v[46:49], v6, s[10:11]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            nt, nt, nt, nt);
        s += b;
    };
    auto emit_load_w23 = [&]() {
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[50:53], v7, s[12:13]%s\n"
            "  global_load_b128 v[54:57], v7, s[14:15]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[58:61], v6, s[12:13]%s\n"
            "  global_load_b128 v[62:65], v6, s[14:15]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            nt, nt, nt, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_r4_nt
  .workgroup_id x y
  .vgprs 88
  .sgprs 64
  .lds 128
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b64  s[30:31], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb (K/256), N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2r4nt", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 4                 ; wg_x * 16
  s_lshl_b32   s29, s29, 2                ; wave * 4
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2r4nt_exit

  s_mul_i32    s24, s3, s21
  s_mul_hi_u32 s25, s3, s21
  s_add_u32    s34, s10, s24
  s_addc_u32   s35, s11, s25

  s_mul_i32    s24, s3, s22
  s_mul_hi_u32 s25, s3, s22
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25
  s_lshl_b32   s24, s28, 2
  s_lshr_b32   s25, s28, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  s_sub_u32    s26, s17, 1                ; N - 1
  s_add_u32    s27, s28, 1
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s10, s8, s24
  s_addc_u32   s11, s9, s25               ; row1
  s_add_u32    s27, s28, 2
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s12, s8, s24
  s_addc_u32   s13, s9, s25               ; row2
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s14, s8, s24
  s_addc_u32   s15, s9, s25               ; row3
  s_mul_i32    s24, s28, s20
  s_mul_hi_u32 s25, s28, s20
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25               ; row0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v15, 0
  v_lshrrev_b32_e32 v3,  2, v0            ; blk_half (0..7)
  v_and_b32_e32     v4,  3, v0            ; sub_pair (0..3)
  v_lshlrev_b32_e32 v5,  3, v4            ; sub_pair * 8
  v_lshrrev_b32_e32 v10, 1, v3            ; sb (0..3)
  v_and_b32_e32     v11, 1, v3            ; h (0..1)
)ASM";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v6, v12
  v_lshlrev_b32_e32 v12, 4, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
)ASM";
    emit_pq4_2_mul144(s, 8, 3, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  5, v4
  v_add_nc_u32_e32  v9,  v8, v9
  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  s_mov_b32 s63, 0x01010101
  s_lshr_b32 s56, s16, 2
  s_and_b32  s57, s16, 3
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lp2r4nt_tail
)ASM";
    emit_load_x(16);
    emit_load_w01();
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         ".Lp2r4nt_lp:\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 16, 5, 0, 66);
    s += "  s_add_u32  s8,  s8,  576\n"
         "  s_addc_u32 s9,  s9,  0\n"
         "  s_add_u32  s10, s10, 576\n"
         "  s_addc_u32 s11, s11, 0\n"
         "  s_cmp_eq_u32 s56, 0\n"
         "  s_cbranch_scc1 .Lp2r4nt_last23_A\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n";
    emit_load_x(25);
    emit_load_w01();
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 16, 5, 0, 66);
    s += "  s_add_u32  s12, s12, 576\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 576\n"
         "  s_addc_u32 s15, s15, 0\n";
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 25, 5, 0, 66);
    s += "  s_add_u32  s8,  s8,  576\n"
         "  s_addc_u32 s9,  s9,  0\n"
         "  s_add_u32  s10, s10, 576\n"
         "  s_addc_u32 s11, s11, 0\n"
         "  s_cmp_eq_u32 s56, 0\n"
         "  s_cbranch_scc1 .Lp2r4nt_last23_B\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n";
    emit_load_x(16);
    emit_load_w01();
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 25, 5, 0, 66);
    s += "  s_add_u32  s12, s12, 576\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 576\n"
         "  s_addc_u32 s15, s15, 0\n";
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         "  s_branch .Lp2r4nt_lp\n"
         ".Lp2r4nt_last23_A:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 16, 5, 0, 66);
    s += "  s_branch .Lp2r4nt_last_adv\n"
         ".Lp2r4nt_last23_B:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 25, 5, 0, 66);
    s += ".Lp2r4nt_last_adv:\n"
         "  s_add_u32  s12, s12, 576\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 576\n"
         "  s_addc_u32 s15, s15, 0\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n"
         ".Lp2r4nt_tail:\n"
         "  s_cmp_eq_u32 s57, 0\n"
         "  s_cbranch_scc1 .Lp2r4nt_reduce\n"
         "  s_sub_u32         s58, s57, 1\n"
         "  v_min_u32_e32     v10, s58, v10\n";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += "  v_lshlrev_b32_e32 v12, 6, v11\n"
         "  v_add_nc_u32_e32  v7,  v6, v12\n"
         "  v_lshlrev_b32_e32 v12, 4, v4\n"
         "  v_add_nc_u32_e32  v7,  v7, v12\n"
         "  v_add_nc_u32_e32  v7,  16, v7\n"
         "  v_lshl_or_b32     v12, v10, 1, v11\n";
    emit_pq4_2_mul144(s, 8, 12, 13);
    s += "  v_lshlrev_b32_e32 v9,  5, v4\n"
         "  v_add_nc_u32_e32  v9,  v8, v9\n";
    emit_load_x(16);
    emit_load_w01();
    emit_load_w23();
    s += "  s_waitcnt vmcnt(4)\n"
         "  v_mov_b32_e32 v25, 0\n"
         "  v_mov_b32_e32 v26, 0\n"
         "  v_mov_b32_e32 v27, 0\n"
         "  v_mov_b32_e32 v28, 0\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 25, 38, 46, 26, 16, 5, 0, 66);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 27, 54, 62, 28, 16, 5, 0, 66);
    s += "  s_lshl_b32        s58, s57, 3\n"
         "  v_cmp_gt_u32_e32  vcc_lo, s58, v0\n"
         "  v_cndmask_b32_e32 v25, 0, v25, vcc_lo\n"
         "  v_cndmask_b32_e32 v26, 0, v26, vcc_lo\n"
         "  v_cndmask_b32_e32 v27, 0, v27, vcc_lo\n"
         "  v_cndmask_b32_e32 v28, 0, v28, vcc_lo\n"
         "  v_add_f32_e32 v1,  v1,  v25\n"
         "  v_add_f32_e32 v2,  v2,  v26\n"
         "  v_add_f32_e32 v14, v14, v27\n"
         "  v_add_f32_e32 v15, v15, v28\n"
         ".Lp2r4nt_reduce:\n"
         "  v_add_f32_dpp v1,  v1,  v1  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1,  v1,  v1  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1,  v1,  v1  row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1,  v1,  v1  row_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  row_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 row_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 row_mirror row_mask:0xf bank_mask:0xf\n"
         "  ds_swizzle_b32 v50, v1  offset:0x401f\n"
         "  ds_swizzle_b32 v51, v2  offset:0x401f\n"
         "  ds_swizzle_b32 v52, v14 offset:0x401f\n"
         "  ds_swizzle_b32 v53, v15 offset:0x401f\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_add_f32_e32 v24, v1,  v50\n"
         "  v_add_f32_e32 v25, v2,  v51\n"
         "  v_add_f32_e32 v26, v14, v52\n"
         "  v_add_f32_e32 v27, v15, v53\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s58, vcc_lo\n"
         "  s_cbranch_execz .Lp2r4nt_exit\n"
         "  v_mov_b32_e32 v12, 0\n"
         "  s_add_u32 s29, s28, 3\n"
         "  s_cmp_lt_u32 s29, s17\n"
         "  s_cbranch_scc0 .Lp2r4nt_sttail\n"
         "  global_store_b128 v12, v[24:27], s[30:31]\n"
         "  s_branch .Lp2r4nt_exit\n"
         ".Lp2r4nt_sttail:\n"
         "  global_store_b32 v12, v24, s[30:31]\n"
         "  s_add_u32 s29, s28, 1\n"
         "  s_cmp_lt_u32 s29, s17\n"
         "  s_cbranch_scc0 .Lp2r4nt_exit\n"
         "  global_store_b32 v12, v25, s[30:31] offset:4\n"
         "  s_add_u32 s29, s28, 2\n"
         "  s_cmp_lt_u32 s29, s17\n"
         "  s_cbranch_scc0 .Lp2r4nt_exit\n"
         "  global_store_b32 v12, v26, s[30:31] offset:8\n"
         ".Lp2r4nt_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// 2b. mul_mat_w32_pq4_2_q8_r2_w1: ka_mul_mat_vec4_t (wg=32, 2 rows/WG, optional scale+silu via pad, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_r2_w1(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_r2_w1
  .workgroup_id x y z
  .vgprs 88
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
    emit_pq4_2_q8_r2_body(s, ".Lpq42r2w1_", false, true, true, is_gfx12);
    s += ".end_kernel\n";
}

// 2c. mul_mat_qkv3_pq4_2_q8_r2: ka_mul_mat_qkv3_t (wg=128, gx=g0+g1+g2, K_blk=K/256, lds=128 B)
inline void append_mul_mat_qkv3_pq4_2_q8_r2(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv3_pq4_2_q8_r2
  .workgroup_id x
  .vgprs 88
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2qkv3", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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
    emit_pq4_2_q8_r2_body(s, ".Lp2qkv3_", false, false, false, is_gfx12);
    s += ".end_kernel\n";
}

// 2d. mul_mat_qkv4_pq4_2_q8_r2: ka_mul_mat_qkv4_t (wg=128, gx=g0+g1+g2+g3, K_blk=K/256, lds=128 B)
inline void append_mul_mat_qkv4_pq4_2_q8_r2(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_pq4_2_q8_r2
  .workgroup_id x
  .vgprs 88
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2qkv4", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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
    emit_pq4_2_q8_r2_body(s, ".Lp2qkv4_", false, false, false, is_gfx12);
    s += ".end_kernel\n";
}

// 2d-r4. mul_mat_qkv4_pq4_2_q8_r4_nt: ka_mul_mat_qkv4_t (wg=128, 4 rows/wave = 16 rows/WG, slc weights, lds=128 B)
//        1,024 elem/iter (global_load_b128) + double-buffered X + paired 2-wide v_xad_u32 at .vgprs 88!
inline void append_mul_mat_qkv4_pq4_2_q8_r4_nt(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_load_x = [&](int x0) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
            "  global_load_b128 v[%d:%d], v9, s[34:35] offset:16\n"
            "  global_load_b32  v%d,      v8, s[34:35] offset:128\n",
            x0, x0 + 3, x0 + 4, x0 + 7, x0 + 8);
        s += b;
    };
    auto emit_load_w01 = [&]() {
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[34:37], v7, s[8:9]%s\n"
            "  global_load_b128 v[38:41], v7, s[10:11]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[42:45], v6, s[8:9]%s\n"
            "  global_load_b128 v[46:49], v6, s[10:11]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            nt, nt, nt, nt);
        s += b;
    };
    auto emit_load_w23 = [&]() {
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[50:53], v7, s[12:13]%s\n"
            "  global_load_b128 v[54:57], v7, s[14:15]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[58:61], v6, s[12:13]%s\n"
            "  global_load_b128 v[62:65], v6, s[14:15]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            nt, nt, nt, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_qkv4_pq4_2_q8_r4_nt
  .workgroup_id x
  .vgprs 88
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2qkv4r4", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_mov_b64  s[34:35], s[12:13]           ; x_va
  s_add_u32  s24, s23, 15
  s_lshr_b32 s24, s24, 4
  s_add_u32  s25, s36, 15
  s_lshr_b32 s25, s25, 4
  s_add_u32  s25, s24, s25
  s_add_u32  s26, s37, 15
  s_lshr_b32 s26, s26, 4
  s_add_u32  s26, s25, s26

  s_cmp_lt_u32 s2, s24
  s_cbranch_scc1 .Lp2qkv4r4_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lp2qkv4r4_sel1
  s_cmp_lt_u32 s2, s26
  s_cbranch_scc1 .Lp2qkv4r4_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[30:31], s[20:21]
  s_mov_b32  s17,      s38
  s_sub_u32  s28,      s2, s26
  s_branch   .Lp2qkv4r4_go
.Lp2qkv4r4_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s23
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv4r4_go
.Lp2qkv4r4_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s36
  s_sub_u32  s28,      s2, s24
  s_branch   .Lp2qkv4r4_go
.Lp2qkv4r4_sel2:
  s_mov_b64  s[30:31], s[18:19]
  s_mov_b32  s17,      s37
  s_sub_u32  s28,      s2, s25

.Lp2qkv4r4_go:
  s_mov_b32    s16, s22                   ; K_sb
  s_mov_b32    s20, s39                   ; nb01
  s_lshl_b32   s28, s28, 4                ; wg_x * 16
  s_lshl_b32   s29, s29, 2                ; wave * 4
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv4r4_exit

  s_lshl_b32   s24, s28, 2
  s_lshr_b32   s25, s28, 30
  s_add_u32    s30, s30, s24
  s_addc_u32   s31, s31, s25

  s_sub_u32    s26, s17, 1                ; N - 1
  s_add_u32    s27, s28, 1
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s10, s8, s24
  s_addc_u32   s11, s9, s25               ; row1
  s_add_u32    s27, s28, 2
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s12, s8, s24
  s_addc_u32   s13, s9, s25               ; row2
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s26
  s_mul_i32    s24, s27, s20
  s_mul_hi_u32 s25, s27, s20
  s_add_u32    s14, s8, s24
  s_addc_u32   s15, s9, s25               ; row3
  s_mul_i32    s24, s28, s20
  s_mul_hi_u32 s25, s28, s20
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25               ; row0

  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v15, 0
  v_lshrrev_b32_e32 v3,  2, v0            ; blk_half (0..7)
  v_and_b32_e32     v4,  3, v0            ; sub_pair (0..3)
  v_lshlrev_b32_e32 v5,  3, v4            ; sub_pair * 8
  v_lshrrev_b32_e32 v10, 1, v3            ; sb (0..3)
  v_and_b32_e32     v11, 1, v3            ; h (0..1)
)ASM";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v6, v12
  v_lshlrev_b32_e32 v12, 4, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
)ASM";
    emit_pq4_2_mul144(s, 8, 3, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  5, v4
  v_add_nc_u32_e32  v9,  v8, v9
  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  s_mov_b32 s63, 0x01010101
  s_lshr_b32 s56, s16, 2
  s_and_b32  s57, s16, 3
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lp2qkv4r4_tail
)ASM";
    emit_load_x(16);
    emit_load_w01();
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         ".Lp2qkv4r4_lp:\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 16, 5, 0, 66);
    s += "  s_add_u32  s8,  s8,  576\n"
         "  s_addc_u32 s9,  s9,  0\n"
         "  s_add_u32  s10, s10, 576\n"
         "  s_addc_u32 s11, s11, 0\n"
         "  s_cmp_eq_u32 s56, 0\n"
         "  s_cbranch_scc1 .Lp2qkv4r4_last23_A\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n";
    emit_load_x(25);
    emit_load_w01();
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 16, 5, 0, 66);
    s += "  s_add_u32  s12, s12, 576\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 576\n"
         "  s_addc_u32 s15, s15, 0\n";
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         "  s_waitcnt vmcnt(4)\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 25, 5, 0, 66);
    s += "  s_add_u32  s8,  s8,  576\n"
         "  s_addc_u32 s9,  s9,  0\n"
         "  s_add_u32  s10, s10, 576\n"
         "  s_addc_u32 s11, s11, 0\n"
         "  s_cmp_eq_u32 s56, 0\n"
         "  s_cbranch_scc1 .Lp2qkv4r4_last23_B\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n";
    emit_load_x(16);
    emit_load_w01();
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 25, 5, 0, 66);
    s += "  s_add_u32  s12, s12, 576\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 576\n"
         "  s_addc_u32 s15, s15, 0\n";
    emit_load_w23();
    s += "  s_sub_u32 s56, s56, 1\n"
         "  s_branch .Lp2qkv4r4_lp\n"
         ".Lp2qkv4r4_last23_A:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 16, 5, 0, 66);
    s += "  s_branch .Lp2qkv4r4_last_adv\n"
         ".Lp2qkv4r4_last23_B:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 14, 54, 62, 15, 25, 5, 0, 66);
    s += ".Lp2qkv4r4_last_adv:\n"
         "  s_add_u32  s12, s12, 576\n"
         "  s_addc_u32 s13, s13, 0\n"
         "  s_add_u32  s14, s14, 576\n"
         "  s_addc_u32 s15, s15, 0\n"
         "  s_add_u32  s34, s34, 1152\n"
         "  s_addc_u32 s35, s35, 0\n"
         ".Lp2qkv4r4_tail:\n"
         "  s_cmp_eq_u32 s57, 0\n"
         "  s_cbranch_scc1 .Lp2qkv4r4_reduce\n"
         "  s_sub_u32         s58, s57, 1\n"
         "  v_min_u32_e32     v10, s58, v10\n";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += "  v_lshlrev_b32_e32 v12, 6, v11\n"
         "  v_add_nc_u32_e32  v7,  v6, v12\n"
         "  v_lshlrev_b32_e32 v12, 4, v4\n"
         "  v_add_nc_u32_e32  v7,  v7, v12\n"
         "  v_add_nc_u32_e32  v7,  16, v7\n"
         "  v_lshl_or_b32     v12, v10, 1, v11\n";
    emit_pq4_2_mul144(s, 8, 12, 13);
    s += "  v_lshlrev_b32_e32 v9,  5, v4\n"
         "  v_add_nc_u32_e32  v9,  v8, v9\n";
    emit_load_x(16);
    emit_load_w01();
    emit_load_w23();
    s += "  s_waitcnt vmcnt(4)\n"
         "  v_mov_b32_e32 v25, 0\n"
         "  v_mov_b32_e32 v26, 0\n"
         "  v_mov_b32_e32 v27, 0\n"
         "  v_mov_b32_e32 v28, 0\n";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 25, 38, 46, 26, 16, 5, 0, 66);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 27, 54, 62, 28, 16, 5, 0, 66);
    s += "  s_lshl_b32        s58, s57, 3\n"
         "  v_cmp_gt_u32_e32  vcc_lo, s58, v0\n"
         "  v_cndmask_b32_e32 v25, 0, v25, vcc_lo\n"
         "  v_cndmask_b32_e32 v26, 0, v26, vcc_lo\n"
         "  v_cndmask_b32_e32 v27, 0, v27, vcc_lo\n"
         "  v_cndmask_b32_e32 v28, 0, v28, vcc_lo\n"
         "  v_add_f32_e32 v1,  v1,  v25\n"
         "  v_add_f32_e32 v2,  v2,  v26\n"
         "  v_add_f32_e32 v14, v14, v27\n"
         "  v_add_f32_e32 v15, v15, v28\n"
         ".Lp2qkv4r4_reduce:\n"
         "  v_add_f32_dpp v1,  v1,  v1  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1,  v1,  v1  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1,  v1,  v1  row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 row_half_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v1,  v1,  v1  row_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v2,  v2,  v2  row_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v14, v14, v14 row_mirror row_mask:0xf bank_mask:0xf\n"
         "  v_add_f32_dpp v15, v15, v15 row_mirror row_mask:0xf bank_mask:0xf\n"
         "  ds_swizzle_b32 v50, v1  offset:0x401f\n"
         "  ds_swizzle_b32 v51, v2  offset:0x401f\n"
         "  ds_swizzle_b32 v52, v14 offset:0x401f\n"
         "  ds_swizzle_b32 v53, v15 offset:0x401f\n"
         "  s_waitcnt lgkmcnt(0)\n"
         "  v_add_f32_e32 v24, v1,  v50\n"
         "  v_add_f32_e32 v25, v2,  v51\n"
         "  v_add_f32_e32 v26, v14, v52\n"
         "  v_add_f32_e32 v27, v15, v53\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s58, vcc_lo\n"
         "  s_cbranch_execz .Lp2qkv4r4_exit\n"
         "  v_mov_b32_e32 v12, 0\n"
         "  s_add_u32 s29, s28, 3\n"
         "  s_cmp_lt_u32 s29, s17\n"
         "  s_cbranch_scc0 .Lp2qkv4r4_sttail\n"
         "  global_store_b128 v12, v[24:27], s[30:31]\n"
         "  s_branch .Lp2qkv4r4_exit\n"
         ".Lp2qkv4r4_sttail:\n"
         "  global_store_b32 v12, v24, s[30:31]\n"
         "  s_add_u32 s29, s28, 1\n"
         "  s_cmp_lt_u32 s29, s17\n"
         "  s_cbranch_scc0 .Lp2qkv4r4_exit\n"
         "  global_store_b32 v12, v25, s[30:31] offset:4\n"
         "  s_add_u32 s29, s28, 2\n"
         "  s_cmp_lt_u32 s29, s17\n"
         "  s_cbranch_scc0 .Lp2qkv4r4_exit\n"
         "  global_store_b32 v12, v26, s[30:31] offset:8\n"
         ".Lp2qkv4r4_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// 2e. mul_mat_glu_pq4_2_q8: ka_mul_mat_glu_t (wg=128, gx=div_ceil(N,4), gy=M, K=K/256, lds=128 B)
inline void append_mul_mat_glu_pq4_2_q8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_glu_pq4_2_q8
  .workgroup_id x y
  .vgprs 88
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2glu", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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
    emit_pq4_2_q8_r2_body(s, ".Lp2glu_", true, false, false, is_gfx12);
    s += ".end_kernel\n";
}

// 2f. mul_mat_vec1_pq4_2_q8: ka_mul_mat_vec4_t (wg=128, gx=N, gy=M, K=K/256, optional scale+silu via pad, lds=144 B)
inline void append_mul_mat_vec1_pq4_2_q8(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_load_w1 = [&](int q0, int h0) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b64  v[%d:%d], v7, s[8:9]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[%d:%d], v6, s[8:9]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            q0, q0 + 1, nt, h0, h0 + 3, nt);
        s += b;
    };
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2v1", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v2, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v2
  s_waitcnt_depctr depctr_va_sdst(0)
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
)ASM";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v6, v12
  v_lshlrev_b32_e32 v12, 3, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7           ; qs_off
)ASM";
    emit_pq4_2_mul144(s, 8, 3, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  4, v4
  v_add_nc_u32_e32  v9,  v8, v9           ; x_off
  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  s_mov_b32 s63, 0x00010001

  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2v1_tail

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
)ASM";
    emit_load_w1(24, 28);
    s += R"ASM(  s_waitcnt vmcnt(0)

.Lp2v1_loop:
  s_add_u32 s68, s68, 8
  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2v1_epi_A
  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_w1(32, 36);
    emit_pq4_2_q8_row(s, 24, 28, 1);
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
)ASM";
    emit_load_w1(24, 28);
    emit_pq4_2_q8_row(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)
  s_branch .Lp2v1_loop

.Lp2v1_epi_A:
)ASM";
    emit_pq4_2_q8_row(s, 24, 28, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
  s_branch .Lp2v1_tail

.Lp2v1_epi_B:
)ASM";
    emit_pq4_2_q8_row(s, 32, 36, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0

.Lp2v1_tail:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lp2v1_reduce
  v_mov_b32_e32     v6,  0
  v_and_b32_e32     v11, 1, v3
  v_lshlrev_b32_e32 v7,  6, v11
  v_lshlrev_b32_e32 v12, 3, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
)ASM";
    emit_pq4_2_mul144(s, 8, 11, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  4, v4
  v_add_nc_u32_e32  v9,  v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
)ASM";
    emit_load_w1(24, 28);
    s += R"ASM(  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v40, 0
)ASM";
    emit_pq4_2_q8_row(s, 24, 28, 40);
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  v_cndmask_b32_e32 v40, 0, v40, vcc_lo
  v_add_f32_e32 v1, v1, v40

.Lp2v1_reduce:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v50, v1 offset:0x401f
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
inline void append_mul_mat_w32_pq4_2_k512_r4_lds(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_ld_pair = [&](int q0, int h0, int sp) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v70, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s42, s65\n"
            "  global_load_b128 v[%d:%d], v69, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s42\n",
            q0, q0 + 3, sp, sp + 1, nt,
            h0, h0 + 3, sp, sp + 1, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_k512_r4_lds
  .workgroup_id x y z
  .vgprs 80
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2k5", 0, 50, 51, 42, 43, 576, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s40, s29, 9                ; wave * 512 bytes
  s_add_u32    s34, s34, s40
  s_addc_u32   s35, s35, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v58, v2, s[34:35]
  global_load_b32 v59, v2, s[34:35] offset:128
  global_load_b32 v60, v2, s[34:35] offset:256
  global_load_b32 v61, v2, s[34:35] offset:384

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
)ASM";
    emit_pq4_2_mul144(s, 69, 15, 14);
    s += R"ASM(  v_mul_lo_u32      v12, v12, s20         ; row_half * nb01
  v_add_nc_u32_e32  v69, v69, v12         ; hdr_off (sb*144 + row_half*nb01)
  v_lshlrev_b32_e32 v70, 6, v25           ; h * 64
  v_add_nc_u32_e32  v70, v69, v70
  v_lshlrev_b32_e32 v12, 4, v13           ; sub_pair * 16
  v_add_nc_u32_e32  v70, v70, v12
  v_add_nc_u32_e32  v70, 16, v70          ; qs_off (16B-aligned!)
  s_mov_b32         s65, 0x01010101

  s_waitcnt vmcnt(0)
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2k5_skip_w1
)ASM";
    emit_ld_pair(26, 30, 8);
    emit_ld_pair(34, 38, 10);
    emit_ld_pair(42, 46, 70);
    s += ".Lp2k5_skip_w1:\n";
    emit_pq4_2_fwht128_wave32(s, 58, 59, 60, 61, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 144
  v_add_nc_u32_e32 v68, s41, v0
)ASM";
    emit_pq4_2_q8_store_lds(s, 58, 59, 60, 61, 68, 50, 42, 60);
    s += R"ASM(
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2k5_skip_w2
)ASM";
    emit_ld_pair(50, 54, 72);
    s += R"ASM(.Lp2k5_skip_w2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2k5_exit

)ASM";
    emit_pq4_2_mul144(s, 8, 11, 9);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 5,   v13          ; sub_pair * 32
  v_add_nc_u32_e32  v9, v8,  v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 26, 30, 1, 34, 38, 2, 16, 7, 576, 58);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 42, 46, 3, 50, 54, 4, 16, 7, 576, 58);

    s += R"ASM(  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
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
  ds_swizzle_b32 v8,  v1 offset:0x401f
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
inline void append_hc_up_gate_mean_pq4_2_q8(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_ld_str = [&](int q0, int h0, int sp) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v68, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s42, s65\n"
            "  global_load_b128 v[%d:%d], v69, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s42\n",
            q0, q0 + 3, sp, sp + 1, nt,
            h0, h0 + 3, sp, sp + 1, nt);
        s += b;
    };
    s += R"ASM(
.kernel hc_up_gate_mean_pq4_2_q8
  .workgroup_id x y
  .vgprs 80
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2hcu", 0, 50, 51, 42, 43, 288, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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
  v_lshrrev_b32_e32 v70, 3, v0            ; stream c (0..3)
  v_and_b32_e32     v71, 7, v0            ; q (0..7)
  v_lshrrev_b32_e32 v73, 2, v71           ; h (0..1)
  v_and_b32_e32     v74, 3, v71           ; sub_pair (0..3)
  v_lshlrev_b32_e32 v72, 3, v74           ; sub_pair * 8 (sc shift)
  v_mul_lo_u32      v69, v70, s38         ; hdr_off = c * n_embd * nb01
  v_lshlrev_b32_e32 v73, 6, v73           ; h * 64
  v_add_nc_u32_e32  v68, v69, v73
  v_lshlrev_b32_e32 v74, 4, v74           ; sub_pair * 16
  v_add_nc_u32_e32  v68, v68, v74
  v_add_nc_u32_e32  v68, 16,  v68         ; qs_off
  v_lshlrev_b32_e32 v74, 2, v70           ; c * 4 for w_vec
  s_lshl_b32        s39, s16, 2
  v_mul_lo_u32      v73, v70, s39         ; c * n_embd * 4 for xn
  s_mov_b32         s65, 0x01010101

  s_waitcnt vmcnt(0)
)ASM";
    emit_ld_str(32, 36, 8);
    emit_ld_str(40, 44, 10);
    emit_ld_str(48, 52, 48);
    s += R"ASM(  global_load_b128 v[26:29], v73, s[22:23]
  global_load_b32  v30,      v74, s[44:45]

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

  v_lshrrev_b32_e32 v8, 2, v71            ; h (0..1)
  v_and_b32_e32     v9, 3, v71            ; sub_pair (0..3)
)ASM";
    emit_pq4_2_mul144(s, 8, 8, 10);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 5,  v9
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt vmcnt(6)
)ASM";
    emit_pq4_2_q8_row32(s, 32, 36, 1, 72, 288, 58, 60, 61, 62, 75, 76);
    emit_ld_str(32, 36, 50);
    s += "  s_waitcnt vmcnt(6)\n";
    emit_pq4_2_q8_row32(s, 40, 44, 2, 72, 288, 58, 60, 61, 62, 75, 76);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_pq4_2_q8_row32(s, 48, 52, 3, 72, 288, 58, 60, 61, 62, 75, 76);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32(s, 32, 36, 4, 72, 288, 58, 60, 61, 62, 75, 76);

    s += R"ASM(  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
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
  v_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v3, v3, v3 row_xmask:8 row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf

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
inline void append_hc_up_gate_mean_pq4_2_q8_q8out(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_ld_str = [&](int q0, int h0, int sp) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v70, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s42, s79\n"
            "  global_load_b128 v[%d:%d], v69, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s42\n",
            q0, q0 + 3, sp, sp + 1, nt,
            h0, h0 + 3, sp, sp + 1, nt);
        s += b;
    };
    auto emit_stream_acc = [&](int q0, int h0, int s_w, int v_xn, bool first) {
        char sb[1024];
        s += "  v_mov_b32_e32 v2, 0\n";
        emit_pq4_2_q8_row32(s, q0, h0, 2, 73, 288, 58, 74, 75, 76, 75, 76);
        static const char * kDpp[3] = {
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n",
            "  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n",
            "  v_add_f32_dpp v2, v2, v2 row_xmask:4 row_mask:0xf bank_mask:0xf\n"
        };
        for (int st = 0; st < 3; ++st) {
            s += kDpp[st];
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
  .vgprs 80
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
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2hcuf", 0, 50, 51, 42, 43, 288, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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

  s_or_b32     s44, s14, s15
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2hcuf_const_w
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[56:59], s[44:45], 0x0
  s_branch     .Lp2hcuf_w_done
.Lp2hcuf_const_w:
  s_mov_b32    s56, s21
  s_mov_b32    s57, s21
  s_mov_b32    s58, s21
  s_mov_b32    s59, s21
.Lp2hcuf_w_done:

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

  v_lshrrev_b32_e32 v71, 3, v0            ; rl (0..3)
  v_and_b32_e32     v72, 7, v0            ; q (0..7)
  v_lshrrev_b32_e32 v74, 2, v72           ; h (0..1)
  v_and_b32_e32     v73, 3, v72           ; sub_pair (0..3)
  v_mul_lo_u32      v69, v71, s17         ; hdr_off = rl * nb01 (144)
  v_lshlrev_b32_e32 v74, 6, v74           ; h * 64
  v_add_nc_u32_e32  v70, v69, v74
  v_lshlrev_b32_e32 v74, 4, v73           ; sub_pair * 16
  v_add_nc_u32_e32  v70, v70, v74
  v_add_nc_u32_e32  v70, 16,  v70         ; qs_off
  v_lshlrev_b32_e32 v73, 3, v73           ; sub_pair * 8
  v_lshlrev_b32_e32 v74, 2, v71           ; rl * 4
  s_mov_b32         s79, 0x01010101

  s_waitcnt vmcnt(0)
  global_load_b32  v26, v74, s[22:23]
  global_load_b32  v27, v74, s[62:63]
  global_load_b32  v28, v74, s[64:65]
  global_load_b32  v29, v74, s[66:67]
)ASM";
    emit_ld_str(32, 36, 8);
    emit_ld_str(40, 44, 10);
    emit_ld_str(48, 52, 48);
    s += R"ASM(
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

  v_lshrrev_b32_e32 v8, 2, v72
  v_and_b32_e32     v9, 3, v72
)ASM";
    emit_pq4_2_mul144(s, 8, 8, 10);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 5,  v9
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s74, 0x0000ff00
  s_mov_b32 s75, 0x07070707
  s_mov_b32 s76, 0x01010101
  s_lshl_b32 s46, s17, 2
  s_lshl_b32 s47, s29, 5
  v_mov_b32_e32 v68, s47

  ; Pass 0: j0..j3
  s_waitcnt vmcnt(4)
)ASM";
    emit_stream_acc(32, 36, 56, 26, true);
    emit_ld_str(32, 36, 50);
    s += "  s_waitcnt vmcnt(4)\n";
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
    emit_ld_str(40, 44, 8);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(48, 52, 58, 28, false);
    emit_ld_str(48, 52, 10);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(32, 36, 59, 29, false);
    s += R"ASM(  global_load_b32  v26, v74, s[22:23] offset:16
  global_load_b32  v27, v74, s[62:63] offset:16
  global_load_b32  v28, v74, s[64:65] offset:16
  global_load_b32  v29, v74, s[66:67] offset:16
)ASM";
    emit_ld_str(32, 36, 48);
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v72
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v74, v1, s[30:31]
  v_add_nc_u32_e32 v3, v68, v74
  ds_store_b32 v3, v1 offset:512
  s_mov_b32 exec_lo, s42

  ; Pass 1: j4..j7
  s_waitcnt vmcnt(2)
)ASM";
    emit_stream_acc(40, 44, 56, 26, true);
    emit_ld_str(40, 44, 50);
    emit_stream_acc(48, 52, 57, 27, false);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_stream_acc(32, 36, 58, 28, false);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_stream_acc(40, 44, 59, 29, false);

    s += R"ASM(  s_load_b64   s[46:47], s[0:1], 0x40
  s_load_b32   s52,      s[0:1], 0x48
  s_load_b64   s[54:55], s[0:1], 0x50
  s_load_b32   s53,      s[0:1], 0x58
  v_cmp_eq_u32_e32 vcc_lo, 0, v72
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v74, v1, s[30:31] offset:16
  v_add_nc_u32_e32 v3, v68, v74
  ds_store_b32 v3, v1 offset:528
  s_mov_b32 exec_lo, s42
  s_waitcnt_vscnt null, 0
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_or_b32     s45, s54, s55
  s_or_b32     s44, s44, s45
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2hcuf_exit
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lp2hcuf_w0
  s_cmp_eq_u32 s29, 1
  s_cbranch_scc0 .Lp2hcuf_exit

  ; Wave 1: quantize 128 floats from LDS[512..1023] -> 8 Q8_16 blocks (192 B: [16B qs, f32 d, f32 s_div4] x 8)
  s_or_b32     s44, s54, s55
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2hcuf_exit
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
  v_max_f32_dpp v8,  v8,  v8  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_max_f32_dpp v8,  v8,  v8  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_mul_f32_e32 v12, s55, v8
  v_mul_f32_e32 v13, 0x3e800000, v10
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
  s_branch .Lp2hcuf_exit

.Lp2hcuf_w0:
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2hcuf_exit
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

// 2j. hc_up_gate_mean_pq4_2_q8_q8out_gx64: ka_hc_up_gate_mean_t (wg=128, gx=div_ceil(n_embd,32), gy=nt, lds=416 B)
//     4 waves/WG (32 cols/WG) -> gx=64 WGs for n_embd=2048 (saturates all 40 CUs vs 16 WGs in wg=512!).
//     Last of the 4 WGs per 128-col block (atomic counter in q8_1_va) immediately emits q8_pq128r from GL2!
inline void append_hc_up_gate_mean_pq4_2_q8_q8out_gx64(std::string & s, bool is_gfx12 = false) {
    if (is_gfx12) return;
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_ld_str = [&](int q0, int h0, int sp) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v70, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s42, s79\n"
            "  global_load_b128 v[%d:%d], v69, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s42\n",
            q0, q0 + 3, sp, sp + 1, nt,
            h0, h0 + 3, sp, sp + 1, nt);
        s += b;
    };
    auto emit_stream_acc = [&](int q0, int h0, int s_w, int v_xn, bool first) {
        char sb[1024];
        s += "  v_mov_b32_e32 v2, 0\n";
        emit_pq4_2_q8_row32(s, q0, h0, 2, 73, 288, 58, 74, 75, 76, 75, 76);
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
.kernel hc_up_gate_mean_pq4_2_q8_q8out_gx64
  .workgroup_id x y
  .vgprs 80
  .sgprs 80
  .lds 416
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va(8:9), lo_f32_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va(12:13), w_va(14:15)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2hcgx", 0, 50, 51, 42, 43, 288, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0             ; wave (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lp2hcgx_skip_lold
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
.Lp2hcgx_skip_lold:

  s_or_b32     s44, s14, s15
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2hcgx_const_w
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[56:59], s[44:45], 0x0
  s_branch     .Lp2hcgx_w_done
.Lp2hcgx_const_w:
  s_mov_b32    s56, s21
  s_mov_b32    s57, s21
  s_mov_b32    s58, s21
  s_mov_b32    s59, s21
.Lp2hcgx_w_done:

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

  v_lshrrev_b32_e32 v71, 3, v0            ; rl (0..3)
  v_and_b32_e32     v72, 7, v0            ; q (0..7)
  v_lshrrev_b32_e32 v74, 2, v72           ; h (0..1)
  v_and_b32_e32     v73, 3, v72           ; sub_pair (0..3)
  v_mul_lo_u32      v69, v71, s17         ; hdr_off = rl * nb01 (144)
  v_lshlrev_b32_e32 v74, 6, v74           ; h * 64
  v_add_nc_u32_e32  v70, v69, v74
  v_lshlrev_b32_e32 v74, 4, v73           ; sub_pair * 16
  v_add_nc_u32_e32  v70, v70, v74
  v_add_nc_u32_e32  v70, 16,  v70         ; qs_off
  v_lshlrev_b32_e32 v73, 3, v73           ; sub_pair * 8
  v_lshlrev_b32_e32 v74, 2, v71           ; rl * 4
  s_mov_b32         s79, 0x01010101

  s_waitcnt vmcnt(0)
  global_load_b32  v26, v74, s[22:23]
  global_load_b32  v27, v74, s[62:63]
  global_load_b32  v28, v74, s[64:65]
  global_load_b32  v29, v74, s[66:67]
)ASM";
    emit_ld_str(32, 36, 8);
    emit_ld_str(40, 44, 10);
    emit_ld_str(48, 52, 48);
    s += R"ASM(
  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lp2hcgx_after_q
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
.Lp2hcgx_after_q:
  s_barrier

  v_lshrrev_b32_e32 v8, 2, v72
  v_and_b32_e32     v9, 3, v72
)ASM";
    emit_pq4_2_mul144(s, 8, 8, 10);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 5,  v9
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s74, 0x0000ff00
  s_mov_b32 s75, 0x07070707
  s_mov_b32 s76, 0x01010101
  s_lshl_b32 s46, s17, 2

  ; ---- Pass 0: j0..j3 ----
  s_waitcnt vmcnt(4)
)ASM";
    emit_stream_acc(32, 36, 56, 26, true);
    emit_ld_str(32, 36, 50);
    s += "  s_waitcnt vmcnt(4)\n";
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
    emit_ld_str(40, 44, 8);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(48, 52, 58, 28, false);
    emit_ld_str(48, 52, 10);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_stream_acc(32, 36, 59, 29, false);
    s += R"ASM(  global_load_b32  v26, v74, s[22:23] offset:16
  global_load_b32  v27, v74, s[62:63] offset:16
  global_load_b32  v28, v74, s[64:65] offset:16
  global_load_b32  v29, v74, s[66:67] offset:16
)ASM";
    emit_ld_str(32, 36, 48);
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v72
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v74, v1, s[30:31] glc
  s_mov_b32 exec_lo, s42

  ; ---- Pass 1: j4..j7 ----
  s_waitcnt vmcnt(2)
)ASM";
    emit_stream_acc(40, 44, 56, 26, true);
    emit_ld_str(40, 44, 50);
    emit_stream_acc(48, 52, 57, 27, false);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_stream_acc(32, 36, 58, 28, false);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_stream_acc(40, 44, 59, 29, false);

    s += R"ASM(  s_load_b64   s[46:47], s[0:1], 0x40     ; q8_va
  s_load_b32   s52,      s[0:1], 0x48     ; q8_nb1
  s_load_b64   s[54:55], s[0:1], 0x50     ; sync_va (via q8_1_va)
  v_cmp_eq_u32_e32 vcc_lo, 0, v72
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v74, v1, s[30:31] offset:16 glc dlc
  s_mov_b32 exec_lo, s42
  s_waitcnt_vscnt null, 0
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lp2hcgx_exit
  s_or_b32     s45, s54, s55
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lp2hcgx_exit
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lp2hcgx_exit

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
  s_waitcnt_depctr depctr_va_sdst(0)
  s_cmp_eq_u32 s59, 3
  s_cbranch_scc0 .Lp2hcgx_exit

  ; 4th and last WG of this 128-col block: reset counter to 0 and emit q8_pq128r from GL2!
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
    emit_pq4_2_fwht128_q8_contig(s, 4, 5, 6, 7, 16, 12, 0, 46, 54);
    s += R"ASM(.Lp2hcgx_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 3. mul_mat_id_w32_pq4_2_q8_r2: ka_mul_mat_id_t (wg=128, 8 rows/WG, gx=div_ceil(N,8), gy=n_used, gz=n_tok, lds=128 B)
inline void append_mul_mat_id_w32_pq4_2_q8_r2(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_w32_pq4_2_q8_r2
  .workgroup_id x y z
  .vgprs 88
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lpq42id", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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
    emit_pq4_2_q8_r2_body(s, ".Lpq42id_", false, false, false, is_gfx12);
    s += ".end_kernel\n";
}

// 3b. mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2: ka_mul_mat_id_glu_q4k_bias_se_t (wg=128, gx=div_ceil(N,4), gy=n_used, lds=128 B)
//     1,024 elem/iter (global_load_b128) + double-buffered X + paired 2-wide v_xad_u32 at .vgprs 88 (max occupancy!).
inline void append_mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_load_x = [&](int x0) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
            "  global_load_b128 v[%d:%d], v9, s[34:35] offset:16\n"
            "  global_load_b32  v%d,      v8, s[34:35] offset:128\n",
            x0, x0 + 3, x0 + 4, x0 + 7, x0 + 8);
        s += b;
    };
    auto emit_load_w = [&](int qA, int qB, int hA, int hB) {
        char b[512];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v7, s[8:9]%s\n"
            "  global_load_b128 v[%d:%d], v7, s[10:11]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[%d:%d], v6, s[8:9]%s\n"
            "  global_load_b128 v[%d:%d], v6, s[10:11]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            qA, qA + 3, nt,
            qB, qB + 3, nt,
            hA, hA + 3, nt,
            hB, hB + 3, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2
  .workgroup_id x y
  .vgprs 88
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2idglu", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v15, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v15
  s_waitcnt_depctr depctr_va_sdst(0)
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
  v_lshrrev_b32_e32 v3,  2, v0
  v_and_b32_e32     v4,  3, v0
  v_lshlrev_b32_e32 v5,  3, v4
  v_lshrrev_b32_e32 v10, 1, v3
  v_and_b32_e32     v11, 1, v3
)ASM";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v6, v12
  v_lshlrev_b32_e32 v12, 4, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
)ASM";
    emit_pq4_2_mul144(s, 8, 3, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  5, v4
  v_add_nc_u32_e32  v9,  v8, v9
  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  s_mov_b32 s63, 0x01010101
  s_lshr_b32 s68, s16, 2
  s_and_b32  s69, s16, 3
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_tail
)ASM";
    emit_load_x(16);
    emit_load_w(34, 38, 42, 46);
    s += R"ASM(  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_last_A
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_x(25);
    emit_load_w(50, 54, 58, 62);
    s += R"ASM(
.Lp2idglu_lp:
  s_waitcnt vmcnt(7)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 16, 5, 0, 66);
    s += R"ASM(  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_last_B
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_x(16);
    emit_load_w(34, 38, 42, 46);
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 1, 54, 62, 2, 25, 5, 0, 66);
    s += R"ASM(  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglu_last_A
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_x(25);
    emit_load_w(50, 54, 58, 62);
    s += R"ASM(  s_branch .Lp2idglu_lp

.Lp2idglu_last_A:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 16, 5, 0, 66);
    s += R"ASM(  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
  s_branch .Lp2idglu_tail

.Lp2idglu_last_B:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 1, 54, 62, 2, 25, 5, 0, 66);
    s += R"ASM(  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0

.Lp2idglu_tail:
  s_cmp_eq_u32 s69, 0
  s_cbranch_scc1 .Lp2idglu_reduce
  s_sub_u32         s70, s69, 1
  v_min_u32_e32     v10, s70, v10
)ASM";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v6, v12
  v_lshlrev_b32_e32 v12, 4, v4
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
  v_lshl_or_b32     v12, v10, 1, v11
)ASM";
    emit_pq4_2_mul144(s, 8, 12, 13);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  5, v4
  v_add_nc_u32_e32  v9,  v8, v9
)ASM";
    emit_load_x(16);
    emit_load_w(34, 38, 42, 46);
    s += R"ASM(  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
)ASM";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 50, 38, 46, 51, 16, 5, 0, 66);
    s += R"ASM(  s_lshl_b32        s70, s69, 3
  v_cmp_gt_u32_e32  vcc_lo, s70, v0
  v_cndmask_b32_e32 v50, 0, v50, vcc_lo
  v_cndmask_b32_e32 v51, 0, v51, vcc_lo
  v_add_f32_e32 v1, v1, v50
  v_add_f32_e32 v2, v2, v51

.Lp2idglu_reduce:
  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_half_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf
  v_add_f32_dpp v2, v2, v2 row_mirror row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v34, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v34
  v_mov_b32_e32 v14, 0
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

// 3b2. mul_mat_id_glu_w32_pq4_2_q8_r2x2: ka_mul_mat_id_glu_q4k_bias_se_t (wg=128, gx=div_ceil(N,8), gy=n_used, lds=128 B)
//      2 output rows/wave (g0, u0, g1, u1 = 4 weight rows/wave, 8 outputs/WG), 1,024 elem/iter + double-buffered X at .vgprs 88!
inline void append_mul_mat_id_glu_w32_pq4_2_q8_r2x2(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_load_x = [&](int x0) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
            "  global_load_b128 v[%d:%d], v9, s[34:35] offset:16\n"
            "  global_load_b32  v%d,      v8, s[34:35] offset:128\n",
            x0, x0 + 3, x0 + 4, x0 + 7, x0 + 8);
        s += b;
    };
    auto emit_load_pair = [&](int qA, int qB, int hA, int hB, int sA, int sB) {
        char b[512];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v7, s[%d:%d]%s\n"
            "  global_load_b128 v[%d:%d], v7, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[%d:%d], v6, s[%d:%d]%s\n"
            "  global_load_b128 v[%d:%d], v6, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            qA, qA + 3, sA, sA + 1, nt,
            qB, qB + 3, sB, sB + 1, nt,
            hA, hA + 3, sA, sA + 1, nt,
            hB, hB + 3, sB, sB + 1, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_id_glu_w32_pq4_2_q8_r2x2
  .workgroup_id x y
  .vgprs 88
  .sgprs 80
  .lds 128
  .kernarg_size 144
  .max_workgroup_size 128
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va, up_va
  s_load_b64  s[34:35], s[0:1], 0x10      ; src1_q8_pq128r_va
  s_load_b64  s[36:37], s[0:1], 0x18      ; ids_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va
  s_load_b128 s[16:19], s[0:1], 0x50      ; K_sb, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x60      ; nb01, nb02, nb11, ids_nb0
  s_load_b64  s[24:25], s[0:1], 0x70      ; dst_nb1, dst_nb2
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2idglux2", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v15, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v15
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29              ; r0 = tgid_x*8 + wave*2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idglux2_exit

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
  s_cbranch_scc0 .Lp2idglux2_nox
  s_mul_i32    s46, s3, s22
  s_mul_hi_u32 s47, s3, s22
  s_add_u32    s34, s34, s46
  s_addc_u32   s35, s35, s47
.Lp2idglux2_nox:

  s_mul_i32    s46, s3, s23
  s_load_b32   s39, s[36:37], s46
  s_waitcnt    lgkmcnt(0)
  s_cmp_ge_u32 s39, s18
  s_cbranch_scc1 .Lp2idglux2_zero

  s_mul_i32    s46, s39, s21
  s_mul_hi_u32 s47, s39, s21
  s_add_u32    s8,  s8,  s46
  s_addc_u32   s9,  s9,  s47
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47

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
  v_lshrrev_b32_e32 v13, 2, v0            ; blk_half (0..7)
  v_and_b32_e32     v14, 3, v0            ; sub_pair (0..3)
  v_lshlrev_b32_e32 v5,  3, v14           ; sub_pair * 8
  v_lshrrev_b32_e32 v10, 1, v13           ; sb (0..3)
  v_and_b32_e32     v11, 1, v13           ; h (0..1)
)ASM";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v6, v12
  v_lshlrev_b32_e32 v12, 4, v14
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
)ASM";
    emit_pq4_2_mul144(s, 8, 13, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  5, v14
  v_add_nc_u32_e32  v9,  v8, v9
  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  s_mov_b32 s63, 0x01010101
  s_lshr_b32 s68, s16, 2
  s_and_b32  s69, s16, 3
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglux2_tail
)ASM";
    emit_load_x(16);
    emit_load_pair(34, 38, 42, 46, 8, 10);
    emit_load_pair(50, 54, 58, 62, 48, 50);
    s += R"ASM(  s_sub_u32 s68, s68, 1
.Lp2idglux2_lp:
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 16, 5, 0, 66);
    s += R"ASM(  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglux2_last23_A
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_x(25);
    emit_load_pair(34, 38, 42, 46, 8, 10);
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 3, 54, 62, 4, 16, 5, 0, 66);
    s += R"ASM(  s_add_u32  s48, s48, 576
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 576
  s_addc_u32 s51, s51, 0
)ASM";
    emit_load_pair(50, 54, 58, 62, 48, 50);
    s += R"ASM(  s_sub_u32 s68, s68, 1
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 1, 38, 46, 2, 25, 5, 0, 66);
    s += R"ASM(  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lp2idglux2_last23_B
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_x(16);
    emit_load_pair(34, 38, 42, 46, 8, 10);
    s += "  s_waitcnt vmcnt(7)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 3, 54, 62, 4, 25, 5, 0, 66);
    s += R"ASM(  s_add_u32  s48, s48, 576
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 576
  s_addc_u32 s51, s51, 0
)ASM";
    emit_load_pair(50, 54, 58, 62, 48, 50);
    s += R"ASM(  s_sub_u32 s68, s68, 1
  s_branch .Lp2idglux2_lp

.Lp2idglux2_last23_A:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 3, 54, 62, 4, 16, 5, 0, 66);
    s += R"ASM(  s_branch .Lp2idglux2_last_adv
.Lp2idglux2_last23_B:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 3, 54, 62, 4, 25, 5, 0, 66);
    s += R"ASM(.Lp2idglux2_last_adv:
  s_add_u32  s48, s48, 576
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, 576
  s_addc_u32 s51, s51, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0

.Lp2idglux2_tail:
  s_cmp_eq_u32 s69, 0
  s_cbranch_scc1 .Lp2idglux2_reduce
  s_sub_u32         s70, s69, 1
  v_min_u32_e32     v10, s70, v10
)ASM";
    emit_pq4_2_mul144(s, 6, 10, 12);
    s += R"ASM(  v_lshlrev_b32_e32 v12, 6, v11
  v_add_nc_u32_e32  v7,  v6, v12
  v_lshlrev_b32_e32 v12, 4, v14
  v_add_nc_u32_e32  v7,  v7, v12
  v_add_nc_u32_e32  v7,  16, v7
  v_lshl_or_b32     v12, v10, 1, v11
)ASM";
    emit_pq4_2_mul144(s, 8, 12, 15);
    s += R"ASM(  v_lshlrev_b32_e32 v9,  5, v14
  v_add_nc_u32_e32  v9,  v8, v9
)ASM";
    emit_load_x(16);
    emit_load_pair(34, 38, 42, 46, 8, 10);
    emit_load_pair(50, 54, 58, 62, 48, 50);
    s += R"ASM(  s_waitcnt vmcnt(4)
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
)ASM";
    emit_pq4_2_q8_row32_pair(s, 34, 42, 25, 38, 46, 26, 16, 5, 0, 66);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 50, 58, 27, 54, 62, 28, 16, 5, 0, 66);
    s += R"ASM(  s_lshl_b32        s70, s69, 3
  v_cmp_gt_u32_e32  vcc_lo, s70, v0
  v_cndmask_b32_e32 v25, 0, v25, vcc_lo
  v_cndmask_b32_e32 v26, 0, v26, vcc_lo
  v_cndmask_b32_e32 v27, 0, v27, vcc_lo
  v_cndmask_b32_e32 v28, 0, v28, vcc_lo
  v_add_f32_e32 v1, v1, v25
  v_add_f32_e32 v2, v2, v26
  v_add_f32_e32 v3, v3, v27
  v_add_f32_e32 v4, v4, v28

.Lp2idglux2_reduce:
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
  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  ds_swizzle_b32 v34, v3 offset:0x401f
  ds_swizzle_b32 v35, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v33
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v35
  v_mov_b32_e32 v14, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lp2idglux2_exit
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
  s_cbranch_scc0 .Lp2idglux2_st1
  global_store_b64 v14, v[1:2], s[30:31]
  s_branch .Lp2idglux2_exit
.Lp2idglux2_st1:
  global_store_b32 v14, v1, s[30:31]
  s_branch .Lp2idglux2_exit
.Lp2idglux2_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lp2idglux2_exit
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  s_add_u32    s45, s28, 1
  s_cmp_lt_u32 s45, s17
  s_cbranch_scc0 .Lp2idglux2_st1
  global_store_b64 v14, v[1:2], s[30:31]
.Lp2idglux2_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 3c. mul_mat_id_w32_pq4_2_k512_r8_lds: ka_mul_mat_id_q4k_bias_se_t (wg=128, K=512, 32 rows/WG, lds=704 B)
//     Inline H_128*D FWHT overlapped with 3-pair DRAM prefetch; LDS 0..575=x_q8r[4], 576..703=LUT.
inline void append_mul_mat_id_w32_pq4_2_k512_r8_lds(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_ld_pair = [&](int q0, int h0, int sp) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v70, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s42, s65\n"
            "  global_load_b128 v[%d:%d], v69, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s42\n",
            q0, q0 + 3, sp, sp + 1, nt,
            h0, h0 + 3, sp, sp + 1, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_id_w32_pq4_2_k512_r8_lds
  .workgroup_id x y z
  .vgprs 80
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
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2idk5", 0, 50, 51, 42, 43, 576, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt_depctr depctr_va_sdst(0)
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
  global_load_b32 v58, v2, s[34:35]
  global_load_b32 v59, v2, s[34:35] offset:128
  global_load_b32 v60, v2, s[34:35] offset:256
  global_load_b32 v61, v2, s[34:35] offset:384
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
)ASM";
    emit_pq4_2_mul144(s, 69, 15, 14);
    s += R"ASM(  v_mul_lo_u32      v12, v12, s20
  v_add_nc_u32_e32  v69, v69, v12
  v_lshlrev_b32_e32 v70, 6, v25
  v_add_nc_u32_e32  v70, v69, v70
  v_lshlrev_b32_e32 v12, 4, v13
  v_add_nc_u32_e32  v70, v70, v12
  v_add_nc_u32_e32  v70, 16, v70
  s_mov_b32         s65, 0x01010101

  s_waitcnt vmcnt(0)
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idk5_skip_w1
)ASM";
    emit_ld_pair(26, 30, 8);
    emit_ld_pair(34, 38, 10);
    emit_ld_pair(42, 46, 70);
    s += ".Lp2idk5_skip_w1:\n";
    emit_pq4_2_fwht128_wave32(s, 58, 59, 60, 61, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
)ASM";
    emit_pq4_2_q8_store_lds(s, 58, 59, 60, 61, 68, 50, 42, 60);
    s += R"ASM(
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idk5_skip_w2
)ASM";
    emit_ld_pair(50, 54, 72);
    s += R"ASM(.Lp2idk5_skip_w2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idk5_exit

)ASM";
    emit_pq4_2_mul144(s, 8, 11, 9);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 5,   v13
  v_add_nc_u32_e32  v9, v8,  v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 26, 30, 1, 34, 38, 2, 16, 7, 576, 58);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32_pair(s, 42, 46, 3, 50, 54, 4, 16, 7, 576, 58);

    s += R"ASM(  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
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
  ds_swizzle_b32 v8,  v1 offset:0x401f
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
inline void emit_pq4_2_q8_m8_body(std::string & s, const std::string & pfx, bool is_moe, bool is_gfx12 = false, int mode = 0, bool skip_lut_init = false) {
    if (!skip_lut_init) {
        emit_pq4_2_init_lut_lds(s, pfx, 0, 47, 48, 58, 0, false);
    }
    const char * nt = is_moe ? pq4_2_nt_hint(is_gfx12) : "";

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
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b64  v[35:36], v21, s[8:9]%s\n"
            "  global_load_b64  v[40:41], v21, s[10:11]%s\n"
            "  s_and_saveexec_b32 s66, s73\n"
            "  global_load_b128 v[48:51], v20, s[8:9]%s\n"
            "  global_load_b128 v[52:55], v20, s[10:11]%s\n"
            "  s_mov_b32 exec_lo, s66\n",
            nt, nt, nt, nt);
        s += b;
    };
    auto emit_unpack_w = [&]() {
        s +=
            "  ds_swizzle_b32    v48, v48 offset:0x0010\n"
            "  ds_swizzle_b32    v49, v49 offset:0x0010\n"
            "  ds_swizzle_b32    v50, v50 offset:0x0010\n"
            "  ds_swizzle_b32    v51, v51 offset:0x0010\n"
            "  ds_swizzle_b32    v52, v52 offset:0x0010\n"
            "  ds_swizzle_b32    v53, v53 offset:0x0010\n"
            "  ds_swizzle_b32    v54, v54 offset:0x0010\n"
            "  ds_swizzle_b32    v55, v55 offset:0x0010\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_mov_b32         vcc_lo, 0xff00ff00\n"
            "  v_cndmask_b32_e32 v39, v48, v49, vcc_lo\n"
            "  v_cndmask_b32_e32 v45, v50, v51, vcc_lo\n"
            "  v_cndmask_b32_e32 v44, v52, v53, vcc_lo\n"
            "  v_cndmask_b32_e32 v46, v54, v55, vcc_lo\n"
            "  v_lshrrev_b32_e32 v45, v19, v45\n"
            "  v_and_b32_e32     v45, 15,  v45\n"
            "  v_lshlrev_b32_e32 v45, 3,   v45\n"
            "  ds_load_b64       v[47:48], v45 offset:0\n"
            "  v_lshrrev_b32_e32 v46, v19, v46\n"
            "  v_and_b32_e32     v46, 15,  v46\n"
            "  v_lshlrev_b32_e32 v46, 3,   v46\n"
            "  ds_load_b64       v[49:50], v46 offset:0\n"
            "  s_waitcnt lgkmcnt(0)\n";
        emit_pq4_2_unpack_16w_inplace(s, 35, 36, 47, 48, 61, 72, 60, 35, 36, 37, 38, 51, 52, 53, 54);
        emit_pq4_2_unpack_16w_inplace(s, 40, 41, 49, 50, 61, 72, 60, 40, 41, 42, 43, 51, 52, 53, 54);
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
        "  v_and_b32_e32     v48, 1, v17\n";       // h (0..1)
    emit_pq4_2_mul144(s, 20, 47, 49);
    s +=
        "  v_lshlrev_b32_e32 v49, 6, v48\n"
        "  v_add_nc_u32_e32  v21, v20, v49\n"
        "  v_lshlrev_b32_e32 v49, 3, v18\n"
        "  v_add_nc_u32_e32  v21, v21, v49\n"
        "  v_add_nc_u32_e32  v21, 16, v21\n";      // qs_off
    emit_pq4_2_mul144(s, 22, 17, 49);
    s +=
        "  v_lshlrev_b32_e32 v23, 4, v18\n"
        "  v_add_nc_u32_e32  v23, v22, v23\n"      // x_off
        "  s_mov_b32 s60, 0x0000ff00\n"
        "  s_mov_b32 s61, 0x07070707\n"
        "  s_mov_b32 s72, 0x01010101\n"
        "  s_mov_b32 s73, 0x00010001\n"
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
        "  v_mov_b32_e32     v20, s59\n"
        "  v_lshlrev_b32_e32 v21, 6, v48\n"
        "  v_lshlrev_b32_e32 v49, 3, v18\n"
        "  v_add_nc_u32_e32  v21, v21, v49\n"
        "  v_add_nc_u32_e32  v21, 16, v21\n"
        "  v_add_nc_u32_e32  v21, s59, v21\n";
    emit_pq4_2_mul144(s, 22, 48, 49);
    s +=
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
            "  ds_swizzle_b32 v55, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v56, v%d offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v55\n"
            "  v_add_f32_e32 v%d, v%d, v56\n",
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a1, a0, a0, a1, a1);
        s += sb;
        if (mode == 2) {
            const int pr = 48 + t;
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
                "  v_mul_f32_e32 v55, s67, v%d\n"
                "  v_mul_f32_e32 v56, s67, v%d\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s66, vcc_lo\n"
                "  s_cbranch_execz %sst_dn_%d\n"
                "  global_atomic_add_f32 v%d, v55, s[62:63]\n"
                "  s_add_u32 s64, s28, 1\n"
                "  s_cmp_lt_u32 s64, s17\n"
                "  s_cbranch_scc0 %sst_dn_%d\n"
                "  global_atomic_add_f32 v%d, v56, s[62:63] offset:4\n"
                "%sst_dn_%d:\n"
                "  s_mov_b32 exec_lo, s66\n",
                pr, pr, a0, a1, 32 + 2 * t, 33 + 2 * t, pfx.c_str(), t, 32 + 2 * t, pfx.c_str(), t, 33 + 2 * t, pfx.c_str(), t);
            s += stb;
        } else {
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
            if (mode == 1) {
                char stb[1024];
                std::snprintf(stb, sizeof(stb),
                    "  v_mul_f32_e32 v55, 0xbfb8aa3b, v%d\n"
                    "  v_exp_f32_e32 v55, v55\n"
                    "  v_add_f32_e32 v55, 1.0, v55\n"
                    "  v_rcp_f32_e32 v55, v55\n"
                    "  v_mul_f32_e32 v55, v%d, v55\n"
                    "  v_mul_f32_e32 v55, v55, v%d\n"
                    "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                    "  s_and_saveexec_b32 s66, vcc_lo\n"
                    "  s_cbranch_execz %sst_dn_%d\n"
                    "  global_store_b32 v24, v55, s[62:63]\n"
                    "%sst_dn_%d:\n"
                    "  s_mov_b32 exec_lo, s66\n",
                    a0, a0, a1, pfx.c_str(), t, pfx.c_str(), t);
                s += stb;
            } else {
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
        }
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}

// 3d. mul_mat_w32_pq4_2_q8_m8: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=div_ceil(M,8), gz=B, K=K/256, lds=128 B)
inline void append_mul_mat_w32_pq4_2_q8_m8(std::string & s, bool is_gfx12 = false) {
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
    emit_pq4_2_q8_m8_body(s, ".Lp2m8_", false, is_gfx12);
}

// 3e. mul_mat_qkv4_pq4_2_q8_m8: ka_mul_mat_qkv4_m8_t (wg=32, gx=g0+g1+g2+g3, gy=div_ceil(M,8), K_blk=K/256, lds=128 B)
inline void append_mul_mat_qkv4_pq4_2_q8_m8(std::string & s, bool is_gfx12 = false) {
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
    emit_pq4_2_q8_m8_body(s, ".Lp2qkv4m8_", false, is_gfx12);
}

// 3f. mul_mat_id_t8_pq4_2_q8: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks8, K=K/256, lds=128 B)
inline void append_mul_mat_id_t8_pq4_2_q8(std::string & s, bool is_gfx12 = false) {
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
    emit_pq4_2_q8_m8_body(s, ".Lp2idt8_", true, is_gfx12);
}

// 3g. mul_mat_id_t8_glu_pq4_2_q8: ka_mul_mat_id_glu_t (96 B, wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks8, K=K/256, lds=128 B)
//     Fused 2-row-per-wave MoE Gate+Up+SwiGLU for PQ4_2 x Q8_PQ128R (adjacent-row DRAM fetches, zero X reload for count<=2!)
inline void append_mul_mat_id_t8_glu_pq4_2_q8(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    s += R"ASM(
.kernel mul_mat_id_t8_glu_pq4_2_q8
  .workgroup_id x y z
  .vgprs 96
  .sgprs 80
  .lds 128
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va(8:9), up_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va(12:13), tasks8_va(14:15)
  s_load_b64  s[70:71], s[0:1], 0x20      ; dst_va(70:71)
  s_load_b128 s[16:19], s[0:1], 0x28      ; K_sb(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x38      ; nb_g1(20), nb_g2(21), nb_u1(22), nb_u2(23)
  s_load_b64  s[24:25], s[0:1], 0x48      ; nb11(24), nb12(25)
  s_load_b64  s[26:27], s[0:1], 0x58      ; dst_nb1(26), dst_nb2(27)
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2idgt8", 0, 58, 59, 62, 63, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s67, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s67, s67, 1                ; wave * 2
  s_add_u32    s28, s28, s67              ; r0 = wg_x*8 + wave*2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2idgt8_exit

  s_mul_i32    s62, s4, 40
  s_mul_hi_u32 s63, s4, 40
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63
  s_load_b64   s[30:31], s[14:15], 0x0
  s_load_b128  s[48:51], s[14:15], 0x8
  s_load_b128  s[52:55], s[14:15], 0x18
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lp2idgt8_exit
  s_min_u32    s29, s31, 8

  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s70, s62
  s_addc_u32   s15, s71, s63

  s_cmp_ge_u32 s30, s18
  s_cbranch_scc0 .Lp2idgt8_exp_ok
  v_mov_b32_e32 v40, 0
  v_mov_b32_e32 v71, 0
  v_mov_b32_e32 v72, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s66, vcc_lo
  s_cbranch_execz .Lp2idgt8_exit
)ASM";
    for (int t = 0; t < 8; ++t) {
        const int pr = 48 + t;
        char zb[1024];
        if (t > 0) {
            std::snprintf(zb, sizeof(zb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lp2idgt8_exit\n", t);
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
            "  s_cbranch_scc0 .Lp2idgt8_z1_%d\n"
            "  global_store_b64 v40, v[71:72], s[62:63]\n"
            "  s_branch .Lp2idgt8_zd_%d\n"
            ".Lp2idgt8_z1_%d:\n"
            "  global_store_b32 v40, v71, s[62:63]\n"
            ".Lp2idgt8_zd_%d:\n",
            pr, pr, t, t, t, t);
        s += zb;
    }
    s += R"ASM(
  s_branch .Lp2idgt8_exit
.Lp2idgt8_exp_ok:
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2idgt8_hasx
  s_mov_b32    s24, 0
.Lp2idgt8_hasx:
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
                "  s_cbranch_scc0 .Lp2idgt8_xc_%d\n"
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
                "  s_branch .Lp2idgt8_xd_%d\n"
                ".Lp2idgt8_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lp2idgt8_xd_%d:\n",
                t, t, pr, pr, sp, sp + 1, sp, sp, sp + 1, sp + 1, t, t, sp, sp + 1, t);
        }
        s += xb;
    }
    s += R"ASM(
  s_sub_u32    s64, s17, 1
  s_add_u32    s65, s28, 1
  s_min_u32    s65, s65, s64
  ; up_r0(s[74:75]), up_r1(s[76:77])
  s_mul_i32    s62, s30, s23
  s_mul_hi_u32 s63, s30, s23
  s_add_u32    s74, s10, s62
  s_addc_u32   s75, s11, s63
  s_mul_i32    s62, s65, s22
  s_mul_hi_u32 s63, s65, s22
  s_add_u32    s76, s74, s62
  s_addc_u32   s77, s75, s63
  s_mul_i32    s62, s28, s22
  s_mul_hi_u32 s63, s28, s22
  s_add_u32    s74, s74, s62
  s_addc_u32   s75, s75, s63
  ; gate_r0(s[8:9]), gate_r1(s[10:11])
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
  v_mov_b32_e32     v40, 0
  v_lshrrev_b32_e32 v33, 3, v0            ; half_id (0..3)
  v_and_b32_e32     v34, 7, v0            ; sub (0..7)
  v_lshlrev_b32_e32 v35, 2, v34           ; sub * 4
  v_lshrrev_b32_e32 v63, 1, v33           ; sb (0..1)
  v_and_b32_e32     v64, 1, v33           ; h (0..1)
)ASM";
    emit_pq4_2_mul144(s, 36, 63, 65);
    s += R"ASM(
  v_lshlrev_b32_e32 v65, 6, v64
  v_add_nc_u32_e32  v37, v36, v65
  v_lshlrev_b32_e32 v65, 3, v34
  v_add_nc_u32_e32  v37, v37, v65
  v_add_nc_u32_e32  v37, 16, v37          ; qs_off
)ASM";
    emit_pq4_2_mul144(s, 38, 33, 65);
    s += R"ASM(
  v_lshlrev_b32_e32 v39, 4, v34
  v_add_nc_u32_e32  v39, v38, v39         ; x_off
  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s72, 0x01010101
  s_mov_b32 s73, 0x00010001
  s_lshr_b32 s56, s16, 1                  ; n_pairs = K_sb / 2
  s_and_b32  s57, s16, 1                  ; tail_sb = K_sb & 1
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lp2idgt8_tail
)ASM";

    auto emit_load_x = [&](int buf_base, int tok) {
        const int sp = 32 + tok * 2;
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v39, s[%d:%d]\n"
            "  global_load_b32  v%d,      v38, s[%d:%d] offset:128\n",
            buf_base, buf_base + 3, sp, sp + 1,
            buf_base + 4, sp, sp + 1);
        s += b;
    };
    auto emit_load_w_into = [&](int sp0, int sp1, int q0, int q1, int h0, int h1) {
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b64  v[%d:%d], v37, s[%d:%d]%s\n"
            "  global_load_b64  v[%d:%d], v37, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s66, s73\n"
            "  global_load_b128 v[%d:%d], v36, s[%d:%d]%s\n"
            "  global_load_b128 v[%d:%d], v36, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s66\n",
            q0, q0 + 1, sp0, sp0 + 1, nt, q1, q1 + 1, sp1, sp1 + 1, nt,
            h0, h0 + 3, sp0, sp0 + 1, nt, h1, h1 + 3, sp1, sp1 + 1, nt);
        s += b;
    };
    auto emit_unpack_w_from = [&](bool is_tail, int q0, int q1, int h0, int h1) {
        char ub[1024];
        std::snprintf(ub, sizeof(ub),
            "  ds_swizzle_b32    v64, v%d offset:0x0010\n"
            "  ds_swizzle_b32    v65, v%d offset:0x0010\n"
            "  ds_swizzle_b32    v66, v%d offset:0x0010\n"
            "  ds_swizzle_b32    v67, v%d offset:0x0010\n"
            "  ds_swizzle_b32    v68, v%d offset:0x0010\n"
            "  ds_swizzle_b32    v69, v%d offset:0x0010\n"
            "  ds_swizzle_b32    v70, v%d offset:0x0010\n"
            "  ds_swizzle_b32    v71, v%d offset:0x0010\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_mov_b32         vcc_lo, 0xff00ff00\n"
            "  v_cndmask_b32_e32 v55, v64, v65, vcc_lo\n"
            "  v_cndmask_b32_e32 v61, v66, v67, vcc_lo\n"
            "  v_cndmask_b32_e32 v60, v68, v69, vcc_lo\n"
            "  v_cndmask_b32_e32 v62, v70, v71, vcc_lo\n"
            "  v_lshrrev_b32_e32 v61, v35, v61\n"
            "  v_and_b32_e32     v61, 15,  v61\n"
            "  v_lshlrev_b32_e32 v61, 3,   v61\n"
            "  ds_load_b64       v[63:64], v61 offset:0\n"
            "  v_lshrrev_b32_e32 v62, v35, v62\n"
            "  v_and_b32_e32     v62, 15,  v62\n"
            "  v_lshlrev_b32_e32 v62, 3,   v62\n"
            "  ds_load_b64       v[65:66], v62 offset:0\n"
            "  s_waitcnt lgkmcnt(0)\n",
            h0, h0 + 1, h0 + 2, h0 + 3, h1, h1 + 1, h1 + 2, h1 + 3);
        s += ub;
        emit_pq4_2_unpack_16w_inplace(s, q0, q0 + 1, 63, 64, 61, 72, 60, 51, 52, 53, 54, 67, 68, 69, 70);
        emit_pq4_2_unpack_16w_inplace(s, q1, q1 + 1, 65, 66, 61, 72, 60, 56, 57, 58, 59, 67, 68, 69, 70);
        if (is_tail) {
            s +=
                "  v_cmp_gt_u32_e32 vcc_lo, 16, v0\n"
                "  v_cndmask_b32_e32 v55, 0, v55, vcc_lo\n"
                "  v_cndmask_b32_e32 v60, 0, v60, vcc_lo\n";
        }
    };
    auto emit_dot_tok = [&](int buf_base, int tok, int acc_off) {
        const int x0 = buf_base, xd = buf_base + 4;
        const int a0 = acc_off + 1 + tok, a1 = acc_off + 9 + tok;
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
    auto emit_gen_tok_loop = [&](const std::string & tag, int acc_off) {
        for (int t = 0; t < 8; ++t) {
            const int cur_buf = (t & 1) ? 46 : 41;
            const int nxt_buf = (t & 1) ? 41 : 46;
            if (t < 7) {
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_gt_u32 s29, %d\n"
                    "  s_cbranch_scc0 .Lp2idgt8_%s_w0_%d\n",
                    t + 1, tag.c_str(), t);
                s += tb;
                emit_load_x(nxt_buf, t + 1);
                std::snprintf(tb, sizeof(tb),
                    "  s_waitcnt vmcnt(2)\n"
                    "  s_branch .Lp2idgt8_%s_dot_%d\n"
                    ".Lp2idgt8_%s_w0_%d:\n"
                    "  s_waitcnt vmcnt(0)\n"
                    ".Lp2idgt8_%s_dot_%d:\n",
                    tag.c_str(), t, tag.c_str(), t, tag.c_str(), t);
                s += tb;
                emit_dot_tok(cur_buf, t, acc_off);
                std::snprintf(tb, sizeof(tb),
                    "  s_cmp_le_u32 s29, %d\n"
                    "  s_cbranch_scc1 .Lp2idgt8_%s_done\n",
                    t + 1, tag.c_str());
                s += tb;
            } else {
                s += "  s_waitcnt vmcnt(0)\n";
                emit_dot_tok(cur_buf, 7, acc_off);
            }
        }
        s += ".Lp2idgt8_" + tag + "_done:\n";
    };
    auto emit_k_step = [&](const std::string & tag, bool is_tail) {
        s += "  s_cmp_gt_u32 s29, 2\n"
             "  s_cbranch_scc1 .Lp2idgt8_" + tag + "_g3\n";
        emit_load_w_into(8, 10, 51, 56, 64, 68);
        emit_load_x(41, 0);
        s += "  s_cmp_eq_u32 s29, 2\n"
             "  s_cbranch_scc0 .Lp2idgt8_" + tag + "_c1\n";
        emit_load_x(46, 1);
        emit_load_w_into(74, 76, 73, 75, 77, 81);
        s += "  s_waitcnt vmcnt(8)\n";
        emit_unpack_w_from(is_tail, 51, 56, 64, 68);
        s += "  s_waitcnt vmcnt(6)\n";
        emit_dot_tok(41, 0, 0);
        s += "  s_waitcnt vmcnt(4)\n";
        emit_dot_tok(46, 1, 0);
        s += "  s_waitcnt vmcnt(0)\n";
        emit_unpack_w_from(is_tail, 73, 75, 77, 81);
        emit_dot_tok(41, 0, 16);
        emit_dot_tok(46, 1, 16);
        s += "  s_branch .Lp2idgt8_" + tag + "_end\n"
             ".Lp2idgt8_" + tag + "_c1:\n";
        emit_load_w_into(74, 76, 73, 75, 77, 81);
        s += "  s_waitcnt vmcnt(6)\n";
        emit_unpack_w_from(is_tail, 51, 56, 64, 68);
        s += "  s_waitcnt vmcnt(4)\n";
        emit_dot_tok(41, 0, 0);
        s += "  s_waitcnt vmcnt(0)\n";
        emit_unpack_w_from(is_tail, 73, 75, 77, 81);
        emit_dot_tok(41, 0, 16);
        s += "  s_branch .Lp2idgt8_" + tag + "_end\n"
             ".Lp2idgt8_" + tag + "_g3:\n";
        emit_load_w_into(8, 10, 51, 56, 64, 68);
        emit_load_x(41, 0);
        s += "  s_waitcnt vmcnt(2)\n";
        emit_unpack_w_from(is_tail, 51, 56, 64, 68);
        emit_gen_tok_loop(tag + "g", 0);
        emit_load_w_into(74, 76, 51, 56, 64, 68);
        emit_load_x(41, 0);
        s += "  s_waitcnt vmcnt(2)\n";
        emit_unpack_w_from(is_tail, 51, 56, 64, 68);
        emit_gen_tok_loop(tag + "u", 16);
        s += ".Lp2idgt8_" + tag + "_end:\n";
    };

    s += ".Lp2idgt8_lp:\n";
    emit_k_step("m", false);
    s += R"ASM(
  v_add_nc_u32_e32 v36, 288, v36
  v_add_nc_u32_e32 v37, 288, v37
  v_add_nc_u32_e32 v38, 576, v38
  v_add_nc_u32_e32 v39, 576, v39
  s_sub_u32 s56, s56, 1
  s_cmp_gt_u32 s56, 0
  s_cbranch_scc1 .Lp2idgt8_lp

.Lp2idgt8_tail:
  s_cmp_eq_u32 s57, 0
  s_cbranch_scc1 .Lp2idgt8_reduce
  s_lshr_b32 s58, s16, 1
  s_lshl_b32 s58, s58, 1
  s_mul_i32  s59, s58, 144
  s_mul_i32  s58, s58, 288
  v_and_b32_e32     v64, 1, v33
  v_mov_b32_e32     v36, s59
  v_lshlrev_b32_e32 v37, 6, v64
  v_lshlrev_b32_e32 v65, 3, v34
  v_add_nc_u32_e32  v37, v37, v65
  v_add_nc_u32_e32  v37, 16, v37
  v_add_nc_u32_e32  v37, s59, v37
)ASM";
    emit_pq4_2_mul144(s, 38, 64, 65);
    s += R"ASM(
  v_add_nc_u32_e32  v38, s58, v38
  v_lshlrev_b32_e32 v39, 4, v34
  v_add_nc_u32_e32  v39, v38, v39
)ASM";
    emit_k_step("t", true);

    s += ".Lp2idgt8_reduce:\n";
    for (int t = 0; t < 8; ++t) {
        const int g0 = 1 + t, g1 = 9 + t;
        const int u0 = 17 + t, u1 = 25 + t;
        const int pr = 48 + t;
        if (t > 0) {
            char cb[128];
            std::snprintf(cb, sizeof(cb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lp2idgt8_exit\n", t);
            s += cb;
        }
        char sb[1536];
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
            "  ds_swizzle_b32 v69, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v70, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v71, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v72, v%d offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v69\n"
            "  v_add_f32_e32 v%d, v%d, v70\n"
            "  v_add_f32_e32 v%d, v%d, v71\n"
            "  v_add_f32_e32 v%d, v%d, v72\n",
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g0, g0, g1, g1, g1, u0, u0, u0, u1, u1, u1,
            g0, g1, u0, u1, g0, g0, g1, g1, u0, u0, u1, u1);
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
            "  v_mul_f32_e32 v71, 0xbfb8aa3b, v%d\n"
            "  v_mul_f32_e32 v72, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v71, v71\n"
            "  v_exp_f32_e32 v72, v72\n"
            "  v_add_f32_e32 v71, 1.0, v71\n"
            "  v_add_f32_e32 v72, 1.0, v72\n"
            "  v_rcp_f32_e32 v71, v71\n"
            "  v_rcp_f32_e32 v72, v72\n"
            "  v_mul_f32_e32 v71, v%d, v71\n"
            "  v_mul_f32_e32 v72, v%d, v72\n"
            "  v_mul_f32_e32 v71, v71, v%d\n"
            "  v_mul_f32_e32 v72, v72, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s66, vcc_lo\n"
            "  s_cbranch_execz .Lp2idgt8_st_dn_%d\n"
            "  s_add_u32 s64, s28, 1\n"
            "  s_cmp_lt_u32 s64, s17\n"
            "  s_cbranch_scc0 .Lp2idgt8_st1_%d\n"
            "  global_store_b64 v40, v[71:72], s[62:63]\n"
            "  s_branch .Lp2idgt8_st_dn_%d\n"
            ".Lp2idgt8_st1_%d:\n"
            "  global_store_b32 v40, v71, s[62:63]\n"
            ".Lp2idgt8_st_dn_%d:\n"
            "  s_mov_b32 exec_lo, s66\n",
            pr, pr, g0, g1, g0, g1, u0, u1, t, t, t, t, t);
        s += stb;
    }
    s += ".Lp2idgt8_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// 3h. mul_mat_id_t8_wsum_pq4_2_q8: ka_mul_mat_id_t (80 B, wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks8, K=K/256, lds=128 B)
inline void append_mul_mat_id_t8_wsum_pq4_2_q8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_t8_wsum_pq4_2_q8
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
  s_cbranch_scc1 .Lp2idwst8_exit

  s_mul_i32    s62, s4, 40
  s_mul_hi_u32 s63, s4, 40
  s_add_u32    s12, s12, s62
  s_addc_u32   s13, s13, s63
  s_load_b64   s[30:31], s[12:13], 0x0
  s_load_b128  s[48:51], s[12:13], 0x8
  s_load_b128  s[52:55], s[12:13], 0x18
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s31, 0
  s_cbranch_scc1 .Lp2idwst8_exit
  s_cmp_ge_u32 s30, s18
  s_cbranch_scc1 .Lp2idwst8_exit
  s_min_u32    s29, s31, 8

  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2idwst8_hasx
  s_mov_b32    s22, 0
.Lp2idwst8_hasx:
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
                "  s_cbranch_scc0 .Lp2idwst8_xc_%d\n"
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
                "  s_branch .Lp2idwst8_xd_%d\n"
                ".Lp2idwst8_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lp2idwst8_xd_%d:\n",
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
    emit_pq4_2_q8_m8_body(s, ".Lp2idwst8_", true, is_gfx12, 2, false);
}

// 3i. mul_mat_id_t8_wsum_pq4_2_k512_q8: ka_mul_mat_id_t (80 B, wg=128, gx=div_ceil(N,16), gy=1, gz=max_tasks8, lds=128 B)
//     4-wave x 16-lane half-wave (16 rows/WG, 4x fewer WGs, slc weights, shared w4 LUT init!), zero K-loop, 4x DPP reduce!
inline void append_mul_mat_id_t8_wsum_pq4_2_k512_q8(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    s += R"ASM(
.kernel mul_mat_id_t8_wsum_pq4_2_k512_q8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 128
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids(tasks8_va), dst_va(ws)
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_sb=2(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01(20), nb02(21), nb11(22), nb12(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; w_va_lo(24), w_va_hi(25), w_tok_stride(26), ws_nb1(27)
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2wsk5t8", 0, 60, 40, 62, 63, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s67, v1
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s67, s67, 2                ; wave * 4
  s_add_u32    s28, s28, s67              ; r_base = wg_x*16 + wave*4
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2wsk5t8_exit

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
  s_cbranch_scc1 .Lp2wsk5t8_exit
  s_cmp_ge_u32 s30, s18
  s_cbranch_scc1 .Lp2wsk5t8_exit
  s_min_u32    s29, s31, 8                ; count = min(count, 8)
  ; dst_va += r_base * 4
  s_lshl_b32   s62, s28, 2
  s_lshr_b32   s63, s28, 30
  s_add_u32    s14, s14, s62
  s_addc_u32   s15, s15, s63

  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2wsk5t8_hasx
  s_mov_b32    s22, 0
.Lp2wsk5t8_hasx:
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
                "  s_cbranch_scc0 .Lp2wsk5t8_xc_%d\n"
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
                "  s_branch .Lp2wsk5t8_xd_%d\n"
                ".Lp2wsk5t8_xc_%d:\n"
                "  s_mov_b32 s%d, s32\n"
                "  s_mov_b32 s%d, s33\n"
                ".Lp2wsk5t8_xd_%d:\n",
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
  s_mov_b32    s60, 0x0000ff00
  s_mov_b32    s61, 0x07070707
  s_mov_b32    s66, 0x01010101
)ASM";
    for (int i = 1; i <= 16; ++i) {
        char zb[48];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v68, 4, v0            ; half (0 or 1)
  v_and_b32_e32     v70, 15, v0           ; h_lane (0..15)
  v_lshrrev_b32_e32 v17, 2, v70           ; h_blk (0..3)
  v_and_b32_e32     v18, 3, v70           ; sub_pair (0..3)
  v_lshlrev_b32_e32 v23, 3, v68           ; store voffset: 0 (half 0) or 8 (half 1)
  v_lshlrev_b32_e32 v69, 1, v68
  v_add_nc_u32_e32  v69, s28, v69         ; r_eff0 = r_base + half*2
  v_add_nc_u32_e32  v71, 1, v69           ; r_eff1 = r_eff0 + 1

  v_mov_b32_e32     v64, s58
  v_mov_b32_e32     v65, s59
  v_cmp_ne_u32_e32  vcc_lo, 0, v68
  v_cndmask_b32_e32 v64, 0, v64, vcc_lo   ; extra0
  v_cndmask_b32_e32 v65, 0, v65, vcc_lo   ; extra1

  v_lshrrev_b32_e32 v62, 1, v17           ; sb (0..1)
  v_and_b32_e32     v63, 1, v17           ; sh (0..1)
)ASM";
    emit_pq4_2_mul144(s, 19, 62, 20);
    s += R"ASM(  v_add_nc_u32_e32  v66, v19, v65         ; hdr1_off
  v_add_nc_u32_e32  v19, v19, v64         ; hdr0_off
  v_lshlrev_b32_e32 v64, 6, v63           ; sh * 64
  v_lshlrev_b32_e32 v65, 4, v18           ; sub_pair * 16
  v_add_nc_u32_e32  v64, v64, v65
  v_add_nc_u32_e32  v64, 16, v64          ; 16 + sh*64 + sub_pair*16
  v_add_nc_u32_e32  v20, v19, v64         ; qs0_off
  v_add_nc_u32_e32  v67, v66, v64         ; qs1_off
)ASM";
    emit_pq4_2_mul144(s, 21, 17, 22);
    s += R"ASM(  v_lshlrev_b32_e32 v22, 5, v18
  v_add_nc_u32_e32  v22, v21, v22         ; x_lo_off = h_blk*144 + sub_pair*32
)ASM";
    // Load all K=512 weights (2 superblocks = 4 halves) for both rows + unpack once!
    {
        char wb[512];
        std::snprintf(wb, sizeof(wb),
            "  global_load_b128 v[24:27], v20, s[8:9]%s\n"
            "  global_load_b128 v[28:31], v67, s[10:11]%s\n"
            "  s_and_saveexec_b32 s62, s66\n"
            "  global_load_b128 v[32:35], v19, s[8:9]%s\n"
            "  global_load_b128 v[36:39], v66, s[10:11]%s\n"
            "  s_mov_b32 exec_lo, s62\n",
            nt, nt, nt, nt);
        s += wb;
    }
    s += "  s_waitcnt vmcnt(0)\n";
    s += R"ASM(  ds_swizzle_b32    v32, v32 offset:0x0018
  ds_swizzle_b32    v33, v33 offset:0x0018
  ds_swizzle_b32    v34, v34 offset:0x0018
  ds_swizzle_b32    v35, v35 offset:0x0018
  ds_swizzle_b32    v36, v36 offset:0x0018
  ds_swizzle_b32    v37, v37 offset:0x0018
  ds_swizzle_b32    v38, v38 offset:0x0018
  ds_swizzle_b32    v39, v39 offset:0x0018
  v_lshlrev_b32_e32 v64, 3, v18           ; sub_pair * 8
  s_waitcnt lgkmcnt(0)
  s_mov_b32         vcc_lo, 0xf0f0f0f0
  v_cndmask_b32_e32 v52, v32, v33, vcc_lo ; row0 d (FP32)
  v_cndmask_b32_e32 v40, v34, v35, vcc_lo ; row0 sc
  v_cndmask_b32_e32 v61, v36, v37, vcc_lo ; row1 d (FP32)
  v_cndmask_b32_e32 v41, v38, v39, vcc_lo ; row1 sc
  v_lshrrev_b32_e32 v40, v64, v40
  v_lshrrev_b32_e32 v41, v64, v41
  v_and_b32_e32     v62, 15, v40
  v_lshlrev_b32_e32 v62, 3,  v62
  ds_load_b64       v[32:33], v62 offset:0
  v_bfe_u32         v63, v40, 4, 4
  v_lshlrev_b32_e32 v63, 3,  v63
  ds_load_b64       v[34:35], v63 offset:0
  v_and_b32_e32     v62, 15, v41
  v_lshlrev_b32_e32 v62, 3,  v62
  ds_load_b64       v[36:37], v62 offset:0
  v_bfe_u32         v63, v41, 4, 4
  v_lshlrev_b32_e32 v63, 3,  v63
  ds_load_b64       v[38:39], v63 offset:0
  s_waitcnt lgkmcnt(0)
)ASM";
    emit_pq4_2_unpack_16w(s, 24, 25, 32, 33, 61, 66, 60, 44, 45, 46, 47, 62, 63, 64, 65);
    emit_pq4_2_unpack_16w(s, 26, 27, 34, 35, 61, 66, 60, 48, 49, 50, 51, 62, 63, 64, 65);
    emit_pq4_2_unpack_16w(s, 28, 29, 36, 37, 61, 66, 60, 53, 54, 55, 56, 62, 63, 64, 65);
    emit_pq4_2_unpack_16w(s, 30, 31, 38, 39, 61, 66, 60, 57, 58, 59, 60, 62, 63, 64, 65);

    // Issue token 0 X load into buf0 (v[24:32])
    s +=
        "  global_load_b128 v[24:27], v22, s[32:33] offset:0\n"
        "  global_load_b128 v[28:31], v22, s[32:33] offset:16\n"
        "  global_load_b32  v32,      v21, s[32:33] offset:128\n";

    auto emit_dot_k5 = [&](int buf_base, int tok) {
        const int xl = buf_base, xh = buf_base + 4, xd = buf_base + 8;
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
            "  v_mul_f32_e32     v62, v62, v%d\n"
            "  v_mul_f32_e32     v63, v63, v%d\n"
            "  v_fmac_f32_e32    v%d, v62, v52\n"
            "  v_fmac_f32_e32    v%d, v63, v61\n",
            xl + 0, xh + 0, xl + 0, xh + 0,
            xl + 1, xh + 1, xl + 1, xh + 1,
            xl + 2, xh + 2, xl + 2, xh + 2,
            xl + 3, xh + 3, xl + 3, xh + 3,
            xd, xd, a0, a1);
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
                "  s_cbranch_scc0 .Lp2wsk5t8_w0_%d\n"
                "  global_load_b128 v[%d:%d], v22, s[%d:%d] offset:0\n"
                "  global_load_b128 v[%d:%d], v22, s[%d:%d] offset:16\n"
                "  global_load_b32  v%d,      v21, s[%d:%d] offset:128\n"
                "  s_waitcnt vmcnt(3)\n"
                "  s_branch .Lp2wsk5t8_dot_%d\n"
                ".Lp2wsk5t8_w0_%d:\n"
                "  s_waitcnt vmcnt(0)\n"
                ".Lp2wsk5t8_dot_%d:\n",
                t + 1, t,
                nxt_buf, nxt_buf + 3, sp, sp + 1,
                nxt_buf + 4, nxt_buf + 7, sp, sp + 1,
                nxt_buf + 8, sp, sp + 1,
                t, t, t);
            s += tb;
            emit_dot_k5(cur_buf, t);
            std::snprintf(tb, sizeof(tb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lp2wsk5t8_reduce\n",
                t + 1);
            s += tb;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
            emit_dot_k5(cur_buf, 7);
        }
    }

    s += ".Lp2wsk5t8_reduce:\n";
    for (int t = 0; t < 8; ++t) {
        const int a0 = 1 + t, a1 = 9 + t;
        const int pr = 48 + t;
        if (t > 0) {
            char cb[128];
            std::snprintf(cb, sizeof(cb),
                "  s_cmp_le_u32 s29, %d\n"
                "  s_cbranch_scc1 .Lp2wsk5t8_exit\n", t);
            s += cb;
        }
        char rb[768];
        std::snprintf(rb, sizeof(rb),
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf\n",
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1,
            a0, a0, a0, a1, a1, a1);
        s += rb;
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
            "  v_mov_b32_e32 v%d, v23\n"
            "  v_mov_b32_e32 v%d, v23\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v70\n"
            "  s_and_saveexec_b32 s66, vcc_lo\n"
            "  s_cbranch_execz .Lp2wsk5t8_st_dn_%d\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v69\n"
            "  s_and_saveexec_b32 s70, vcc_lo\n"
            "  s_cbranch_execz .Lp2wsk5t8_st0_%d\n"
            "  global_atomic_add_f32 v%d, v64, s[62:63]\n"
            ".Lp2wsk5t8_st0_%d:\n"
            "  s_mov_b32 exec_lo, s70\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v71\n"
            "  s_and_saveexec_b32 s70, vcc_lo\n"
            "  s_cbranch_execz .Lp2wsk5t8_st1_%d\n"
            "  global_atomic_add_f32 v%d, v65, s[62:63] offset:4\n"
            ".Lp2wsk5t8_st1_%d:\n"
            "  s_mov_b32 exec_lo, s70\n"
            ".Lp2wsk5t8_st_dn_%d:\n"
            "  s_mov_b32 exec_lo, s66\n",
            pr, pr, a0, a1, 32 + 2 * t, 33 + 2 * t, t, t, 32 + 2 * t, t, t, 33 + 2 * t, t, t);
        s += stb;
    }
    s += ".Lp2wsk5t8_exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// ============================================================================
// Shared 1-wave (wg=32), 2-row x up-to-16-tokens PQ4_2 x Q8_PQ128R DP4A body.
// Uses VGPRs v0..v71 (.vgprs 80), SGPRs s0..s79 (.sgprs 80), LDS 0..127 (LUT).
// ============================================================================
inline void emit_pq4_2_q8_m16_body(std::string & s, const std::string & pfx, bool is_moe, bool is_gfx12 = false) {
    emit_pq4_2_init_lut_lds(s, pfx, 0, 63, 64, 75, 0, false);
    const char * nt = pq4_2_nt_hint(is_gfx12);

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
        char b[384];
        std::snprintf(b, sizeof(b),
            "  global_load_b64  v[51:52], v37, s[8:9]%s\n"
            "  global_load_b64  v[56:57], v37, s[10:11]%s\n"
            "  s_and_saveexec_b32 s79, s78\n"
            "  global_load_b128 v[64:67], v36, s[8:9]%s\n"
            "  global_load_b128 v[68:71], v36, s[10:11]%s\n"
            "  s_mov_b32 exec_lo, s79\n",
            nt, nt, nt, nt);
        s += b;
    };
    auto emit_unpack_w = [&]() {
        s +=
            "  ds_swizzle_b32    v64, v64 offset:0x0010\n"
            "  ds_swizzle_b32    v65, v65 offset:0x0010\n"
            "  ds_swizzle_b32    v66, v66 offset:0x0010\n"
            "  ds_swizzle_b32    v67, v67 offset:0x0010\n"
            "  ds_swizzle_b32    v68, v68 offset:0x0010\n"
            "  ds_swizzle_b32    v69, v69 offset:0x0010\n"
            "  ds_swizzle_b32    v70, v70 offset:0x0010\n"
            "  ds_swizzle_b32    v71, v71 offset:0x0010\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_mov_b32         vcc_lo, 0xff00ff00\n"
            "  v_cndmask_b32_e32 v55, v64, v65, vcc_lo\n"
            "  v_cndmask_b32_e32 v61, v66, v67, vcc_lo\n"
            "  v_cndmask_b32_e32 v60, v68, v69, vcc_lo\n"
            "  v_cndmask_b32_e32 v62, v70, v71, vcc_lo\n"
            "  v_lshrrev_b32_e32 v61, v35, v61\n"
            "  v_and_b32_e32     v61, 15,  v61\n"
            "  v_lshlrev_b32_e32 v61, 3,   v61\n"
            "  ds_load_b64       v[63:64], v61 offset:0\n"
            "  v_lshrrev_b32_e32 v62, v35, v62\n"
            "  v_and_b32_e32     v62, 15,  v62\n"
            "  v_lshlrev_b32_e32 v62, 3,   v62\n"
            "  ds_load_b64       v[65:66], v62 offset:0\n"
            "  s_waitcnt lgkmcnt(0)\n";
        emit_pq4_2_unpack_16w_inplace(s, 51, 52, 63, 64, 73, 77, 74, 51, 52, 53, 54, 67, 68, 69, 70);
        emit_pq4_2_unpack_16w_inplace(s, 56, 57, 65, 66, 73, 77, 74, 56, 57, 58, 59, 67, 68, 69, 70);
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
        "  v_and_b32_e32     v64, 1, v33\n";
    emit_pq4_2_mul144(s, 36, 63, 65);
    s +=
        "  v_lshlrev_b32_e32 v65, 6, v64\n"
        "  v_add_nc_u32_e32  v37, v36, v65\n"
        "  v_lshlrev_b32_e32 v65, 3, v34\n"
        "  v_add_nc_u32_e32  v37, v37, v65\n"
        "  v_add_nc_u32_e32  v37, 16, v37\n";
    emit_pq4_2_mul144(s, 38, 33, 65);
    s +=
        "  v_lshlrev_b32_e32 v39, 4, v34\n"
        "  v_add_nc_u32_e32  v39, v38, v39\n"
        "  s_mov_b32 s73, 0x07070707\n"
        "  s_mov_b32 s74, 0x0000ff00\n"
        "  s_mov_b32 s77, 0x01010101\n"
        "  s_mov_b32 s78, 0x00010001\n"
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
        "  v_mov_b32_e32     v36, s75\n"
        "  v_lshlrev_b32_e32 v37, 6, v64\n"
        "  v_lshlrev_b32_e32 v65, 3, v34\n"
        "  v_add_nc_u32_e32  v37, v37, v65\n"
        "  v_add_nc_u32_e32  v37, 16, v37\n"
        "  v_add_nc_u32_e32  v37, s75, v37\n";
    emit_pq4_2_mul144(s, 38, 64, 65);
    s +=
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
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:4 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "  v_add_f32_dpp v%d, v%d, v%d row_xmask:8 row_mask:0xf bank_mask:0xf\n"
            "  ds_swizzle_b32 v69, v%d offset:0x401f\n"
            "  ds_swizzle_b32 v70, v%d offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v69\n"
            "  v_add_f32_e32 v%d, v%d, v70\n",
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
inline void append_mul_mat_w32_pq4_2_q8_m16(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_2_q8_m16
  .workgroup_id x y z
  .vgprs 80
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
    emit_pq4_2_q8_m16_body(s, ".Lp2m16_", false, is_gfx12);
}

// 3h. mul_mat_id_t16_pq4_2_q8: ka_mul_mat_id_t (wg=32, gx=div_ceil(N,2), gy=1, gz=max_tasks16, K=K/256, lds=128 B)
inline void append_mul_mat_id_t16_pq4_2_q8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_t16_pq4_2_q8
  .workgroup_id x y z
  .vgprs 80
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
    emit_pq4_2_q8_m16_body(s, ".Lp2idt16_", true, is_gfx12);
}

// Shared software-pipelined 64x32 PQ4_2 INT8 WMMA K-loop (GFX11 4-VGPR & GFX12 2-VGPR, wg=128, 128 elems/iter).
// Overlaps next 128-half W+X+dx global loads behind current block's ping-pong WMMAs + b128 vectorized FP32 scaling.
// LDS layout (14592 B):
//   0..9215     : sh_W[64][144 B]
//   9216..13823 : sh_X[32][144 B]
//   13824..14079: sh_d[64] (FP32)
//   14080..14207: sh_dx[32] (FP32, de-interleaved even/odd on GFX11, linear on GFX12 -> b128 readable!)
//   14208..14335: sh_lut[16][8] (128 B PQ4_2_MAG_LUT)
//   14336..14463: sh_pairs[32] (MoE)
// Persistent VGPRs:
//   v[0:15]=FP32 acc, v56=tid, v[57:58]=w_row_ptr, v[59:60]=x_row_ptr,
//   v61=sh_W wr, v62=sh_X wr, v63=w_rd, v64=x0_rd, v65=d_rd, v66=dx_rd (half*32),
//   v88=lh*32, v89=xl*32, v90=lh*16.
// Prefetch VGPRs (zeroed once in _kentry): v67=dx_pf, v[68:71]={d0,d1,sc0,sc1}, v[72:79]=w_qs, v[80:87]=x_qs.
// Persistent SGPRs:
//   s47=count(1..32), s48=blk, s49=blk_end, s56=0x0000FF00, s57=0x07070707, s58=0x01010101,
//   s60=w_valid, s61=w_dr_valid, s62=x_valid, s63=x_d_valid, s64=(lh==0), s65=(xl==0).
// Clobbers: v[16:55], v[67:87], s[50:55], s66.
inline void emit_pq4_2_iu8_64x32_kloop(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false, bool slc_w = false, bool init_lut = true) {
    const char * wslc = slc_w ? pq4_2_nt_hint(is_gfx12) : "";
    auto emit_loads = [&](const char * tag, bool skip_odd_hdr) {
        char lb[2048];
        std::snprintf(lb, sizeof(lb),
            "  s_lshr_b32 s52, s48, 1\n"
            "  s_and_b32  s53, s48, 1\n"
            "  s_mul_i32  s54, s52, 144\n"
            "  s_lshl_b32 s55, s53, 6\n"
            "  s_add_u32  s55, s54, s55\n"
            "  s_add_u32  s55, s55, 16\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  v_add_nc_u32_e32 v34, s55, v88\n"
            "  v_add_co_u32     v32, vcc_lo, v57, v34\n"
            "  v_add_co_ci_u32_e32 v33, vcc_lo, 0, v58, vcc_lo\n"
            "  global_load_b128 v[72:75], v[32:33], off offset:0%s\n"
            "  global_load_b128 v[76:79], v[32:33], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, wslc, pfx, tag);
        s += lb;
        if (skip_odd_hdr) {
            std::snprintf(lb, sizeof(lb),
                "  s_cmp_lg_u32 s53, 0\n"
                "  s_cbranch_scc1 %s_%s_hdr_dn\n",
                pfx, tag);
            s += lb;
        }
        std::snprintf(lb, sizeof(lb),
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz %s_%s_hdr\n"
            "  v_add_co_u32     v32, vcc_lo, s54, v57\n"
            "  v_add_co_ci_u32_e32 v33, vcc_lo, 0, v58, vcc_lo\n"
            "  global_load_b128 v[68:71], v[32:33], off offset:0%s\n"
            "%s_%s_hdr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_hdr_dn:\n"
            "  s_mul_i32  s66, s48, 144\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_xld\n"
            "  v_add_nc_u32_e32 v34, s66, v89\n"
            "  v_add_co_u32     v32, vcc_lo, v59, v34\n"
            "  v_add_co_ci_u32_e32 v33, vcc_lo, 0, v60, vcc_lo\n"
            "  global_load_b128 v[80:83], v[32:33], off offset:0\n"
            "  global_load_b128 v[84:87], v[32:33], off offset:16\n"
            "%s_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_xd\n"
            "  v_add_co_u32     v32, vcc_lo, s66, v59\n"
            "  v_add_co_ci_u32_e32 v33, vcc_lo, 0, v60, vcc_lo\n"
            "  global_load_b32  v67, v[32:33], off offset:128\n"
            "%s_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    char buf[2048];
    std::snprintf(buf, sizeof(buf), "%s_kentry:\n", pfx);
    s += buf;
    for (int v = 67; v <= 87; ++v) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", v);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_cmp_lt_u32 s48, s49\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += buf;
    emit_loads("pre", false);
    if (init_lut) {
        emit_pq4_2_init_lut_lds_w4(s, pfx, 56, 32, 33, 50, 51, 14208, true);
    }

    std::snprintf(buf, sizeof(buf),
        "%s_kloop:\n"
        "  s_waitcnt vmcnt(0)\n"
        "  s_bitcmp1_b32     s48, 0\n"
        "  s_cselect_b32     s50, -1, 0\n"
        "  s_mov_b32         vcc_lo, s50\n"
        "  v_cndmask_b32_e32 v33, v70, v71, vcc_lo\n"
        "  v_cndmask_b32_e32 v32, v68, v69, vcc_lo\n"
        "  v_mov_b32_dpp     v33, v33 quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf\n"
        "  v_lshrrev_b32_e32 v33, v90, v33\n"
        "  v_bfe_u32         v36, v33, 0,  4\n"
        "  v_bfe_u32         v37, v33, 4,  4\n"
        "  v_bfe_u32         v38, v33, 8,  4\n"
        "  v_bfe_u32         v39, v33, 12, 4\n"
        "  v_lshlrev_b32_e32 v36, 3, v36\n"
        "  v_lshlrev_b32_e32 v37, 3, v37\n"
        "  v_lshlrev_b32_e32 v38, 3, v38\n"
        "  v_lshlrev_b32_e32 v39, 3, v39\n"
        "  ds_load_b64       v[48:49], v36 offset:14208\n"
        "  ds_load_b64       v[50:51], v37 offset:14208\n"
        "  ds_load_b64       v[52:53], v38 offset:14208\n"
        "  ds_load_b64       v[54:55], v39 offset:14208\n"
        "  v_lshlrev_b32_e32 v34, 1, v56\n",
        pfx);
    s += buf;
    if (!is_gfx12) {
        s += "  v_and_b32_e32     v35, 0x40, v56\n"
             "  v_and_b32_e32     v40, 4,    v56\n"
             "  v_lshlrev_b32_e32 v40, 3,    v40\n"
             "  v_and_b32_e32     v41, 0x38, v56\n"
             "  v_lshrrev_b32_e32 v41, 1,    v41\n"
             "  v_or_b32_e32      v35, v35,  v40\n"
             "  v_or_b32_e32      v35, v35,  v41\n";
    }
    s += "  s_waitcnt lgkmcnt(0)\n";

    // Unpack all 4 micro-blocks interleaved with sh_X/sh_d/sh_dx stores (zero store-before-LUT stall!)
    for (int m = 0; m < 4; ++m) {
        emit_pq4_2_unpack_16w(s, 72 + m * 2, 73 + m * 2, 48 + m * 2, 49 + m * 2,
                              57, 58, 56, 36, 37, 38, 39, 40, 41, 42, 43);
        std::snprintf(buf, sizeof(buf), "  ds_store_b128 v61, v[36:39] offset:%d\n", m * 16);
        s += buf;
        if (m == 0) {
            s += "  ds_store_b128     v62, v[80:83] offset:0\n";
        } else if (m == 1) {
            s += "  ds_store_b128     v62, v[84:87] offset:16\n";
        } else if (m == 2) {
            s += "  s_and_saveexec_b32 s50, s64\n"
                 "  ds_store_b32      v34, v32 offset:13824\n"
                 "  s_mov_b32 exec_lo, s50\n";
        } else {
            s += "  s_and_saveexec_b32 s50, s65\n";
            s += is_gfx12 ? "  ds_store_b32      v56, v67 offset:14080\n"
                          : "  ds_store_b32      v35, v67 offset:14080\n";
            s += "  s_mov_b32 exec_lo, s50\n";
        }
    }

    std::snprintf(buf, sizeof(buf),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s49\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += buf;
    emit_loads("pf", true);

    auto emit_scale_4_64 = [&](int dst_base, int i32_base, int dx_base) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = p * 2;
            const int r1 = p * 2 + 1;
            char sc[384];
            std::snprintf(sc, sizeof(sc),
                "  v_cvt_f32_i32_e32 v52, v%d\n"
                "  v_cvt_f32_i32_e32 v53, v%d\n"
                "  v_mul_f32_e32     v52, v52, v%d\n"
                "  v_mul_f32_e32     v53, v53, v%d\n"
                "  v_fmac_f32_e32    v%d, v32, v52\n"
                "  v_fmac_f32_e32    v%d, v32, v53\n",
                i32_base + r0, i32_base + r1,
                dx_base + r0, dx_base + r1,
                dst_base + r0, dst_base + r1);
            s += sc;
        }
    };

    const char * ld_op = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    ld_w  = is_gfx12 ? 1 : 3;

    // Fast path (s47 > 16): branchless 16x ping-pong INT8 WMMA + overlapped b128 scale loads!
    std::snprintf(buf, sizeof(buf),
        "%s_skip_pf:\n"
        "  s_cmp_gt_u32 s47, 16\n"
        "  s_cbranch_scc0 %s_m16\n"
        "  %s v[32:%d], v63 offset:0\n"
        "  %s v[36:%d], v64 offset:0\n"
        "  %s v[40:%d], v64 offset:2304\n",
        pfx, pfx,
        ld_op, 32 + ld_w,
        ld_op, 36 + ld_w,
        ld_op, 40 + ld_w);
    s += buf;
    for (int i = 16; i < 32; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    for (int kk = 0; kk < 8; ++kk) {
        const int cw  = (kk & 1) ? 44 : 32;
        const int cx0 = (kk & 1) ? 48 : 36;
        const int cx1 = (kk & 1) ? 52 : 40;
        const int nw  = (kk & 1) ? 32 : 44;
        const int nx0 = (kk & 1) ? 36 : 48;
        const int nx1 = (kk & 1) ? 40 : 52;
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(buf, sizeof(buf),
                "  %s v[%d:%d], v63 offset:%d\n"
                "  %s v[%d:%d], v64 offset:%d\n"
                "  %s v[%d:%d], v64 offset:%d\n"
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[%d:%d], v[%d:%d], v[16:23] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[24:31], v[%d:%d], v[%d:%d], v[24:31] neg_lo:[1,1,0]\n",
                ld_op, nw, nw + ld_w, noff,
                ld_op, nx0, nx0 + ld_w, noff,
                ld_op, nx1, nx1 + ld_w, 2304 + noff,
                cx0, cx0 + ld_w, cw, cw + ld_w,
                cx1, cx1 + ld_w, cw, cw + ld_w);
            s += buf;
        } else {
            s += "  ds_load_b32  v32,      v65 offset:13824\n"
                 "  ds_load_b128 v[36:39], v66 offset:14080\n"
                 "  ds_load_b128 v[40:43], v66 offset:14096\n";
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[%d:%d], v[%d:%d], v[16:23] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[24:31], v[%d:%d], v[%d:%d], v[24:31] neg_lo:[1,1,0]\n",
                cx0, cx0 + ld_w, cw, cw + ld_w,
                cx1, cx1 + ld_w, cw, cw + ld_w);
            s += buf;
        }
    }
    s += "  ds_load_b128 v[44:47], v66 offset:14144\n"
         "  ds_load_b128 v[48:51], v66 offset:14160\n"
         "  s_waitcnt lgkmcnt(2)\n";
    emit_scale_4_64(0, 16, 36);
    emit_scale_4_64(4, 20, 40);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4_64(8,  24, 44);
    emit_scale_4_64(12, 28, 48);

    // Small-M path (s47 <= 16): skips x1 LDS loads (-33% LDS traffic!) + 8x ping-pong WMMA!
    std::snprintf(buf, sizeof(buf),
        "  s_branch %s_knext\n"
        "%s_m16:\n"
        "  %s v[32:%d], v63 offset:0\n"
        "  %s v[36:%d], v64 offset:0\n",
        pfx, pfx,
        ld_op, 32 + ld_w,
        ld_op, 36 + ld_w);
    s += buf;
    for (int i = 16; i < 24; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    for (int kk = 0; kk < 8; ++kk) {
        const int cw  = (kk & 1) ? 44 : 32;
        const int cx0 = (kk & 1) ? 48 : 36;
        const int nw  = (kk & 1) ? 32 : 44;
        const int nx0 = (kk & 1) ? 36 : 48;
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(buf, sizeof(buf),
                "  %s v[%d:%d], v63 offset:%d\n"
                "  %s v[%d:%d], v64 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[%d:%d], v[%d:%d], v[16:23] neg_lo:[1,1,0]\n",
                ld_op, nw, nw + ld_w, noff,
                ld_op, nx0, nx0 + ld_w, noff,
                cx0, cx0 + ld_w, cw, cw + ld_w);
            s += buf;
        } else {
            s += "  ds_load_b32  v32,      v65 offset:13824\n"
                 "  ds_load_b128 v[36:39], v66 offset:14080\n"
                 "  ds_load_b128 v[40:43], v66 offset:14096\n";
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_wmma_i32_16x16x16_iu8 v[16:23], v[%d:%d], v[%d:%d], v[16:23] neg_lo:[1,1,0]\n",
                cx0, cx0 + ld_w, cw, cw + ld_w);
            s += buf;
        }
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4_64(0, 16, 36);
    emit_scale_4_64(4, 20, 40);

    std::snprintf(buf, sizeof(buf),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s49\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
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
    // LUT initialized in parallel (w4) inside kloop _kentry hidden behind emit_loads("pre")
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
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v88, 5, v33           ; lh * 32
  v_lshlrev_b32_e32 v90, 4, v33           ; lh * 16

  v_lshrrev_b32_e32 v32, 2, v56           ; xr (0..31)
  v_and_b32_e32     v33, 3, v56           ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v89, 5, v33
  v_add_nc_u32_e32  v62, v62, v89
  v_add_nc_u32_e32  v62, 9216, v62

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
             "  v_add_nc_u32_e32  v64, v64, v34\n";
    }
    s += "  v_lshlrev_b32_e32 v66, 5, v66\n"
         "  s_mov_b32 s48, 0\n";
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
    s += R"ASM(  ; Branchless fast-path for full dense 64x32 tile
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc0 .Lp2w64_st_slow
  s_cmp_lt_u32 s47, 32
  s_cbranch_scc1 .Lp2w64_st_slow
  s_add_u32    s50, s28, 64
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lp2w64_st_slow
  s_lshl_b32   s48, s4, 5
  v_add_nc_u32_e32  v45, s48, v41
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_lshlrev_b32_e32 v42, 2, v40
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s52, s27\n"
             "  s_mov_b32 s53, 0\n"
             "  s_mul_i32 s54, s27, 9\n"
             "  s_mul_hi_u32 s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32 s52, s27, 1\n"
             "  s_lshr_b32 s53, s27, 31\n";
    }
    for (int acc = 0; acc < 16; ++acc) {
        char fb[192];
        std::snprintf(fb, sizeof(fb), "  global_store_b32 v[49:50], v%d, off\n", acc);
        s += fb;
        if (acc < 15) {
            if (is_gfx12 && acc == 7) {
                s += "  v_add_co_u32      v49, vcc_lo, s54, v49\n"
                     "  v_add_co_ci_u32_e32 v50, vcc_lo, s55, v50, vcc_lo\n";
            } else {
                s += "  v_add_co_u32      v49, vcc_lo, s52, v49\n"
                     "  v_add_co_ci_u32_e32 v50, vcc_lo, s53, v50, vcc_lo\n";
            }
        }
    }
    s += R"ASM(  s_endpgm
.Lp2w64_st_slow:
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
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
    // LUT initialized in parallel (w4) inside kloop _kentry hidden behind emit_loads("pre")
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
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2ws64_lut", 56, 32, 33, 50, 51, 14208, false);
    s += R"ASM(  s_barrier

  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2ws64_exp_ok
  s_mov_b32    s22, 0
.Lp2ws64_exp_ok:
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v88, 5, v33
  v_lshlrev_b32_e32 v90, 4, v33

  v_lshrrev_b32_e32 v32, 2, v56
  v_and_b32_e32     v33, 3, v56
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v89, 5, v33
  v_add_nc_u32_e32  v62, v62, v89
  v_add_nc_u32_e32  v62, 9216, v62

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
             "  v_add_nc_u32_e32  v64, v64, v34\n";
    }
    s += "  v_lshlrev_b32_e32 v66, 5, v66\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_64x32_kloop(s, ".Lp2ws64", ".Lp2ws64_store", is_gfx12, false, false);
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
    // Batched zero-stall WSUM epilogue: 1 lgkmcnt + 1 vmcnt per h!
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lp2ws64_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  v_cndmask_b32_e32 v43, 0, v43, vcc_lo\n"
                "  v_lshlrev_b32_e32 v43, 2, v43\n"
                "  ds_load_b32      v%d, v43 offset:14336\n",
                t_off, 16 + r);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            char wb[512];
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
            const int acc   = h * 8 + r;
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            char ab[640];
            std::snprintf(ab, sizeof(ab),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lp2ws64_sk_%d\n"
                "  v_mul_lo_u32      v47, v%d, s27\n"
                "  v_mul_hi_u32      v48, v%d, s27\n"
                "  v_add_co_u32      v49, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  v_mul_f32_e32     v52, v%d, v%d\n"
                "  global_atomic_add_f32 v[49:50], v52, off\n"
                ".Lp2ws64_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, 24 + r, 24 + r, acc, 32 + r, acc);
            s += ab;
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
    // LUT initialized in parallel (w4) inside kloop _kentry hidden behind emit_loads("pre")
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
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2g32_lut", 56, 32, 33, 50, 51, 14208, false);
    s += R"ASM(  s_barrier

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
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v88, 5, v33
  v_lshlrev_b32_e32 v90, 4, v33

  v_lshrrev_b32_e32 v32, 2, v56
  v_and_b32_e32     v33, 3, v56
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v89, 5, v33
  v_add_nc_u32_e32  v62, v62, v89
  v_add_nc_u32_e32  v62, 9216, v62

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
             "  v_add_nc_u32_e32  v64, v64, v34\n";
    }
    s += "  v_lshlrev_b32_e32 v66, 5, v66\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_64x32_kloop(s, ".Lp2g32", ".Lp2g32_epi", is_gfx12, false, false);
    s += R"ASM(.Lp2g32_epi:
  s_barrier
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v39, 5,  v56
  v_readfirstlane_b32 s52, v39
  s_waitcnt_depctr  depctr_va_sdst(0)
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
    // Batched zero-stall GLU epilogue: 1 lgkmcnt(0) per h!
    for (int h = 0; h < 2; ++h) {
        if (h == 1) s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lp2g32_exit\n";
        for (int r = 0; r < 8; ++r) {
            const int t_off  = h * 16 + (is_gfx12 ? r : r * 2);
            const int up_off = t_off * 4;
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  v_cndmask_b32_e32 v43, 0, v43, vcc_lo\n"
                "  v_lshlrev_b32_e32 v43, 2, v43\n"
                "  ds_load_b32      v%d, v43 offset:14336\n"
                "  ds_load_b32      v%d, v54 offset:%d\n",
                t_off, 16 + r, 24 + r, up_off);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int acc   = h * 8 + r;
            const int t_off = h * 16 + (is_gfx12 ? r : r * 2);
            char sb[1024];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lp2g32_sk_%d\n"
                "  v_mul_f32_e32    v53, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32    v53, v53\n"
                "  v_add_f32_e32    v53, 1.0, v53\n"
                "  v_rcp_f32_e32    v53, v53\n"
                "  v_mul_f32_e32    v53, v%d, v53\n"
                "  v_mul_f32_e32    v53, v53, v%d\n"
                "  v_lshrrev_b32_e32 v45, 8, v%d\n"
                "  v_and_b32_e32     v46, 255, v%d\n"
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
                t_off, acc, acc, acc, 24 + r, 16 + r, 16 + r, acc);
            s += sb;
        }
    }
    s += R"ASM(.Lp2g32_exit:
  s_endpgm
.end_kernel
)ASM";
}

// Shared software-pipelined 128x64 PQ4_2 INT8 WMMA K-loop (GFX11 4-VGPR & GFX12 2-VGPR, wg=256, 128 elems/iter).
// Fits inside .vgprs 128 (2 WGs/CU on GFX1151 & GFX1201!), zero neg8q, shared 1x b128 superblock header,
// 4x up-front LUT loads (zero LDS stalls), 2-wide interleaved SWAR unpack, ping-pong WMMA, b128 overlapped scaling.
// LDS layout (28928 B):
//   0..18431    : sh_W[128][144 B]
//   18432..27647: sh_X[64][144 B]
//   27648..28159: sh_d[128] (FP32)
//   28160..28415: sh_dx[64] (FP32, de-interleaved even/odd on GFX11, linear on GFX12 -> b128 readable!)
//   28416..28543: sh_lut[16][8] (128 B PQ4_2_MAG_LUT)
//   28672..28927: sh_pairs[64] (MoE)
// Persistent VGPRs:
//   v[0:31]=FP32 acc, v80=tid, v[81:82]=w_row_ptr, v[83:84]=x_row_ptr,
//   v85=sh_W wr, v86=sh_X wr, v92=w0_rd, v93=x0_rd, v94=d0_rd, v95=dx0_rd (w_m*128 + half*32).
// Prefetch VGPRs (zeroed once in _kentry): v87=dx_pf, v[88:91]={d0,d1,sc0,sc1}, v[112:119]=w_qs, v[120:127]=x_qs.
// Persistent SGPRs:
//   s46=blk_end, s48=blk, s56=0x0000FF00, s57=0x07070707, s59=m_wave_cnt, s66=0x01010101,
//   s60=w_valid, s61=w_dr_valid, s62=x_valid, s63=x_d_valid, s64=(lh==0), s65=(xl==0).
// Clobbers: v[32:79], v[87:91], v[96:127], s[50:55], s67.
inline void emit_pq4_2_iu8_128x64_kloop(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false, bool slc_w = false, bool init_lut = true) {
    const char * wslc = slc_w ? pq4_2_nt_hint(is_gfx12) : "";
    auto emit_loads = [&](const char * tag, bool skip_odd_hdr) {
        char lb[2048];
        std::snprintf(lb, sizeof(lb),
            "  s_lshr_b32 s52, s48, 1\n"
            "  s_and_b32  s53, s48, 1\n"
            "  s_mul_i32  s54, s52, 144\n"
            "  s_lshl_b32 s55, s53, 6\n"
            "  s_add_u32  s55, s54, s55\n"
            "  s_add_u32  s55, s55, 16\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  v_add_co_u32      v64, vcc_lo, s55, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  global_load_b128  v[112:115], v[64:65], off offset:0%s\n"
            "  global_load_b128  v[116:119], v[64:65], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, wslc, pfx, tag);
        s += lb;
        if (skip_odd_hdr) {
            std::snprintf(lb, sizeof(lb),
                "  s_cmp_lg_u32 s53, 0\n"
                "  s_cbranch_scc1 %s_%s_hdr_dn\n",
                pfx, tag);
            s += lb;
        }
        std::snprintf(lb, sizeof(lb),
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz %s_%s_hdr\n"
            "  v_add_co_u32      v64, vcc_lo, s54, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  global_load_b128  v[88:91], v[64:65], off offset:0%s\n"
            "%s_%s_hdr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_hdr_dn:\n"
            "  s_mul_i32  s67, s48, 144\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_xld\n"
            "  v_add_co_u32      v64, vcc_lo, s67, v83\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
            "  global_load_b128  v[120:123], v[64:65], off offset:0\n"
            "  global_load_b128  v[124:127], v[64:65], off offset:16\n"
            "%s_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_xd\n"
            "  v_add_co_u32      v64, vcc_lo, s67, v83\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
            "  global_load_b32   v87, v[64:65], off offset:128\n"
            "%s_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    char buf[2048];
    std::snprintf(buf, sizeof(buf), "%s_kentry:\n", pfx);
    s += buf;
    for (int v = 87; v <= 91; ++v) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", v);
        s += buf;
    }
    for (int v = 112; v <= 127; ++v) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", v);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += buf;
    emit_loads("pre", false);
    if (init_lut) {
        emit_pq4_2_init_lut_lds_w8(s, pfx, 80, 64, 65, 50, 51, 28416, true);
    }

    std::snprintf(buf, sizeof(buf),
        "%s_kloop:\n"
        "  s_waitcnt vmcnt(0)\n"
        "  s_bitcmp1_b32     s48, 0\n"
        "  s_cselect_b32     s50, -1, 0\n"
        "  s_mov_b32         vcc_lo, s50\n"
        "  v_cndmask_b32_e32 v65, v90, v91, vcc_lo\n"
        "  v_cndmask_b32_e32 v64, v88, v89, vcc_lo\n"
        "  v_and_b32_e32     v66, 1, v80\n"
        "  v_lshlrev_b32_e32 v66, 4, v66\n"
        "  v_mov_b32_dpp     v65, v65 quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf\n"
        "  v_lshrrev_b32_e32 v65, v66, v65\n"
        "  v_bfe_u32         v68, v65, 0,  4\n"
        "  v_bfe_u32         v69, v65, 4,  4\n"
        "  v_bfe_u32         v70, v65, 8,  4\n"
        "  v_bfe_u32         v71, v65, 12, 4\n"
        "  v_lshlrev_b32_e32 v68, 3, v68\n"
        "  v_lshlrev_b32_e32 v69, 3, v69\n"
        "  v_lshlrev_b32_e32 v70, 3, v70\n"
        "  v_lshlrev_b32_e32 v71, 3, v71\n"
        "  ds_load_b64       v[96:97],   v68 offset:28416\n"
        "  ds_load_b64       v[98:99],   v69 offset:28416\n"
        "  ds_load_b64       v[100:101], v70 offset:28416\n"
        "  ds_load_b64       v[102:103], v71 offset:28416\n"
        "  v_lshlrev_b32_e32 v66, 1, v80\n",
        pfx);
    s += buf;
    if (!is_gfx12) {
        s += "  v_and_b32_e32     v67, 0xc0, v80\n"
             "  v_and_b32_e32     v72, 4,    v80\n"
             "  v_lshlrev_b32_e32 v72, 3,    v72\n"
             "  v_and_b32_e32     v73, 0x38, v80\n"
             "  v_lshrrev_b32_e32 v73, 1,    v73\n"
             "  v_or_b32_e32      v67, v67,  v72\n"
             "  v_or_b32_e32      v67, v67,  v73\n";
    }
    s += "  s_waitcnt lgkmcnt(0)\n";

    // Unpack all 4 micro-blocks interleaved with sh_X/sh_d/sh_dx stores (zero store-before-LUT stall!)
    for (int m = 0; m < 4; ++m) {
        emit_pq4_2_unpack_16w(s, 112 + m * 2, 113 + m * 2, 96 + m * 2, 97 + m * 2,
                              57, 66, 56, 68, 69, 70, 71, 72, 73, 74, 75);
        std::snprintf(buf, sizeof(buf), "  ds_store_b128 v85, v[68:71] offset:%d\n", m * 16);
        s += buf;
        if (m == 0) {
            s += "  ds_store_b128     v86, v[120:123] offset:0\n";
        } else if (m == 1) {
            s += "  ds_store_b128     v86, v[124:127] offset:16\n";
        } else if (m == 2) {
            s += "  s_and_saveexec_b32 s50, s64\n"
                 "  ds_store_b32      v66, v64 offset:27648\n"
                 "  s_mov_b32 exec_lo, s50\n";
        } else {
            s += "  s_and_saveexec_b32 s50, s65\n";
            s += is_gfx12 ? "  ds_store_b32      v80, v87 offset:28160\n"
                          : "  ds_store_b32      v67, v87 offset:28160\n";
            s += "  s_mov_b32 exec_lo, s50\n";
        }
    }

    // Issue next K-block prefetch BEFORE s59==0 check so ALL 8 waves prefetch W rows 0..127!
    std::snprintf(buf, sizeof(buf),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += buf;
    emit_loads("pf", true);

    // 2-wide interleaved F32 rescaling: hides cvt->mul->fmac latency with 4 scratch regs (v66,v67,v108,v109)!
    auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = p * 2;
            const int r1 = p * 2 + 1;
            char sc[640];
            std::snprintf(sc, sizeof(sc),
                "  v_cvt_f32_i32_e32 v66,  v%d\n"
                "  v_cvt_f32_i32_e32 v67,  v%d\n"
                "  v_cvt_f32_i32_e32 v108, v%d\n"
                "  v_cvt_f32_i32_e32 v109, v%d\n"
                "  v_mul_f32_e32     v66,  v66,  v%d\n"
                "  v_mul_f32_e32     v67,  v67,  v%d\n"
                "  v_mul_f32_e32     v108, v108, v%d\n"
                "  v_mul_f32_e32     v109, v109, v%d\n"
                "  v_fmac_f32_e32    v%d,  v64,  v66\n"
                "  v_fmac_f32_e32    v%d,  v65,  v67\n"
                "  v_fmac_f32_e32    v%d,  v64,  v108\n"
                "  v_fmac_f32_e32    v%d,  v65,  v109\n",
                acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                dx_base + r0, dx_base + r0, dx_base + r1, dx_base + r1,
                (acc0_base - 32) + r0, (acc1_base - 32) + r0,
                (acc0_base - 32) + r1, (acc1_base - 32) + r1);
            s += sc;
        }
    };

    const char * ld_op = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    ld_w  = is_gfx12 ? 1 : 3;

    std::snprintf(buf, sizeof(buf),
        "%s_skip_pf:\n"
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %s_knext\n"
        "  s_cmp_gt_u32 s59, 16\n"
        "  s_cbranch_scc0 %s_m16\n"
        "  %s v[64:%d], v92 offset:0\n"
        "  %s v[68:%d], v92 offset:2304\n"
        "  %s v[72:%d], v93 offset:0\n"
        "  %s v[76:%d], v93 offset:2304\n",
        pfx, pfx, pfx,
        ld_op, 64 + ld_w,
        ld_op, 68 + ld_w,
        ld_op, 72 + ld_w,
        ld_op, 76 + ld_w);
    s += buf;
    for (int i = 32; i < 64; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    // Fast path (s59 > 16): branchless 32x ping-pong INT8 WMMA + overlapped b128 scale pipeline!
    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 96  : 64;
        const int cw1 = (kk & 1) ? 100 : 68;
        const int cx0 = (kk & 1) ? 104 : 72;
        const int cx1 = (kk & 1) ? 108 : 76;
        const int nw0 = (kk & 1) ? 64  : 96;
        const int nw1 = (kk & 1) ? 68  : 100;
        const int nx0 = (kk & 1) ? 72  : 104;
        const int nx1 = (kk & 1) ? 76  : 108;
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(buf, sizeof(buf),
                "  %s v[%d:%d], v92 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  %s v[%d:%d], v93 offset:%d\n"
                "  %s v[%d:%d], v93 offset:%d\n"
                "  s_waitcnt lgkmcnt(4)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                ld_op, nw0, nw0 + ld_w, noff,
                ld_op, nw1, nw1 + ld_w, 2304 + noff,
                ld_op, nx0, nx0 + ld_w, noff,
                ld_op, nx1, nx1 + ld_w, 2304 + noff,
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w,
                cx1, cx1 + ld_w, cw0, cw0 + ld_w,
                cx1, cx1 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        } else {
            // Overlap d0, d1, dx[0..11] (5 LDS loads) behind final 4 WMMAs (v[64:79] is dead!)
            s += "  ds_load_b32  v64,      v94 offset:27648\n"
                 "  ds_load_b32  v65,      v94 offset:27712\n"
                 "  ds_load_b128 v[68:71], v95 offset:28160\n"
                 "  ds_load_b128 v[72:75], v95 offset:28176\n"
                 "  ds_load_b128 v[76:79], v95 offset:28224\n";
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt lgkmcnt(5)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w,
                cx1, cx1 + ld_w, cw0, cw0 + ld_w,
                cx1, cx1 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        }
    }
    s += "  ds_load_b128 v[96:99], v95 offset:28240\n"
         "  s_waitcnt lgkmcnt(1)\n";
    emit_scale_4(32, 48, 68);
    emit_scale_4(36, 52, 72);
    emit_scale_4(40, 56, 76);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(44, 60, 96);

    // Small-M path (1 <= s59 <= 16): skips x1 LDS loads (-25% LDS traffic!) + branchless 16x ping-pong WMMA!
    std::snprintf(buf, sizeof(buf),
        "  s_branch %s_knext\n"
        "%s_m16:\n"
        "  %s v[64:%d], v92 offset:0\n"
        "  %s v[68:%d], v92 offset:2304\n"
        "  %s v[72:%d], v93 offset:0\n",
        pfx, pfx,
        ld_op, 64 + ld_w,
        ld_op, 68 + ld_w,
        ld_op, 72 + ld_w);
    s += buf;
    for (int i = 32; i < 40; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }
    for (int i = 48; i < 56; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 96  : 64;
        const int cw1 = (kk & 1) ? 100 : 68;
        const int cx0 = (kk & 1) ? 104 : 72;
        const int nw0 = (kk & 1) ? 64  : 96;
        const int nw1 = (kk & 1) ? 68  : 100;
        const int nx0 = (kk & 1) ? 72  : 104;
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(buf, sizeof(buf),
                "  %s v[%d:%d], v92 offset:%d\n"
                "  %s v[%d:%d], v92 offset:%d\n"
                "  %s v[%d:%d], v93 offset:%d\n"
                "  s_waitcnt lgkmcnt(3)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
                ld_op, nw0, nw0 + ld_w, noff,
                ld_op, nw1, nw1 + ld_w, 2304 + noff,
                ld_op, nx0, nx0 + ld_w, noff,
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        } else {
            s += "  ds_load_b32  v64,      v94 offset:27648\n"
                 "  ds_load_b32  v65,      v94 offset:27712\n"
                 "  ds_load_b128 v[68:71], v95 offset:28160\n"
                 "  ds_load_b128 v[72:75], v95 offset:28176\n";
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt lgkmcnt(4)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        }
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(32, 48, 68);
    emit_scale_4(36, 52, 72);

    std::snprintf(buf, sizeof(buf),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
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
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v81, vcc_lo, v81, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, 0, v82, vcc_lo
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35

  v_lshrrev_b32_e32 v32, 2, v80           ; xr (0..63)
  v_and_b32_e32     v33, 3, v80           ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_nc_u32_e32  v86, v86, v35
  v_add_nc_u32_e32  v86, 18432, v86

  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s23
  v_mul_hi_u32      v37, v35, s23
  v_add_co_u32      v83, vcc_lo, s10, v36
  v_add_co_ci_u32_e32 v84, vcc_lo, s11, v37, vcc_lo
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v83, vcc_lo, v83, v35
  v_add_co_ci_u32_e32 v84, vcc_lo, 0, v84, vcc_lo

  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v92, v36, 144
  v_lshlrev_b32_e32 v94, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v93, v37, 144
  v_add_nc_u32_e32  v93, 18432, v93
  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n"
             "  v_add_nc_u32_e32  v93, v93, v39\n";
    }
    s += "  v_lshlrev_b32_e32 v95, 2,   v35\n"
         "  v_lshlrev_b32_e32 v39, 5,   v38\n"
         "  v_add_nc_u32_e32  v95, v95, v39\n"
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
    s += R"ASM(  s_add_u32 s52, s49, s58
  ; Branchless fast-path when full 32 rows & full 128 cols in-bounds
  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lp2w128_slow_st
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lp2w128_slow_st
  v_add_nc_u32_e32  v100, s52, v96
  v_mul_lo_u32      v101, v100, s27
  v_mul_hi_u32      v102, v100, s27
  v_lshlrev_b32_e32 v98,  2, v95
  v_add_co_u32      v103, vcc_lo, s14, v101
  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo
  v_add_co_u32      v103, vcc_lo, v103, v98
  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s50, s27\n"
             "  s_mov_b32 s51, 0\n"
             "  s_mul_i32 s54, s27, 9\n"
             "  s_mul_hi_u32 s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32 s50, s27, 1\n"
             "  s_lshr_b32 s51, s27, 31\n";
    }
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
                if (is_gfx12 && mh == 0 && r == 7) {
                    s += "  v_add_co_u32     v103, vcc_lo, s54, v103\n"
                         "  v_add_co_ci_u32_e32 v104, vcc_lo, s55, v104, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v103, vcc_lo, s50, v103\n"
                         "  v_add_co_ci_u32_e32 v104, vcc_lo, s51, v104, vcc_lo\n";
                }
            }
        }
    }
    s += "  s_branch .Lp2w128_exit\n.Lp2w128_slow_st:\n";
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
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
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
)ASM";
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2ws128_lut", 80, 32, 33, 50, 51, 28416, false);
    s += R"ASM(  s_barrier

  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2ws128_exp_ok
  s_mov_b32    s22, 0
.Lp2ws128_exp_ok:
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v81, vcc_lo, v81, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, 0, v82, vcc_lo
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35

  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_nc_u32_e32  v86, v86, v35
  v_add_nc_u32_e32  v86, 18432, v86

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
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v83, vcc_lo, v83, v35
  v_add_co_ci_u32_e32 v84, vcc_lo, 0, v84, vcc_lo

  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v92, v36, 144
  v_lshlrev_b32_e32 v94, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v93, v37, 144
  v_add_nc_u32_e32  v93, 18432, v93
  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n"
             "  v_add_nc_u32_e32  v93, v93, v39\n";
    }
    s += "  v_lshlrev_b32_e32 v95, 2,   v35\n"
         "  v_lshlrev_b32_e32 v39, 5,   v38\n"
         "  v_add_nc_u32_e32  v95, v95, v39\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2ws128", ".Lp2ws128_store", is_gfx12, false, false);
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
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v95
  s_mov_b32         s50, vcc_lo
  v_add_nc_u32_e32  v97, 16, v95
  v_cmp_gt_u32_e32  vcc_lo, s17, v97
  s_mov_b32         s51, vcc_lo
  v_lshlrev_b32_e32 v98, 2,  v95
  v_lshlrev_b32_e32 v99, 2,  v97
)ASM";
    // Batched zero-stall WSUM epilogue: 1 lgkmcnt + 1 vmcnt per mh (shared across nh=0 & nh=1!)
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) {
            s += "  s_cmp_le_u32 s59, 16\n  s_cbranch_scc1 .Lp2ws128_exit\n";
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
            char wb[640];
            std::snprintf(wb, sizeof(wb),
                "  v_lshrrev_b32_e32 v%d, 8, v%d\n"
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
                "  s_cbranch_scc1   .Lp2ws128_st_%d_%d\n"
                "  v_mul_lo_u32     v103, v%d, s27\n"
                "  v_mul_hi_u32     v104, v%d, s27\n"
                "  v_add_co_u32     v105, vcc_lo, s14, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                "  s_and_b32        s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lp2ws128_nh0_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v98\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lp2ws128_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32        s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lp2ws128_nh1_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v99\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lp2ws128_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lp2ws128_st_%d_%d:\n",
                t_off, mh, r,
                40 + r, 40 + r,
                mh, r, acc0, 48 + r, mh, r,
                mh, r, acc1, 48 + r, mh, r,
                mh, r);
            s += ab;
        }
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
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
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
)ASM";
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2g64_lut", 80, 32, 33, 50, 51, 28416, false);
    s += R"ASM(  s_barrier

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
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v81, vcc_lo, v81, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, 0, v82, vcc_lo
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35

  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_nc_u32_e32  v86, v86, v35
  v_add_nc_u32_e32  v86, 18432, v86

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
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v83, vcc_lo, v83, v35
  v_add_co_ci_u32_e32 v84, vcc_lo, 0, v84, vcc_lo

  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v92, v36, 144
  v_lshlrev_b32_e32 v94, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v93, v37, 144
  v_add_nc_u32_e32  v93, 18432, v93
  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n"
             "  v_add_nc_u32_e32  v93, v93, v39\n";
    }
    s += "  v_lshlrev_b32_e32 v95, 2,   v35\n"
         "  v_lshlrev_b32_e32 v39, 5,   v38\n"
         "  v_add_nc_u32_e32  v95, v95, v39\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2g64", ".Lp2g64_epi", is_gfx12, false, false);
    s += R"ASM(.Lp2g64_epi:
  s_barrier
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_and_b32_e32     v99, 3,  v98
  v_readfirstlane_b32 s52, v99
  s_waitcnt_depctr  depctr_va_sdst(0)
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
  v_cmp_gt_u32_e32  vcc_lo, s19, v95
  s_mov_b32         s50, vcc_lo
  v_add_nc_u32_e32  v97, 16, v95
  v_cmp_gt_u32_e32  vcc_lo, s19, v97
  s_mov_b32         s51, vcc_lo
  v_lshlrev_b32_e32 v98, 2,  v95
  v_lshlrev_b32_e32 v99, 2,  v97
)ASM";
    // Batched zero-stall GLU epilogue: 1 lgkmcnt(0) per mh (24 LDS loads batched, dst_row shared across nh=0 & nh=1!)
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) {
            s += "  s_cmp_le_u32 s59, 16\n  s_cbranch_scc1 .Lp2g64_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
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
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            const int acc0  = 0  + mh * 8 + r;
            const int acc1  = 16 + mh * 8 + r;
            char sb[2048];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v100, %d, v96\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v100\n"
                "  s_mov_b32        s52, vcc_lo\n"
                "  s_cmp_eq_u32     s52, 0\n"
                "  s_cbranch_scc1   .Lp2g64_st_%d_%d\n"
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
                "  s_cbranch_execz   .Lp2g64_nh0_%d_%d\n"
                "  v_add_co_u32      v110, vcc_lo, v108, v98\n"
                "  v_add_co_ci_u32_e32 v111, vcc_lo, 0, v109, vcc_lo\n"
                "  global_store_b32  v[110:111], v106, off\n"
                ".Lp2g64_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32         s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz   .Lp2g64_nh1_%d_%d\n"
                "  v_add_co_u32      v110, vcc_lo, v108, v99\n"
                "  v_add_co_ci_u32_e32 v111, vcc_lo, 0, v109, vcc_lo\n"
                "  global_store_b32  v[110:111], v107, off\n"
                ".Lp2g64_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lp2g64_st_%d_%d:\n",
                t_off, mh, r,
                32 + r, 32 + r,
                acc0, acc1, acc0, acc1, 40 + r, 48 + r,
                mh, r, mh, r,
                mh, r, mh, r,
                mh, r);
            s += sb;
        }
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
    // LUT initialized in parallel (w4) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v88, 5, v33
  v_lshlrev_b32_e32 v90, 4, v33

  v_lshrrev_b32_e32 v32, 2, v56
  v_and_b32_e32     v33, 3, v56
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v62, v32, 144
  v_lshlrev_b32_e32 v89, 5, v33
  v_add_nc_u32_e32  v62, v62, v89
  v_add_nc_u32_e32  v62, 9216, v62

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
             "  v_add_nc_u32_e32  v64, v64, v34\n";
    }
    s += "  v_lshlrev_b32_e32 v66, 5, v66\n";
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
    s += R"ASM(  ; Branchless fast-path when non-SplitK and full 64x32 tile
  s_cmp_lg_u32 s68, 0
  s_cbranch_scc1 .Lp2qkv64_st_slow
  s_cmp_lt_u32 s47, 32
  s_cbranch_scc1 .Lp2qkv64_st_slow
  s_add_u32    s50, s28, 64
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lp2qkv64_st_slow
  v_add_nc_u32_e32  v45, s46, v41
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_lshlrev_b32_e32 v42, 2, v40
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s52, s27\n"
             "  s_mov_b32 s53, 0\n"
             "  s_mul_i32 s54, s27, 9\n"
             "  s_mul_hi_u32 s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32 s52, s27, 1\n"
             "  s_lshr_b32 s53, s27, 31\n";
    }
    for (int acc = 0; acc < 16; ++acc) {
        char fb[192];
        std::snprintf(fb, sizeof(fb), "  global_store_b32 v[49:50], v%d, off\n", acc);
        s += fb;
        if (acc < 15) {
            if (is_gfx12 && acc == 7) {
                s += "  v_add_co_u32      v49, vcc_lo, s54, v49\n"
                     "  v_add_co_ci_u32_e32 v50, vcc_lo, s55, v50, vcc_lo\n";
            } else {
                s += "  v_add_co_u32      v49, vcc_lo, s52, v49\n"
                     "  v_add_co_ci_u32_e32 v50, vcc_lo, s53, v50, vcc_lo\n";
            }
        }
    }
    s += R"ASM(  s_endpgm
.Lp2qkv64_st_slow:
  v_cmp_gt_u32_e32  vcc_lo, s17, v40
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
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v81, vcc_lo, v81, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, 0, v82, vcc_lo
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35

  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_nc_u32_e32  v86, v86, v35
  v_add_nc_u32_e32  v86, 18432, v86

  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s23
  v_mul_hi_u32      v37, v35, s23
  v_add_co_u32      v83, vcc_lo, s10, v36
  v_add_co_ci_u32_e32 v84, vcc_lo, s11, v37, vcc_lo
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v83, vcc_lo, v83, v35
  v_add_co_ci_u32_e32 v84, vcc_lo, 0, v84, vcc_lo

  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v92, v36, 144
  v_lshlrev_b32_e32 v94, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s72, s49, s58         ; m_base_wave
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v93, v37, 144
  v_add_nc_u32_e32  v93, 18432, v93
  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n"
             "  v_add_nc_u32_e32  v93, v93, v39\n";
    }
    s += "  v_lshlrev_b32_e32 v95, 2,   v35\n"
         "  v_lshlrev_b32_e32 v39, 5,   v38\n"
         "  v_add_nc_u32_e32  v95, v95, v39\n";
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
    s += R"ASM(  ; Branchless fast-path when full 32 rows, full 128 cols, and non-SplitK (s71 == 0)
  s_cmp_lg_u32 s71, 0
  s_cbranch_scc1 .Lp2qkv128_slow_st
  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lp2qkv128_slow_st
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lp2qkv128_slow_st
  v_add_nc_u32_e32  v100, s72, v96
  v_mul_lo_u32      v101, v100, s27
  v_mul_hi_u32      v102, v100, s27
  v_lshlrev_b32_e32 v98,  2, v95
  v_add_co_u32      v103, vcc_lo, s14, v101
  v_add_co_ci_u32_e32 v104, vcc_lo, s15, v102, vcc_lo
  v_add_co_u32      v103, vcc_lo, v103, v98
  v_add_co_ci_u32_e32 v104, vcc_lo, 0, v104, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s52, s27\n"
             "  s_mov_b32 s53, 0\n"
             "  s_mul_i32 s54, s27, 9\n"
             "  s_mul_hi_u32 s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32 s52, s27, 1\n"
             "  s_lshr_b32 s53, s27, 31\n";
    }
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
                if (is_gfx12 && mh == 0 && r == 7) {
                    s += "  v_add_co_u32     v103, vcc_lo, s54, v103\n"
                         "  v_add_co_ci_u32_e32 v104, vcc_lo, s55, v104, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v103, vcc_lo, s52, v103\n"
                         "  v_add_co_ci_u32_e32 v104, vcc_lo, s53, v104, vcc_lo\n";
                }
            }
        }
    }
    s += "  s_branch .Lp2qkv128_exit\n.Lp2qkv128_slow_st:\n";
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
inline void append_hc_up_pre_wmma_128x64_pq4_2_iu8(std::string & s, bool is_gfx12 = false, bool f16_xn = false) {
    const std::string kname = f16_xn ? "hc_up_pre_wmma_128x64_pq4_2_iu8_f16x"
                                     : "hc_up_pre_wmma_128x64_pq4_2_iu8";
    const char * slc_s = is_gfx12 ? "" : " slc";
    s += "\n.kernel " + kname + "\n";
    s += R"ASM(  .workgroup_id x y z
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
    // Initialize LUT ONCE before the 4-stream loop (avoids 3 redundant LUT inits + barriers across streams!)
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2hcu128_lut", 80, 32, 33, 50, 51, 28416, true);
    s += R"ASM(
  s_mov_b32  s56, 0x0000ff00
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
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v81, vcc_lo, v81, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, 0, v82, vcc_lo
  v_mul_lo_u32      v85, v32, 144
  v_lshlrev_b32_e32 v35, 6, v33
  v_add_nc_u32_e32  v85, v85, v35

  v_lshrrev_b32_e32 v32, 2, v80
  v_and_b32_e32     v33, 3, v80
  v_cmp_gt_u32_e32  vcc_lo, s47, v32
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v33
  s_mov_b32         s65, vcc_lo
  s_and_b32         s63, s62, s65
  v_mul_lo_u32      v86, v32, 144
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_nc_u32_e32  v86, v86, v35
  v_add_nc_u32_e32  v86, 18432, v86

  v_add_nc_u32_e32  v35, s49, v32
  v_mul_lo_u32      v36, v35, s22
  v_mul_hi_u32      v37, v35, s22
  v_add_co_u32      v83, vcc_lo, s10, v36
  v_add_co_ci_u32_e32 v84, vcc_lo, s11, v37, vcc_lo
  v_lshlrev_b32_e32 v35, 5, v33
  v_add_co_u32      v83, vcc_lo, v83, v35
  v_add_co_ci_u32_e32 v84, vcc_lo, 0, v84, vcc_lo

  v_and_b32_e32     v32, 15, v80
  v_lshrrev_b32_e32 v33, 5,  v80
  v_and_b32_e32     v34, 3,  v33
  v_lshrrev_b32_e32 v35, 2,  v33
  v_lshlrev_b32_e32 v34, 5,  v34
  v_add_nc_u32_e32  v36, v34, v32
  v_mul_lo_u32      v92, v36, 144
  v_lshlrev_b32_e32 v94, 2,   v36

  v_lshlrev_b32_e32 v35, 5,  v35
  v_readfirstlane_b32 s58, v35
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s71, s49, s58         ; m_base_wave
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v37, v35, v32
  v_mul_lo_u32      v93, v37, 144
  v_add_nc_u32_e32  v93, 18432, v93
  v_bfe_u32         v38, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n"
             "  v_add_nc_u32_e32  v93, v93, v39\n";
    }
    s += "  v_lshlrev_b32_e32 v95, 2,   v35\n"
         "  v_lshlrev_b32_e32 v39, 5,   v38\n"
         "  v_add_nc_u32_e32  v95, v95, v39\n";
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
    emit_pq4_2_iu8_128x64_kloop(s, ".Lp2hcu128", ".Lp2hcu128_acc", is_gfx12, false, false);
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
    s += R"ASM(  ; Branchless fast-path for full 32x128 tile
  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lp2hcu128_acc_slow
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s19
  s_cbranch_scc1 .Lp2hcu128_acc_slow
  v_add_nc_u32_e32  v102, s71, v98
  v_mul_lo_u32      v103, v102, s24
  v_mul_hi_u32      v104, v102, s24
)ASM";
    s += f16_xn ? "  v_lshlrev_b32_e32 v100, 1, v97\n"
                : "  v_lshlrev_b32_e32 v100, 2, v97\n";
    s += R"ASM(  v_add_co_u32      v105, vcc_lo, s72, v103
  v_add_co_ci_u32_e32 v106, vcc_lo, s73, v104, vcc_lo
  v_add_co_u32      v105, vcc_lo, v105, v100
  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s52, s24\n"
             "  s_mov_b32 s53, 0\n"
             "  s_mul_i32 s54, s24, 9\n"
             "  s_mul_hi_u32 s55, s24, 9\n";
    } else {
        s += "  s_lshl_b32 s52, s24, 1\n"
             "  s_lshr_b32 s53, s24, 31\n";
    }
    for (int mh = 0; mh < 2; ++mh) {
        for (int r = 0; r < 8; ++r) {
            char lb[256];
            if (f16_xn) {
                std::snprintf(lb, sizeof(lb),
                    "  global_load_u16 v%d, v[105:106], off%s\n"
                    "  global_load_u16 v%d, v[105:106], off offset:32%s\n",
                    32 + r, slc_s, 40 + r, slc_s);
            } else {
                std::snprintf(lb, sizeof(lb),
                    "  global_load_b32 v%d, v[105:106], off%s\n"
                    "  global_load_b32 v%d, v[105:106], off offset:64%s\n",
                    32 + r, slc_s, 40 + r, slc_s);
            }
            s += lb;
            if (!(mh == 1 && r == 7)) {
                if (is_gfx12 && mh == 0 && r == 7) {
                    s += "  v_add_co_u32     v105, vcc_lo, s54, v105\n"
                         "  v_add_co_ci_u32_e32 v106, vcc_lo, s55, v106, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v105, vcc_lo, s52, v105\n"
                         "  v_add_co_ci_u32_e32 v106, vcc_lo, s53, v106, vcc_lo\n";
                }
            }
        }
        for (int r = 0; r < 8; ++r) {
            const int acc0 = 0  + mh * 8 + r;
            const int acc1 = 16 + mh * 8 + r;
            char sbuf[384];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
                "  v_mul_f32_e32 v%d, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32 v%d, v%d\n"
                "  v_exp_f32_e32 v%d, v%d\n"
                "  v_add_f32_e32 v%d, 0x3f800000, v%d\n"
                "  v_add_f32_e32 v%d, 0x3f800000, v%d\n"
                "  v_rcp_f32_e32 v%d, v%d\n"
                "  v_rcp_f32_e32 v%d, v%d\n",
                acc0, acc0, acc1, acc1,
                acc0, acc0, acc1, acc1,
                acc0, acc0, acc1, acc1,
                acc0, acc0, acc1, acc1);
            s += sbuf;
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
    s += "  s_branch .Lp2hcu128_nexts\n.Lp2hcu128_acc_slow:\n";
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v99, %d, v97\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s19, v99\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2hcu128_nh_sk_%d\n"
            "  v_lshlrev_b32_e32 v100, %d, v99\n",
            nh * 16, nh, f16_xn ? 1 : 2);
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
                    "  %s  v%d, v[105:106], off%s\n"
                    ".Lp2hcu128_xld_%d_%d_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    32 + r, t_off, nh, mh, r,
                    f16_xn ? "global_load_u16" : "global_load_b32", 32 + r, slc_s, nh, mh, r);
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
                char fbuf[192];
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
  s_or_b32     s50, s14, s15
  s_cmp_eq_u32 s50, 0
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
    s += R"ASM(  s_cmp_lt_u32 s59, 32
  s_cbranch_scc1 .Lp2hcu128_epi_slow
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s19
  s_cbranch_scc1 .Lp2hcu128_epi_slow
  v_add_nc_u32_e32  v102, s71, v98
  v_mul_lo_u32      v103, v102, s25
  v_mul_hi_u32      v104, v102, s25
  v_lshlrev_b32_e32 v100, 2, v97
  v_add_co_u32      v105, vcc_lo, s14, v103
  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo
  v_add_co_u32      v105, vcc_lo, v105, v100
  v_add_co_ci_u32_e32 v106, vcc_lo, 0, v106, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s52, s25\n"
             "  s_mov_b32 s53, 0\n"
             "  s_mul_i32 s54, s25, 9\n"
             "  s_mul_hi_u32 s55, s25, 9\n";
    } else {
        s += "  s_lshl_b32 s52, s25, 1\n"
             "  s_lshr_b32 s53, s25, 31\n";
    }
    for (int mh = 0; mh < 2; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int acc0 = 0  + mh * 8 + r;
            const int acc1 = 16 + mh * 8 + r;
            char fb[256];
            std::snprintf(fb, sizeof(fb),
                "  global_store_b32 v[105:106], v%d, off%s\n"
                "  global_store_b32 v[105:106], v%d, off offset:64%s\n",
                128 + acc0, slc_s, 128 + acc1, slc_s);
            s += fb;
            if (!(mh == 1 && r == 7)) {
                if (is_gfx12 && mh == 0 && r == 7) {
                    s += "  v_add_co_u32     v105, vcc_lo, s54, v105\n"
                         "  v_add_co_ci_u32_e32 v106, vcc_lo, s55, v106, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v105, vcc_lo, s52, v105\n"
                         "  v_add_co_ci_u32_e32 v106, vcc_lo, s53, v106, vcc_lo\n";
                }
            }
        }
    }
    s += "  s_branch .Lp2hcu128_q8chk\n.Lp2hcu128_epi_slow:\n";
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
  s_waitcnt_depctr  depctr_va_sdst(0)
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

// ============================================================================
// Shared software-pipelined 128x128 PQ4_2 INT8 WMMA K-loop (GFX11 4-VGPR & GFX12 2-VGPR).
//   - N_tile=128, M_tile=128, BK=128, wg=256 (8 waves = 4 N-waves x 2 M-waves).
//   - 2x4 tiles/wave = 64 WMMAs/wave/K-block (2x higher arithmetic intensity vs 128x64!).
//   - .vgprs 224, .sgprs 88, .lds 38528 B.
// LDS layout (38528 B):
//   0..18431    : sh_W[128][144 B]
//   18432..36863: sh_X[128][144 B] (sh_X0[0..63] @ 18432, sh_X1[64..127] @ 27648)
//   36864..37375: sh_d[128] (FP32)
//   37376..37887: sh_dx[128] (FP32, de-interleaved even/odd on GFX11, linear on GFX12 -> b128!)
//   37888..38015: sh_lut[16][8] (128 B PQ4_2_MAG_LUT)
//   38016..38527: sh_pairs[128] (512 B MoE tasks128)
// Persistent VGPRs:
//   v[0:63]=FP32 acc (nh*32 + mh*8 + r), v128=tid, v[129:130]=w_row_ptr,
//   v[131:132]=x0_row_ptr, v[133:134]=x1_row_ptr, v135=sh_W wr, v136=sh_X0 wr,
//   v137=w0_rd, v138=x0_rd, v139=d0_rd, v140=dx0_rd (w_m*256 + half*32), v143=lh*32.
// Prefetch VGPRs (zeroed once in _kentry):
//   v141=dx0_pf, v142=dx1_pf, v[144:147]={d0,d1,sc0,sc1}, v[148:155]=w_qs,
//   v[156:163]=x0_qs, v[164:171]=x1_qs.
// Persistent SGPRs:
//   s46=blk_end, s48=blk, s56=0x0000FF00, s57=0x07070707, s58=w_m*64, s59=m_wave_cnt(0..64),
//   s60=w_valid, s61=w_dr_valid, s62=x0_valid, s63=x0_d_valid, s64=x1_valid, s65=x1_d_valid,
//   s66=0x01010101, s68=(lh==0), s69=(xl==0).
// Clobbers: v[64:127], v[141:142], v[144:171], v[172:223], s[50:55], s67.
// ============================================================================
inline void emit_pq4_2_iu8_128x128_kloop(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false, bool slc_w = false, bool init_lut = true) {
    const char * wslc = slc_w ? pq4_2_nt_hint(is_gfx12) : "";
    auto emit_loads = [&](const char * tag, bool skip_odd_hdr) {
        char lb[2560];
        std::snprintf(lb, sizeof(lb),
            "  s_lshr_b32 s52, s48, 1\n"
            "  s_and_b32  s53, s48, 1\n"
            "  s_mul_i32  s54, s52, 144\n"
            "  s_lshl_b32 s55, s53, 6\n"
            "  s_add_u32  s55, s54, s55\n"
            "  s_add_u32  s55, s55, 16\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  v_add_nc_u32_e32  v174, s55, v143\n"
            "  v_add_co_u32      v172, vcc_lo, v129, v174\n"
            "  v_add_co_ci_u32_e32 v173, vcc_lo, 0, v130, vcc_lo\n"
            "  global_load_b128  v[148:151], v[172:173], off offset:0%s\n"
            "  global_load_b128  v[152:155], v[172:173], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, wslc, pfx, tag);
        s += lb;
        if (skip_odd_hdr) {
            std::snprintf(lb, sizeof(lb),
                "  s_cmp_lg_u32 s53, 0\n"
                "  s_cbranch_scc1 %s_%s_hdr_dn\n",
                pfx, tag);
            s += lb;
        }
        std::snprintf(lb, sizeof(lb),
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz %s_%s_hdr\n"
            "  v_add_co_u32      v172, vcc_lo, s54, v129\n"
            "  v_add_co_ci_u32_e32 v173, vcc_lo, 0, v130, vcc_lo\n"
            "  global_load_b128  v[144:147], v[172:173], off offset:0%s\n"
            "%s_%s_hdr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_hdr_dn:\n"
            "  s_mul_i32  s67, s48, 144\n"
            "  v_and_b32_e32     v175, 3, v128\n"
            "  v_lshlrev_b32_e32 v175, 5, v175\n"
            "  v_add_nc_u32_e32  v175, s67, v175\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_x0ld\n"
            "  v_add_co_u32      v172, vcc_lo, v131, v175\n"
            "  v_add_co_ci_u32_e32 v173, vcc_lo, 0, v132, vcc_lo\n"
            "  global_load_b128  v[156:159], v[172:173], off offset:0\n"
            "  global_load_b128  v[160:163], v[172:173], off offset:16\n"
            "%s_%s_x0ld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_x0d\n"
            "  v_add_co_u32      v172, vcc_lo, s67, v131\n"
            "  v_add_co_ci_u32_e32 v173, vcc_lo, 0, v132, vcc_lo\n"
            "  global_load_b32   v141, v[172:173], off offset:128\n"
            "%s_%s_x0d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s64\n"
            "  s_cbranch_execz %s_%s_x1ld\n"
            "  v_add_co_u32      v172, vcc_lo, v133, v175\n"
            "  v_add_co_ci_u32_e32 v173, vcc_lo, 0, v134, vcc_lo\n"
            "  global_load_b128  v[164:167], v[172:173], off offset:0\n"
            "  global_load_b128  v[168:171], v[172:173], off offset:16\n"
            "%s_%s_x1ld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s65\n"
            "  s_cbranch_execz %s_%s_x1d\n"
            "  v_add_co_u32      v172, vcc_lo, s67, v133\n"
            "  v_add_co_ci_u32_e32 v173, vcc_lo, 0, v134, vcc_lo\n"
            "  global_load_b32   v142, v[172:173], off offset:128\n"
            "%s_%s_x1d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    char buf[2048];
    std::snprintf(buf, sizeof(buf), "%s_kentry:\n", pfx);
    s += buf;
    s += "  v_mov_b32_e32 v141, 0\n"
         "  v_mov_b32_e32 v142, 0\n";
    for (int v = 144; v <= 171; ++v) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", v);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += buf;
    emit_loads("pre", false);
    if (init_lut) {
        emit_pq4_2_init_lut_lds_w8(s, pfx, 128, 172, 173, 50, 51, 37888, true);
    }

    std::snprintf(buf, sizeof(buf),
        "%s_kloop:\n"
        "  s_waitcnt vmcnt(0)\n"
        "  s_bitcmp1_b32     s48, 0\n"
        "  s_cselect_b32     s50, -1, 0\n"
        "  s_mov_b32         vcc_lo, s50\n"
        "  v_cndmask_b32_e32 v173, v146, v147, vcc_lo\n"
        "  v_cndmask_b32_e32 v172, v144, v145, vcc_lo\n"
        "  v_and_b32_e32     v174, 1, v128\n"
        "  v_lshlrev_b32_e32 v174, 4, v174\n"
        "  v_mov_b32_dpp     v173, v173 quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf\n"
        "  v_lshrrev_b32_e32 v173, v174, v173\n"
        "  v_bfe_u32         v176, v173, 0,  4\n"
        "  v_bfe_u32         v177, v173, 4,  4\n"
        "  v_bfe_u32         v178, v173, 8,  4\n"
        "  v_bfe_u32         v179, v173, 12, 4\n"
        "  v_lshlrev_b32_e32 v176, 3, v176\n"
        "  v_lshlrev_b32_e32 v177, 3, v177\n"
        "  v_lshlrev_b32_e32 v178, 3, v178\n"
        "  v_lshlrev_b32_e32 v179, 3, v179\n"
        "  ds_load_b64       v[180:181], v176 offset:37888\n"
        "  ds_load_b64       v[182:183], v177 offset:37888\n"
        "  ds_load_b64       v[184:185], v178 offset:37888\n"
        "  ds_load_b64       v[186:187], v179 offset:37888\n"
        "  v_lshlrev_b32_e32 v174, 1, v128\n",
        pfx);
    s += buf;
    if (!is_gfx12) {
        s += "  v_and_b32_e32     v175, 0xc0, v128\n"
             "  v_and_b32_e32     v188, 4,    v128\n"
             "  v_lshlrev_b32_e32 v188, 3,    v188\n"
             "  v_and_b32_e32     v189, 0x38, v128\n"
             "  v_lshrrev_b32_e32 v189, 1,    v189\n"
             "  v_or_b32_e32      v175, v175, v188\n"
             "  v_or_b32_e32      v175, v175, v189\n";
    }
    s += "  s_waitcnt lgkmcnt(0)\n";

    // Unpack all 4 micro-blocks interleaved with sh_X0/sh_X1/sh_d/sh_dx stores!
    for (int m = 0; m < 4; ++m) {
        emit_pq4_2_unpack_16w(s, 148 + m * 2, 149 + m * 2, 180 + m * 2, 181 + m * 2,
                              57, 66, 56, 188, 189, 190, 191, 192, 193, 194, 195);
        std::snprintf(buf, sizeof(buf), "  ds_store_b128 v135, v[188:191] offset:%d\n", m * 16);
        s += buf;
        if (m == 0) {
            s += "  ds_store_b128     v136, v[156:159] offset:0\n"
                 "  ds_store_b128     v136, v[160:163] offset:16\n";
        } else if (m == 1) {
            s += "  ds_store_b128     v136, v[164:167] offset:9216\n"
                 "  ds_store_b128     v136, v[168:171] offset:9232\n";
        } else if (m == 2) {
            s += "  s_and_saveexec_b32 s50, s68\n"
                 "  ds_store_b32      v174, v172 offset:36864\n"
                 "  s_mov_b32 exec_lo, s50\n";
        } else {
            s += "  s_and_saveexec_b32 s50, s69\n";
            if (is_gfx12) {
                s += "  ds_store_b32      v128, v141 offset:37376\n"
                     "  ds_store_b32      v128, v142 offset:37632\n";
            } else {
                s += "  ds_store_b32      v175, v141 offset:37376\n"
                     "  ds_store_b32      v175, v142 offset:37632\n";
            }
            s += "  s_mov_b32 exec_lo, s50\n";
        }
    }

    // Issue next K-block prefetch BEFORE s59==0 check so ALL 8 waves prefetch W & X!
    std::snprintf(buf, sizeof(buf),
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += buf;
    emit_loads("pf", true);

    // 2-wide interleaved F32 rescaling: scratch regs v208..v211, d0/d1 in v172/v173!
    auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = p * 2;
            const int r1 = p * 2 + 1;
            char sc[640];
            std::snprintf(sc, sizeof(sc),
                "  v_cvt_f32_i32_e32 v208, v%d\n"
                "  v_cvt_f32_i32_e32 v209, v%d\n"
                "  v_cvt_f32_i32_e32 v210, v%d\n"
                "  v_cvt_f32_i32_e32 v211, v%d\n"
                "  v_mul_f32_e32     v208, v208, v%d\n"
                "  v_mul_f32_e32     v209, v209, v%d\n"
                "  v_mul_f32_e32     v210, v210, v%d\n"
                "  v_mul_f32_e32     v211, v211, v%d\n"
                "  v_fmac_f32_e32    v%d,  v172, v208\n"
                "  v_fmac_f32_e32    v%d,  v173, v209\n"
                "  v_fmac_f32_e32    v%d,  v172, v210\n"
                "  v_fmac_f32_e32    v%d,  v173, v211\n",
                acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                dx_base + r0, dx_base + r0, dx_base + r1, dx_base + r1,
                (acc0_base - 64) + r0, (acc1_base - 64) + r0,
                (acc0_base - 64) + r1, (acc1_base - 64) + r1);
            s += sc;
        }
    };

    const char * ld_op = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    ld_w  = is_gfx12 ? 1 : 3;

    std::snprintf(buf, sizeof(buf),
        "%s_skip_pf:\n"
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %s_knext\n"
        "  s_cmp_gt_u32 s59, 32\n"
        "  s_cbranch_scc0 %s_m32\n"
        "  %s v[172:%d], v137 offset:0\n"
        "  %s v[176:%d], v137 offset:2304\n"
        "  %s v[180:%d], v138 offset:0\n"
        "  %s v[184:%d], v138 offset:2304\n"
        "  %s v[188:%d], v138 offset:4608\n"
        "  %s v[192:%d], v138 offset:6912\n",
        pfx, pfx, pfx,
        ld_op, 172 + ld_w,
        ld_op, 176 + ld_w,
        ld_op, 180 + ld_w,
        ld_op, 184 + ld_w,
        ld_op, 188 + ld_w,
        ld_op, 192 + ld_w);
    s += buf;
    for (int i = 64; i < 128; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    // Fast path (s59 > 32): branchless 64x ping-pong INT8 WMMA + overlapped b128 scale pipeline!
    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 196 : 172;
        const int cw1 = (kk & 1) ? 200 : 176;
        const int cx0 = (kk & 1) ? 204 : 180;
        const int cx1 = (kk & 1) ? 208 : 184;
        const int cx2 = (kk & 1) ? 212 : 188;
        const int cx3 = (kk & 1) ? 216 : 192;
        const int nw0 = (kk & 1) ? 172 : 196;
        const int nw1 = (kk & 1) ? 176 : 200;
        const int nx0 = (kk & 1) ? 180 : 204;
        const int nx1 = (kk & 1) ? 184 : 208;
        const int nx2 = (kk & 1) ? 188 : 212;
        const int nx3 = (kk & 1) ? 192 : 216;
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(buf, sizeof(buf),
                "  %s v[%d:%d], v137 offset:%d\n"
                "  %s v[%d:%d], v137 offset:%d\n"
                "  %s v[%d:%d], v138 offset:%d\n"
                "  %s v[%d:%d], v138 offset:%d\n"
                "  %s v[%d:%d], v138 offset:%d\n"
                "  %s v[%d:%d], v138 offset:%d\n"
                "  s_waitcnt lgkmcnt(6)\n"
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[80:87],   v[%d:%d], v[%d:%d], v[80:87]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[112:119], v[%d:%d], v[%d:%d], v[112:119] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[88:95],   v[%d:%d], v[%d:%d], v[88:95]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[120:127], v[%d:%d], v[%d:%d], v[120:127] neg_lo:[1,1,0]\n",
                ld_op, nw0, nw0 + ld_w, noff,
                ld_op, nw1, nw1 + ld_w, 2304 + noff,
                ld_op, nx0, nx0 + ld_w, noff,
                ld_op, nx1, nx1 + ld_w, 2304 + noff,
                ld_op, nx2, nx2 + ld_w, 4608 + noff,
                ld_op, nx3, nx3 + ld_w, 6912 + noff,
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w,
                cx1, cx1 + ld_w, cw0, cw0 + ld_w,
                cx1, cx1 + ld_w, cw1, cw1 + ld_w,
                cx2, cx2 + ld_w, cw0, cw0 + ld_w,
                cx2, cx2 + ld_w, cw1, cw1 + ld_w,
                cx3, cx3 + ld_w, cw0, cw0 + ld_w,
                cx3, cx3 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        } else {
            // Overlap d0, d1 + 5x b128 dx loads (7 LDS loads) behind final 8 WMMAs (v[172:195] is dead!)
            s += "  ds_load_b32  v172,       v139 offset:36864\n"
                 "  ds_load_b32  v173,       v139 offset:36928\n"
                 "  ds_load_b128 v[176:179], v140 offset:37376\n"
                 "  ds_load_b128 v[180:183], v140 offset:37392\n"
                 "  ds_load_b128 v[184:187], v140 offset:37440\n"
                 "  ds_load_b128 v[188:191], v140 offset:37456\n"
                 "  ds_load_b128 v[192:195], v140 offset:37504\n";
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt lgkmcnt(7)\n"
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[80:87],   v[%d:%d], v[%d:%d], v[80:87]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[112:119], v[%d:%d], v[%d:%d], v[112:119] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[88:95],   v[%d:%d], v[%d:%d], v[88:95]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[120:127], v[%d:%d], v[%d:%d], v[120:127] neg_lo:[1,1,0]\n",
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w,
                cx1, cx1 + ld_w, cw0, cw0 + ld_w,
                cx1, cx1 + ld_w, cw1, cw1 + ld_w,
                cx2, cx2 + ld_w, cw0, cw0 + ld_w,
                cx2, cx2 + ld_w, cw1, cw1 + ld_w,
                cx3, cx3 + ld_w, cw0, cw0 + ld_w,
                cx3, cx3 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        }
    }
    s += "  ds_load_b128 v[196:199], v140 offset:37520\n"
         "  ds_load_b128 v[200:203], v140 offset:37568\n"
         "  ds_load_b128 v[204:207], v140 offset:37584\n"
         "  s_waitcnt lgkmcnt(3)\n";
    emit_scale_4(64, 96,  176);
    emit_scale_4(68, 100, 180);
    emit_scale_4(72, 104, 184);
    emit_scale_4(76, 108, 188);
    emit_scale_4(80, 112, 192);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(84, 116, 196);
    emit_scale_4(88, 120, 200);
    emit_scale_4(92, 124, 204);

    // Tail-M path (1 <= s59 <= 32): skips x2/x3 LDS loads (-33% LDS traffic!) + 32x ping-pong WMMA!
    std::snprintf(buf, sizeof(buf),
        "  s_branch %s_knext\n"
        "%s_m32:\n"
        "  %s v[172:%d], v137 offset:0\n"
        "  %s v[176:%d], v137 offset:2304\n"
        "  %s v[180:%d], v138 offset:0\n"
        "  %s v[184:%d], v138 offset:2304\n",
        pfx, pfx,
        ld_op, 172 + ld_w,
        ld_op, 176 + ld_w,
        ld_op, 180 + ld_w,
        ld_op, 184 + ld_w);
    s += buf;
    for (int i = 64; i < 80; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }
    for (int i = 96; i < 112; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    for (int kk = 0; kk < 8; ++kk) {
        const int cw0 = (kk & 1) ? 196 : 172;
        const int cw1 = (kk & 1) ? 200 : 176;
        const int cx0 = (kk & 1) ? 204 : 180;
        const int cx1 = (kk & 1) ? 208 : 184;
        const int nw0 = (kk & 1) ? 172 : 196;
        const int nw1 = (kk & 1) ? 176 : 200;
        const int nx0 = (kk & 1) ? 180 : 204;
        const int nx1 = (kk & 1) ? 184 : 208;
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(buf, sizeof(buf),
                "  %s v[%d:%d], v137 offset:%d\n"
                "  %s v[%d:%d], v137 offset:%d\n"
                "  %s v[%d:%d], v138 offset:%d\n"
                "  %s v[%d:%d], v138 offset:%d\n"
                "  s_waitcnt lgkmcnt(4)\n"
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,1,0]\n",
                ld_op, nw0, nw0 + ld_w, noff,
                ld_op, nw1, nw1 + ld_w, 2304 + noff,
                ld_op, nx0, nx0 + ld_w, noff,
                ld_op, nx1, nx1 + ld_w, 2304 + noff,
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w,
                cx1, cx1 + ld_w, cw0, cw0 + ld_w,
                cx1, cx1 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        } else {
            s += "  ds_load_b32  v172,       v139 offset:36864\n"
                 "  ds_load_b32  v173,       v139 offset:36928\n"
                 "  ds_load_b128 v[176:179], v140 offset:37376\n"
                 "  ds_load_b128 v[180:183], v140 offset:37392\n"
                 "  ds_load_b128 v[184:187], v140 offset:37440\n"
                 "  ds_load_b128 v[188:191], v140 offset:37456\n";
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt lgkmcnt(6)\n"
                "  v_wmma_i32_16x16x16_iu8 v[64:71],   v[%d:%d], v[%d:%d], v[64:71]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[96:103],  v[%d:%d], v[%d:%d], v[96:103]  neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[72:79],   v[%d:%d], v[%d:%d], v[72:79]   neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[104:111], v[%d:%d], v[%d:%d], v[104:111] neg_lo:[1,1,0]\n",
                cx0, cx0 + ld_w, cw0, cw0 + ld_w,
                cx0, cx0 + ld_w, cw1, cw1 + ld_w,
                cx1, cx1 + ld_w, cw0, cw0 + ld_w,
                cx1, cx1 + ld_w, cw1, cw1 + ld_w);
            s += buf;
        }
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(64, 96,  176);
    emit_scale_4(68, 100, 180);
    emit_scale_4(72, 104, 184);
    emit_scale_4(76, 108, 188);

    std::snprintf(buf, sizeof(buf),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
    s += buf;
}

// 13. mul_mat_wmma_128x128_pq4_2_iu8: ka_mul_mat_id_t (dense prefill, wg=256, 2x4 tiles/wave, lds=38528 B)
inline void append_mul_mat_wmma_128x128_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_wmma_128x128_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 88
  .lds 38528
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v128, v0
  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s4, 7                 ; n_base = wg_z * 128 (M-inner for MALL weight reuse)
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2w128x128_exit
  s_lshl_b32   s49, s2, 7                 ; tok_base = wg_x * 128
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lp2w128x128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 128
)ASM";
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v64, 1, v128          ; lr (0..127)
  v_and_b32_e32     v65, 1, v128          ; lh (0..1)
  v_add_nc_u32_e32  v66, s28, v64
  v_cmp_gt_u32_e32  vcc_lo, s17, v66
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s68, vcc_lo
  s_and_b32         s61, s60, s68
  v_mul_lo_u32      v67, v66, s20
  v_mul_hi_u32      v68, v66, s20
  v_add_co_u32      v129, vcc_lo, s8, v67
  v_add_co_ci_u32_e32 v130, vcc_lo, s9, v68, vcc_lo
  v_mul_lo_u32      v135, v64, 144
  v_lshlrev_b32_e32 v67, 6, v65
  v_add_nc_u32_e32  v135, v135, v67
  v_lshlrev_b32_e32 v143, 5, v65

  v_lshrrev_b32_e32 v64, 2, v128          ; xr0 (0..63)
  v_and_b32_e32     v65, 3, v128          ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v64
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s69, vcc_lo
  s_and_b32         s63, s62, s69
  v_add_nc_u32_e32  v66, 64, v64          ; xr1 (64..127)
  v_cmp_gt_u32_e32  vcc_lo, s47, v66
  s_mov_b32         s64, vcc_lo
  s_and_b32         s65, s64, s69

  v_mul_lo_u32      v136, v64, 144
  v_lshlrev_b32_e32 v67, 5, v65
  v_add_nc_u32_e32  v136, v136, v67
  v_add_nc_u32_e32  v136, 18432, v136

  v_add_nc_u32_e32  v67, s49, v64
  v_mul_lo_u32      v68, v67, s23
  v_mul_hi_u32      v69, v67, s23
  v_add_co_u32      v131, vcc_lo, s10, v68
  v_add_co_ci_u32_e32 v132, vcc_lo, s11, v69, vcc_lo
  v_add_nc_u32_e32  v67, s49, v66
  v_mul_lo_u32      v68, v67, s23
  v_mul_hi_u32      v69, v67, s23
  v_add_co_u32      v133, vcc_lo, s10, v68
  v_add_co_ci_u32_e32 v134, vcc_lo, s11, v69, vcc_lo

  v_and_b32_e32     v64, 15, v128
  v_lshrrev_b32_e32 v65, 5,  v128
  v_and_b32_e32     v66, 3,  v65          ; w_n (0..3)
  v_lshrrev_b32_e32 v67, 2,  v65          ; w_m (0..1)
  v_lshlrev_b32_e32 v66, 5,  v66
  v_add_nc_u32_e32  v68, v66, v64
  v_mul_lo_u32      v137, v68, 144
  v_lshlrev_b32_e32 v139, 2,   v68

  v_lshlrev_b32_e32 v67, 6,  v67          ; w_m * 64
  v_readfirstlane_b32 s58, v67
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v69, v67, v64
  v_mul_lo_u32      v138, v69, 144
  v_add_nc_u32_e32  v138, 18432, v138
  v_bfe_u32         v70, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v71, 3,    v70\n"
             "  v_add_nc_u32_e32  v137, v137, v71\n"
             "  v_add_nc_u32_e32  v138, v138, v71\n";
    }
    s += "  v_lshlrev_b32_e32 v140, 2,   v67\n"
         "  v_lshlrev_b32_e32 v71,  5,   v70\n"
         "  v_add_nc_u32_e32  v140, v140, v71\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x128_kloop(s, ".Lp2w128x128", ".Lp2w128x128_store", is_gfx12);
    s += R"ASM(.Lp2w128x128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2w128x128_exit
  v_and_b32_e32     v174, 15, v128
  v_lshrrev_b32_e32 v175, 5,  v128
  v_and_b32_e32     v175, 3,  v175
  v_lshlrev_b32_e32 v175, 5,  v175
  v_add_nc_u32_e32  v174, v175, v174
  v_add_nc_u32_e32  v172, s28, v174
  v_bfe_u32         v173, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v173, 3, v173\n";
    }
    s += R"ASM(  s_add_u32 s52, s49, s58
  ; Branchless fast-path when full 64 wave-rows & full 128 cols in-bounds
  s_cmp_lt_u32 s59, 64
  s_cbranch_scc1 .Lp2w128x128_slow_st
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lp2w128x128_slow_st
  v_add_nc_u32_e32  v177, s52, v173
  v_mul_lo_u32      v178, v177, s27
  v_mul_hi_u32      v179, v177, s27
  v_lshlrev_b32_e32 v175, 2, v172
  v_add_co_u32      v180, vcc_lo, s14, v178
  v_add_co_ci_u32_e32 v181, vcc_lo, s15, v179, vcc_lo
  v_add_co_u32      v180, vcc_lo, v180, v175
  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v181, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s50, s27\n"
             "  s_mov_b32 s51, 0\n"
             "  s_mul_i32 s54, s27, 9\n"
             "  s_mul_hi_u32 s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32 s50, s27, 1\n"
             "  s_lshr_b32 s51, s27, 31\n";
    }
    for (int mh = 0; mh < 4; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int acc0 = 0  + mh * 8 + r;
            const int acc1 = 32 + mh * 8 + r;
            char fb[256];
            std::snprintf(fb, sizeof(fb),
                "  global_store_b32 v[180:181], v%d, off\n"
                "  global_store_b32 v[180:181], v%d, off offset:64\n",
                acc0, acc1);
            s += fb;
            if (!(mh == 3 && r == 7)) {
                if (is_gfx12 && r == 7) {
                    s += "  v_add_co_u32     v180, vcc_lo, s54, v180\n"
                         "  v_add_co_ci_u32_e32 v181, vcc_lo, s55, v181, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v180, vcc_lo, s50, v180\n"
                         "  v_add_co_ci_u32_e32 v181, vcc_lo, s51, v181, vcc_lo\n";
                }
            }
        }
    }
    s += "  s_branch .Lp2w128x128_exit\n.Lp2w128x128_slow_st:\n";
    for (int nh = 0; nh < 2; ++nh) {
        char nb[384];
        std::snprintf(nb, sizeof(nb),
            "  v_add_nc_u32_e32 v174, %d, v172\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v174\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2w128x128_nh_%d\n"
            "  v_lshlrev_b32_e32 v175, 2, v174\n",
            nh * 16, nh);
        s += nb;
        for (int mh = 0; mh < 4; ++mh) {
            if (mh > 0) {
                char ms[96];
                std::snprintf(ms, sizeof(ms),
                    "  s_cmp_le_u32 s59, %d\n"
                    "  s_cbranch_scc1 .Lp2w128x128_nh_%d\n",
                    mh * 16, nh);
                s += ms;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc   = nh * 32 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sb[768];
                std::snprintf(sb, sizeof(sb),
                    "  v_add_nc_u32_e32 v176, %d, v173\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v176\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lp2w128x128_st_%d\n"
                    "  v_add_nc_u32_e32 v177, s52, v176\n"
                    "  v_mul_lo_u32     v178, v177, s27\n"
                    "  v_mul_hi_u32     v179, v177, s27\n"
                    "  v_add_co_u32     v180, vcc_lo, s14, v178\n"
                    "  v_add_co_ci_u32_e32 v181, vcc_lo, s15, v179, vcc_lo\n"
                    "  v_add_co_u32     v180, vcc_lo, v180, v175\n"
                    "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v181, vcc_lo\n"
                    "  global_store_b32 v[180:181], v%d, off\n"
                    ".Lp2w128x128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc);
                s += sb;
            }
        }
        char ne[64];
        std::snprintf(ne, sizeof(ne), ".Lp2w128x128_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += ne;
    }
    s += R"ASM(.Lp2w128x128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 14. mul_mat_qkv4_wmma_128x128_pq4_2_iu8: ka_mul_mat_qkv4_m8_t (wg=256, 2x4 tiles/wave, optional Split-K, lds=38528 B)
inline void append_mul_mat_qkv4_wmma_128x128_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_wmma_128x128_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 88
  .lds 38528
  .kernarg_size 128
  .max_workgroup_size 256
  .arg by_value 0 128

  s_mov_b32     s70, s4                   ; save wg_z (k_split)
  s_mov_b32     s73, s2                   ; swap wg_x (m_tile) <-> wg_y (n_tile) for MALL weight reuse
  s_mov_b32     s2,  s3
  s_mov_b32     s3,  s73
  v_mov_b32_e32 v128, v0                  ; save tid (0..255)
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
  s_cbranch_scc1 .Lp2qkv128x128_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lp2qkv128x128_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lp2qkv128x128_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s27,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lp2qkv128x128_go
.Lp2qkv128x128_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s27,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv128x128_go
.Lp2qkv128x128_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s27,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lp2qkv128x128_go
.Lp2qkv128x128_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s27,      s60
  s_sub_u32  s28,      s2, s65

.Lp2qkv128x128_go:
  s_mov_b64    s[10:11], s[12:13]
  s_lshr_b32   s71, s22, 16               ; k_per_split
  s_and_b32    s46, s22, 0xffff           ; K_blk (K / 128)
  s_mov_b32    s20, s55
  s_mov_b32    s23, s56
  s_mov_b32    s19, s57
  s_lshl_b32   s28, s28, 7
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv128x128_exit

  s_lshl_b32   s49, s3, 7                 ; tok_base = wg_y * 128
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lp2qkv128x128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 128

  s_mov_b32    s48, 0
  s_cmp_eq_u32 s71, 0
  s_cbranch_scc1 .Lp2qkv128x128_kset
  s_mul_i32    s48, s70, s71
  s_cmp_ge_u32 s48, s46
  s_cbranch_scc1 .Lp2qkv128x128_exit
  s_add_u32    s50, s48, s71
  s_min_u32    s46, s46, s50
.Lp2qkv128x128_kset:
)ASM";
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v64, 1, v128
  v_and_b32_e32     v65, 1, v128
  v_add_nc_u32_e32  v66, s28, v64
  v_cmp_gt_u32_e32  vcc_lo, s17, v66
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s68, vcc_lo
  s_and_b32         s61, s60, s68
  v_mul_lo_u32      v67, v66, s20
  v_mul_hi_u32      v68, v66, s20
  v_add_co_u32      v129, vcc_lo, s8, v67
  v_add_co_ci_u32_e32 v130, vcc_lo, s9, v68, vcc_lo
  v_mul_lo_u32      v135, v64, 144
  v_lshlrev_b32_e32 v67, 6, v65
  v_add_nc_u32_e32  v135, v135, v67
  v_lshlrev_b32_e32 v143, 5, v65

  v_lshrrev_b32_e32 v64, 2, v128
  v_and_b32_e32     v65, 3, v128
  v_cmp_gt_u32_e32  vcc_lo, s47, v64
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s69, vcc_lo
  s_and_b32         s63, s62, s69
  v_add_nc_u32_e32  v66, 64, v64
  v_cmp_gt_u32_e32  vcc_lo, s47, v66
  s_mov_b32         s64, vcc_lo
  s_and_b32         s65, s64, s69

  v_mul_lo_u32      v136, v64, 144
  v_lshlrev_b32_e32 v67, 5, v65
  v_add_nc_u32_e32  v136, v136, v67
  v_add_nc_u32_e32  v136, 18432, v136

  v_add_nc_u32_e32  v67, s49, v64
  v_mul_lo_u32      v68, v67, s23
  v_mul_hi_u32      v69, v67, s23
  v_add_co_u32      v131, vcc_lo, s10, v68
  v_add_co_ci_u32_e32 v132, vcc_lo, s11, v69, vcc_lo
  v_add_nc_u32_e32  v67, s49, v66
  v_mul_lo_u32      v68, v67, s23
  v_mul_hi_u32      v69, v67, s23
  v_add_co_u32      v133, vcc_lo, s10, v68
  v_add_co_ci_u32_e32 v134, vcc_lo, s11, v69, vcc_lo

  v_and_b32_e32     v64, 15, v128
  v_lshrrev_b32_e32 v65, 5,  v128
  v_and_b32_e32     v66, 3,  v65
  v_lshrrev_b32_e32 v67, 2,  v65
  v_lshlrev_b32_e32 v66, 5,  v66
  v_add_nc_u32_e32  v68, v66, v64
  v_mul_lo_u32      v137, v68, 144
  v_lshlrev_b32_e32 v139, 2,   v68

  v_lshlrev_b32_e32 v67, 6,  v67
  v_readfirstlane_b32 s58, v67
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s72, s49, s58         ; m_base_wave
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v69, v67, v64
  v_mul_lo_u32      v138, v69, 144
  v_add_nc_u32_e32  v138, 18432, v138
  v_bfe_u32         v70, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v71, 3,    v70\n"
             "  v_add_nc_u32_e32  v137, v137, v71\n"
             "  v_add_nc_u32_e32  v138, v138, v71\n";
    }
    s += "  v_lshlrev_b32_e32 v140, 2,   v67\n"
         "  v_lshlrev_b32_e32 v71,  5,   v70\n"
         "  v_add_nc_u32_e32  v140, v140, v71\n";
    emit_pq4_2_iu8_128x128_kloop(s, ".Lp2qkv128x128", ".Lp2qkv128x128_store", is_gfx12);
    s += R"ASM(.Lp2qkv128x128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2qkv128x128_exit
  v_and_b32_e32     v174, 15, v128
  v_lshrrev_b32_e32 v175, 5,  v128
  v_and_b32_e32     v175, 3,  v175
  v_lshlrev_b32_e32 v175, 5,  v175
  v_add_nc_u32_e32  v174, v175, v174
  v_add_nc_u32_e32  v172, s28, v174
  v_bfe_u32         v173, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v173, 3, v173\n";
    }
    s += R"ASM(  ; Branchless fast-path when full 64 rows, full 128 cols, and non-SplitK (s71 == 0)
  s_cmp_lg_u32 s71, 0
  s_cbranch_scc1 .Lp2qkv128x128_slow_st
  s_cmp_lt_u32 s59, 64
  s_cbranch_scc1 .Lp2qkv128x128_slow_st
  s_add_u32    s50, s28, 128
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lp2qkv128x128_slow_st
  v_add_nc_u32_e32  v177, s72, v173
  v_mul_lo_u32      v178, v177, s27
  v_mul_hi_u32      v179, v177, s27
  v_lshlrev_b32_e32 v175, 2, v172
  v_add_co_u32      v180, vcc_lo, s14, v178
  v_add_co_ci_u32_e32 v181, vcc_lo, s15, v179, vcc_lo
  v_add_co_u32      v180, vcc_lo, v180, v175
  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v181, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s52, s27\n"
             "  s_mov_b32 s53, 0\n"
             "  s_mul_i32 s54, s27, 9\n"
             "  s_mul_hi_u32 s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32 s52, s27, 1\n"
             "  s_lshr_b32 s53, s27, 31\n";
    }
    for (int mh = 0; mh < 4; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int acc0 = 0  + mh * 8 + r;
            const int acc1 = 32 + mh * 8 + r;
            char fb[256];
            std::snprintf(fb, sizeof(fb),
                "  global_store_b32 v[180:181], v%d, off\n"
                "  global_store_b32 v[180:181], v%d, off offset:64\n",
                acc0, acc1);
            s += fb;
            if (!(mh == 3 && r == 7)) {
                if (is_gfx12 && r == 7) {
                    s += "  v_add_co_u32     v180, vcc_lo, s54, v180\n"
                         "  v_add_co_ci_u32_e32 v181, vcc_lo, s55, v181, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v180, vcc_lo, s52, v180\n"
                         "  v_add_co_ci_u32_e32 v181, vcc_lo, s53, v181, vcc_lo\n";
                }
            }
        }
    }
    s += "  s_branch .Lp2qkv128x128_exit\n.Lp2qkv128x128_slow_st:\n";
    for (int nh = 0; nh < 2; ++nh) {
        char nbuf[384];
        std::snprintf(nbuf, sizeof(nbuf),
            "  v_add_nc_u32_e32 v174, %d, v172\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v174\n"
            "  s_and_saveexec_b32 s50, vcc_lo\n"
            "  s_cbranch_execz .Lp2qkv128x128_nh_%d\n"
            "  v_lshlrev_b32_e32 v175, 2, v174\n",
            nh * 16, nh);
        s += nbuf;
        for (int mh = 0; mh < 4; ++mh) {
            if (mh > 0) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s59, %d\n"
                    "  s_cbranch_scc1 .Lp2qkv128x128_nh_%d\n",
                    mh * 16, nh);
                s += msk;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc   = nh * 32 + mh * 8 + r;
                const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
                char sbuf[1024];
                std::snprintf(sbuf, sizeof(sbuf),
                    "  v_add_nc_u32_e32 v176, %d, v173\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s59, v176\n"
                    "  s_and_saveexec_b32 s51, vcc_lo\n"
                    "  s_cbranch_execz .Lp2qkv128x128_st_%d\n"
                    "  v_add_nc_u32_e32 v177, s72, v176\n"
                    "  v_mul_lo_u32     v178, v177, s27\n"
                    "  v_mul_hi_u32     v179, v177, s27\n"
                    "  v_add_co_u32     v180, vcc_lo, s14, v178\n"
                    "  v_add_co_ci_u32_e32 v181, vcc_lo, s15, v179, vcc_lo\n"
                    "  v_add_co_u32     v180, vcc_lo, v180, v175\n"
                    "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v181, vcc_lo\n"
                    "  s_cmp_eq_u32 s71, 0\n"
                    "  s_cbranch_scc1 .Lp2qkv128x128_wr_%d\n"
                    "  global_atomic_add_f32 v[180:181], v%d, off\n"
                    "  s_branch .Lp2qkv128x128_st_%d\n"
                    ".Lp2qkv128x128_wr_%d:\n"
                    "  global_store_b32 v[180:181], v%d, off\n"
                    ".Lp2qkv128x128_st_%d:\n"
                    "  s_mov_b32 exec_lo, s51\n",
                    t_off, acc, acc, acc, acc, acc, acc, acc);
                s += sbuf;
            }
        }
        char nend[64];
        std::snprintf(nend, sizeof(nend), ".Lp2qkv128x128_nh_%d:\n  s_mov_b32 exec_lo, s50\n", nh);
        s += nend;
    }
    s += R"ASM(.Lp2qkv128x128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 14b. emit_pq4_2_iu8_64x128_kloop: WG=256 (4 N-waves x 2 M-waves = 64x128 tile), LDS=28928 B -> 2 WGs/CU!
//      4x weight reuse vs 64x32 for narrow-N / huge-M QKV pairs (e.g. Qwen4 mHC w_down[256]+w_inject[4] on pp2048!).
//      v[0:31]=F32 acc (4 M-tiles x 8), v[32:63]=I32 acc, v64=tid, v[65:66]=w_ptr, v[67:68]=x0_ptr, v[69:70]=x1_ptr,
//      v71=w_lds_wr, v72=x_lds_wr, v73=w_lds_rd, v74=x_lds_rd, v75=dw_lds_rd, v76=dx_lds_rd,
//      v77=x0_d, v78=x1_d, v79=w_qs_off, v[80:83]=w_hdr, v[84:91]=w_qs, v[92:99]=x0_qs, v[100:107]=x1_qs,
//      s46=k_end, s48=k_cur, s56=0xff00, s57=0x07070707, s66=0x01010101,
//      s60=w_active(tid<128 && r<N), s61=w_hdr_active, s62=x0_active, s63=x0_d_active,
//      s64=x1_active, s65=x1_d_active, s68=(tid<128 && (tid&1)==0), s69=((tid&3)==0), s73=(tid<128), s59=wave_m_cnt.
inline void emit_pq4_2_iu8_64x128_kloop(std::string & s, const char * pfx, const char * done_label, bool is_gfx12 = false, bool slc_w = false) {
    const char * wslc = slc_w ? pq4_2_nt_hint(is_gfx12) : "";
    auto emit_loads = [&](const char * tag, bool skip_odd_hdr) {
        char lb[2560];
        std::snprintf(lb, sizeof(lb),
            "  s_lshr_b32 s52, s48, 1\n"
            "  s_and_b32  s53, s48, 1\n"
            "  s_mul_i32  s54, s52, 144\n"
            "  s_lshl_b32 s55, s53, 6\n"
            "  s_add_u32  s55, s54, s55\n"
            "  s_add_u32  s55, s55, 16\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  v_add_nc_u32_e32  v110, s55, v79\n"
            "  v_add_co_u32      v108, vcc_lo, v65, v110\n"
            "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v66, vcc_lo\n"
            "  global_load_b128  v[84:87], v[108:109], off offset:0%s\n"
            "  global_load_b128  v[88:91], v[108:109], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, wslc, pfx, tag);
        s += lb;
        if (skip_odd_hdr) {
            std::snprintf(lb, sizeof(lb),
                "  s_cmp_lg_u32 s53, 0\n"
                "  s_cbranch_scc1 %s_%s_hdr_dn\n",
                pfx, tag);
            s += lb;
        }
        std::snprintf(lb, sizeof(lb),
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz %s_%s_hdr\n"
            "  v_add_co_u32      v108, vcc_lo, s54, v65\n"
            "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v66, vcc_lo\n"
            "  global_load_b128  v[80:83], v[108:109], off offset:0%s\n"
            "%s_%s_hdr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_hdr_dn:\n"
            "  s_mul_i32  s67, s48, 144\n"
            "  v_and_b32_e32     v111, 3, v64\n"
            "  v_lshlrev_b32_e32 v111, 5, v111\n"
            "  v_add_nc_u32_e32  v111, s67, v111\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_x0ld\n"
            "  v_add_co_u32      v108, vcc_lo, v67, v111\n"
            "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v68, vcc_lo\n"
            "  global_load_b128  v[92:95], v[108:109], off offset:0\n"
            "  global_load_b128  v[96:99], v[108:109], off offset:16\n"
            "%s_%s_x0ld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_x0d\n"
            "  v_add_co_u32      v108, vcc_lo, s67, v67\n"
            "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v68, vcc_lo\n"
            "  global_load_b32   v77, v[108:109], off offset:128\n"
            "%s_%s_x0d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s64\n"
            "  s_cbranch_execz %s_%s_x1ld\n"
            "  v_add_co_u32      v108, vcc_lo, v69, v111\n"
            "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v70, vcc_lo\n"
            "  global_load_b128  v[100:103], v[108:109], off offset:0\n"
            "  global_load_b128  v[104:107], v[108:109], off offset:16\n"
            "%s_%s_x1ld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s65\n"
            "  s_cbranch_execz %s_%s_x1d\n"
            "  v_add_co_u32      v108, vcc_lo, s67, v69\n"
            "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v70, vcc_lo\n"
            "  global_load_b32   v78, v[108:109], off offset:128\n"
            "%s_%s_x1d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    char buf[2048];
    std::snprintf(buf, sizeof(buf), "%s_kentry:\n", pfx);
    s += buf;
    s += "  v_mov_b32_e32 v77, 0\n"
         "  v_mov_b32_e32 v78, 0\n";
    for (int v = 80; v <= 107; ++v) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", v);
        s += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n",
        done_label);
    s += buf;
    emit_loads("pre", false);
    emit_pq4_2_init_lut_lds_w8(s, pfx, 64, 108, 109, 50, 51, 28416, true);

    std::snprintf(buf, sizeof(buf),
        "%s_kloop:\n"
        "  s_waitcnt vmcnt(0)\n"
        "  s_and_saveexec_b32 s50, s73\n"
        "  s_cbranch_execz %s_skip_wunp\n"
        "  s_bitcmp1_b32     s48, 0\n"
        "  s_cselect_b32     s51, -1, 0\n"
        "  s_mov_b32         vcc_lo, s51\n"
        "  v_cndmask_b32_e32 v109, v82, v83, vcc_lo\n"
        "  v_cndmask_b32_e32 v108, v80, v81, vcc_lo\n"
        "  v_and_b32_e32     v110, 1, v64\n"
        "  v_lshlrev_b32_e32 v110, 4, v110\n"
        "  v_mov_b32_dpp     v109, v109 quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf\n"
        "  v_lshrrev_b32_e32 v109, v110, v109\n"
        "  v_bfe_u32         v112, v109, 0,  4\n"
        "  v_bfe_u32         v113, v109, 4,  4\n"
        "  v_bfe_u32         v114, v109, 8,  4\n"
        "  v_bfe_u32         v115, v109, 12, 4\n"
        "  v_lshlrev_b32_e32 v112, 3, v112\n"
        "  v_lshlrev_b32_e32 v113, 3, v113\n"
        "  v_lshlrev_b32_e32 v114, 3, v114\n"
        "  v_lshlrev_b32_e32 v115, 3, v115\n"
        "  ds_load_b64       v[116:117], v112 offset:28416\n"
        "  ds_load_b64       v[118:119], v113 offset:28416\n"
        "  ds_load_b64       v[120:121], v114 offset:28416\n"
        "  ds_load_b64       v[122:123], v115 offset:28416\n"
        "  v_lshlrev_b32_e32 v110, 1, v64\n"
        "  s_waitcnt lgkmcnt(0)\n",
        pfx, pfx);
    s += buf;
    for (int m = 0; m < 4; ++m) {
        emit_pq4_2_unpack_16w(s, 84 + m * 2, 85 + m * 2, 116 + m * 2, 117 + m * 2,
                              57, 66, 56, 124, 125, 126, 127, 128, 129, 130, 131);
        std::snprintf(buf, sizeof(buf), "  ds_store_b128 v71, v[124:127] offset:%d\n", m * 16);
        s += buf;
        if (m == 0) {
            s += "  s_and_saveexec_b32 s51, s68\n"
                 "  ds_store_b32      v110, v108 offset:27648\n"
                 "  s_mov_b32 exec_lo, s51\n";
        }
    }
    std::snprintf(buf, sizeof(buf),
        "%s_skip_wunp:\n"
        "  s_mov_b32 exec_lo, s50\n"
        "  ds_store_b128     v72, v[92:95]   offset:0\n"
        "  ds_store_b128     v72, v[96:99]   offset:16\n"
        "  ds_store_b128     v72, v[100:103] offset:9216\n"
        "  ds_store_b128     v72, v[104:107] offset:9232\n"
        "  s_and_saveexec_b32 s50, s69\n",
        pfx);
    s += buf;
    if (is_gfx12) {
        s += "  ds_store_b32      v64, v77 offset:27904\n"
             "  ds_store_b32      v64, v78 offset:28160\n";
    } else {
        s += "  v_and_b32_e32     v110, 0xc0, v64\n"
             "  v_and_b32_e32     v111, 4,    v64\n"
             "  v_lshlrev_b32_e32 v111, 3,    v111\n"
             "  v_and_b32_e32     v112, 0x38, v64\n"
             "  v_lshrrev_b32_e32 v112, 1,    v112\n"
             "  v_or_b32_e32      v110, v110, v111\n"
             "  v_or_b32_e32      v110, v110, v112\n"
             "  ds_store_b32      v110, v77 offset:27904\n"
             "  ds_store_b32      v110, v78 offset:28160\n";
    }
    std::snprintf(buf, sizeof(buf),
        "  s_mov_b32 exec_lo, s50\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  s_add_u32 s48, s48, 1\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s_skip_pf\n",
        pfx);
    s += buf;
    emit_loads("pf", true);

    auto emit_scale_4 = [&](int acc_base, int dx_base) {
        char sc[640];
        std::snprintf(sc, sizeof(sc),
            "  v_cvt_f32_i32_e32 v148, v%d\n"
            "  v_cvt_f32_i32_e32 v149, v%d\n"
            "  v_cvt_f32_i32_e32 v150, v%d\n"
            "  v_cvt_f32_i32_e32 v151, v%d\n"
            "  v_mul_f32_e32     v148, v148, v%d\n"
            "  v_mul_f32_e32     v149, v149, v%d\n"
            "  v_mul_f32_e32     v150, v150, v%d\n"
            "  v_mul_f32_e32     v151, v151, v%d\n"
            "  v_fmac_f32_e32    v%d,  v108, v148\n"
            "  v_fmac_f32_e32    v%d,  v108, v149\n"
            "  v_fmac_f32_e32    v%d,  v108, v150\n"
            "  v_fmac_f32_e32    v%d,  v108, v151\n",
            acc_base + 0, acc_base + 1, acc_base + 2, acc_base + 3,
            dx_base + 0, dx_base + 1, dx_base + 2, dx_base + 3,
            (acc_base - 32) + 0, (acc_base - 32) + 1, (acc_base - 32) + 2, (acc_base - 32) + 3);
        s += sc;
    };

    const char * ld_op = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    ld_w  = is_gfx12 ? 1 : 3;

    std::snprintf(buf, sizeof(buf),
        "%s_skip_pf:\n"
        "  s_cmp_eq_u32 s59, 0\n"
        "  s_cbranch_scc1 %s_knext\n"
        "  %s v[108:%d], v73 offset:0\n"
        "  %s v[112:%d], v74 offset:0\n"
        "  %s v[116:%d], v74 offset:2304\n"
        "  %s v[120:%d], v74 offset:4608\n"
        "  %s v[124:%d], v74 offset:6912\n",
        pfx, pfx,
        ld_op, 108 + ld_w,
        ld_op, 112 + ld_w,
        ld_op, 116 + ld_w,
        ld_op, 120 + ld_w,
        ld_op, 124 + ld_w);
    s += buf;
    for (int i = 32; i < 64; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    for (int kk = 0; kk < 8; ++kk) {
        const int cw  = (kk & 1) ? 128 : 108;
        const int cx0 = (kk & 1) ? 132 : 112;
        const int cx1 = (kk & 1) ? 136 : 116;
        const int cx2 = (kk & 1) ? 140 : 120;
        const int cx3 = (kk & 1) ? 144 : 124;
        const int nw  = (kk & 1) ? 108 : 128;
        const int nx0 = (kk & 1) ? 112 : 132;
        const int nx1 = (kk & 1) ? 116 : 136;
        const int nx2 = (kk & 1) ? 120 : 140;
        const int nx3 = (kk & 1) ? 124 : 144;
        if (kk < 7) {
            const int noff = (kk + 1) * 16;
            std::snprintf(buf, sizeof(buf),
                "  %s v[%d:%d], v73 offset:%d\n"
                "  %s v[%d:%d], v74 offset:%d\n"
                "  %s v[%d:%d], v74 offset:%d\n"
                "  %s v[%d:%d], v74 offset:%d\n"
                "  %s v[%d:%d], v74 offset:%d\n"
                "  s_waitcnt lgkmcnt(5)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                ld_op, nw,  nw  + ld_w, noff,
                ld_op, nx0, nx0 + ld_w, noff,
                ld_op, nx1, nx1 + ld_w, 2304 + noff,
                ld_op, nx2, nx2 + ld_w, 4608 + noff,
                ld_op, nx3, nx3 + ld_w, 6912 + noff,
                cx0, cx0 + ld_w, cw, cw + ld_w,
                cx1, cx1 + ld_w, cw, cw + ld_w,
                cx2, cx2 + ld_w, cw, cw + ld_w,
                cx3, cx3 + ld_w, cw, cw + ld_w);
            s += buf;
        } else {
            s += "  ds_load_b32  v108,       v75 offset:27648\n"
                 "  ds_load_b128 v[112:115], v76 offset:27904\n"
                 "  ds_load_b128 v[116:119], v76 offset:27920\n"
                 "  ds_load_b128 v[120:123], v76 offset:27968\n"
                 "  ds_load_b128 v[124:127], v76 offset:27984\n";
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt lgkmcnt(5)\n"
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                cx0, cx0 + ld_w, cw, cw + ld_w,
                cx1, cx1 + ld_w, cw, cw + ld_w,
                cx2, cx2 + ld_w, cw, cw + ld_w,
                cx3, cx3 + ld_w, cw, cw + ld_w);
            s += buf;
        }
    }
    s += "  ds_load_b128 v[128:131], v76 offset:28032\n"
         "  ds_load_b128 v[132:135], v76 offset:28048\n"
         "  ds_load_b128 v[136:139], v76 offset:28096\n"
         "  ds_load_b128 v[140:143], v76 offset:28112\n"
         "  s_waitcnt lgkmcnt(4)\n";
    emit_scale_4(32, 112);
    emit_scale_4(36, 116);
    emit_scale_4(40, 120);
    emit_scale_4(44, 124);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(48, 128);
    emit_scale_4(52, 132);
    emit_scale_4(56, 136);
    emit_scale_4(60, 140);

    std::snprintf(buf, sizeof(buf),
        "%s_knext:\n"
        "  s_cmp_lt_u32 s48, s46\n"
        "  s_cbranch_scc0 %s\n"
        "  s_barrier\n"
        "  s_branch %s_kloop\n",
        pfx, done_label, pfx);
    s += buf;
}

// 14c. mul_mat_qkv4_wmma_64x128_pq4_2_iu8: ka_mul_mat_qkv4_m8_t (wg=256, gx=div_ceil(M,128), gy=g_tot, gz=ks, lds=28928 B)
inline void append_mul_mat_qkv4_wmma_64x128_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_qkv4_wmma_64x128_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 160
  .sgprs 88
  .lds 28928
  .kernarg_size 128
  .max_workgroup_size 256
  .arg by_value 0 128

  s_mov_b32     s70, s4                   ; save wg_z (k_split)
  s_mov_b32     s74, s2                   ; swap wg_x (m_tile) <-> wg_y (n_tile) for MALL weight reuse
  s_mov_b32     s2,  s3
  s_mov_b32     s3,  s74
  v_mov_b32_e32 v64, v0                   ; save tid (0..255)
  s_load_b128 s[4:7],   s[0:1], 0x00
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
  s_load_b128 s[52:55], s[0:1], 0x50
  s_load_b128 s[56:59], s[0:1], 0x60
  s_load_b64  s[60:61], s[0:1], 0x70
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
  s_cbranch_scc1 .Lp2qkv64x128_sel0
  s_cmp_lt_u32 s2, s65
  s_cbranch_scc1 .Lp2qkv64x128_sel1
  s_cmp_lt_u32 s2, s66
  s_cbranch_scc1 .Lp2qkv64x128_sel2
  s_mov_b64  s[8:9],   s[10:11]
  s_mov_b64  s[14:15], s[20:21]
  s_mov_b32  s17,      s54
  s_mov_b32  s27,      s61
  s_sub_u32  s28,      s2, s66
  s_branch   .Lp2qkv64x128_go
.Lp2qkv64x128_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b32  s17,      s23
  s_mov_b32  s27,      s58
  s_mov_b32  s28,      s2
  s_branch   .Lp2qkv64x128_go
.Lp2qkv64x128_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[14:15], s[16:17]
  s_mov_b32  s17,      s52
  s_mov_b32  s27,      s59
  s_sub_u32  s28,      s2, s64
  s_branch   .Lp2qkv64x128_go
.Lp2qkv64x128_sel2:
  s_mov_b64  s[14:15], s[18:19]
  s_mov_b32  s17,      s53
  s_mov_b32  s27,      s60
  s_sub_u32  s28,      s2, s65

.Lp2qkv64x128_go:
  s_mov_b64    s[10:11], s[12:13]
  s_lshr_b32   s71, s22, 16               ; k_per_split
  s_and_b32    s46, s22, 0xffff           ; K_blk (K / 128)
  s_mov_b32    s20, s55
  s_mov_b32    s23, s56
  s_mov_b32    s19, s57
  s_lshl_b32   s28, s28, 6                ; n_base = n_tile * 64
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2qkv64x128_exit

  s_lshl_b32   s49, s3, 7                 ; tok_base = wg_y * 128
  s_cmp_ge_u32 s49, s19
  s_cbranch_scc1 .Lp2qkv64x128_exit
  s_sub_u32    s47, s19, s49
  s_min_u32    s47, s47, 128

  s_mov_b32    s48, 0
  s_cmp_eq_u32 s71, 0
  s_cbranch_scc1 .Lp2qkv64x128_kset
  s_mul_i32    s48, s70, s71
  s_cmp_ge_u32 s48, s46
  s_cbranch_scc1 .Lp2qkv64x128_exit
  s_add_u32    s50, s48, s71
  s_min_u32    s46, s46, s50
.Lp2qkv64x128_kset:
  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; W loader setup: only tid < 128 (waves 0..3) load 64 rows x 2 halves!
  v_cmp_gt_u32_e32  vcc_lo, 128, v64
  s_mov_b32         s73, vcc_lo           ; tid < 128
  v_lshrrev_b32_e32 v108, 1, v64          ; row_loc (0..63 for tid<128)
  v_and_b32_e32     v109, 1, v64          ; half (0..1)
  v_add_nc_u32_e32  v110, s28, v108
  v_cmp_gt_u32_e32  vcc_lo, s17, v110
  s_and_b32         s60, s73, vcc_lo      ; w_active
  v_cmp_eq_u32_e32  vcc_lo, 0, v109
  s_and_b32         s68, s73, vcc_lo      ; tid < 128 && half == 0
  s_and_b32         s61, s60, s68         ; w_hdr_active
  v_mul_lo_u32      v111, v110, s20
  v_mul_hi_u32      v112, v110, s20
  v_add_co_u32      v65, vcc_lo, s8, v111
  v_add_co_ci_u32_e32 v66, vcc_lo, s9, v112, vcc_lo
  v_mul_lo_u32      v71, v108, 144
  v_lshlrev_b32_e32 v111, 6, v109
  v_add_nc_u32_e32  v71, v71, v111        ; w_lds_wr
  v_lshlrev_b32_e32 v79, 5, v109          ; w_qs_off

  ; X loader setup: all 256 threads load 2 rows each (128 rows total) into LDS[9216..27647]
  v_lshrrev_b32_e32 v108, 2, v64          ; x_row_loc (0..63)
  v_and_b32_e32     v109, 3, v64          ; x_sub (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v108
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v109
  s_mov_b32         s69, vcc_lo
  s_and_b32         s63, s62, s69
  v_add_nc_u32_e32  v110, 64, v108
  v_cmp_gt_u32_e32  vcc_lo, s47, v110
  s_mov_b32         s64, vcc_lo
  s_and_b32         s65, s64, s69

  v_mul_lo_u32      v72, v108, 144
  v_lshlrev_b32_e32 v111, 5, v109
  v_add_nc_u32_e32  v72, v72, v111
  v_add_nc_u32_e32  v72, 9216, v72        ; x_lds_wr

  v_add_nc_u32_e32  v111, s49, v108
  v_mul_lo_u32      v112, v111, s23
  v_mul_hi_u32      v113, v111, s23
  v_add_co_u32      v67, vcc_lo, s10, v112
  v_add_co_ci_u32_e32 v68, vcc_lo, s11, v113, vcc_lo
  v_add_nc_u32_e32  v111, s49, v110
  v_mul_lo_u32      v112, v111, s23
  v_mul_hi_u32      v113, v111, s23
  v_add_co_u32      v69, vcc_lo, s10, v112
  v_add_co_ci_u32_e32 v70, vcc_lo, s11, v113, vcc_lo

  ; WMMA wave geometry: nw = wave & 3 (0..3 -> 16 rows each), mw = wave >> 2 (0..1 -> 64 tokens each)
  v_and_b32_e32     v108, 15, v64         ; lane16
  v_lshrrev_b32_e32 v109, 5,  v64         ; wave (0..7)
  v_and_b32_e32     v110, 3,  v109        ; nw (0..3)
  v_lshrrev_b32_e32 v111, 2,  v109        ; mw (0..1)
  v_lshlrev_b32_e32 v110, 4,  v110        ; nw * 16
  v_add_nc_u32_e32  v112, v110, v108      ; nw*16 + lane16
  v_mul_lo_u32      v73, v112, 144        ; w_lds_rd
  v_lshlrev_b32_e32 v75, 2,   v112        ; dw_lds_rd

  v_lshlrev_b32_e32 v111, 6,  v111        ; mw * 64
  v_readfirstlane_b32 s58, v111
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_add_u32         s72, s49, s58         ; m_base_wave
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v113, v111, v108      ; mw*64 + lane16
  v_mul_lo_u32      v74, v113, 144
  v_add_nc_u32_e32  v74, 9216, v74        ; x_lds_rd
  v_bfe_u32         v114, v64, 4, 1       ; half
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v115, 3, v114\n"
             "  v_add_nc_u32_e32  v73, v73, v115\n"
             "  v_add_nc_u32_e32  v74, v74, v115\n";
    }
    s += "  v_lshlrev_b32_e32 v76,  2, v111\n"
         "  v_lshlrev_b32_e32 v115, 5, v114\n"
         "  v_add_nc_u32_e32  v76, v76, v115\n";
    emit_pq4_2_iu8_64x128_kloop(s, ".Lp2qkv64x128", ".Lp2qkv64x128_store", is_gfx12);
    s += R"ASM(.Lp2qkv64x128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2qkv64x128_exit
  v_and_b32_e32     v110, 15, v64
  v_lshrrev_b32_e32 v111, 5,  v64
  v_and_b32_e32     v111, 3,  v111
  v_lshlrev_b32_e32 v111, 4,  v111
  v_add_nc_u32_e32  v110, v111, v110
  v_add_nc_u32_e32  v108, s28, v110       ; col = n_base + nw*16 + lane16
  v_bfe_u32         v109, v64, 4, 1       ; half
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v109, 3, v109\n";
    }
    s += R"ASM(  ; Branchless fast-path when full 64 rows, full 64 cols, and non-SplitK (s71 == 0)
  s_cmp_lg_u32 s71, 0
  s_cbranch_scc1 .Lp2qkv64x128_slow_st
  s_cmp_lt_u32 s59, 64
  s_cbranch_scc1 .Lp2qkv64x128_slow_st
  s_add_u32    s50, s28, 64
  s_cmp_gt_u32 s50, s17
  s_cbranch_scc1 .Lp2qkv64x128_slow_st
  v_add_nc_u32_e32  v113, s72, v109
  v_mul_lo_u32      v114, v113, s27
  v_mul_hi_u32      v115, v113, s27
  v_lshlrev_b32_e32 v111, 2, v108
  v_add_co_u32      v116, vcc_lo, s14, v114
  v_add_co_ci_u32_e32 v117, vcc_lo, s15, v115, vcc_lo
  v_add_co_u32      v116, vcc_lo, v116, v111
  v_add_co_ci_u32_e32 v117, vcc_lo, 0, v117, vcc_lo
)ASM";
    if (is_gfx12) {
        s += "  s_mov_b32 s52, s27\n"
             "  s_mov_b32 s53, 0\n"
             "  s_mul_i32 s54, s27, 9\n"
             "  s_mul_hi_u32 s55, s27, 9\n";
    } else {
        s += "  s_lshl_b32 s52, s27, 1\n"
             "  s_lshr_b32 s53, s27, 31\n";
    }
    for (int mh = 0; mh < 4; ++mh) {
        for (int r = 0; r < 8; ++r) {
            const int acc = mh * 8 + r;
            char fb[128];
            std::snprintf(fb, sizeof(fb), "  global_store_b32 v[116:117], v%d, off\n", acc);
            s += fb;
            if (!(mh == 3 && r == 7)) {
                if (is_gfx12 && r == 7) {
                    s += "  v_add_co_u32     v116, vcc_lo, s54, v116\n"
                         "  v_add_co_ci_u32_e32 v117, vcc_lo, s55, v117, vcc_lo\n";
                } else {
                    s += "  v_add_co_u32     v116, vcc_lo, s52, v116\n"
                         "  v_add_co_ci_u32_e32 v117, vcc_lo, s53, v117, vcc_lo\n";
                }
            }
        }
    }
    s += R"ASM(  s_branch .Lp2qkv64x128_exit
.Lp2qkv64x128_slow_st:
  v_cmp_gt_u32_e32  vcc_lo, s17, v108
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2qkv64x128_exit
  v_lshlrev_b32_e32 v111, 2, v108
)ASM";
    for (int mh = 0; mh < 4; ++mh) {
        if (mh > 0) {
            char msk[96];
            std::snprintf(msk, sizeof(msk),
                "  s_cmp_le_u32 s59, %d\n"
                "  s_cbranch_scc1 .Lp2qkv64x128_exit\n",
                mh * 16);
            s += msk;
        }
        for (int r = 0; r < 8; ++r) {
            const int acc   = mh * 8 + r;
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            char sbuf[1024];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v112, %d, v109\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v112\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lp2qkv64x128_st_%d\n"
                "  v_add_nc_u32_e32 v113, s72, v112\n"
                "  v_mul_lo_u32     v114, v113, s27\n"
                "  v_mul_hi_u32     v115, v113, s27\n"
                "  v_add_co_u32     v116, vcc_lo, s14, v114\n"
                "  v_add_co_ci_u32_e32 v117, vcc_lo, s15, v115, vcc_lo\n"
                "  v_add_co_u32     v116, vcc_lo, v116, v111\n"
                "  v_add_co_ci_u32_e32 v117, vcc_lo, 0, v117, vcc_lo\n"
                "  s_cmp_eq_u32 s71, 0\n"
                "  s_cbranch_scc1 .Lp2qkv64x128_wr_%d\n"
                "  global_atomic_add_f32 v[116:117], v%d, off\n"
                "  s_branch .Lp2qkv64x128_st_%d\n"
                ".Lp2qkv64x128_wr_%d:\n"
                "  global_store_b32 v[116:117], v%d, off\n"
                ".Lp2qkv64x128_st_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(.Lp2qkv64x128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 15. mul_mat_id_wsum_wmma_128x128_pq4_2_iu8: ka_mul_mat_id_t (MoE tasks128 stride 520B, wg=256, lds=38528 B)
inline void append_mul_mat_id_wsum_wmma_128x128_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_128x128_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 88
  .lds 38528
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v128, v0
  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 7
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2ws128x128_exit

  s_mul_i32    s48, s4, 520
  s_mul_hi_u32 s49, s4, 520
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2ws128x128_exit
  s_min_u32    s47, s47, 128
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lp2ws128x128_exit
)ASM";
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v128
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2ws128x128_pairs_dn
  v_lshlrev_b32_e32 v64, 2, v128
  v_add_nc_u32_e32  v65, 8, v64
  global_load_b32   v66, v65, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v64, v66 offset:38016
.Lp2ws128x128_pairs_dn:
  s_mov_b32 exec_lo, s50
)ASM";
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2ws128x128_lut", 128, 64, 65, 50, 51, 37888, false);
    s += R"ASM(  s_barrier

  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2ws128x128_exp_ok
  s_mov_b32    s22, 0
.Lp2ws128x128_exp_ok:
  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s16, 7
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v64, 1, v128
  v_and_b32_e32     v65, 1, v128
  v_add_nc_u32_e32  v66, s28, v64
  v_cmp_gt_u32_e32  vcc_lo, s17, v66
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s68, vcc_lo
  s_and_b32         s61, s60, s68
  v_mul_lo_u32      v67, v66, s20
  v_mul_hi_u32      v68, v66, s20
  v_add_co_u32      v129, vcc_lo, s8, v67
  v_add_co_ci_u32_e32 v130, vcc_lo, s9, v68, vcc_lo
  v_mul_lo_u32      v135, v64, 144
  v_lshlrev_b32_e32 v67, 6, v65
  v_add_nc_u32_e32  v135, v135, v67
  v_lshlrev_b32_e32 v143, 5, v65

  v_lshrrev_b32_e32 v64, 2, v128          ; xr0 (0..63)
  v_and_b32_e32     v65, 3, v128          ; xl (0..3)
  v_cmp_gt_u32_e32  vcc_lo, s47, v64
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s69, vcc_lo
  s_and_b32         s63, s62, s69
  v_add_nc_u32_e32  v66, 64, v64          ; xr1 (64..127)
  v_cmp_gt_u32_e32  vcc_lo, s47, v66
  s_mov_b32         s64, vcc_lo
  s_and_b32         s65, s64, s69

  v_mul_lo_u32      v136, v64, 144
  v_lshlrev_b32_e32 v67, 5, v65
  v_add_nc_u32_e32  v136, v136, v67
  v_add_nc_u32_e32  v136, 18432, v136

  v_mov_b32_e32 v131, s10
  v_mov_b32_e32 v132, s11
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lp2ws128x128_x0ptr_dn
  v_lshlrev_b32_e32 v67, 2, v64
  ds_load_b32       v67, v67 offset:38016
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v68, 8, v67
  v_and_b32_e32     v69, 255, v67
  v_mul_lo_u32      v70, v68, s23
  v_mul_hi_u32      v71, v68, s23
  v_add_co_u32      v131, vcc_lo, v131, v70
  v_add_co_ci_u32_e32 v132, vcc_lo, v132, v71, vcc_lo
  v_mul_lo_u32      v70, v69, s22
  v_mul_hi_u32      v71, v69, s22
  v_add_co_u32      v131, vcc_lo, v131, v70
  v_add_co_ci_u32_e32 v132, vcc_lo, v132, v71, vcc_lo
.Lp2ws128x128_x0ptr_dn:
  s_mov_b32 exec_lo, s50

  v_mov_b32_e32 v133, s10
  v_mov_b32_e32 v134, s11
  s_and_saveexec_b32 s50, s64
  s_cbranch_execz .Lp2ws128x128_x1ptr_dn
  v_lshlrev_b32_e32 v67, 2, v66
  ds_load_b32       v67, v67 offset:38016
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v68, 8, v67
  v_and_b32_e32     v69, 255, v67
  v_mul_lo_u32      v70, v68, s23
  v_mul_hi_u32      v71, v68, s23
  v_add_co_u32      v133, vcc_lo, v133, v70
  v_add_co_ci_u32_e32 v134, vcc_lo, v134, v71, vcc_lo
  v_mul_lo_u32      v70, v69, s22
  v_mul_hi_u32      v71, v69, s22
  v_add_co_u32      v133, vcc_lo, v133, v70
  v_add_co_ci_u32_e32 v134, vcc_lo, v134, v71, vcc_lo
.Lp2ws128x128_x1ptr_dn:
  s_mov_b32 exec_lo, s50

  v_and_b32_e32     v64, 15, v128
  v_lshrrev_b32_e32 v65, 5,  v128
  v_and_b32_e32     v66, 3,  v65
  v_lshrrev_b32_e32 v67, 2,  v65
  v_lshlrev_b32_e32 v66, 5,  v66
  v_add_nc_u32_e32  v68, v66, v64
  v_mul_lo_u32      v137, v68, 144
  v_lshlrev_b32_e32 v139, 2,   v68

  v_lshlrev_b32_e32 v67, 6,  v67
  v_readfirstlane_b32 s58, v67
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v69, v67, v64
  v_mul_lo_u32      v138, v69, 144
  v_add_nc_u32_e32  v138, 18432, v138
  v_bfe_u32         v70, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v71, 3,    v70\n"
             "  v_add_nc_u32_e32  v137, v137, v71\n"
             "  v_add_nc_u32_e32  v138, v138, v71\n";
    }
    s += "  v_lshlrev_b32_e32 v140, 2,   v67\n"
         "  v_lshlrev_b32_e32 v71,  5,   v70\n"
         "  v_add_nc_u32_e32  v140, v140, v71\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x128_kloop(s, ".Lp2ws128x128", ".Lp2ws128x128_store", is_gfx12, false, false);
    s += R"ASM(.Lp2ws128x128_store:
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2ws128x128_exit
  v_and_b32_e32     v174, 15, v128
  v_lshrrev_b32_e32 v175, 5,  v128
  v_and_b32_e32     v175, 3,  v175
  v_lshlrev_b32_e32 v175, 5,  v175
  v_add_nc_u32_e32  v174, v175, v174
  v_add_nc_u32_e32  v172, s28, v174
  v_bfe_u32         v173, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v173, 3, v173\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v172
  s_mov_b32         s50, vcc_lo
  v_add_nc_u32_e32  v174, 16, v172
  v_cmp_gt_u32_e32  vcc_lo, s17, v174
  s_mov_b32         s51, vcc_lo
  v_lshlrev_b32_e32 v175, 2, v172
  v_lshlrev_b32_e32 v176, 2, v174
)ASM";
    for (int mh = 0; mh < 4; ++mh) {
        if (mh > 0) {
            char ms[96];
            std::snprintf(ms, sizeof(ms),
                "  s_cmp_le_u32 s59, %d\n"
                "  s_cbranch_scc1 .Lp2ws128x128_exit\n",
                mh * 16);
            s += ms;
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            char lb[256];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v177, %d, v173\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v177\n"
                "  v_cndmask_b32_e32 v177, 0, v177, vcc_lo\n"
                "  v_add_nc_u32_e32 v177, s58, v177\n"
                "  v_lshlrev_b32_e32 v177, 2, v177\n"
                "  ds_load_b32      v%d, v177 offset:38016\n",
                t_off, 64 + r);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            char wb[640];
            std::snprintf(wb, sizeof(wb),
                "  v_lshrrev_b32_e32 v%d, 8, v%d\n"
                "  v_and_b32_e32     v179, 255, v%d\n"
                "  v_mul_lo_u32      v180, v%d, s26\n"
                "  v_mul_hi_u32      v181, v%d, s26\n"
                "  v_add_co_u32      v182, vcc_lo, s24, v180\n"
                "  v_add_co_ci_u32_e32 v183, vcc_lo, s25, v181, vcc_lo\n"
                "  v_lshlrev_b32_e32 v180, 2, v179\n"
                "  v_add_co_u32      v182, vcc_lo, v182, v180\n"
                "  v_add_co_ci_u32_e32 v183, vcc_lo, 0, v183, vcc_lo\n"
                "  global_load_b32   v%d, v[182:183], off\n",
                72 + r, 64 + r, 64 + r, 72 + r, 72 + r, 80 + r);
            s += wb;
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            const int acc0  = 0  + mh * 8 + r;
            const int acc1  = 32 + mh * 8 + r;
            char ab[1024];
            std::snprintf(ab, sizeof(ab),
                "  v_add_nc_u32_e32 v177, %d, v173\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v177\n"
                "  s_mov_b32        s52, vcc_lo\n"
                "  s_cmp_eq_u32     s52, 0\n"
                "  s_cbranch_scc1   .Lp2ws128x128_st_%d_%d\n"
                "  v_mul_lo_u32     v180, v%d, s27\n"
                "  v_mul_hi_u32     v181, v%d, s27\n"
                "  v_add_co_u32     v182, vcc_lo, s14, v180\n"
                "  v_add_co_ci_u32_e32 v183, vcc_lo, s15, v181, vcc_lo\n"
                "  s_and_b32        s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lp2ws128x128_nh0_%d_%d\n"
                "  v_add_co_u32     v185, vcc_lo, v182, v175\n"
                "  v_add_co_ci_u32_e32 v186, vcc_lo, 0, v183, vcc_lo\n"
                "  v_mul_f32_e32    v184, v%d, v%d\n"
                "  global_atomic_add_f32 v[185:186], v184, off\n"
                ".Lp2ws128x128_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32        s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lp2ws128x128_nh1_%d_%d\n"
                "  v_add_co_u32     v185, vcc_lo, v182, v176\n"
                "  v_add_co_ci_u32_e32 v186, vcc_lo, 0, v183, vcc_lo\n"
                "  v_mul_f32_e32    v184, v%d, v%d\n"
                "  global_atomic_add_f32 v[185:186], v184, off\n"
                ".Lp2ws128x128_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lp2ws128x128_st_%d_%d:\n",
                t_off, mh, r,
                72 + r, 72 + r,
                mh, r, acc0, 80 + r, mh, r,
                mh, r, acc1, 80 + r, mh, r,
                mh, r);
            s += ab;
        }
    }
    s += R"ASM(.Lp2ws128x128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 16. mul_mat_id_glu_wmma_64x128_pq4_2_iu8: ka_mul_mat_id_glu_t (96 B, MoE tasks128 520B, wg=256, lds=38528 B)
inline void append_mul_mat_id_glu_wmma_64x128_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_wmma_64x128_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 224
  .sgprs 88
  .lds 38528
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v128, v0
  s_load_b128 s[8:11],  s[0:1], 0x00
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b128 s[20:23], s[0:1], 0x30
  s_load_b128 s[24:27], s[0:1], 0x40
  s_load_b128 s[28:31], s[0:1], 0x50
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lp2g64x128_exit

  s_mul_i32    s48, s4, 520
  s_mul_hi_u32 s49, s4, 520
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2g64x128_exit
  s_min_u32    s47, s47, 128
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lp2g64x128_exit
)ASM";
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v128
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2g64x128_pairs_dn
  v_lshlrev_b32_e32 v64, 2, v128
  v_add_nc_u32_e32  v65, 8, v64
  global_load_b32   v66, v65, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v64, v66 offset:38016
.Lp2g64x128_pairs_dn:
  s_mov_b32 exec_lo, s50
)ASM";
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2g64x128_lut", 128, 64, 65, 50, 51, 37888, false);
    s += R"ASM(  s_barrier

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
  s_cbranch_scc1 .Lp2g64x128_nx_ok
  s_mov_b32    s26, 0
.Lp2g64x128_nx_ok:
  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s18, 7
)ASM";
    for (int i = 0; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_lshrrev_b32_e32 v64, 1, v128
  v_and_b32_e32     v65, 1, v128
  v_and_b32_e32     v70, 63, v64
  v_add_nc_u32_e32  v66, s32, v70
  v_cmp_gt_u32_e32  vcc_lo, s19, v66
  s_mov_b32         s60, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s68, vcc_lo
  s_and_b32         s61, s60, s68
  v_mul_lo_u32      v67, v66, s22
  v_mul_hi_u32      v68, v66, s22
  v_add_co_u32      v129, vcc_lo, s8, v67
  v_add_co_ci_u32_e32 v130, vcc_lo, s9, v68, vcc_lo
  v_cmp_le_u32_e32  vcc_lo, 64, v64
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2g64x128_wptr_dn
  v_mul_lo_u32      v67, v66, s24
  v_mul_hi_u32      v68, v66, s24
  v_add_co_u32      v129, vcc_lo, s10, v67
  v_add_co_ci_u32_e32 v130, vcc_lo, s11, v68, vcc_lo
.Lp2g64x128_wptr_dn:
  s_mov_b32 exec_lo, s50
  v_mul_lo_u32      v135, v64, 144
  v_lshlrev_b32_e32 v67, 6, v65
  v_add_nc_u32_e32  v135, v135, v67
  v_lshlrev_b32_e32 v143, 5, v65

  v_lshrrev_b32_e32 v64, 2, v128
  v_and_b32_e32     v65, 3, v128
  v_cmp_gt_u32_e32  vcc_lo, s47, v64
  s_mov_b32         s62, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 0, v65
  s_mov_b32         s69, vcc_lo
  s_and_b32         s63, s62, s69
  v_add_nc_u32_e32  v66, 64, v64
  v_cmp_gt_u32_e32  vcc_lo, s47, v66
  s_mov_b32         s64, vcc_lo
  s_and_b32         s65, s64, s69

  v_mul_lo_u32      v136, v64, 144
  v_lshlrev_b32_e32 v67, 5, v65
  v_add_nc_u32_e32  v136, v136, v67
  v_add_nc_u32_e32  v136, 18432, v136

  v_mov_b32_e32 v131, s12
  v_mov_b32_e32 v132, s13
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lp2g64x128_x0ptr_dn
  v_lshlrev_b32_e32 v67, 2, v64
  ds_load_b32       v67, v67 offset:38016
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v68, 8, v67
  v_and_b32_e32     v69, 255, v67
  v_mul_lo_u32      v70, v68, s27
  v_mul_hi_u32      v71, v68, s27
  v_add_co_u32      v131, vcc_lo, v131, v70
  v_add_co_ci_u32_e32 v132, vcc_lo, v132, v71, vcc_lo
  v_mul_lo_u32      v70, v69, s26
  v_mul_hi_u32      v71, v69, s26
  v_add_co_u32      v131, vcc_lo, v131, v70
  v_add_co_ci_u32_e32 v132, vcc_lo, v132, v71, vcc_lo
.Lp2g64x128_x0ptr_dn:
  s_mov_b32 exec_lo, s50

  v_mov_b32_e32 v133, s12
  v_mov_b32_e32 v134, s13
  s_and_saveexec_b32 s50, s64
  s_cbranch_execz .Lp2g64x128_x1ptr_dn
  v_lshlrev_b32_e32 v67, 2, v66
  ds_load_b32       v67, v67 offset:38016
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v68, 8, v67
  v_and_b32_e32     v69, 255, v67
  v_mul_lo_u32      v70, v68, s27
  v_mul_hi_u32      v71, v68, s27
  v_add_co_u32      v133, vcc_lo, v133, v70
  v_add_co_ci_u32_e32 v134, vcc_lo, v134, v71, vcc_lo
  v_mul_lo_u32      v70, v69, s26
  v_mul_hi_u32      v71, v69, s26
  v_add_co_u32      v133, vcc_lo, v133, v70
  v_add_co_ci_u32_e32 v134, vcc_lo, v134, v71, vcc_lo
.Lp2g64x128_x1ptr_dn:
  s_mov_b32 exec_lo, s50

  v_and_b32_e32     v64, 15, v128
  v_lshrrev_b32_e32 v65, 5,  v128
  v_and_b32_e32     v66, 3,  v65
  v_lshrrev_b32_e32 v67, 2,  v65
  v_lshlrev_b32_e32 v66, 5,  v66
  v_add_nc_u32_e32  v68, v66, v64
  v_mul_lo_u32      v137, v68, 144
  v_lshlrev_b32_e32 v139, 2,   v68

  v_lshlrev_b32_e32 v67, 6,  v67
  v_readfirstlane_b32 s58, v67
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_sub_u32         s59, s47, s58
  s_cmp_gt_u32      s47, s58
  s_cselect_b32     s59, s59, 0

  v_add_nc_u32_e32  v69, v67, v64
  v_mul_lo_u32      v138, v69, 144
  v_add_nc_u32_e32  v138, 18432, v138
  v_bfe_u32         v70, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v71, 3,    v70\n"
             "  v_add_nc_u32_e32  v137, v137, v71\n"
             "  v_add_nc_u32_e32  v138, v138, v71\n";
    }
    s += "  v_lshlrev_b32_e32 v140, 2,   v67\n"
         "  v_lshlrev_b32_e32 v71,  5,   v70\n"
         "  v_add_nc_u32_e32  v140, v140, v71\n"
         "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_128x128_kloop(s, ".Lp2g64x128", ".Lp2g64x128_epi", is_gfx12, false, false);
    s += R"ASM(.Lp2g64x128_epi:
  s_barrier
  v_and_b32_e32     v174, 15, v128
  v_lshrrev_b32_e32 v175, 5,  v128
  v_and_b32_e32     v176, 3,  v175
  v_readfirstlane_b32 s52, v176
  s_waitcnt_depctr  depctr_va_sdst(0)
  v_and_b32_e32     v176, 1,  v176
  v_lshlrev_b32_e32 v176, 5,  v176
  v_add_nc_u32_e32  v176, v176, v174
  v_bfe_u32         v173, v128, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v173, 3, v173\n";
    }
    // Up exchange in LDS 0..32767: col * 512 + (s58 + row) * 4 (nh=1 at +8192)
    s += R"ASM(  v_lshlrev_b32_e32 v182, 9, v176
  v_add_nc_u32_e32  v183, s58, v173
  v_lshlrev_b32_e32 v183, 2, v183
  v_add_nc_u32_e32  v182, v182, v183
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc0 .Lp2g64x128_up_wait
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2g64x128_up_wait
)ASM";
    for (int nh = 0; nh < 2; ++nh) {
        for (int mh = 0; mh < 4; ++mh) {
            if (mh > 0) {
                char ms[96];
                std::snprintf(ms, sizeof(ms),
                    "  s_cmp_le_u32 s59, %d\n"
                    "  s_cbranch_scc1 .Lp2g64x128_up_nh_%d\n",
                    mh * 16, nh);
                s += ms;
            }
            for (int r = 0; r < 8; ++r) {
                const int acc = nh * 32 + mh * 8 + r;
                const int off = nh * 8192 + (mh * 16 + (is_gfx12 ? r : r * 2)) * 4;
                char ub[96];
                std::snprintf(ub, sizeof(ub), "  ds_store_b32 v182, v%d offset:%d\n", acc, off);
                s += ub;
            }
        }
        char ne[64];
        std::snprintf(ne, sizeof(ne), ".Lp2g64x128_up_nh_%d:\n", nh);
        s += ne;
    }
    s += R"ASM(.Lp2g64x128_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 2
  s_cbranch_scc1 .Lp2g64x128_exit
  s_cmp_eq_u32 s59, 0
  s_cbranch_scc1 .Lp2g64x128_exit
  v_add_nc_u32_e32  v172, s32, v176
  v_cmp_gt_u32_e32  vcc_lo, s19, v172
  s_mov_b32         s50, vcc_lo
  v_add_nc_u32_e32  v174, 16, v172
  v_cmp_gt_u32_e32  vcc_lo, s19, v174
  s_mov_b32         s51, vcc_lo
  v_lshlrev_b32_e32 v175, 2, v172
  v_lshlrev_b32_e32 v176, 2, v174
)ASM";
    for (int mh = 0; mh < 4; ++mh) {
        if (mh > 0) {
            char ms[96];
            std::snprintf(ms, sizeof(ms),
                "  s_cmp_le_u32 s59, %d\n"
                "  s_cbranch_scc1 .Lp2g64x128_exit\n",
                mh * 16);
            s += ms;
        }
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            char lb[320];
            std::snprintf(lb, sizeof(lb),
                "  v_add_nc_u32_e32 v177, %d, v173\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v177\n"
                "  v_cndmask_b32_e32 v177, 0, v177, vcc_lo\n"
                "  v_add_nc_u32_e32 v177, s58, v177\n"
                "  v_lshlrev_b32_e32 v177, 2, v177\n"
                "  ds_load_b32      v%d, v177 offset:38016\n"
                "  ds_load_b32      v%d, v182 offset:%d\n"
                "  ds_load_b32      v%d, v182 offset:%d\n",
                t_off,
                64 + r,
                72 + r, t_off * 4,
                80 + r, 8192 + t_off * 4);
            s += lb;
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        for (int r = 0; r < 8; ++r) {
            const int t_off = mh * 16 + (is_gfx12 ? r : r * 2);
            const int acc0  = 0  + mh * 8 + r;
            const int acc1  = 32 + mh * 8 + r;
            char sb[2048];
            std::snprintf(sb, sizeof(sb),
                "  v_add_nc_u32_e32 v177, %d, v173\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s59, v177\n"
                "  s_mov_b32        s52, vcc_lo\n"
                "  s_cmp_eq_u32     s52, 0\n"
                "  s_cbranch_scc1   .Lp2g64x128_st_%d_%d\n"
                "  v_lshrrev_b32_e32 v178, 8,   v%d\n"
                "  v_and_b32_e32     v179, 255, v%d\n"
                "  v_mul_lo_u32      v180, v178, s31\n"
                "  v_mul_hi_u32      v181, v178, s31\n"
                "  v_add_co_u32      v186, vcc_lo, s16, v180\n"
                "  v_add_co_ci_u32_e32 v187, vcc_lo, s17, v181, vcc_lo\n"
                "  v_mul_lo_u32      v180, v179, s30\n"
                "  v_mul_hi_u32      v181, v179, s30\n"
                "  v_add_co_u32      v186, vcc_lo, v186, v180\n"
                "  v_add_co_ci_u32_e32 v187, vcc_lo, v187, v181, vcc_lo\n"
                "  v_mul_f32_e32     v184, 0xbfb8aa3b, v%d\n"
                "  v_mul_f32_e32     v185, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32     v184, v184\n"
                "  v_exp_f32_e32     v185, v185\n"
                "  v_add_f32_e32     v184, 1.0, v184\n"
                "  v_add_f32_e32     v185, 1.0, v185\n"
                "  v_rcp_f32_e32     v184, v184\n"
                "  v_rcp_f32_e32     v185, v185\n"
                "  v_mul_f32_e32     v184, v%d, v184\n"
                "  v_mul_f32_e32     v185, v%d, v185\n"
                "  v_mul_f32_e32     v184, v184, v%d\n"
                "  v_mul_f32_e32     v185, v185, v%d\n"
                "  s_and_b32         s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz   .Lp2g64x128_nh0_%d_%d\n"
                "  v_add_co_u32      v188, vcc_lo, v186, v175\n"
                "  v_add_co_ci_u32_e32 v189, vcc_lo, 0, v187, vcc_lo\n"
                "  global_store_b32  v[188:189], v184, off\n"
                ".Lp2g64x128_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32         s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz   .Lp2g64x128_nh1_%d_%d\n"
                "  v_add_co_u32      v188, vcc_lo, v186, v176\n"
                "  v_add_co_ci_u32_e32 v189, vcc_lo, 0, v187, vcc_lo\n"
                "  global_store_b32  v[188:189], v185, off\n"
                ".Lp2g64x128_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lp2g64x128_st_%d_%d:\n",
                t_off, mh, r,
                64 + r, 64 + r,
                acc0, acc1, acc0, acc1, 72 + r, 80 + r,
                mh, r, mh, r,
                mh, r, mh, r,
                mh, r);
            s += sb;
        }
    }
    s += R"ASM(.Lp2g64x128_exit:
  s_endpgm
.end_kernel
)ASM";
}

// ============================================================================
// Shared 256x32 INT8 WMMA PQ4_2 x Q8_PQ128R register-prefetched K-loop (GFX11, wg=256, .vgprs 144, .lds 43008).
// ALL 8 waves (w_n=0..7) stay 100% active on every expert with count <= 32:
//   sh_W[0..36863]     : 256 rows x 144 B (1 thread/row, 4x b128 slc nibbles; 16B header loaded once per 2 K-blocks)
//   sh_X[36864..41471] : 32 tokens x 144 B (8 lanes/token, 1x coalesced 128B b128 load/thread)
//   sh_d[41472..42495] : 256 F32 weight scales
//   sh_dx[42496..42623]: 32 F32 de-interleaved X scales (zero n8 term needed for signed PQ4_2!)
//   sh_lut[42624..42751]: 128 B PQ4_2_MAG_LUT_U32[16][2]
//   sh_pairs[42752..42879]: 32 uint32 (tok<<8 | slot)
// ============================================================================
inline void emit_pq4_2_iu8_256x32_kloop_prefetched(std::string & s, const char * pfx, const char * done_label, bool slc_w = false, bool init_lut = true, bool is_gfx12 = false) {
    const char * wslc  = slc_w ? pq4_2_nt_hint(is_gfx12) : "";
    const char * ds_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    vr    = is_gfx12 ? 1 : 3;
    auto emit_loads = [&](const char * tag, bool skip_odd_hdr) {
        char lb[2048];
        std::snprintf(lb, sizeof(lb),
            "  s_lshr_b32        s52, s48, 1\n"
            "  s_and_b32         s53, s48, 1\n"
            "  s_mul_i32         s54, s52, 144\n"
            "  s_lshl_b32        s55, s53, 6\n"
            "  s_add_u32         s55, s54, s55\n"
            "  s_add_u32         s55, s55, 16\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  v_add_co_u32      v64, vcc_lo, s55, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  global_load_b128  v[116:119], v[64:65], off offset:0%s\n"
            "  global_load_b128  v[120:123], v[64:65], off offset:16%s\n"
            "  global_load_b128  v[124:127], v[64:65], off offset:32%s\n"
            "  global_load_b128  v[128:131], v[64:65], off offset:48%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, wslc, wslc, wslc, pfx, tag);
        s += lb;
        if (skip_odd_hdr) {
            std::snprintf(lb, sizeof(lb),
                "  s_cmp_lg_u32 s53, 0\n"
                "  s_cbranch_scc1 %s_%s_hdr_dn\n",
                pfx, tag);
            s += lb;
        }
        std::snprintf(lb, sizeof(lb),
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_hdr\n"
            "  v_add_co_u32      v64, vcc_lo, s54, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  global_load_b128  v[112:115], v[64:65], off offset:0%s\n"
            "%s_%s_hdr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_hdr_dn:\n"
            "  s_mul_i32         s52, s48, 144\n"
            "  v_add_co_u32      v64, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_xd\n"
            "  global_load_b32   v88, v[64:65], off offset:128\n"
            "%s_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_xld\n"
            "  global_load_b128  v[132:135], v[66:67], off\n"
            "%s_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, pfx, tag, pfx, tag,
            pfx, tag, pfx, tag,
            pfx, tag, pfx, tag);
        s += lb;
    };

    char ent[96];
    std::snprintf(ent, sizeof(ent), "%s_kentry:\n", pfx);
    s += ent;
    s += "  v_mov_b32_e32 v88, 0\n";
    for (int v = 112; v <= 135; ++v) {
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
    emit_loads("pre", false);
    if (init_lut) {
        emit_pq4_2_init_lut_lds_w8(s, pfx, 80, 64, 65, 50, 51, 42624, true);
    }

    char kl[128];
    std::snprintf(kl, sizeof(kl), "%s_kloop:\n  s_waitcnt vmcnt(0)\n", pfx);
    s += kl;

    // Issue 8x LUT loads FIRST, hide latency behind dx swizzle math, then interleave X/dx/d stores with unpack!
    s += "  s_bitcmp1_b32     s48, 0\n"
         "  s_cselect_b32     s50, -1, 0\n"
         "  s_mov_b32         vcc_lo, s50\n"
         "  v_cndmask_b32_e32 v90, v112, v113, vcc_lo\n"
         "  v_cndmask_b32_e32 v89, v114, v115, vcc_lo\n";
    for (int m = 0; m < 8; ++m) {
        char lb[192];
        std::snprintf(lb, sizeof(lb),
            "  v_bfe_u32         v%d, v89, %d, 4\n"
            "  v_lshlrev_b32_e32 v%d, 3, v%d\n"
            "  ds_load_b64       v[%d:%d], v%d offset:42624\n",
            32 + m, m * 4,
            32 + m, 32 + m,
            40 + m * 2, 41 + m * 2, 32 + m);
        s += lb;
    }
    s += "  v_lshrrev_b32_e32 v33, 3,   v80\n";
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
    s += "  s_waitcnt lgkmcnt(0)\n";
    for (int m = 0; m < 8; ++m) {
        emit_pq4_2_unpack_16w(s, 116 + m * 2, 117 + m * 2, 40 + m * 2, 41 + m * 2,
                              57, 58, 56, 136, 137, 138, 139, 140, 141, 142, 143);
        char sb[96];
        std::snprintf(sb, sizeof(sb), "  ds_store_b128     v85, v[136:139] offset:%d\n", m * 16);
        s += sb;
        if (m == 0) {
            s += "  ds_store_b128     v86, v[132:135]\n";
        } else if (m == 1) {
            s += "  ds_store_b32      v87, v90 offset:41472\n";
        } else if (m == 2) {
            s += "  s_and_saveexec_b32 s50, s65\n"
                 "  ds_store_b32      v33, v88 offset:42496\n"
                 "  s_mov_b32 exec_lo, s50\n";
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
    emit_loads("pf", true);

    auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = p * 2;
            const int r1 = p * 2 + 1;
            char sc[640];
            std::snprintf(sc, sizeof(sc),
                "  v_cvt_f32_i32_e32 v100, v%d\n"
                "  v_cvt_f32_i32_e32 v101, v%d\n"
                "  v_cvt_f32_i32_e32 v102, v%d\n"
                "  v_cvt_f32_i32_e32 v103, v%d\n"
                "  v_mul_f32_e32     v100, v100, v%d\n"
                "  v_mul_f32_e32     v101, v101, v%d\n"
                "  v_mul_f32_e32     v102, v102, v%d\n"
                "  v_mul_f32_e32     v103, v103, v%d\n"
                "  v_fmac_f32_e32    v%d,  v64,  v100\n"
                "  v_fmac_f32_e32    v%d,  v65,  v101\n"
                "  v_fmac_f32_e32    v%d,  v64,  v102\n"
                "  v_fmac_f32_e32    v%d,  v65,  v103\n",
                acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                dx_base + r0, dx_base + r0, dx_base + r1, dx_base + r1,
                (acc0_base - 32) + r0, (acc1_base - 32) + r0,
                (acc0_base - 32) + r1, (acc1_base - 32) + r1);
            s += sc;
        }
    };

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
    for (int i = 32; i < 64; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }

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
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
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
                 "  ds_load_b128 v[76:79], v94 offset:42560\n"
                 "  s_waitcnt lgkmcnt(5)\n";
            std::snprintf(wbuf, sizeof(wbuf),
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr,
                cx1, cx1 + vr, cw0, cw0 + vr,
                cx1, cx1 + vr, cw1, cw1 + vr);
            s += wbuf;
        }
    }
    s += "  ds_load_b128 v[96:99], v94 offset:42576\n"
         "  s_waitcnt lgkmcnt(1)\n";
    emit_scale_4(32, 48, 68);
    emit_scale_4(36, 52, 72);
    emit_scale_4(40, 56, 76);
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(44, 60, 96);

    char m16_hdr[320];
    std::snprintf(m16_hdr, sizeof(m16_hdr),
        "  s_branch %s_knext\n"
        "%s_m16:\n"
        "  %s v[64:%d], v91 offset:0\n"
        "  %s v[68:%d], v91 offset:2304\n"
        "  %s v[72:%d], v92 offset:0\n",
        pfx, pfx, ds_ld, 64 + vr, ds_ld, 68 + vr, ds_ld, 72 + vr);
    s += m16_hdr;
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
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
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
                 "  s_waitcnt lgkmcnt(4)\n";
            std::snprintf(wbuf, sizeof(wbuf),
                "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
                cx0, cx0 + vr, cw0, cw0 + vr,
                cx0, cx0 + vr, cw1, cw1 + vr);
            s += wbuf;
        }
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    emit_scale_4(32, 48, 68);
    emit_scale_4(36, 52, 72);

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

// 17. mul_mat_id_glu_q8_wmma_128x32_pq4_2_iu8: ka_mul_mat_id_glu_t (96 B, wg=256, gx=N/128, gz=max_tasks32)
//     Fused PQ4_2 MoE Gate+Up+SiLU+Rademacher-D+FWHT-128 -> q8_pq128r directly (ZERO F32 glu_out, ZERO quantize launch!)
inline void append_mul_mat_id_glu_q8_wmma_128x32_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_glu_q8_wmma_128x32_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 144
  .sgprs 76
  .lds 43008
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128r), ids_va[14:15](tasks32)
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_dst_va[16:17], K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), q8_nb1(30), q8_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lp2gq8_exit

  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2gq8_exit
  s_min_u32    s47, s47, 32
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lp2gq8_exit
)ASM";
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2gq8_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:42752
.Lp2gq8_pairs_dn:
  s_mov_b32 exec_lo, s50
)ASM";
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2gq8_lut", 80, 32, 33, 50, 51, 42624, false);
    s += R"ASM(  s_barrier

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
  s_cbranch_scc1 .Lp2gq8_nx_ok
  s_mov_b32    s26, 0
.Lp2gq8_nx_ok:

  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s58, 0x01010101
  s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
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
  s_cbranch_execz .Lp2gq8_wptr_dn
  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v81, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s11, v36, vcc_lo
.Lp2gq8_wptr_dn:
  s_mov_b32 exec_lo, s50

  v_mul_lo_u32      v85, v80, 144         ; lds_w_wr
  v_lshlrev_b32_e32 v87, 2,   v80         ; w_d_lds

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
  s_cbranch_execz .Lp2gq8_xptr_dn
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
.Lp2gq8_xptr_dn:
  s_mov_b32 exec_lo, s50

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
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v39, 3,   v38\n"
             "  v_add_nc_u32_e32  v91, v91, v39\n"
             "  v_add_nc_u32_e32  v92, v92, v39\n";
    }
    s += "  s_mov_b32 s48, 0\n";
    emit_pq4_2_iu8_256x32_kloop_prefetched(s, ".Lp2gq8", ".Lp2gq8_epi", false, false, is_gfx12);
    s += R"ASM(.Lp2gq8_epi:
  s_barrier
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_readfirstlane_b32 s52, v98
  s_waitcnt_depctr  depctr_va_sdst(0)
  v_and_b32_e32     v99, 3,  v98
  v_lshlrev_b32_e32 v99, 5,  v99
  v_add_nc_u32_e32  v99, v99, v97
  v_bfe_u32         v96, v80, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v96, 3, v96\n";
    }
    s += R"ASM(  v_lshlrev_b32_e32 v105, 7, v99
  v_lshlrev_b32_e32 v106, 2, v96
  v_add_nc_u32_e32  v105, v105, v106

  s_cmp_ge_u32 s52, 4
  s_cbranch_scc0 .Lp2gq8_up_wait
)ASM";
    for (int nh = 0; nh < 2; ++nh) {
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 s47, 16\n"
                    "  s_cbranch_scc1 .Lp2gq8_up_nh_%d\n", nh);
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
        std::snprintf(nend, sizeof(nend), ".Lp2gq8_up_nh_%d:\n", nh);
        s += nend;
    }
    s += R"ASM(.Lp2gq8_up_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s52, 4
  s_cbranch_scc1 .Lp2gq8_fwht_wait

  v_lshlrev_b32_e32 v107, 9, v96
  v_lshlrev_b32_e32 v108, 2, v99
  v_add_nc_u32_e32  v107, v107, v108
  v_add_nc_u32_e32  v107, 16384, v107
)ASM";
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) {
            s += "  s_cmp_le_u32 s47, 16\n"
                 "  s_cbranch_scc1 .Lp2gq8_fwht_wait\n";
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
    s += R"ASM(.Lp2gq8_fwht_wait:
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_and_b32_e32     v2,  31, v80
  v_lshlrev_b32_e32 v22, 2,  v2
  v_lshlrev_b32_e32 v23, 4,  v2
  s_mul_i32         s54, s2, 144
  s_mov_b32         s53, s52
.Lp2gq8_fwht_lp:
  s_cmp_lt_u32 s53, s47
  s_cbranch_scc0 .Lp2gq8_exit
  s_lshl_b32        s55, s53, 2
  v_mov_b32_e32     v32, s55
  ds_load_b32       v32, v32 offset:42752
  s_lshl_b32        s55, s53, 9
  v_add_nc_u32_e32  v34, s55, v23
  ds_load_b128      v[4:7], v34 offset:16384
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s48, v32
  s_waitcnt_depctr  depctr_va_sdst(0)
  s_lshr_b32        s49, s48, 8
  s_and_b32         s48, s48, 255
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
    emit_pq4_2_fwht128_q8_contig(s, 4, 5, 6, 7, 12, 22, 2, 50, 56);
    s += R"ASM(  s_add_u32 s53, s53, 8
  s_branch .Lp2gq8_fwht_lp
.Lp2gq8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 18. mul_mat_id_wsum_wmma_256x32_pq4_2_iu8: ka_mul_mat_id_t (80 B, wg=256, gx=div_ceil(N,256), gz=max_tasks32)
//     256x32 PQ4_2 MoE down-projection sharing moe_plan_t32 with glu_q8_128x32 (2x fewer WGs & X reads, 8/8 waves active!)
inline void append_mul_mat_id_wsum_wmma_256x32_pq4_2_iu8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_wsum_wmma_256x32_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 144
  .sgprs 76
  .lds 43008
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(PQ4_2), src1(q8_pq128r)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va(tasks32), dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_elem, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; w_va_lo, w_va_hi, w_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 8                 ; n_base = wg_x * 256
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2w256_exit

  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_load_b64   s[46:47], s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2w256_exit
  s_min_u32    s47, s47, 32
  s_cmp_ge_u32 s46, s18
  s_cbranch_scc1 .Lp2w256_exit
)ASM";
    // LUT initialized in parallel (w8) inside kloop _kentry hidden behind emit_loads("pre")
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2w256_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:42752
.Lp2w256_pairs_dn:
  s_mov_b32 exec_lo, s50
)ASM";
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2w256_lut", 80, 32, 33, 50, 51, 42624, false);
    s += R"ASM(  s_barrier

  s_mul_i32    s48, s46, s21
  s_mul_hi_u32 s49, s46, s21
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_and_b32    s19, s19, 0x7fffffff
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lp2w256_exp_ok
  s_mov_b32    s22, 0
.Lp2w256_exp_ok:

  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s58, 0x01010101
  s_lshr_b32 s46, s16, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  v_add_nc_u32_e32  v34, s28, v80
  v_cmp_gt_u32_e32  vcc_lo, s17, v34
  s_mov_b32         s60, vcc_lo
  v_mul_lo_u32      v35, v34, s20
  v_mul_hi_u32      v36, v34, s20
  v_add_co_u32      v81, vcc_lo, s8, v35
  v_add_co_ci_u32_e32 v82, vcc_lo, s9, v36, vcc_lo
  v_mul_lo_u32      v85, v80, 144
  v_lshlrev_b32_e32 v87, 2,   v80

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
  s_cbranch_execz .Lp2w256_xptr_dn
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
.Lp2w256_xptr_dn:
  s_mov_b32 exec_lo, s50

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
    emit_pq4_2_iu8_256x32_kloop_prefetched(s, ".Lp2w256", ".Lp2w256_store", false, false);
    s += R"ASM(.Lp2w256_store:
  v_and_b32_e32     v97, 15, v80
  v_lshrrev_b32_e32 v98, 5,  v80
  v_lshlrev_b32_e32 v98, 5,  v98
  v_add_nc_u32_e32  v97, v98, v97
  v_add_nc_u32_e32  v95, s28, v97
  v_bfe_u32         v96, v80, 4, 1
  v_cmp_gt_u32_e32  vcc_lo, s17, v95
  s_mov_b32         s50, vcc_lo
  v_add_nc_u32_e32  v97, 16, v95
  v_cmp_gt_u32_e32  vcc_lo, s17, v97
  s_mov_b32         s51, vcc_lo
  v_lshlrev_b32_e32 v98, 2,  v95
  v_lshlrev_b32_e32 v99, 2,  v97
)ASM";
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) {
            s += "  s_cmp_le_u32 s47, 16\n"
                 "  s_cbranch_scc1 .Lp2w256_exit\n";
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
                "  s_cbranch_scc1   .Lp2w256_st_%d_%d\n"
                "  v_mul_lo_u32     v103, v%d, s27\n"
                "  v_mul_hi_u32     v104, v%d, s27\n"
                "  v_add_co_u32     v105, vcc_lo, s14, v103\n"
                "  v_add_co_ci_u32_e32 v106, vcc_lo, s15, v104, vcc_lo\n"
                "  s_and_b32        s53, s52, s50\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lp2w256_nh0_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v98\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lp2w256_nh0_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                "  s_and_b32        s53, s52, s51\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz  .Lp2w256_nh1_%d_%d\n"
                "  v_add_co_u32     v108, vcc_lo, v105, v99\n"
                "  v_add_co_ci_u32_e32 v109, vcc_lo, 0, v106, vcc_lo\n"
                "  v_mul_f32_e32    v107, v%d, v%d\n"
                "  global_atomic_add_f32 v[108:109], v107, off\n"
                ".Lp2w256_nh1_%d_%d:\n"
                "  s_mov_b32 exec_lo, s54\n"
                ".Lp2w256_st_%d_%d:\n",
                t_off, mh, r,
                40 + r, 40 + r,
                mh, r, acc0, 48 + r, mh, r,
                mh, r, acc1, 48 + r, mh, r,
                mh, r);
            s += ab;
        }
    }
    s += R"ASM(.Lp2w256_exit:
  s_endpgm
.end_kernel
)ASM";
}

// ============================================================================
// Shared 256x64 INT8 WMMA PQ4_2 x Q8_PQ128R register-prefetched K-loop (GFX11, wg=256, .vgprs 192, .lds 48128).
// Two 32-token halves sharing ONE sh_W load + LUT unpack per K-block (2x weight reuse at -ub 2048!):
//   sh_W[0..36863]       : 256 rows x 144 B
//   sh_X0[36864..41471]  : 32 tokens x 144 B (mhalf=0)
//   sh_X1[41472..46079]  : 32 tokens x 144 B (mhalf=1)
//   sh_d[46080..47103]   : 256 F32 weight scales
//   sh_dx0[47104..47231] : 32 F32 de-interleaved X0 scales
//   sh_dx1[47232..47359] : 32 F32 de-interleaved X1 scales
//   sh_lut[47360..47487] : 128 B PQ4_2_MAG_LUT_U32[16][2]
//   sh_pairs[47616..47871]: 64 uint32 (tok<<8 | slot)
//   mhalf=0 FP32 accs in v[0:31]; mhalf=1 FP32 accs in v[144:175].
// ============================================================================
inline void emit_pq4_2_iu8_256x64_kloop_prefetched(std::string & s, const char * pfx, const char * done_label, bool slc_w = false) {
    const char * wslc = slc_w ? " slc" : "";
    auto emit_loads = [&](const char * tag, bool skip_odd_hdr) {
        char lb[3072];
        std::snprintf(lb, sizeof(lb),
            "  s_lshr_b32        s52, s48, 1\n"
            "  s_and_b32         s53, s48, 1\n"
            "  s_mul_i32         s54, s52, 144\n"
            "  s_lshl_b32        s55, s53, 6\n"
            "  s_add_u32         s55, s54, s55\n"
            "  s_add_u32         s55, s55, 16\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz %s_%s_wld\n"
            "  v_add_nc_u32_e32  v66, s55, v179\n"
            "  v_add_co_u32      v64, vcc_lo, v81, v66\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  v_add_co_u32      v188, vcc_lo, v184, v66\n"
            "  v_add_co_ci_u32_e32 v189, vcc_lo, 0, v185, vcc_lo\n"
            "  global_load_b128  v[116:119], v[64:65],   off offset:0%s\n"
            "  global_load_b128  v[120:123], v[64:65],   off offset:16%s\n"
            "  global_load_b128  v[124:127], v[188:189], off offset:0%s\n"
            "  global_load_b128  v[128:131], v[188:189], off offset:16%s\n"
            "%s_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            pfx, tag, wslc, wslc, wslc, wslc, pfx, tag);
        s += lb;
        if (skip_odd_hdr) {
            std::snprintf(lb, sizeof(lb),
                "  s_cmp_lg_u32 s53, 0\n"
                "  s_cbranch_scc1 %s_%s_hdr_dn\n",
                pfx, tag);
            s += lb;
        }
        std::snprintf(lb, sizeof(lb),
            "  s_and_saveexec_b32 s50, s70\n"
            "  s_cbranch_execz %s_%s_hdr\n"
            "  v_add_co_u32      v64, vcc_lo, s54, v81\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v82, vcc_lo\n"
            "  v_add_co_u32      v188, vcc_lo, s54, v184\n"
            "  v_add_co_ci_u32_e32 v189, vcc_lo, 0, v185, vcc_lo\n"
            "  global_load_b128  v[112:115], v[64:65],   off offset:0%s\n"
            "  global_load_b128  v[136:139], v[188:189], off offset:0%s\n"
            "%s_%s_hdr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_hdr_dn:\n"
            "  s_mul_i32         s52, s48, 144\n"
            "  v_add_co_u32      v64, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v65, vcc_lo, 0, v84, vcc_lo\n"
            "  v_add_co_u32      v66, vcc_lo, v64, v95\n"
            "  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz %s_%s_x0d\n"
            "  global_load_b32   v88, v[64:65], off offset:128\n"
            "%s_%s_x0d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz %s_%s_x0ld\n"
            "  global_load_b128  v[132:135], v[66:67], off\n"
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
            "  global_load_b32   v178, v[64:65], off offset:128\n"
            "%s_%s_x1d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s66\n"
            "  s_cbranch_execz %s_%s_x1ld\n"
            "  global_load_b128  v[180:183], v[66:67], off\n"
            "%s_%s_x1ld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s_%s_x1skip:\n",
            pfx, tag, wslc, wslc, pfx, tag, pfx, tag,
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
         "  v_mov_b32_e32 v178, 0\n";
    for (int v = 112; v <= 139; ++v) {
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
    emit_loads("pre", false);
    emit_pq4_2_init_lut_lds_w8(s, pfx, 80, 64, 65, 50, 51, 47360, true);

    char kl[128];
    std::snprintf(kl, sizeof(kl), "%s_kloop:\n  s_waitcnt vmcnt(0)\n", pfx);
    s += kl;

    // DPP broadcast sc + issue all 8x LUT loads FIRST so they overlap completely with sh_X/sh_dx/sh_d stores!
    s += "  s_bitcmp1_b32     s48, 0\n"
         "  s_cselect_b32     s50, -1, 0\n"
         "  s_mov_b32         vcc_lo, s50\n"
         "  v_cndmask_b32_e32 v89,  v114, v115, vcc_lo\n"
         "  v_cndmask_b32_e32 v187, v138, v139, vcc_lo\n"
         "  v_cndmask_b32_e32 v90,  v112, v113, vcc_lo\n"
         "  v_cndmask_b32_e32 v186, v136, v137, vcc_lo\n"
         "  v_and_b32_e32     v39,  1,    v80\n"
         "  v_lshlrev_b32_e32 v39,  4,    v39\n"
         "  v_mov_b32_dpp     v89,  v89  quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf\n"
         "  v_mov_b32_dpp     v187, v187 quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf\n"
         "  v_lshrrev_b32_e32 v89,  v39,  v89\n"
         "  v_lshrrev_b32_e32 v187, v39,  v187\n";
    for (int m = 0; m < 4; ++m) {
        char lb[384];
        std::snprintf(lb, sizeof(lb),
            "  v_bfe_u32         v%d, v89,  %d, 4\n"
            "  v_bfe_u32         v%d, v187, %d, 4\n"
            "  v_lshlrev_b32_e32 v%d, 3, v%d\n"
            "  v_lshlrev_b32_e32 v%d, 3, v%d\n"
            "  ds_load_b64       v[%d:%d], v%d offset:47360\n"
            "  ds_load_b64       v[%d:%d], v%d offset:47360\n",
            32 + m, m * 4,
            36 + m, m * 4,
            32 + m, 32 + m,
            36 + m, 36 + m,
            40 + m * 2, 41 + m * 2, 32 + m,
            48 + m * 2, 49 + m * 2, 36 + m);
        s += lb;
    }
    s += "  ds_store_b128     v86, v[132:135]\n"
         "  s_and_saveexec_b32 s50, s65\n"
         "  v_lshrrev_b32_e32 v33, 3,   v80\n"
         "  v_and_b32_e32     v36, 16,  v33\n"
         "  v_lshlrev_b32_e32 v36, 2,   v36\n"
         "  v_and_b32_e32     v37, 1,   v33\n"
         "  v_lshlrev_b32_e32 v37, 5,   v37\n"
         "  v_and_b32_e32     v38, 14,  v33\n"
         "  v_lshlrev_b32_e32 v38, 1,   v38\n"
         "  v_or_b32_e32      v33, v36, v37\n"
         "  v_or_b32_e32      v33, v33, v38\n"
         "  ds_store_b32      v33, v88 offset:47104\n"
         "  s_mov_b32 exec_lo, s50\n";
    char x1st[384];
    std::snprintf(x1st, sizeof(x1st),
        "  s_cmp_gt_u32 s47, 32\n"
        "  s_cbranch_scc0 %s_x1st_dn\n"
        "  ds_store_b128     v86, v[180:183] offset:4608\n"
        "  s_and_saveexec_b32 s50, s65\n"
        "  ds_store_b32      v33, v178 offset:47232\n"
        "  s_mov_b32 exec_lo, s50\n"
        "%s_x1st_dn:\n", pfx, pfx);
    s += x1st;
    s += "  s_and_saveexec_b32 s50, s71\n"
         "  ds_store_b32      v87, v90  offset:46080\n"
         "  ds_store_b32      v87, v186 offset:46592\n"
         "  s_mov_b32 exec_lo, s50\n"
         "  s_waitcnt lgkmcnt(0)\n";
    for (int m = 0; m < 4; ++m) {
        emit_pq4_2_unpack_16w(s, 116 + m * 2, 117 + m * 2, 40 + m * 2, 41 + m * 2,
                              57, 58, 56, 64, 65, 66, 67, 68, 69, 70, 71);
        char sb[96];
        std::snprintf(sb, sizeof(sb), "  ds_store_b128     v85, v[64:67] offset:%d\n", m * 16);
        s += sb;
    }
    for (int m = 0; m < 4; ++m) {
        emit_pq4_2_unpack_16w(s, 124 + m * 2, 125 + m * 2, 48 + m * 2, 49 + m * 2,
                              57, 58, 56, 64, 65, 66, 67, 68, 69, 70, 71);
        char sb[96];
        std::snprintf(sb, sizeof(sb), "  ds_store_b128     v85, v[64:67] offset:%d\n", 18432 + m * 16);
        s += sb;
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
    emit_loads("pf", true);
    char pf_end[128];
    std::snprintf(pf_end, sizeof(pf_end), "%s_skip_pf:\n", pfx);
    s += pf_end;

    auto emit_half_wmma = [&](int h, int fp32_base, const char * cnt_sreg, int x_off, int dx_off) {
        auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base) {
            for (int p = 0; p < 2; ++p) {
                const int r0 = p * 2;
                const int r1 = p * 2 + 1;
                char sc[640];
                std::snprintf(sc, sizeof(sc),
                    "  v_cvt_f32_i32_e32 v100, v%d\n"
                    "  v_cvt_f32_i32_e32 v101, v%d\n"
                    "  v_cvt_f32_i32_e32 v102, v%d\n"
                    "  v_cvt_f32_i32_e32 v103, v%d\n"
                    "  v_mul_f32_e32     v100, v100, v%d\n"
                    "  v_mul_f32_e32     v101, v101, v%d\n"
                    "  v_mul_f32_e32     v102, v102, v%d\n"
                    "  v_mul_f32_e32     v103, v103, v%d\n"
                    "  v_fmac_f32_e32    v%d,  v64,  v100\n"
                    "  v_fmac_f32_e32    v%d,  v65,  v101\n"
                    "  v_fmac_f32_e32    v%d,  v64,  v102\n"
                    "  v_fmac_f32_e32    v%d,  v65,  v103\n",
                    acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                    dx_base + r0, dx_base + r0, dx_base + r1, dx_base + r1,
                    fp32_base + (acc0_base - 32) + r0, fp32_base + (acc1_base - 32) + r0,
                    fp32_base + (acc0_base - 32) + r1, fp32_base + (acc1_base - 32) + r1);
                s += sc;
            }
        };
        char mchk[384];
        std::snprintf(mchk, sizeof(mchk),
            "  s_cmp_gt_u32 %s, 16\n"
            "  s_cbranch_scc0 %s_h%d_m16\n"
            "  ds_load_b128 v[64:67], v91 offset:0\n"
            "  ds_load_b128 v[68:71], v91 offset:2304\n"
            "  ds_load_b128 v[72:75], v92 offset:%d\n"
            "  ds_load_b128 v[76:79], v92 offset:%d\n",
            cnt_sreg, pfx, h, x_off, x_off + 2304);
        s += mchk;
        for (int i = 32; i < 64; ++i) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
            s += zb;
        }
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
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                    nw0, nw0 + 3, noff,
                    nw1, nw1 + 3, 2304 + noff,
                    nx0, nx0 + 3, x_off + noff,
                    nx1, nx1 + 3, x_off + 2304 + noff,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3,
                    cx1, cx1 + 3, cw0, cw0 + 3,
                    cx1, cx1 + 3, cw1, cw1 + 3);
                s += wbuf;
            } else {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b32  v64,     v93 offset:46080\n"
                    "  ds_load_b32  v65,     v93 offset:46144\n"
                    "  ds_load_b128 v[68:71], v94 offset:%d\n"
                    "  ds_load_b128 v[72:75], v94 offset:%d\n"
                    "  ds_load_b128 v[76:79], v94 offset:%d\n"
                    "  s_waitcnt lgkmcnt(5)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                    dx_off, dx_off + 16, dx_off + 64,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3,
                    cx1, cx1 + 3, cw0, cw0 + 3,
                    cx1, cx1 + 3, cw1, cw1 + 3);
                s += wbuf;
            }
        }
        char sc1[160];
        std::snprintf(sc1, sizeof(sc1),
            "  ds_load_b128 v[96:99], v94 offset:%d\n"
            "  s_waitcnt lgkmcnt(1)\n",
            dx_off + 80);
        s += sc1;
        emit_scale_4(32, 48, 68);
        emit_scale_4(36, 52, 72);
        emit_scale_4(40, 56, 76);
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(44, 60, 96);

        char br[384];
        std::snprintf(br, sizeof(br),
            "  s_branch %s_h%d_done\n"
            "%s_h%d_m16:\n"
            "  ds_load_b128 v[64:67], v91 offset:0\n"
            "  ds_load_b128 v[68:71], v91 offset:2304\n"
            "  ds_load_b128 v[72:75], v92 offset:%d\n",
            pfx, h, pfx, h, x_off);
        s += br;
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
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v91 offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v92 offset:%d\n"
                    "  s_waitcnt lgkmcnt(3)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
                    nw0, nw0 + 3, noff,
                    nw1, nw1 + 3, 2304 + noff,
                    nx0, nx0 + 3, x_off + noff,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3);
                s += wbuf;
            } else {
                std::snprintf(wbuf, sizeof(wbuf),
                    "  ds_load_b32  v64,     v93 offset:46080\n"
                    "  ds_load_b32  v65,     v93 offset:46144\n"
                    "  ds_load_b128 v[68:71], v94 offset:%d\n"
                    "  ds_load_b128 v[72:75], v94 offset:%d\n"
                    "  s_waitcnt lgkmcnt(4)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
                    dx_off, dx_off + 16,
                    cx0, cx0 + 3, cw0, cw0 + 3,
                    cx0, cx0 + 3, cw1, cw1 + 3);
                s += wbuf;
            }
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(32, 48, 68);
        emit_scale_4(36, 52, 72);
        char hd[64];
        std::snprintf(hd, sizeof(hd), "%s_h%d_done:\n", pfx, h);
        s += hd;
    };

    emit_half_wmma(0, 0, "s68", 0, 47104);
    char h1chk[128];
    std::snprintf(h1chk, sizeof(h1chk),
        "  s_cmp_gt_u32 s47, 32\n"
        "  s_cbranch_scc0 %s_knext\n", pfx);
    s += h1chk;
    emit_half_wmma(1, 144, "s69", 4608, 47232);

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

// 17b. mul_mat_id_glu_q8_wmma_128x64_pq4_2_iu8: ka_mul_mat_id_glu_t (96 B, wg=256, gx=N/128, gz=max_tasks64)
//      Fused PQ4_2 MoE Gate+Up+SiLU+Rademacher-D+FWHT-128 -> q8_pq128r with t=64 task plan (2x weight reuse!)
inline void append_mul_mat_id_glu_q8_wmma_128x64_pq4_2_iu8(std::string & s, bool is_gfx12 = false) {
    const char * ds_ld = is_gfx12 ? "ds_load_b64" : "ds_load_b128";
    const int    vr    = is_gfx12 ? 1 : 3;
    // 2-Phase 28,928 B LDS (2 WGs/CU = DOUBLE OCCUPANCY on RDNA3!) fused Gate+Up+SiLU+FWHT-128 Q8_PQ128R!
    // Shares sh_X[64,144] across Phase G (gate -> v[0:31]) and Phase U (up -> v[128:159]);
    // 100% overlapped prefetch (W_up behind Gate WMMA, W_gate+X behind Up WMMA) + ZERO cross-wave epilogue exchange!
    auto emit_w_loads = [&](const char * tag, int ptr_lo, int hdr0, bool skip_odd_hdr) {
        char lb[1536];
        std::snprintf(lb, sizeof(lb),
            "  s_lshr_b32 s52, s48, 1\n"
            "  s_and_b32  s53, s48, 1\n"
            "  s_mul_i32  s54, s52, 144\n"
            "  s_lshl_b32 s55, s53, 6\n"
            "  s_add_u32  s55, s54, s55\n"
            "  s_add_u32  s55, s55, 16\n"
            "  s_and_saveexec_b32 s50, s60\n"
            "  s_cbranch_execz .Lp2gq864_%s_wld\n"
            "  v_add_co_u32      v180, vcc_lo, s55, v%d\n"
            "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v%d, vcc_lo\n"
            "  global_load_b128  v[104:107], v[180:181], off offset:0\n"
            "  global_load_b128  v[108:111], v[180:181], off offset:16\n"
            ".Lp2gq864_%s_wld:\n"
            "  s_mov_b32 exec_lo, s50\n",
            tag, ptr_lo, ptr_lo + 1, tag);
        s += lb;
        if (skip_odd_hdr) {
            std::snprintf(lb, sizeof(lb),
                "  s_cmp_lg_u32 s53, 0\n"
                "  s_cbranch_scc1 .Lp2gq864_%s_hdr_dn\n", tag);
            s += lb;
        }
        std::snprintf(lb, sizeof(lb),
            "  s_and_saveexec_b32 s50, s61\n"
            "  s_cbranch_execz .Lp2gq864_%s_hdr\n"
            "  v_add_co_u32      v180, vcc_lo, s54, v%d\n"
            "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v%d, vcc_lo\n"
            "  global_load_b128  v[%d:%d], v[180:181], off offset:0\n"
            ".Lp2gq864_%s_hdr:\n"
            "  s_mov_b32 exec_lo, s50\n"
            ".Lp2gq864_%s_hdr_dn:\n",
            tag, ptr_lo, ptr_lo + 1, hdr0, hdr0 + 3, tag, tag);
        s += lb;
    };
    auto emit_x_loads = [&](const char * tag) {
        char lb[1024];
        std::snprintf(lb, sizeof(lb),
            "  s_mul_i32         s52, s48, 144\n"
            "  s_and_saveexec_b32 s50, s62\n"
            "  s_cbranch_execz .Lp2gq864_%s_xld\n"
            "  v_add_co_u32      v180, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v84, vcc_lo\n"
            "  global_load_b128  v[112:115], v[180:181], off offset:0\n"
            "  global_load_b128  v[116:119], v[180:181], off offset:16\n"
            ".Lp2gq864_%s_xld:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  s_and_saveexec_b32 s50, s63\n"
            "  s_cbranch_execz .Lp2gq864_%s_xd\n"
            "  v_add_co_u32      v180, vcc_lo, s52, v83\n"
            "  v_add_co_ci_u32_e32 v181, vcc_lo, 0, v84, vcc_lo\n"
            "  global_load_b32   v120, v[180:181], off offset:128\n"
            ".Lp2gq864_%s_xd:\n"
            "  s_mov_b32 exec_lo, s50\n",
            tag, tag, tag, tag);
        s += lb;
    };
    auto emit_unpack_w = [&](int hdr0, bool also_store_x) {
        char ub[1536];
        std::snprintf(ub, sizeof(ub),
            "  s_bitcmp1_b32     s48, 0\n"
            "  s_cselect_b32     s50, -1, 0\n"
            "  s_mov_b32         vcc_lo, s50\n"
            "  v_cndmask_b32_e32 v65, v%d, v%d, vcc_lo\n"
            "  v_cndmask_b32_e32 v64, v%d, v%d, vcc_lo\n"
            "  v_and_b32_e32     v66, 1, v80\n"
            "  v_lshlrev_b32_e32 v66, 4, v66\n"
            "  v_mov_b32_dpp     v65, v65 quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf\n"
            "  v_lshrrev_b32_e32 v65, v66, v65\n"
            "  v_bfe_u32         v68, v65, 0,  4\n"
            "  v_bfe_u32         v69, v65, 4,  4\n"
            "  v_bfe_u32         v70, v65, 8,  4\n"
            "  v_bfe_u32         v71, v65, 12, 4\n"
            "  v_lshlrev_b32_e32 v68, 3, v68\n"
            "  v_lshlrev_b32_e32 v69, 3, v69\n"
            "  v_lshlrev_b32_e32 v70, 3, v70\n"
            "  v_lshlrev_b32_e32 v71, 3, v71\n"
            "  ds_load_b64       v[32:33], v68 offset:28416\n"
            "  ds_load_b64       v[34:35], v69 offset:28416\n"
            "  ds_load_b64       v[36:37], v70 offset:28416\n"
            "  ds_load_b64       v[38:39], v71 offset:28416\n"
            "  v_lshlrev_b32_e32 v66, 1, v80\n"
            "  s_waitcnt lgkmcnt(0)\n",
            hdr0 + 2, hdr0 + 3, hdr0, hdr0 + 1);
        s += ub;
        for (int m = 0; m < 4; ++m) {
            emit_pq4_2_unpack_16w(s, 104 + m * 2, 105 + m * 2, 32 + m * 2, 33 + m * 2,
                                  57, 66, 56, 40, 41, 42, 43, 44, 45, 46, 47);
            char sb[96];
            std::snprintf(sb, sizeof(sb), "  ds_store_b128 v85, v[40:43] offset:%d\n", m * 16);
            s += sb;
            if (also_store_x && m == 0) {
                s += "  ds_store_b128     v86, v[112:115] offset:0\n";
            } else if (also_store_x && m == 1) {
                s += "  ds_store_b128     v86, v[116:119] offset:16\n";
            } else if (m == 2) {
                s += "  s_and_saveexec_b32 s50, s64\n"
                     "  ds_store_b32      v66, v64 offset:27648\n"
                     "  s_mov_b32 exec_lo, s50\n";
            } else if (also_store_x && m == 3) {
                s += "  s_and_saveexec_b32 s50, s65\n"
                     "  ds_store_b32      v91, v120 offset:28160\n"
                     "  s_mov_b32 exec_lo, s50\n";
            }
        }
    };
    auto emit_wmma_phase = [&](const char * ptag, int fp32_base) {
        auto emit_scale_4 = [&](int acc0_base, int acc1_base, int dx_base) {
            for (int p = 0; p < 2; ++p) {
                const int r0 = p * 2;
                const int r1 = p * 2 + 1;
                char sc[640];
                std::snprintf(sc, sizeof(sc),
                    "  v_cvt_f32_i32_e32 v66,  v%d\n"
                    "  v_cvt_f32_i32_e32 v67,  v%d\n"
                    "  v_cvt_f32_i32_e32 v184, v%d\n"
                    "  v_cvt_f32_i32_e32 v185, v%d\n"
                    "  v_mul_f32_e32     v66,  v66,  v%d\n"
                    "  v_mul_f32_e32     v67,  v67,  v%d\n"
                    "  v_mul_f32_e32     v184, v184, v%d\n"
                    "  v_mul_f32_e32     v185, v185, v%d\n"
                    "  v_fmac_f32_e32    v%d,  v64,  v66\n"
                    "  v_fmac_f32_e32    v%d,  v65,  v67\n"
                    "  v_fmac_f32_e32    v%d,  v64,  v184\n"
                    "  v_fmac_f32_e32    v%d,  v65,  v185\n",
                    acc0_base + r0, acc1_base + r0, acc0_base + r1, acc1_base + r1,
                    dx_base + r0, dx_base + r0, dx_base + r1, dx_base + r1,
                    fp32_base + (acc0_base - 32) + r0, fp32_base + (acc1_base - 32) + r0,
                    fp32_base + (acc0_base - 32) + r1, fp32_base + (acc1_base - 32) + r1);
                s += sc;
            }
        };
        char wb[512];
        std::snprintf(wb, sizeof(wb),
            "  s_cmp_eq_u32 s59, 0\n"
            "  s_cbranch_scc1 .Lp2gq864_%s_dn\n"
            "  s_cmp_gt_u32 s59, 16\n"
            "  s_cbranch_scc0 .Lp2gq864_%s_m16\n"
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
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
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
                    "  ds_load_b32  v64,        v94 offset:27648\n"
                    "  ds_load_b32  v65,        v94 offset:27712\n"
                    "  ds_load_b128 v[68:71],   v95 offset:28160\n"
                    "  ds_load_b128 v[72:75],   v95 offset:28176\n"
                    "  ds_load_b128 v[76:79],   v95 offset:28224\n"
                    "  ds_load_b128 v[176:179], v95 offset:28240\n"
                    "  s_waitcnt lgkmcnt(6)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[40:47], v[%d:%d], v[%d:%d], v[40:47] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[56:63], v[%d:%d], v[%d:%d], v[56:63] neg_lo:[1,1,0]\n",
                    cx0, cx0 + vr, cw0, cw0 + vr,
                    cx0, cx0 + vr, cw1, cw1 + vr,
                    cx1, cx1 + vr, cw0, cw0 + vr,
                    cx1, cx1 + vr, cw1, cw1 + vr);
                s += kb;
            }
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(32, 48, 68);
        emit_scale_4(36, 52, 72);
        emit_scale_4(40, 56, 76);
        emit_scale_4(44, 60, 176);
        std::snprintf(wb, sizeof(wb),
            "  s_branch .Lp2gq864_%s_dn\n"
            ".Lp2gq864_%s_m16:\n"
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
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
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
                    "  s_waitcnt lgkmcnt(4)\n"
                    "  v_wmma_i32_16x16x16_iu8 v[32:39], v[%d:%d], v[%d:%d], v[32:39] neg_lo:[1,1,0]\n"
                    "  v_wmma_i32_16x16x16_iu8 v[48:55], v[%d:%d], v[%d:%d], v[48:55] neg_lo:[1,1,0]\n",
                    cx0, cx0 + vr, cw0, cw0 + vr,
                    cx0, cx0 + vr, cw1, cw1 + vr);
                s += kb;
            }
        }
        s += "  s_waitcnt lgkmcnt(0)\n";
        emit_scale_4(32, 48, 68);
        emit_scale_4(36, 52, 72);
        std::snprintf(wb, sizeof(wb), ".Lp2gq864_%s_dn:\n", ptag);
        s += wb;
    };

    s += R"ASM(
.kernel mul_mat_id_glu_q8_wmma_128x64_pq4_2_iu8
  .workgroup_id x y z
  .vgprs 192
  .sgprs 80
  .lds 28928
  .kernarg_size 96
  .max_workgroup_size 256
  .arg by_value 0 96

  v_mov_b32_e32 v80, v0
  s_load_b128 s[8:11],  s[0:1], 0x00      ; gate_va[8:9], up_va[10:11]
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va[12:13](q8_pq128r), ids_va[14:15](tasks64)
  s_load_b128 s[16:19], s[0:1], 0x20      ; q8_dst_va[16:17], K_elem(18), N(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_expert(20), n_x(21), nb_g1(22), nb_g2(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb_u1(24), nb_u2(25), nb11(26), nb12(27)
  s_load_b128 s[28:31], s[0:1], 0x50      ; ids_nb0(28), ids_nb1(29), q8_nb1(30), q8_nb2(31)
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s32, s2, 7                 ; n_base = wg_x * 128
  s_cmp_ge_u32 s32, s19
  s_cbranch_scc1 .Lp2gq864_exit

  s_mul_i32    s48, s4, 264
  s_mul_hi_u32 s49, s4, 264
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_load_b64   s[46:47], s[14:15], 0x0    ; s46 = expert, s47 = count (0..64)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lp2gq864_exit
  s_min_u32    s47, s47, 64
  s_min_u32    s68, s47, 32
  s_sub_u32    s69, s47, 32
  s_cmp_ge_u32 s46, s20
  s_cbranch_scc1 .Lp2gq864_exit

  ; Load pairs[0..count-1] into LDS offset 28672..28927
  v_cmp_gt_u32_e32 vcc_lo, s47, v80
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lp2gq864_pairs_dn
  v_lshlrev_b32_e32 v32, 2, v80
  v_add_nc_u32_e32  v33, 8, v32
  global_load_b32   v34, v33, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v32, v34 offset:28672
.Lp2gq864_pairs_dn:
  s_mov_b32 exec_lo, s50
)ASM";
    emit_pq4_2_init_lut_lds_w8(s, ".Lp2gq864_lut", 80, 32, 33, 50, 51, 28416, false);
    s += R"ASM(  s_barrier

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
  s_cbranch_scc1 .Lp2gq864_nx_ok
  s_mov_b32    s26, 0
.Lp2gq864_nx_ok:

  s_mov_b32  s56, 0x0000ff00
  s_mov_b32  s57, 0x07070707
  s_mov_b32  s66, 0x01010101
  s_lshr_b32 s46, s18, 7                  ; K_blk = K / 128
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[64];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n", i, 128 + i);
        s += zb;
    }
    for (int i = 96; i <= 120; ++i) {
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
  v_lshlrev_b32_e32 v89, 5, v39           ; w_q_off = lh * 32
  v_add_co_u32      v81, vcc_lo, v81, v89
  v_add_co_ci_u32_e32 v82, vcc_lo, 0, v82, vcc_lo

  v_mul_lo_u32      v35, v34, s24
  v_mul_hi_u32      v36, v34, s24
  v_add_co_u32      v87, vcc_lo, s10, v35
  v_add_co_ci_u32_e32 v88, vcc_lo, s11, v36, vcc_lo
  v_add_co_u32      v87, vcc_lo, v87, v89
  v_add_co_ci_u32_e32 v88, vcc_lo, 0, v88, vcc_lo

  v_mul_lo_u32      v85, v38, 144
  v_lshlrev_b32_e32 v35, 6,   v39
  v_add_nc_u32_e32  v85, v85, v35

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

  ; Precompute dx LDS write offset in v91 (linear on GFX12, swizzled on GFX11)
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
  s_cbranch_execz .Lp2gq864_xptr_dn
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
.Lp2gq864_xptr_dn:
  s_mov_b32 exec_lo, s50
  v_add_co_u32      v83, vcc_lo, v83, v90
  v_add_co_ci_u32_e32 v84, vcc_lo, 0, v84, vcc_lo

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
  s_cbranch_scc0 .Lp2gq864_epi
)ASM";
    emit_w_loads("pre_g", 81, 96, false);
    emit_x_loads("pre_x");

    s += ".Lp2gq864_kloop:\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_unpack_w(96, true);
    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n";
    emit_w_loads("pf_u", 87, 100, true);
    emit_wmma_phase("ph_g", 0);
    s += "  s_barrier\n"
         "  s_waitcnt vmcnt(0)\n";
    emit_unpack_w(100, false);
    s += "  s_waitcnt lgkmcnt(0)\n"
         "  s_barrier\n"
         "  s_add_u32 s48, s48, 1\n"
         "  s_cmp_lt_u32 s48, s46\n"
         "  s_cbranch_scc0 .Lp2gq864_skip_pf_g\n";
    emit_w_loads("pf_g", 81, 96, true);
    emit_x_loads("pf_x");
    s += ".Lp2gq864_skip_pf_g:\n";
    emit_wmma_phase("ph_u", 128);
    s += "  s_cmp_lt_u32 s48, s46\n"
         "  s_cbranch_scc0 .Lp2gq864_epi\n"
         "  s_barrier\n"
         "  s_branch .Lp2gq864_kloop\n\n"
         ".Lp2gq864_epi:\n"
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
            "  s_cbranch_scc0 .Lp2gq864_e%d_fw\n", h, h);
        s += p1;
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1) {
                char msk[96];
                std::snprintf(msk, sizeof(msk),
                    "  s_cmp_le_u32 %s, 16\n"
                    "  s_cbranch_scc1 .Lp2gq864_e%d_fw\n", cnt_sreg, h);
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
            ".Lp2gq864_e%d_fw:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  s_mov_b32 s53, s70\n"
            ".Lp2gq864_e%d_lp:\n"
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
        emit_pq4_2_fwht128_q8_contig(s, 32, 33, 34, 35, 40, 111, 110, 58, 60);
        char nxt[128];
        std::snprintf(nxt, sizeof(nxt),
            "  s_add_u32 s53, s53, 8\n"
            "  s_branch .Lp2gq864_e%d_lp\n", h);
        s += nxt;
    };
    emit_half_epi(0, "s68", 28672, ".Lp2gq864_e1_chk");
    s += R"ASM(.Lp2gq864_e1_chk:
  s_cmp_gt_u32 s47, 32
  s_cbranch_scc0 .Lp2gq864_exit
  s_barrier
)ASM";
    emit_half_epi(1, "s69", 28800, ".Lp2gq864_exit");
    s += R"ASM(.Lp2gq864_exit:
  s_endpgm
.end_kernel
)ASM";
}


// 19. hc_down_inject_silu_pq4_2_q8_r2_w1: ka_hc_down_inject_pq4_t (wg=32, gx=dn_wgs+div_ceil(N_inj,2), gy=nt, lds=128 B)
inline void append_hc_down_inject_silu_pq4_2_q8_r2_w1(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel hc_down_inject_silu_pq4_2_q8_r2_w1
  .workgroup_id x y
  .vgprs 88
  .sgprs 64
  .lds 128
  .kernarg_size 96
  .max_workgroup_size 32
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_dn_va, x_va(q8_pq128r)
  s_load_b64  s[14:15], s[0:1], 0x10      ; lo_dst_va
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb, N_dn
  s_load_b128 s[20:23], s[0:1], 0x20      ; w_dn_nb1, x_nb1, lo_nb1, scale_bits
  s_load_b64  s[42:43], s[0:1], 0x30      ; alt_dst_va[42:43]
  s_load_b64  s[44:45], s[0:1], 0x38      ; w_inj_va[44:45]
  s_load_b64  s[46:47], s[0:1], 0x40      ; inj_dst_va
  s_load_b128 s[48:51], s[0:1], 0x48      ; N_inj(48), w_inj_nb1(49), inj_nb1(50), dn_wgs(51)
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s2, s51
  s_cbranch_scc1 .Lhcdipq2_dn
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
  s_branch     .Lhcdipq2_go
.Lhcdipq2_dn:
  s_lshl_b32   s28, s2, 1
.Lhcdipq2_go:
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lhcdipq2_exit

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
    emit_pq4_2_q8_r2_body(s, ".Lhcdipq2_", false, true, true, is_gfx12);
    s += ".end_kernel\n";
}

// 19b. hc_down_inject_silu_pq4_2_q8_sk4: ka_hc_down_inject_pq4_t (wg=128, gx=N_dn+N_inj, gy=nt, lds=144 B)
//      4-wave split-K per row (1 row/WG, 2 superblocks=512 elems/wave/iter, 8 superblocks=2048 elems/WG/iter).
inline void append_hc_down_inject_silu_pq4_2_q8_sk4(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_load_w = [&](int q0, int h0) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b64  v[%d:%d], v7, s[8:9]%s\n"
            "  s_and_saveexec_b32 s59, s63\n"
            "  global_load_b128 v[%d:%d], v6, s[8:9]%s\n"
            "  s_mov_b32 exec_lo, s59\n",
            q0, q0 + 1, nt,
            h0, h0 + 3, nt);
        s += b;
    };
    s += R"ASM(
.kernel hc_down_inject_silu_pq4_2_q8_sk4
  .workgroup_id x y
  .vgprs 72
  .sgprs 72
  .lds 144
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x00      ; w_dn_va, x_va(q8_pq128r)
  s_load_b64  s[14:15], s[0:1], 0x10      ; lo_dst_va
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_sb, N_dn
  s_load_b128 s[20:23], s[0:1], 0x20      ; w_dn_nb1, x_nb1, lo_nb1, scale_bits
  s_load_b64  s[42:43], s[0:1], 0x30      ; alt_dst_va[42:43]
  s_load_b64  s[44:45], s[0:1], 0x38      ; w_inj_va[44:45]
  s_load_b64  s[46:47], s[0:1], 0x40      ; inj_dst_va
  s_load_b128 s[48:51], s[0:1], 0x48      ; N_inj(48), w_inj_nb1(49), inj_nb1(50), dn_wgs(51 = N_dn)
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2hcdisk4", 0, 50, 51, 58, 59, 0, true);
    s += R"ASM(
  v_lshrrev_b32_e32 v2, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v2
  s_waitcnt_depctr depctr_va_sdst(0)
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s2, s51
  s_cbranch_scc1 .Lp2hcdisk4_dn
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
  s_branch     .Lp2hcdisk4_go
.Lp2hcdisk4_dn:
  s_mov_b32    s28, s2
.Lp2hcdisk4_go:
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lp2hcdisk4_exit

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

  ; Each wave starts at sb = wave*2, steps by 8 superblocks (w += 1152, x += 2304)
  s_lshl_b32   s68, s29, 1
  s_mul_i32    s32, s68, 144
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  0
  s_lshl_b32   s32, s32, 1
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, 0

  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v10, 0
  v_lshrrev_b32_e32 v3, 3, v0             ; half_idx (0..3)
  v_and_b32_e32     v4, 7, v0             ; mb (0..7)
  v_lshlrev_b32_e32 v5, 2, v4             ; mb * 4
  v_lshrrev_b32_e32 v11, 1, v3            ; sb_local (0..1)
  v_and_b32_e32     v12, 1, v3            ; half_local (0..1)
)ASM";
    emit_pq4_2_mul144(s, 6, 11, 13);
    s += R"ASM(  v_lshlrev_b32_e32 v13, 6, v12
  v_add_nc_u32_e32  v7,  v6, v13
  v_lshlrev_b32_e32 v13, 3, v4
  v_add_nc_u32_e32  v7,  v7, v13
  v_add_nc_u32_e32  v7,  16, v7
)ASM";
    emit_pq4_2_mul144(s, 8, 3, 13);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 4, v4
  v_add_nc_u32_e32  v9, v8, v9
  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  s_mov_b32 s63, 0x00010001

  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2hcdisk4_tail

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
)ASM";
    emit_load_w(24, 28);
    s += R"ASM(  s_waitcnt vmcnt(0)

.Lp2hcdisk4_loop:
  s_add_u32 s68, s68, 8
  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2hcdisk4_epi_A
  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_w(32, 36);
    emit_pq4_2_q8_row(s, 24, 28, 1, 0);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)

  s_add_u32 s68, s68, 8
  s_add_u32 s69, s68, 2
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lp2hcdisk4_epi_B
  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
)ASM";
    emit_load_w(24, 28);
    emit_pq4_2_q8_row(s, 32, 36, 1, 0);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)
  s_branch .Lp2hcdisk4_loop

.Lp2hcdisk4_epi_A:
)ASM";
    emit_pq4_2_q8_row(s, 24, 28, 1, 0);
    s += R"ASM(  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0
  s_branch .Lp2hcdisk4_tail

.Lp2hcdisk4_epi_B:
)ASM";
    emit_pq4_2_q8_row(s, 32, 36, 1, 0);
    s += R"ASM(  s_add_u32  s8,  s8,  1152
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 2304
  s_addc_u32 s35, s35, 0

.Lp2hcdisk4_tail:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lp2hcdisk4_red
  ; Remaining 1 superblock (2 halves, lanes 0..15 valid)
  v_mov_b32_e32     v6, 0
  v_and_b32_e32     v11, 1, v3
  v_lshlrev_b32_e32 v13, 6, v11
  v_lshlrev_b32_e32 v7,  3, v4
  v_add_nc_u32_e32  v7,  v13, v7
  v_add_nc_u32_e32  v7,  16, v7
)ASM";
    emit_pq4_2_mul144(s, 8, 11, 13);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 4, v4
  v_add_nc_u32_e32  v9, v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b32  v20,      v8, s[34:35] offset:128
)ASM";
    emit_load_w(24, 28);
    s += R"ASM(  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v12, 0
)ASM";
    emit_pq4_2_q8_row(s, 24, 28, 12, 0);
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, 2, v3
  v_cndmask_b32_e32 v12, 0, v12, vcc_lo
  v_add_f32_e32 v1, v1, v12

.Lp2hcdisk4_red:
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
  ds_store_b32 v2, v1 offset:128
  s_mov_b32 exec_lo, s40
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lp2hcdisk4_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lp2hcdisk4_exit
  ds_load_b128 v[64:67], v10 offset:128
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v64, v64, v65
  v_add_f32_e32 v66, v66, v67
  v_add_f32_e32 v64, v64, v66
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lp2hcdisk4_st
  v_mul_f32_e32 v64, s23, v64
  v_mul_f32_e32 v65, 0xbfb8aa3b, v64
  v_exp_f32_e32 v65, v65
  v_add_f32_e32 v65, 0x3f800000, v65
  v_rcp_f32_e32 v65, v65
  v_mul_f32_e32 v64, v64, v65
.Lp2hcdisk4_st:
  global_store_b32 v10, v64, s[30:31]
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lp2hcdisk4_exit
  s_or_b32      s32, s42, s43
  s_cmp_eq_u32  s32, 0
  s_cbranch_scc1 .Lp2hcdisk4_exit
  s_lshl_b32    s32, s17, 2
  s_mul_i32     s33, s3, s32
  s_lshl_b32    s32, s28, 2
  s_add_u32     s32, s32, s33
  s_add_u32     s42, s42, s32
  s_addc_u32    s43, s43, 0
  global_store_b32 v10, v64, s[42:43]
.Lp2hcdisk4_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 20. mul_mat_id_wsum_pq4_2_k512_r8_lds: ka_mul_mat_id_wsum_k512_t (wg=128, gx=div_ceil(N,32), lds=704 B)
//     Fuses M=1 MoE down_exps (K=512, PQ4_2) + weighted sum over n_used experts into 1 launch!
inline void append_mul_mat_id_wsum_pq4_2_k512_r8_lds(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_ld_pair = [&](int q0, int h0, int sp) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v70, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s42, s65\n"
            "  global_load_b128 v[%d:%d], v69, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s42\n",
            q0, q0 + 3, sp, sp + 1, nt,
            h0, h0 + 3, sp, sp + 1, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_id_wsum_pq4_2_k512_r8_lds
  .workgroup_id x
  .vgprs 96
  .sgprs 80
  .lds 704
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[56:59], s[0:1], 0x00      ; src0_va[56:57], src1_va[58:59]
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va[12:13], w_va[14:15]
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va[30:31]
  s_load_b128 s[16:19], s[0:1], 0x28      ; N(16), n_expert(17), n_used(18), nb01(19)
  s_load_b128 s[20:23], s[0:1], 0x38      ; nb02(20), nb11(21), ids_nb0(22), w_nb0(23)
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2idwsk5", 0, 50, 51, 42, 43, 576, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s48, v1             ; wave_id (0..3)
  s_waitcnt_depctr depctr_va_sdst(0)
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

  s_lshl_b32   s49, s48, 9                ; wave_id * 512 bytes
  s_mul_i32    s41, s48, 144
  v_add_nc_u32_e32 v68, s41, v0           ; LDS base + lane
  v_lshlrev_b32_e32 v79, 2, v0            ; lane * 4 (for x_f32 loads)

  v_lshrrev_b32_e32 v14, 2, v0
  v_and_b32_e32     v13, 3, v0
  v_and_b32_e32     v11, 3, v14
  v_lshrrev_b32_e32 v12, 2, v14
  v_lshlrev_b32_e32 v7,  3, v13
  v_lshrrev_b32_e32 v15, 1, v11
  v_and_b32_e32     v25, 1, v11
)ASM";
    emit_pq4_2_mul144(s, 69, 15, 14);
    s += R"ASM(  v_mul_lo_u32      v12, v12, s19
  v_add_nc_u32_e32  v69, v69, v12
  v_lshlrev_b32_e32 v70, 6, v25
  v_add_nc_u32_e32  v70, v69, v70
  v_lshlrev_b32_e32 v12, 4, v13
  v_add_nc_u32_e32  v70, v70, v12
  v_add_nc_u32_e32  v70, 16, v70
  s_mov_b32         s65, 0x01010101

  v_mov_b32_e32 v80, 0
  v_mov_b32_e32 v81, 0
  v_mov_b32_e32 v82, 0
  v_mov_b32_e32 v83, 0
  v_mov_b32_e32 v84, 0
  v_mov_b32_e32 v85, 0
  v_mov_b32_e32 v86, 0
  v_mov_b32_e32 v87, 0

  s_mov_b32 s46, 0
.Lp2idwsk5_loop:
  s_cmp_lt_u32 s46, s18
  s_cbranch_scc0 .Lp2idwsk5_store

  s_mul_i32    s32, s46, s22
  s_load_b32   s29, s[12:13], s32
  s_mul_i32    s33, s46, s23
  s_load_b32   s47, s[14:15], s33

  s_mul_i32    s32, s46, s21
  s_mul_hi_u32 s33, s46, s21
  s_add_u32    s34, s58, s32
  s_addc_u32   s35, s59, s33
  s_add_u32    s34, s34, s49
  s_addc_u32   s35, s35, 0
  global_load_b32 v58, v79, s[34:35]
  global_load_b32 v59, v79, s[34:35] offset:128
  global_load_b32 v60, v79, s[34:35] offset:256
  global_load_b32 v61, v79, s[34:35] offset:384
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s29, s17
  s_cbranch_scc1 .Lp2idwsk5_eok
  s_mov_b32    s29, 0
  s_mov_b32    s47, 0
.Lp2idwsk5_eok:
  s_mul_i32    s32, s29, s20
  s_mul_hi_u32 s33, s29, s20
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33
  s_lshl_b32   s32, s19, 1
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  0
  s_add_u32    s70, s10, s32
  s_addc_u32   s71, s11, 0
  s_add_u32    s72, s70, s32
  s_addc_u32   s73, s71, 0

  s_waitcnt vmcnt(0)
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lp2idwsk5_skw1
)ASM";
    emit_ld_pair(26, 30, 8);
    emit_ld_pair(34, 38, 10);
    emit_ld_pair(42, 46, 70);
    s += ".Lp2idwsk5_skw1:\n";
    emit_pq4_2_fwht128_wave32(s, 58, 59, 60, 61, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
)ASM";
    emit_pq4_2_q8_store_lds(s, 58, 59, 60, 61, 68, 50, 42, 60);
    s += R"ASM(
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lp2idwsk5_skw2
)ASM";
    emit_ld_pair(50, 54, 72);
    s += R"ASM(.Lp2idwsk5_skw2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lp2idwsk5_next

)ASM";
    emit_pq4_2_mul144(s, 8, 11, 9);
    s += R"ASM(  v_lshlrev_b32_e32 v9, 5, v13
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt vmcnt(6)
)ASM";
    emit_pq4_2_q8_row32(s, 26, 30, 1, 7, 576, 58, 60, 61, 62, 71, 72);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_pq4_2_q8_row32(s, 34, 38, 2, 7, 576, 58, 60, 61, 62, 71, 72);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_pq4_2_q8_row32(s, 42, 46, 3, 7, 576, 58, 60, 61, 62, 71, 72);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_2_q8_row32(s, 50, 54, 4, 7, 576, 58, 60, 61, 62, 71, 72);

    s += R"ASM(  v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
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
  v_fmac_f32_e32 v80, s47, v1
  v_fmac_f32_e32 v81, s47, v32
  v_fmac_f32_e32 v82, s47, v2
  v_fmac_f32_e32 v83, s47, v33
  v_fmac_f32_e32 v84, s47, v3
  v_fmac_f32_e32 v85, s47, v34
  v_fmac_f32_e32 v86, s47, v4
  v_fmac_f32_e32 v87, s47, v35

.Lp2idwsk5_next:
  s_barrier
  s_add_u32 s46, s46, 1
  s_branch  .Lp2idwsk5_loop

.Lp2idwsk5_store:
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lp2idwsk5_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lp2idwsk5_exit
  v_mov_b32_e32 v14, 0
  global_store_b128 v14, v[80:83], s[30:31]
  global_store_b128 v14, v[84:87], s[30:31] offset:16
.Lp2idwsk5_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 20b. mul_mat_id_wsum_pq4_2_k512_r4_lds: ka_mul_mat_id_wsum_k512_t (wg=128, gx=div_ceil(N,16), gy=1, lds=1280 B)
//      4 rows/wave (16 rows/WG -> gx=128 WGs for N=2048 = 3.2 WGs/CU!), 72 VGPRs, double-buffered LDS (1 barrier/expert!), DPP reduce!
inline void append_mul_mat_id_wsum_pq4_2_k512_r4_lds(std::string & s, bool is_gfx12 = false) {
    const char * nt = pq4_2_nt_hint(is_gfx12);
    auto emit_ld_pair = [&](int q0, int h0, int sp) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v54, s[%d:%d]%s\n"
            "  s_and_saveexec_b32 s42, s65\n"
            "  global_load_b128 v[%d:%d], v53, s[%d:%d]%s\n"
            "  s_mov_b32 exec_lo, s42\n",
            q0, q0 + 3, sp, sp + 1, nt,
            h0, h0 + 3, sp, sp + 1, nt);
        s += b;
    };
    s += R"ASM(
.kernel mul_mat_id_wsum_pq4_2_k512_r4_lds
  .workgroup_id x
  .vgprs 80
  .sgprs 72
  .lds 1280
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[56:59], s[0:1], 0x00      ; src0_va[56:57], src1_va[58:59]
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va[12:13], w_va[14:15]
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va[30:31]
  s_load_b128 s[16:19], s[0:1], 0x28      ; N(16), n_expert(17), n_used(18), nb01(19)
  s_load_b128 s[20:23], s[0:1], 0x38      ; nb02(20), nb11(21), ids_nb0(22), w_nb0(23)
)ASM";
    emit_pq4_2_init_lut_lds_w4(s, ".Lp2wsk5r4", 0, 50, 51, 42, 43, 1152, false);
    s += R"ASM(
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s48, v1             ; wave_id (0..3)
  s_waitcnt_depctr depctr_va_sdst(0)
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

  s_lshl_b32   s49, s48, 9                ; wave_id * 512 bytes
  s_mul_i32    s41, s48, 144
  v_add_nc_u32_e32 v55, s41, v0           ; LDS base + lane
  v_lshlrev_b32_e32 v52, 2, v0            ; lane * 4 (for x_f32 loads)

  v_lshrrev_b32_e32 v14, 2, v0            ; 0..7
  v_and_b32_e32     v13, 3, v0            ; sub_pair (0..3)
  v_and_b32_e32     v11, 3, v14           ; sub_blk (0..3)
  v_lshrrev_b32_e32 v12, 2, v14           ; row_half (0..1)
  v_lshlrev_b32_e32 v7,  3, v13           ; sub_pair * 8
  v_lshrrev_b32_e32 v15, 1, v11           ; sb (0..1)
  v_and_b32_e32     v25, 1, v11           ; sh (0..1)
)ASM";
    emit_pq4_2_mul144(s, 53, 15, 14);
    s += R"ASM(  v_mul_lo_u32      v12, v12, s19
  v_add_nc_u32_e32  v53, v53, v12         ; hdr_off
  v_lshlrev_b32_e32 v54, 6, v25
  v_add_nc_u32_e32  v54, v53, v54
  v_lshlrev_b32_e32 v12, 4, v13
  v_add_nc_u32_e32  v54, v54, v12
  v_add_nc_u32_e32  v54, 16, v54          ; qs_off
  s_mov_b32         s65, 0x01010101

  v_mov_b32_e32 v42, 0
  v_mov_b32_e32 v43, 0
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0

  s_mov_b32 s46, 0                        ; slot = 0
.Lp2wsk5r4_loop:
  s_cmp_lt_u32 s46, s18
  s_cbranch_scc0 .Lp2wsk5r4_store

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
  s_cbranch_scc1 .Lp2wsk5r4_eok
  s_mov_b32    s29, 0
  s_mov_b32    s47, 0
.Lp2wsk5r4_eok:
  s_mul_i32    s32, s29, s20
  s_mul_hi_u32 s33, s29, s20
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33              ; pair 0 (r0, r0+1)
  s_lshl_b32   s32, s19, 1
  s_add_u32    s10, s8,  s32              ; pair 1 (r0+2, r0+3)
  s_addc_u32   s11, s9,  0

  s_waitcnt vmcnt(0)                      ; x_f32 ready from L2!
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lp2wsk5r4_skw
)ASM";
    emit_ld_pair(26, 30, 8);
    emit_ld_pair(34, 38, 10);
    s += R"ASM(.Lp2wsk5r4_skw:
  ; Double-buffered LDS half: (slot & 1) * 576 -> eliminates 2nd s_barrier per expert!
  s_and_b32    s50, s46, 1
  s_mul_i32    s50, s50, 576
  v_add_nc_u32_e32 v56, s50, v55
)ASM";
    emit_pq4_2_fwht128_wave32(s, 48, 49, 50, 51, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
)ASM";
    emit_pq4_2_q8_store_lds(s, 48, 49, 50, 51, 56, 58, 42, 60);
    s += R"ASM(  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lp2wsk5r4_next

)ASM";
    emit_pq4_2_mul144(s, 8, 11, 9);
    s += R"ASM(  v_add_nc_u32_e32  v8, s50, v8
  v_lshlrev_b32_e32 v9, 5, v13
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9 offset:0
  ds_load_b128 v[20:23], v9 offset:16
  ds_load_b32  v24,      v8 offset:128

  s_mov_b32 s60, 0x0000ff00
  s_mov_b32 s61, 0x07070707
  s_mov_b32 s62, 0x01010101
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_2_q8_row32_pair(s, 26, 30, 1, 34, 38, 2, 16, 7, 1152, 58);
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
  v_fmac_f32_e32 v42, s47, v1
  v_fmac_f32_e32 v43, s47, v32
  v_fmac_f32_e32 v44, s47, v2
  v_fmac_f32_e32 v45, s47, v33

.Lp2wsk5r4_next:
  s_add_u32 s46, s46, 1
  s_branch  .Lp2wsk5r4_loop

.Lp2wsk5r4_store:
  s_cmp_ge_u32 s28, s16
  s_cbranch_scc1 .Lp2wsk5r4_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lp2wsk5r4_exit
  v_mov_b32_e32 v14, 0
  global_store_b128 v14, v[42:45], s[30:31]
.Lp2wsk5r4_exit:
  s_endpgm
.end_kernel
)ASM";
}


inline void append_pq4_2_kernels(std::string & s, bool is_gfx12 = false) {
    append_get_rows_pq4_2_f32(s);
    append_mul_mat_w32_pq4_2_q8_r2(s, is_gfx12);
    append_mul_mat_w32_pq4_2_q8_r4_nt(s, is_gfx12);
    append_mul_mat_w32_pq4_2_q8_r2_w1(s, is_gfx12);
    append_hc_down_inject_silu_pq4_2_q8_r2_w1(s, is_gfx12);
    append_hc_down_inject_silu_pq4_2_q8_sk4(s, is_gfx12);
    append_mul_mat_id_wsum_pq4_2_k512_r8_lds(s, is_gfx12);
    append_mul_mat_id_wsum_pq4_2_k512_r4_lds(s, is_gfx12);
    append_mul_mat_qkv3_pq4_2_q8_r2(s, is_gfx12);
    append_mul_mat_qkv4_pq4_2_q8_r2(s, is_gfx12);
    append_mul_mat_qkv4_pq4_2_q8_r4_nt(s, is_gfx12);
    append_mul_mat_glu_pq4_2_q8(s, is_gfx12);
    append_mul_mat_vec1_pq4_2_q8(s, is_gfx12);
    append_mul_mat_w32_pq4_2_k512_r4_lds(s, is_gfx12);
    append_hc_up_gate_mean_pq4_2_q8(s, is_gfx12);
    append_hc_up_gate_mean_pq4_2_q8_q8out(s, is_gfx12);
    append_hc_up_gate_mean_pq4_2_q8_q8out_gx64(s, is_gfx12);
    append_mul_mat_id_w32_pq4_2_q8_r2(s, is_gfx12);
    append_mul_mat_id_glu_w32_pq4_2_q8_bias_se_r2(s, is_gfx12);
    append_mul_mat_id_glu_w32_pq4_2_q8_r2x2(s, is_gfx12);
    append_mul_mat_id_w32_pq4_2_k512_r8_lds(s, is_gfx12);
    append_mul_mat_w32_pq4_2_q8_m8(s, is_gfx12);
    append_mul_mat_qkv4_pq4_2_q8_m8(s, is_gfx12);
    append_mul_mat_id_t8_pq4_2_q8(s, is_gfx12);
    append_mul_mat_id_t8_glu_pq4_2_q8(s, is_gfx12);
    append_mul_mat_id_t8_wsum_pq4_2_q8(s, is_gfx12);
    append_mul_mat_id_t8_wsum_pq4_2_k512_q8(s, is_gfx12);
    append_mul_mat_w32_pq4_2_q8_m16(s, is_gfx12);
    append_mul_mat_id_t16_pq4_2_q8(s, is_gfx12);
    append_mul_mat_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_64x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_32x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_64x64_pq4_2_iu8(s, is_gfx12);
    append_hc_up_pre_wmma_128x64_pq4_2_iu8(s, is_gfx12, false);
    append_hc_up_pre_wmma_128x64_pq4_2_iu8(s, is_gfx12, true);
    append_mul_mat_wmma_128x128_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_128x128_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_qkv4_wmma_64x128_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_wsum_wmma_128x128_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_wmma_64x128_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_q8_wmma_128x32_pq4_2_iu8(s, is_gfx12);
    append_mul_mat_id_glu_q8_wmma_128x64_pq4_2_iu8(s, is_gfx12);
    if (!is_gfx12) {
        append_mul_mat_id_wsum_wmma_256x32_pq4_2_iu8(s);
    }
}

} // namespace ggml_kiln
