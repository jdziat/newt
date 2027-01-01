#pragma once

// Native GFX11 (RDNA3/3.5, Wave32) WMMA (v_wmma_f32_16x16x16_f16) Chunkwise WY Gated DeltaNet
// (S_v = 128, C = 64, scalar gate g, F32 state recurrence M & exact F32 T = (I+A)^-1):
//   Forward (3 kernels, sharing ka_gdn_wy_t with GFX9):
//     1. gdn_wy_prep_d128_gfx11  : grid = { n_chunks, H, B }, WG=128 (26.6 KiB LDS -> 2 WGs/CU)
//     2. gdn_wy_recur_d128_gfx11 : grid = { 4, H, B },        WG=128 (23.6 KiB LDS -> 2 WGs/CU)
//     3. gdn_wy_out_d128_gfx11   : grid = { n_chunks, H, B }, WG=128 (18.9 KiB LDS -> 3 WGs/CU)

#include <cstdint>
#include <cstdio>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_lightning_indexer_wmma_t {
    uint64_t q_va;     // 0x00: F32 [n_embd, n_head, n_tokens, n_stream]
    uint64_t k_va;     // 0x08: F16 or F32 [n_embd, 1, n_kv, n_stream]
    uint64_t w_va;     // 0x10: F32 [n_head, n_tokens, 1, n_stream]
    uint64_t m_va;     // 0x18: F16 [n_kv, n_tokens, 1, nem3]
    uint64_t dst_va;   // 0x20: F32 [n_kv, n_tokens, 1, n_stream]
    uint32_t n_embd;   // 0x28: <= 128, multiple of 16
    uint32_t n_head;   // 0x2c
    uint32_t k_is_f16; // 0x30: 1 if k is F16, 0 if F32
    uint32_t nem3;     // 0x34
    uint32_t nbq1;     // 0x38
    uint32_t nbq2;     // 0x3c
    uint32_t nbq3;     // 0x40
    uint32_t nbk2;     // 0x44
    uint32_t nbk3;     // 0x48
    uint32_t nbw1;     // 0x4c
    uint32_t nbw3;     // 0x50
    uint32_t nbm1;     // 0x54
    uint32_t nbm3;     // 0x58
    uint32_t nbd1;     // 0x5c
    uint32_t nbd3;     // 0x60
    uint32_t n_kv;     // 0x64
    uint32_t n_tokens; // 0x68
    uint32_t pad0;     // 0x6c
};
static_assert(sizeof(ka_lightning_indexer_wmma_t) == 112, "ka_lightning_indexer_wmma_t size");

struct alignas(8) ka_gdn_wy_t {
    uint64_t q_va;               // 0x00
    uint64_t k_va;               // 0x08
    uint64_t v_va;               // 0x10
    uint64_t g_va;               // 0x18
    uint64_t beta_va;            // 0x20
    uint64_t st_va;              // 0x28
    uint64_t dst_va;             // 0x30
    uint64_t s_out_va;           // 0x38
    uint64_t G_va;               // 0x40: [n_chunks, H, B, 64] F32
    uint64_t W_va;               // 0x48: [n_chunks, H, B, 64, 128] F16/F32
    uint64_t U_va;               // 0x50: [n_chunks, H, B, 64, 128] F16/F32
    uint64_t Unew_va;            // 0x58: [n_chunks, H, B, 64, 64] F16 (P_va) or [64, 128] F32
    uint64_t S_all_va;           // 0x60: [n_chunks, H, B, 128, 128] F32 (0 in 2-kernel F16 mode)
    uint64_t T_va;               // 0x68: optional [n_chunks, H, B, 64, 64] F32 (0 if FWD only)
    uint64_t grad_out_va;        // 0x70
    uint64_t dU_va;              // 0x78
    uint64_t dS_all_va;          // 0x80
    uint32_t H;                  // 0x88
    uint32_t H_k;                // 0x8c
    uint32_t T;                  // 0x90
    uint32_t B;                  // 0x94
    uint32_t n_chunks;           // 0x98
    uint32_t rq3;                // 0x9c
    uint32_t rk3;                // 0xa0
    uint32_t flags;              // 0xa4
    float    scale;              // 0xa8
    uint32_t st_seq_stride_bytes;// 0xac
    uint32_t q_nb1;              // 0xb0
    uint32_t q_nb2;              // 0xb4
    uint32_t q_nb3;              // 0xb8
    uint32_t k_nb1;              // 0xbc
    uint32_t k_nb2;              // 0xc0
    uint32_t k_nb3;              // 0xc4
    uint32_t v_nb1;              // 0xc8
    uint32_t v_nb2;              // 0xcc
    uint32_t v_nb3;              // 0xd0
    uint32_t g_nb1;              // 0xd4
    uint32_t g_nb2;              // 0xd8
    uint32_t g_nb3;              // 0xdc
    uint32_t b_nb1;              // 0xe0
    uint32_t b_nb2;              // 0xe4
    uint32_t b_nb3;              // 0xe8
    uint32_t H_q;                // 0xec
    uint32_t pad[4];             // 0xf0..0xff
};
static_assert(sizeof(ka_gdn_wy_t) == 256, "ka_gdn_wy_t size");

static constexpr int GDN11_F16_STRIDE = 144; // 64*2 + 16 (16B aligned, 0 bank conflicts)

// Helper: advance 64-bit SGPR base by (h % H_mod)*nb1 + (b / r3)*nb3 (Wave32 GFX11)
static inline void emit_g11_adv_hb(std::string & out, const char * pfx, const char * tag,
                                   int s_base_lo, int s_h, int s_hmod, int s_b, int s_r3,
                                   int s_nb1, int s_nb3, int s_t0, int s_t1, int s_t2) {
    char buf[1280];
    std::snprintf(buf, sizeof(buf),
        "  s_mov_b32 s%d, s%d\n"
        ".L%s_%s_mh:\n  s_cmp_lt_u32 s%d, s%d\n  s_cbranch_scc1 .L%s_%s_mhok\n"
        "  s_sub_u32 s%d, s%d, s%d\n  s_branch .L%s_%s_mh\n"
        ".L%s_%s_mhok:\n"
        "  s_mul_i32 s%d, s%d, s%d\n  s_mul_hi_u32 s%d, s%d, s%d\n"
        "  s_add_u32 s%d, s%d, s%d\n  s_addc_u32 s%d, s%d, s%d\n"
        "  s_mov_b32 s%d, 0\n  s_mov_b32 s%d, s%d\n"
        ".L%s_%s_db:\n  s_cmp_lt_u32 s%d, s%d\n  s_cbranch_scc1 .L%s_%s_dbok\n"
        "  s_sub_u32 s%d, s%d, s%d\n  s_add_u32 s%d, s%d, 1\n  s_branch .L%s_%s_db\n"
        ".L%s_%s_dbok:\n"
        "  s_mul_i32 s%d, s%d, s%d\n  s_mul_hi_u32 s%d, s%d, s%d\n"
        "  s_add_u32 s%d, s%d, s%d\n  s_addc_u32 s%d, s%d, s%d\n",
        s_t0, s_h, pfx, tag, s_t0, s_hmod, pfx, tag, s_t0, s_t0, s_hmod, pfx, tag, pfx, tag,
        s_t1, s_t0, s_nb1, s_t2, s_t0, s_nb1,
        s_base_lo, s_base_lo, s_t1, s_base_lo + 1, s_base_lo + 1, s_t2,
        s_t0, s_t1, s_b, pfx, tag, s_t1, s_r3, pfx, tag, s_t1, s_t1, s_r3, s_t0, s_t0, pfx, tag, pfx, tag,
        s_t1, s_t0, s_nb3, s_t2, s_t0, s_nb3,
        s_base_lo, s_base_lo, s_t1, s_base_lo + 1, s_base_lo + 1, s_t2);
    out += buf;
}

// Helper: load [64, 64] F32 from global memory into LDS[lds_off] as F16 (stride 144 B = 9216 B),
// optionally multiplying row r by F32 scalar at LDS[row_scale_off + r*4], optionally transposing!
// Thread geometry (WG=128):
//   v_rb = tid >> 3 (0..15), v_cb = (tid & 7)*8 (0,8..56)
//   v_wrm = v_rb*144 + v_cb*2, v_wtr = v_cb*144 + v_rb*2
// Uses scratch VGPRs v[vs..vs+15] (and optional v[vs_hi..vs_hi+7] for 2-pass pipelined loads), SGPR s_ex.
static inline void emit_g11_load_64x64_f16(std::string & out, const char * pfx, const char * tag,
                                           int s_base_lo, int s_nb2, int s_t0, int s_T,
                                           int col_off_elems, int lds_off, int row_scale_off,
                                           bool transpose,
                                           int v_rb, int v_cb, int v_wrm, int v_wtr,
                                           int vs, int s_ex, int vs_hi = -1, bool use_slc = false) {
    char buf[3072];
    const char * slc_s = use_slc ? " slc" : "";
    // Fast path when all 64 rows are in-bounds (s_t0 + 64 <= s_T) and 16*s_nb2 fits in u32:
    // Eliminates 32x v_mov 0, 4x saveexec/branches, 3x 64-bit multiplies, and overlaps row_scale LDS load!
    std::snprintf(buf, sizeof(buf),
        "  s_add_u32 s%d, s%d, 64\n"
        "  s_cmp_le_u32 s%d, s%d\n"
        "  s_cbranch_scc0 .L%s_%s_slow\n"
        "  s_cmp_lt_u32 s%d, 0x10000000\n"
        "  s_cbranch_scc0 .L%s_%s_slow\n"
        "  v_add_nc_u32_e32 v%d, s%d, v%d\n"
        "  v_mul_lo_u32  v%d, v%d, s%d\n"
        "  v_mul_hi_u32  v%d, v%d, s%d\n"
        "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
        "  v_add_co_ci_u32_e32 v%d, vcc_lo, s%d, v%d, vcc_lo\n"
        "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
        "  v_add_co_u32  v%d, vcc_lo, v%d, v%d\n"
        "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n"
        "  s_lshl_b32 s%d, s%d, 4\n",
        s_ex, s_t0, s_ex, s_T, pfx, tag,
        s_nb2, pfx, tag,
        vs + 14, s_t0, v_rb,
        vs + 12, vs + 14, s_nb2,
        vs + 13, vs + 14, s_nb2,
        vs + 12, s_base_lo, vs + 12,
        vs + 13, s_base_lo + 1, vs + 13,
        vs + 14, v_cb,
        vs + 12, vs + 12, vs + 14,
        vs + 13, vs + 13,
        s_ex, s_nb2);
    out += buf;
    if (row_scale_off >= 0) {
        std::snprintf(buf, sizeof(buf), "  v_lshlrev_b32_e32 v%d, 2, v%d\n", vs + 14, v_rb);
        out += buf;
    }
    auto emit_scale_cvt_st = [&](int vsrc, int p) {
        if (row_scale_off >= 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n",
                vsrc+0, vsrc+0, vs+15, vsrc+1, vsrc+1, vs+15, vsrc+2, vsrc+2, vs+15, vsrc+3, vsrc+3, vs+15,
                vsrc+4, vsrc+4, vs+15, vsrc+5, vsrc+5, vs+15, vsrc+6, vsrc+6, vs+15, vsrc+7, vsrc+7, vs+15);
            out += buf;
        }
        std::snprintf(buf, sizeof(buf),
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n",
            vs+8, vsrc+0, vsrc+1, vs+9, vsrc+2, vsrc+3, vs+10, vsrc+4, vsrc+5, vs+11, vsrc+6, vsrc+7);
        out += buf;
        if (!transpose) {
            std::snprintf(buf, sizeof(buf),
                "  ds_store_b128 v%d, v[%d:%d] offset:%d\n",
                v_wrm, vs + 8, vs + 11, lds_off + p * 16 * GDN11_F16_STRIDE);
            out += buf;
        } else {
            for (int w = 0; w < 4; ++w) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_store_b16        v%d, v%d offset:%d\n"
                    "  ds_store_b16_d16_hi v%d, v%d offset:%d\n",
                    v_wtr, vs + 8 + w, lds_off + p * 32 + (w * 2) * GDN11_F16_STRIDE,
                    v_wtr, vs + 8 + w, lds_off + p * 32 + (w * 2 + 1) * GDN11_F16_STRIDE);
                out += buf;
            }
        }
    };
    if (vs_hi >= 0) {
        // 2-pass pipelined batches: 4x global_load_b128 in flight at once, p0 cvt+store hidden behind p1 DRAM!
        for (int grp = 0; grp < 2; ++grp) {
            const int p0 = grp * 2;
            const int p1 = grp * 2 + 1;
            std::snprintf(buf, sizeof(buf),
                "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
                "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
                "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
                "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n"
                "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
                "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n",
                vs+0,    vs+3,    vs+12, vs+13, col_off_elems * 4,      slc_s,
                vs+4,    vs+7,    vs+12, vs+13, col_off_elems * 4 + 16, slc_s,
                vs+12,   s_ex,    vs+12,
                vs+13,   vs+13,
                vs_hi+0, vs_hi+3, vs+12, vs+13, col_off_elems * 4,      slc_s,
                vs_hi+4, vs_hi+7, vs+12, vs+13, col_off_elems * 4 + 16, slc_s);
            out += buf;
            if (grp == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
                    "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n",
                    vs + 12, s_ex, vs + 12, vs + 13, vs + 13);
                out += buf;
            }
            if (row_scale_off >= 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b32 v%d, v%d offset:%d\n"
                    "  s_waitcnt vmcnt(2) lgkmcnt(0)\n",
                    vs + 15, vs + 14, row_scale_off + p0 * 64);
                out += buf;
            } else {
                out += "  s_waitcnt vmcnt(2)\n";
            }
            emit_scale_cvt_st(vs, p0);
            if (row_scale_off >= 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b32 v%d, v%d offset:%d\n"
                    "  s_waitcnt vmcnt(0) lgkmcnt(0)\n",
                    vs + 15, vs + 14, row_scale_off + p1 * 64);
                out += buf;
            } else {
                out += "  s_waitcnt vmcnt(0)\n";
            }
            emit_scale_cvt_st(vs_hi, p1);
        }
    } else {
        for (int p = 0; p < 4; ++p) {
            std::string sc_load, adv_ptr;
            if (row_scale_off >= 0) {
                char tb[128];
                std::snprintf(tb, sizeof(tb),
                    "  ds_load_b32 v%d, v%d offset:%d\n",
                    vs + 15, vs + 14, row_scale_off + p * 64);
                sc_load = tb;
            }
            if (p < 3) {
                char ta[160];
                std::snprintf(ta, sizeof(ta),
                    "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
                    "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n",
                    vs + 12, s_ex, vs + 12, vs + 13, vs + 13);
                adv_ptr = ta;
            }
            std::snprintf(buf, sizeof(buf),
                "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
                "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
                "%s%s"
                "  s_waitcnt vmcnt(0)%s\n",
                vs+0, vs+3, vs+12, vs+13, col_off_elems * 4, slc_s,
                vs+4, vs+7, vs+12, vs+13, col_off_elems * 4 + 16, slc_s,
                sc_load.c_str(), adv_ptr.c_str(),
                (row_scale_off >= 0) ? " lgkmcnt(0)" : "");
            out += buf;
            emit_scale_cvt_st(vs, p);
        }
    }
    std::snprintf(buf, sizeof(buf),
        "  s_branch .L%s_%s_done\n.L%s_%s_slow:\n", pfx, tag, pfx, tag);
    out += buf;

    for (int p = 0; p < 4; ++p) {
        std::string sc_load, sc_mul;
        if (row_scale_off >= 0) {
            char tb[256];
            std::snprintf(tb, sizeof(tb),
                "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
                "  ds_load_b32 v%d, v%d offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                vs + 15, vs + 12, vs + 15, vs + 15, row_scale_off);
            sc_load = tb;
            char tm[512];
            std::snprintf(tm, sizeof(tm),
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n",
                vs+0, vs+0, vs+15, vs+1, vs+1, vs+15, vs+2, vs+2, vs+15, vs+3, vs+3, vs+15,
                vs+4, vs+4, vs+15, vs+5, vs+5, vs+15, vs+6, vs+6, vs+15, vs+7, vs+7, vs+15);
            sc_mul = tm;
        }
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v%d, %d, v%d\n"
            "  v_add_nc_u32_e32 v%d, s%d, v%d\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s%d, v%d\n"
            "  s_and_saveexec_b32 s%d, vcc_lo\n"
            "  s_cbranch_execz .L%s_%s_p%d\n"
            "  v_mul_lo_u32  v%d, v%d, s%d\n"
            "  v_mul_hi_u32  v%d, v%d, s%d\n"
            "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
            "  v_add_co_ci_u32_e32 v%d, vcc_lo, s%d, v%d, vcc_lo\n"
            "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
            "  v_add_co_u32  v%d, vcc_lo, v%d, v%d\n"
            "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
            ".L%s_%s_p%d:\n"
            "  s_mov_b32 exec_lo, s%d\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s%s"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n",
            vs+0, vs+1, vs+2, vs+3, vs+4, vs+5, vs+6, vs+7,
            vs+12, p * 16, v_rb,
            vs+13, s_t0, vs+12,
            s_T, vs+13,
            s_ex, pfx, tag, p,
            vs+14, vs+13, s_nb2, vs+15, vs+13, s_nb2,
            vs+14, s_base_lo, vs+14, vs+15, s_base_lo + 1, vs+15,
            vs+13, v_cb,
            vs+14, vs+14, vs+13, vs+15, vs+15,
            vs+0, vs+3, vs+14, vs+15, col_off_elems * 4, slc_s,
            vs+4, vs+7, vs+14, vs+15, col_off_elems * 4 + 16, slc_s,
            pfx, tag, p, s_ex,
            sc_load.c_str(), sc_mul.c_str(),
            vs+8, vs+0, vs+1, vs+9, vs+2, vs+3, vs+10, vs+4, vs+5, vs+11, vs+6, vs+7);
        out += buf;
        if (!transpose) {
            std::snprintf(buf, sizeof(buf),
                "  ds_store_b128 v%d, v[%d:%d] offset:%d\n",
                v_wrm, vs + 8, vs + 11, lds_off + p * 16 * GDN11_F16_STRIDE);
            out += buf;
        } else {
            for (int w = 0; w < 4; ++w) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_store_b16        v%d, v%d offset:%d\n"
                    "  ds_store_b16_d16_hi v%d, v%d offset:%d\n",
                    v_wtr, vs + 8 + w, lds_off + p * 32 + (w * 2) * GDN11_F16_STRIDE,
                    v_wtr, vs + 8 + w, lds_off + p * 32 + (w * 2 + 1) * GDN11_F16_STRIDE);
                out += buf;
            }
        }
    }
    std::snprintf(buf, sizeof(buf), ".L%s_%s_done:\n", pfx, tag);
    out += buf;
}

// Helper: 64x64 WMMA C += A @ B^T (A[64,64] at a_off, B[64,64] at b_off, stride 144 B).
// WG=128 (4 waves): wave w owns 16 rows x 64 cols (4 tiles = 32 VGPRs at acc_base..acc_base+31).
// Uses operand VGPRs v[op_a..op_a+7], v[op_b..op_b+7], and optional ping-pong v[op_b2..op_b2+7].
static inline void emit_g11_wmma_64x64(std::string & out, int acc_base,
                                       int v_ard, int a_off, int v_brd, int b_off,
                                       int op_a, int op_b, int op_b2 = -1) {
    for (int kk = 0; kk < 4; ++kk) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
            "  ds_load_b128 v[%d:%d], v%d offset:%d\n",
            op_a, op_a + 3, v_ard, a_off + kk * 32,
            op_a + 4, op_a + 7, v_ard, a_off + kk * 32 + 16);
        out += buf;
        if (op_b2 >= 0) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                op_b, op_b + 3, v_brd, b_off + kk * 32,
                op_b + 4, op_b + 7, v_brd, b_off + kk * 32 + 16);
            out += buf;
            for (int ct = 0; ct < 4; ++ct) {
                const int acc = acc_base + ct * 8;
                const int cur_b = (ct & 1) ? op_b2 : op_b;
                const int nxt_b = (ct & 1) ? op_b : op_b2;
                if (ct < 3) {
                    std::snprintf(buf, sizeof(buf),
                        "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
                        "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  s_waitcnt lgkmcnt(0)\n",
                        nxt_b, nxt_b + 3, v_brd, b_off + (ct + 1) * 2304 + kk * 32,
                        nxt_b + 4, nxt_b + 7, v_brd, b_off + (ct + 1) * 2304 + kk * 32 + 16,
                        acc, acc + 7, op_a, op_a + 7, cur_b, cur_b + 7, acc, acc + 7);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n",
                        acc, acc + 7, op_a, op_a + 7, cur_b, cur_b + 7, acc, acc + 7);
                }
                out += buf;
            }
        } else {
            for (int ct = 0; ct < 4; ++ct) {
                const int acc = acc_base + ct * 8;
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
                    "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n",
                    op_b, op_b + 3, v_brd, b_off + ct * 2304 + kk * 32,
                    op_b + 4, op_b + 7, v_brd, b_off + ct * 2304 + kk * 32 + 16,
                    acc, acc + 7, op_a, op_a + 7, op_b, op_b + 7, acc, acc + 7);
                out += buf;
            }
        }
    }
}

// =============================================================================
// 1. gdn_wy_prep_d128_gfx11: grid = { n_chunks, H, B }, WG = 128, LDS = 26624 B
// =============================================================================
static inline void emit_gdn_wy_prep_d128_gfx11(std::string & out) {
    constexpr int TILE_OFF  = 16384; // [64,64] F16 stride 144 B (9216 B)
    constexpr int G_OFF     = 25600; // 256 B
    constexpr int BETA_OFF  = 25856; // 256 B
    constexpr int BEG_OFF   = 26112; // 256 B
    constexpr int ROWA_OFF  = 26368; // 256 B
    constexpr int LDS_BYTES = 26624; // < 32 KiB -> 2 WGs/CU
    char buf[4096];

    std::snprintf(buf, sizeof(buf),
        "\n.kernel gdn_wy_prep_d128_gfx11\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 96\n"
        "  .sgprs 72\n"
        "  .lds %d\n"
        "  .kernarg_size 256\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 256\n\n"
        "  v_mov_b32_e32 v48, v0                 ; tid (0..127)\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x08    ; k_va[8:9], v_va[10:11]\n"
        "  s_load_b128 s[12:15], s[0:1], 0x18    ; g_va[12:13], beta_va[14:15]\n"
        "  s_load_b128 s[16:19], s[0:1], 0x40    ; G_va[16:17], W_va[18:19]\n"
        "  s_load_b128 s[20:23], s[0:1], 0x50    ; U_va[20:21], Unew_va[22:23]\n"
        "  s_load_b64  s[24:25], s[0:1], 0x68    ; T_va[24:25]\n"
        "  s_load_b128 s[28:31], s[0:1], 0x88    ; H(28), H_k(29), T(30), B(31)\n"
        "  s_load_b128 s[32:35], s[0:1], 0x98    ; n_chunks(32), rq3(33), rk3(34), flags(35)\n"
        "  s_load_b128 s[36:39], s[0:1], 0xbc    ; k_nb1(36), k_nb2(37), k_nb3(38), v_nb1(39)\n"
        "  s_load_b128 s[40:43], s[0:1], 0xcc    ; v_nb2(40), v_nb3(41), g_nb1(42), g_nb2(43)\n"
        "  s_load_b128 s[44:47], s[0:1], 0xdc    ; g_nb3(44), b_nb1(45), b_nb2(46), b_nb3(47)\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  ; Diagonal head swizzle h = (h + c) & (H-1) when H is power-of-2:\n"
        "  ; breaks 32-way 16KB-stride DRAM/L2 bank conflict across chunks of the same head!\n"
        "  s_sub_u32 s64, s28, 1\n"
        "  s_and_b32 s65, s28, s64\n"
        "  s_cmp_eq_u32 s65, 0\n"
        "  s_cbranch_scc0 .Lwyp11_nohswiz\n"
        "  s_add_u32 s3, s3, s2\n"
        "  s_and_b32 s3, s3, s64\n"
        ".Lwyp11_nohswiz:\n"
        "  s_lshl_b32 s53, s2, 6                 ; t0 = c * 64\n"
        "  s_mul_i32 s55, s4, s28\n  s_add_u32 s55, s55, s3\n  s_mul_i32 s55, s55, s32\n  s_add_u32 s55, s55, s2\n"
        "  s_lshl_b32 s64, s55, 8\n   s_lshr_b32 s65, s55, 24\n"
        "  s_add_u32 s16, s16, s64\n  s_addc_u32 s17, s17, s65\n"
        "  s_lshl_b32 s64, s55, 15\n  s_lshr_b32 s65, s55, 17\n"
        "  s_add_u32 s18, s18, s64\n  s_addc_u32 s19, s19, s65\n"
        "  s_add_u32 s20, s20, s64\n  s_addc_u32 s21, s21, s65\n",
        LDS_BYTES);
    out += buf;

    emit_g11_adv_hb(out, "wyp11", "k", 8, 3, 29, 4, 34, 36, 38, 64, 65, 66);
    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32 s64, s3, s39\n  s_mul_hi_u32 s65, s3, s39\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_mul_i32 s64, s4, s41\n  s_mul_hi_u32 s65, s4, s41\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_mul_i32 s64, s3, s42\n  s_mul_hi_u32 s65, s3, s42\n  s_add_u32 s12, s12, s64\n  s_addc_u32 s13, s13, s65\n"
        "  s_mul_i32 s64, s4, s44\n  s_mul_hi_u32 s65, s4, s44\n  s_add_u32 s12, s12, s64\n  s_addc_u32 s13, s13, s65\n"
        "  s_mul_i32 s64, s3, s45\n  s_mul_hi_u32 s65, s3, s45\n  s_add_u32 s14, s14, s64\n  s_addc_u32 s15, s15, s65\n"
        "  s_mul_i32 s64, s4, s47\n  s_mul_hi_u32 s65, s4, s47\n  s_add_u32 s14, s14, s64\n  s_addc_u32 s15, s15, s65\n\n"
        "  ; Thread geometry\n"
        "  s_mov_b32         s63, %d\n"
        "  v_lshrrev_b32_e32 v49, 5, v48         ; wave (0..3)\n"
        "  v_and_b32_e32     v50, 31, v48        ; lane (0..31)\n"
        "  v_and_b32_e32     v51, 15, v50        ; lane16\n"
        "  v_bfe_u32         v52, v50, 4, 1      ; half\n"
        "  v_lshlrev_b32_e32 v59, 4, v49\n"
        "  v_add_nc_u32_e32  v53, v59, v51\n"
        "  v_mul_lo_u32      v53, v53, s63       ; a_rd = (wave*16 + lane16) * 144\n"
        "  v_mul_lo_u32      v54, v51, s63       ; b_rd = lane16 * 144\n"
        "  v_add_nc_u32_e32  v59, v59, v52       ; w_row0 = wave*16 + half\n"
        "  v_lshrrev_b32_e32 v55, 3, v48         ; r_base (0..15)\n"
        "  v_and_b32_e32     v56, 7, v48\n"
        "  v_lshlrev_b32_e32 v56, 3, v56         ; c_base (0,8..56)\n"
        "  v_mul_lo_u32      v57, v55, s63\n"
        "  v_lshlrev_b32_e32 v60, 1, v56\n"
        "  v_add_nc_u32_e32  v57, v57, v60       ; ld_wr_rm\n"
        "  v_mul_lo_u32      v58, v56, s63\n"
        "  v_lshlrev_b32_e32 v60, 1, v55\n"
        "  v_add_nc_u32_e32  v58, v58, v60       ; ld_wr_tr\n\n"
        "  ; Step 1: Threads 0..63 load g, beta and compute inclusive prefix sum G[0..63]\n"
        "  v_mov_b32_e32 v32, 0\n  v_mov_b32_e32 v33, 0\n"
        "  v_lshlrev_b32_e32 v35, 2, v48\n"
        "  v_cmp_gt_u32_e32 vcc_lo, 64, v48\n"
        "  s_mov_b32 s60, vcc_lo                 ; mask_lt64\n"
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwyp11_gb_ld0\n"
        "  v_add_nc_u32_e32 v34, s53, v48\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s30, v34\n"
        "  s_and_saveexec_b32 s62, vcc_lo\n"
        "  s_cbranch_execz .Lwyp11_gb_ld1\n"
        "  v_mul_lo_u32 v44, v34, s43\n  v_mul_hi_u32 v45, v34, s43\n"
        "  v_add_co_u32 v44, vcc_lo, s12, v44\n  v_add_co_ci_u32_e32 v45, vcc_lo, s13, v45, vcc_lo\n"
        "  global_load_b32 v32, v[44:45], off\n"
        "  v_mul_lo_u32 v44, v34, s46\n  v_mul_hi_u32 v45, v34, s46\n"
        "  v_add_co_u32 v44, vcc_lo, s14, v44\n  v_add_co_ci_u32_e32 v45, vcc_lo, s15, v45, vcc_lo\n"
        "  global_load_b32 v33, v[44:45], off\n"
        "  s_waitcnt vmcnt(0)\n"
        ".Lwyp11_gb_ld1:\n  s_mov_b32 exec_lo, s62\n"
        "  ds_store_b32 v35, v32 offset:%d\n"
        "  ds_store_b32 v35, v33 offset:%d\n"
        ".Lwyp11_gb_ld0:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n",
        GDN11_F16_STRIDE, G_OFF, BETA_OFF);
    out += buf;

    for (int step = 1; step <= 32; step *= 2) {
        std::snprintf(buf, sizeof(buf),
            "  s_and_saveexec_b32 s61, s60\n"
            "  v_cmp_le_u32_e32 vcc_lo, %d, v48\n"
            "  s_and_saveexec_b32 s62, vcc_lo\n"
            "  s_cbranch_execz .Lwyp11_ps_%d\n"
            "  v_subrev_nc_u32_e32 v36, %d, v48\n  v_lshlrev_b32_e32 v36, 2, v36\n"
            "  ds_load_b32 v37, v36 offset:%d\n  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v32, v32, v37\n"
            ".Lwyp11_ps_%d:\n  s_mov_b32 exec_lo, s62\n"
            "  s_mov_b32 exec_lo, s61\n"
            "  s_barrier\n"
            "  s_and_saveexec_b32 s61, s60\n"
            "  ds_store_b32 v35, v32 offset:%d\n"
            "  s_mov_b32 exec_lo, s61\n"
            "  s_waitcnt lgkmcnt(0)\n  s_barrier\n",
            step, step, step, G_OFF, step, G_OFF);
        out += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwyp11_gfin\n"
        "  global_store_b32 v35, v32, s[16:17]\n"
        "  v_mul_f32_e32 v36, 0x3fb8aa3b, v32\n"
        "  v_exp_f32_e32 v36, v36\n"
        "  v_mul_f32_e32 v36, v33, v36\n"
        "  ds_store_b32 v35, v36 offset:%d\n"
        ".Lwyp11_gfin:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n",
        BEG_OFF);
    out += buf;

    // Step 2: A = K @ K^T -> v[0:31] (2 halves of 64 cols)
    for (int i = 0; i < 32; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }
    for (int half = 0; half < 2; ++half) {
        emit_g11_load_64x64_f16(out, "wyp11", half ? "k1" : "k0", 8, 37, 53, 30,
                                half * 64, TILE_OFF, -1, false,
                                55, 56, 57, 58, 80, 61);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        emit_g11_wmma_64x64(out, 0, 53, TILE_OFF, 54, TILE_OFF, 64, 72);
        out += "  s_barrier\n";
    }

    // Step 3: Scale strictly lower triangle (r > c) of A -> A_lds[0..16383] (stride 256 B)
    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v80, %d, v59\n"
            "  v_lshlrev_b32_e32 v81, 2, v80\n"
            "  ds_load_b32 v82, v81 offset:%d\n"
            "  ds_load_b32 v83, v81 offset:%d\n"
            "  v_lshlrev_b32_e32 v84, 8, v80\n"
            "  v_lshlrev_b32_e32 v85, 2, v51\n"
            "  v_add_nc_u32_e32  v84, v84, v85\n"
            "  s_waitcnt lgkmcnt(0)\n",
            r * 2, G_OFF, BETA_OFF);
        out += buf;
        for (int ct = 0; ct < 4; ++ct) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b32 v86, v85 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_sub_f32_e32 v86, v82, v86\n"
                "  v_mul_f32_e32 v86, 0x3fb8aa3b, v86\n"
                "  v_exp_f32_e32 v86, v86\n"
                "  v_mul_f32_e32 v86, v83, v86\n"
                "  v_mul_f32_e32 v86, v%d, v86\n"
                "  v_add_nc_u32_e32 v87, %d, v51\n"
                "  v_cmp_gt_u32_e32 vcc_lo, v80, v87\n"
                "  v_mov_b32_e32 v88, 0\n"
                "  v_cndmask_b32_e32 v86, v88, v86, vcc_lo\n"
                "  ds_store_b32 v84, v86 offset:%d\n",
                G_OFF + ct * 64, ct * 8 + r, ct * 16, ct * 64);
            out += buf;
        }
    }
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n";

    // Step 4: Exact F32 lower-triangular inversion T = (I + A)^-1 in-place in LDS[0..16383]
    // All 4 waves execute the outer loop so s_barrier is 100% uniform on Wave32!
    std::snprintf(buf, sizeof(buf),
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwyp11_inv0\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v48\n"
        "  v_mov_b32_e32 v80, 0\n  v_mov_b32_e32 v81, 0x3f800000\n"
        "  v_cndmask_b32_e32 v80, v80, v81, vcc_lo\n"
        "  ds_store_b32 v35, v80 offset:0\n"
        ".Lwyp11_inv0:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n"
        "  s_mov_b32 s66, 1\n"
        ".Lwyp11_inv_rlp:\n"
        "  s_cmp_lt_u32 s66, 64\n  s_cbranch_scc0 .Lwyp11_inv_dn\n"
        "  s_lshl_b32 s67, s66, 8\n"
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwyp11_inv_cp\n"
        "  v_add_nc_u32_e32 v82, s67, v35\n"
        "  ds_load_b32 v83, v82 offset:0\n  s_waitcnt lgkmcnt(0)\n"
        "  ds_store_b32 v35, v83 offset:%d\n"
        ".Lwyp11_inv_cp:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n"
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwyp11_inv_st\n"
        "  v_mov_b32_e32 v84, 0\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s66, v48\n"
        "  s_and_saveexec_b32 s62, vcc_lo\n"
        "  s_cbranch_execz .Lwyp11_inv_mdn\n"
        "  s_mov_b32 s68, 0\n"
        ".Lwyp11_inv_mlp:\n"
        "  s_cmp_lt_u32 s68, s66\n  s_cbranch_scc0 .Lwyp11_inv_mdn\n"
        "  s_lshl_b32 s69, s68, 2\n  v_mov_b32_e32 v85, s69\n"
        "  ds_load_b32 v86, v85 offset:%d\n"
        "  s_lshl_b32 s69, s68, 8\n  v_add_nc_u32_e32 v85, s69, v35\n"
        "  ds_load_b32 v87, v85 offset:0\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_xor_b32_e32 v86, 0x80000000, v86\n"
        "  v_fmac_f32_e32 v84, v86, v87\n"
        "  s_add_u32 s68, s68, 1\n  s_branch .Lwyp11_inv_mlp\n"
        ".Lwyp11_inv_mdn:\n  s_mov_b32 exec_lo, s62\n"
        "  v_cmp_eq_u32_e32 vcc_lo, s66, v48\n"
        "  v_mov_b32_e32 v81, 0x3f800000\n"
        "  v_cndmask_b32_e32 v84, v84, v81, vcc_lo\n"
        "  ds_store_b32 v82, v84 offset:0\n"
        ".Lwyp11_inv_st:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n"
        "  s_add_u32 s66, s66, 1\n  s_branch .Lwyp11_inv_rlp\n"
        ".Lwyp11_inv_dn:\n\n",
        ROWA_OFF, ROWA_OFF);
    out += buf;

    // Step 4B: Convert T_f32 (0..16383, stride 256B) -> T_f16 (0..9215, stride 144B) via v[0:31]
    out += "  v_lshlrev_b32_e32 v80, 8, v55\n"
           "  v_lshlrev_b32_e32 v81, 2, v56\n"
           "  v_add_nc_u32_e32  v80, v80, v81\n";
    for (int p = 0; p < 4; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  ds_load_b128 v[%d:%d], v80 offset:%d\n"
            "  ds_load_b128 v[%d:%d], v80 offset:%d\n",
            p * 8, p * 8 + 3, p * 4096, p * 8 + 4, p * 8 + 7, p * 4096 + 16);
        out += buf;
    }
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
    for (int p = 0; p < 4; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  v_cvt_pkrtz_f16_f32_e32 v82, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v83, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v84, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v85, v%d, v%d\n"
            "  ds_store_b128 v57, v[82:85] offset:%d\n",
            p*8+0, p*8+1, p*8+2, p*8+3, p*8+4, p*8+5, p*8+6, p*8+7,
            p * 16 * GDN11_F16_STRIDE);
        out += buf;
    }
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n";

    // Helper lambda to store v[0:31] ([64, 64] F32) to W_va (s[18:19]) or U_va (s[20:21])
    auto emit_store_wu = [&](int s_dst_lo, int half) {
        out += "  v_lshlrev_b32_e32 v80, 9, v59\n"
               "  v_lshlrev_b32_e32 v81, 2, v51\n"
               "  v_add_nc_u32_e32  v80, v80, v81\n";
        for (int r = 0; r < 8; ++r) {
            if (r == 4) {
                out += "  v_add_nc_u32_e32  v80, 4096, v80\n";
            }
            for (int ct = 0; ct < 4; ++ct) {
                std::snprintf(buf, sizeof(buf),
                    "  global_store_b32 v80, v%d, s[%d:%d] offset:%d\n",
                    ct * 8 + r, s_dst_lo, s_dst_lo + 1, (r & 3) * 1024 + half * 256 + ct * 64);
                out += buf;
            }
        }
    };

    // Step 5A: W = T @ (b_eG * K) -> W_va (2 halves of 64 cols)
    for (int half = 0; half < 2; ++half) {
        emit_g11_load_64x64_f16(out, "wyp11", half ? "kt1" : "kt0", 8, 37, 53, 30,
                                half * 64, TILE_OFF, BEG_OFF, true,
                                55, 56, 57, 58, 80, 61);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        for (int i = 0; i < 32; ++i) {
            std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
            out += buf;
        }
        emit_g11_wmma_64x64(out, 0, 53, 0, 54, TILE_OFF, 64, 72);
        emit_store_wu(18, half);
        out += "  s_barrier\n";
    }

    // Step 5B: U = T @ (beta * V) -> U_va (2 halves of 64 cols)
    for (int half = 0; half < 2; ++half) {
        emit_g11_load_64x64_f16(out, "wyp11", half ? "vt1" : "vt0", 10, 40, 53, 30,
                                half * 64, TILE_OFF, BETA_OFF, true,
                                55, 56, 57, 58, 80, 61);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        for (int i = 0; i < 32; ++i) {
            std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
            out += buf;
        }
        emit_g11_wmma_64x64(out, 0, 53, 0, 54, TILE_OFF, 64, 72);
        emit_store_wu(20, half);
        if (half == 0) out += "  s_barrier\n";
    }
    out += "  s_endpgm\n.end_kernel\n\n";
}

// =============================================================================
// 2. gdn_wy_recur_d128_gfx11: grid = { 4, H, B }, WG = 128, LDS = 23552 B
//    M[j0..j0+31, 0..127] stays 100% resident in v[0:31] across all chunks!
// =============================================================================
static inline void emit_gdn_wy_recur_d128_gfx11(std::string & out) {
    constexpr int M_OFF     = 18432; // [32,64] F16 stride 144 B (4608 B)
    constexpr int KSC_OFF   = 23040; // 256 B
    constexpr int LDS_BYTES = 23552; // < 32 KiB -> 2 WGs/CU
    char buf[4096];

    std::snprintf(buf, sizeof(buf),
        "\n.kernel gdn_wy_recur_d128_gfx11\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 104\n"
        "  .sgprs 72\n"
        "  .lds %d\n"
        "  .kernarg_size 256\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 256\n\n"
        "  v_mov_b32_e32 v48, v0                 ; tid (0..127)\n"
        "  s_load_b64  s[8:9],   s[0:1], 0x08    ; k_va[8:9]\n"
        "  s_load_b64  s[10:11], s[0:1], 0x28    ; st_va[10:11]\n"
        "  s_load_b64  s[12:13], s[0:1], 0x38    ; s_out_va[12:13]\n"
        "  s_load_b128 s[16:19], s[0:1], 0x40    ; G_va[16:17], W_va[18:19]\n"
        "  s_load_b128 s[20:23], s[0:1], 0x50    ; U_va[20:21], Unew_va[22:23]\n"
        "  s_load_b64  s[24:25], s[0:1], 0x60    ; S_all_va[24:25]\n"
        "  s_load_b128 s[28:31], s[0:1], 0x88    ; H(28), H_k(29), T(30), B(31)\n"
        "  s_load_b128 s[32:35], s[0:1], 0x98    ; n_chunks(32), rq3(33), rk3(34), flags(35)\n"
        "  s_load_b32  s36,      s[0:1], 0xac    ; st_seq_stride_bytes(36)\n"
        "  s_load_b128 s[40:43], s[0:1], 0xbc    ; k_nb1(40), k_nb2(41), k_nb3(42), unused(43)\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  s_lshl_b32 s52, s2, 5                 ; j0 = j_tile * 32\n",
        LDS_BYTES);
    out += buf;

    emit_g11_adv_hb(out, "wyr11", "k", 8, 3, 29, 4, 34, 40, 42, 64, 65, 66);
    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32 s64, s4, s36\n  s_mul_hi_u32 s65, s4, s36\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_lshl_b32 s64, s3, 16\n  s_lshr_b32 s65, s3, 16\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_lshl_b32 s64, s52, 9\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, 0\n"
        "  s_mul_i32 s55, s4, s28\n  s_add_u32 s55, s55, s3\n"
        "  s_lshl_b32 s64, s55, 16\n  s_lshr_b32 s65, s55, 16\n  s_add_u32 s12, s12, s64\n  s_addc_u32 s13, s13, s65\n"
        "  s_lshl_b32 s64, s52, 9\n  s_add_u32 s12, s12, s64\n  s_addc_u32 s13, s13, 0\n"
        "  s_mul_i32 s55, s55, s32\n"
        "  s_lshl_b32 s64, s55, 8\n   s_lshr_b32 s65, s55, 24\n  s_add_u32 s16, s16, s64\n  s_addc_u32 s17, s17, s65\n"
        "  s_lshl_b32 s64, s55, 15\n  s_lshr_b32 s65, s55, 17\n  s_add_u32 s18, s18, s64\n  s_addc_u32 s19, s19, s65\n"
        "  s_add_u32 s20, s20, s64\n  s_addc_u32 s21, s21, s65\n"
        "  s_add_u32 s22, s22, s64\n  s_addc_u32 s23, s23, s65\n"
        "  s_lshl_b32 s64, s55, 16\n  s_lshr_b32 s65, s55, 16\n  s_add_u32 s24, s24, s64\n  s_addc_u32 s25, s25, s65\n"
        "  s_lshl_b32 s64, s52, 9\n  s_add_u32 s24, s24, s64\n  s_addc_u32 s25, s25, 0\n"
        "  s_lshl_b32 s64, s52, 2\n"
        "  s_add_u32 s20, s20, s64\n  s_addc_u32 s21, s21, 0\n"
        "  s_add_u32 s22, s22, s64\n  s_addc_u32 s23, s23, 0\n\n"
        "  ; Thread geometry\n"
        "  s_mov_b32         s63, %d\n"
        "  v_lshrrev_b32_e32 v49, 5, v48         ; wave (0..3)\n"
        "  v_and_b32_e32     v50, 31, v48        ; lane\n"
        "  v_and_b32_e32     v51, 15, v50        ; lane16\n"
        "  v_bfe_u32         v52, v50, 4, 1      ; half\n"
        "  v_lshrrev_b32_e32 v60, 1, v49         ; wj (0..1)\n"
        "  v_and_b32_e32     v61, 1, v49         ; wi (0..1)\n"
        "  v_readfirstlane_b32 s59, v61          ; s59 = wi (wave-uniform 0 or 1)\n"
        "  ; M global byte off for (j_local0, wi*64 + lane16): v53\n"
        "  v_lshlrev_b32_e32 v62, 4, v60\n  v_add_nc_u32_e32 v62, v62, v52 ; j_loc0 = wj*16 + half\n"
        "  v_lshlrev_b32_e32 v53, 9, v62         ; j_loc0 * 512\n"
        "  v_lshlrev_b32_e32 v63, 8, v61         ; wi * 256 (64*4)\n"
        "  v_add_nc_u32_e32  v53, v53, v63\n"
        "  v_lshlrev_b32_e32 v63, 2, v51         ; lane16 * 4\n"
        "  v_add_nc_u32_e32  v53, v53, v63       ; m_glob_off0\n"
        "  ; M_lds wr off for own wi half: M_OFF + j_loc0*144 + lane16*2 -> v54\n"
        "  v_mul_lo_u32      v54, v62, s63\n"
        "  v_lshlrev_b32_e32 v63, 1, v51\n"
        "  v_add_nc_u32_e32  v54, v54, v63\n"
        "  v_add_nc_u32_e32  v54, %d, v54\n"
        "  ; Loader geometry (64x64)\n"
        "  v_lshrrev_b32_e32 v55, 3, v48\n"
        "  v_and_b32_e32     v56, 7, v48\n  v_lshlrev_b32_e32 v56, 3, v56\n"
        "  v_mul_lo_u32      v57, v55, s63\n  v_lshlrev_b32_e32 v63, 1, v56\n  v_add_nc_u32_e32 v57, v57, v63\n"
        "  v_mul_lo_u32      v58, v56, s63\n  v_lshlrev_b32_e32 v63, 1, v55\n  v_add_nc_u32_e32 v58, v58, v63\n"
        "  ; WMMA read bases: v59 = W_rd = (wave*16+lane16)*144, v60 = M_rd = M_OFF + lane16*144,\n"
        "  ; v61 = UnewT_rd = M_OFF + (wj*16+lane16)*144, v62 = KdecT_rd = (wi*64+lane16)*144\n"
        "  v_lshlrev_b32_e32 v59, 4, v49\n  v_add_nc_u32_e32 v59, v59, v51\n  v_mul_lo_u32 v59, v59, s63\n"
        "  v_lshlrev_b32_e32 v63, 4, v60\n  v_add_nc_u32_e32 v63, v63, v51\n  v_mul_lo_u32 v61, v63, s63\n  v_add_nc_u32_e32 v61, %d, v61\n"
        "  v_and_b32_e32     v62, 1, v49\n  v_lshlrev_b32_e32 v62, 6, v62\n  v_add_nc_u32_e32 v62, v62, v51\n  v_mul_lo_u32 v62, v62, s63\n"
        "  v_mul_lo_u32      v60, v51, s63\n  v_add_nc_u32_e32 v60, %d, v60\n"
        "  ; v63 = w_row0 = wave*16 + half (for U - WS)\n"
        "  v_lshlrev_b32_e32 v63, 4, v49\n  v_add_nc_u32_e32 v63, v63, v52\n\n"
        "  ; Load initial state M[j0..j0+31, 0..127] -> v[0:31]\n",
        GDN11_F16_STRIDE, M_OFF, M_OFF, M_OFF);
    out += buf;

    out += "  v_add_nc_u32_e32 v80, 4096, v53\n";
    for (int bi = 0; bi < 4; ++bi) {
        for (int r = 0; r < 8; ++r) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32 v%d, v%d, s[10:11] offset:%d\n",
                bi * 8 + r, (r < 4) ? 53 : 80, (r & 3) * 1024 + bi * 64);
            out += buf;
        }
    }
    out += "  s_waitcnt vmcnt(0)\n"
           "  s_mov_b32 s56, 0\n"
           ".Lwyr11_clp:\n"
           "  s_cmp_lt_u32 s56, s32\n  s_cbranch_scc0 .Lwyr11_cdone\n"
           "  s_lshl_b32 s53, s56, 6\n\n"
           "  ; A) Store checkpoint M^(c) -> S_all[c]\n"
           "  v_add_nc_u32_e32 v80, 4096, v53\n";
    for (int bi = 0; bi < 4; ++bi) {
        for (int r = 0; r < 8; ++r) {
            std::snprintf(buf, sizeof(buf),
                "  global_store_b32 v%d, v%d, s[24:25] offset:%d\n",
                (r < 4) ? 53 : 80, bi * 8 + r, (r & 3) * 1024 + bi * 64);
            out += buf;
        }
    }

    // Load G[0..63] -> G_last (s57), exp(G_last) (s58), ksc[0..63] = exp(G_last - G[t])
    std::snprintf(buf, sizeof(buf),
        "  s_load_b32 s57, s[16:17], 0xfc\n"
        "  v_cmp_gt_u32_e32 vcc_lo, 64, v48\n"
        "  s_and_saveexec_b32 s61, vcc_lo\n"
        "  s_cbranch_execz .Lwyr11_gdn\n"
        "  v_lshlrev_b32_e32 v80, 2, v48\n"
        "  global_load_b32 v81, v80, s[16:17]\n"
        "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
        "  v_sub_f32_e32 v82, s57, v81\n"
        "  v_mul_f32_e32 v82, 0x3fb8aa3b, v82\n"
        "  v_exp_f32_e32 v82, v82\n"
        "  ds_store_b32 v80, v82 offset:%d\n"
        ".Lwyr11_gdn:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_mov_b32_e32 v82, s57\n"
        "  v_mul_f32_e32 v82, 0x3fb8aa3b, v82\n"
        "  v_exp_f32_e32 v82, v82\n"
        "  v_readfirstlane_b32 s58, v82          ; exp(G_last)\n\n"
        "  ; B) WS = W[c] @ M^(c)^T -> v[32:47] ([64,32], 2 halves of 64 cols)\n",
        KSC_OFF);
    out += buf;

    for (int i = 32; i < 48; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }
    out += "  s_mov_b32 s44, 512\n  s_mov_b32 s45, 0\n  s_mov_b32 s46, 64\n";
    for (int half = 0; half < 2; ++half) {
        emit_g11_load_64x64_f16(out, "wyr11", half ? "w1" : "w0", 18, 44, 45, 46,
                                half * 64, 0, -1, false,
                                55, 56, 57, 58, 80, 61);
        // Waves with wi == half write M_half (v[0:31]) -> M_lds as F16
        std::snprintf(buf, sizeof(buf),
            "  s_cmp_eq_u32 s59, %d\n  s_cbranch_scc0 .Lwyr11_mh_%d\n", half, half);
        out += buf;
        for (int bi = 0; bi < 4; ++bi) {
            for (int r = 0; r < 8; ++r) {
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f16_f32_e32 v80, v%d\n"
                    "  ds_store_b16 v54, v80 offset:%d\n",
                    bi * 8 + r, r * 2 * GDN11_F16_STRIDE + bi * 32);
                out += buf;
            }
        }
        std::snprintf(buf, sizeof(buf),
            ".Lwyr11_mh_%d:\n  s_waitcnt lgkmcnt(0)\n  s_barrier\n", half);
        out += buf;
        // 4 K-steps x 2 M-tiles (16 cols each = 32 cols)
        for (int kk = 0; kk < 4; ++kk) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[64:67], v59 offset:%d\n"
                "  ds_load_b128 v[68:71], v59 offset:%d\n"
                "  ds_load_b128 v[72:75], v60 offset:%d\n"
                "  ds_load_b128 v[76:79], v60 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[32:39], v[64:71], v[72:79], v[32:39]\n"
                "  ds_load_b128 v[72:75], v60 offset:%d\n"
                "  ds_load_b128 v[76:79], v60 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[40:47], v[64:71], v[72:79], v[40:47]\n",
                kk * 32, kk * 32 + 16,
                kk * 32, kk * 32 + 16,
                2304 + kk * 32, 2304 + kk * 32 + 16);
            out += buf;
        }
        out += "  s_barrier\n";
    }

    // C) U_new = U - WS -> store to Unew_va + store U_new^T F16 into M_lds!
    std::snprintf(buf, sizeof(buf),
        "  v_lshlrev_b32_e32 v80, 9, v63\n"
        "  v_lshlrev_b32_e32 v81, 2, v51\n"
        "  v_add_nc_u32_e32  v80, v80, v81       ; u_glob_off0\n"
        "  v_add_nc_u32_e32  v86, 4096, v80      ; u_glob_off4\n"
        "  v_mul_lo_u32      v82, v51, s63\n"
        "  v_lshlrev_b32_e32 v83, 1, v63\n"
        "  v_add_nc_u32_e32  v82, v82, v83\n"
        "  v_add_nc_u32_e32  v82, %d, v82        ; unewT_lds_wr0\n",
        M_OFF);
    out += buf;
    for (int ct = 0; ct < 2; ++ct) {
        for (int r = 0; r < 8; ++r) {
            const int uoff = (r < 4) ? 80 : 86;
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32 v84, v%d, s[20:21] offset:%d\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_sub_f32_e32 v84, v84, v%d\n"
                "  global_store_b32 v%d, v84, s[22:23] offset:%d\n"
                "  v_cvt_f16_f32_e32 v85, v84\n"
                "  ds_store_b16 v82, v85 offset:%d\n",
                uoff, (r & 3) * 1024 + ct * 64, 32 + ct * 8 + r,
                uoff, (r & 3) * 1024 + ct * 64,
                ct * 2304 + r * 4);
            out += buf;
        }
    }

    // D) Decay M *= exp(G_last) (s58)
    for (int i = 0; i < 32; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mul_f32_e32 v%d, s58, v%d\n", i, i);
        out += buf;
    }

    // E) Load K_dec^T[128, 64] F16 into tile_lds (0..18431) and M += U_new^T @ K_dec!
    emit_g11_load_64x64_f16(out, "wyr11", "kd0", 8, 41, 53, 30, 0,  0,    KSC_OFF, true, 55, 56, 57, 58, 80, 61);
    emit_g11_load_64x64_f16(out, "wyr11", "kd1", 8, 41, 53, 30, 64, 9216, KSC_OFF, true, 55, 56, 57, 58, 80, 61);
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
    for (int kk = 0; kk < 4; ++kk) {
        std::snprintf(buf, sizeof(buf),
            "  ds_load_b128 v[64:67], v61 offset:%d\n"
            "  ds_load_b128 v[68:71], v61 offset:%d\n",
            kk * 32, kk * 32 + 16);
        out += buf;
        for (int bi = 0; bi < 4; ++bi) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[72:75], v62 offset:%d\n"
                "  ds_load_b128 v[76:79], v62 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[64:71], v[72:79], v[%d:%d]\n",
                bi * 2304 + kk * 32, bi * 2304 + kk * 32 + 16,
                bi * 8, bi * 8 + 7, bi * 8, bi * 8 + 7);
            out += buf;
        }
    }
    out +=
        "  s_barrier\n"
        "  s_add_u32 s16, s16, 256\n   s_addc_u32 s17, s17, 0\n"
        "  s_add_u32 s18, s18, 32768\n s_addc_u32 s19, s19, 0\n"
        "  s_add_u32 s20, s20, 32768\n s_addc_u32 s21, s21, 0\n"
        "  s_add_u32 s22, s22, 32768\n s_addc_u32 s23, s23, 0\n"
        "  s_add_u32 s24, s24, 65536\n s_addc_u32 s25, s25, 0\n"
        "  s_add_u32 s56, s56, 1\n"
        "  s_branch .Lwyr11_clp\n\n"
        ".Lwyr11_cdone:\n"
        "  ; Store final state M -> s_out_va\n"
        "  v_add_nc_u32_e32 v80, 4096, v53\n";
    for (int bi = 0; bi < 4; ++bi) {
        for (int r = 0; r < 8; ++r) {
            std::snprintf(buf, sizeof(buf),
                "  global_store_b32 v%d, v%d, s[12:13] offset:%d\n",
                (r < 4) ? 53 : 80, bi * 8 + r, (r & 3) * 1024 + bi * 64);
            out += buf;
        }
    }
    out += "  s_endpgm\n.end_kernel\n\n";
}

// =============================================================================
// 3. gdn_wy_out_d128_gfx11: grid = { n_chunks, H, B }, WG = 128, LDS = 18944 B
// =============================================================================
static inline void emit_gdn_wy_out_d128_gfx11(std::string & out) {
    constexpr int A_OFF     = 0;     // [64,64] F16 stride 144 B (9216 B)
    constexpr int B_OFF     = 9216;  // [64,64] F16 stride 144 B (9216 B)
    constexpr int G_OFF     = 18432; // 256 B
    constexpr int EG_OFF    = 18688; // 256 B
    constexpr int LDS_BYTES = 18944; // < 20 KiB -> 3 WGs/CU
    char buf[4096];

    std::snprintf(buf, sizeof(buf),
        "\n.kernel gdn_wy_out_d128_gfx11\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 112\n"
        "  .sgprs 72\n"
        "  .lds %d\n"
        "  .kernarg_size 256\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 256\n\n"
        "  v_mov_b32_e32 v96, v0                 ; tid (0..127)\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x00    ; q_va[8:9], k_va[10:11]\n"
        "  s_load_b64  s[12:13], s[0:1], 0x30    ; dst_va[12:13]\n"
        "  s_load_b64  s[16:17], s[0:1], 0x40    ; G_va[16:17]\n"
        "  s_load_b128 s[20:23], s[0:1], 0x58    ; Unew_va[20:21], S_all_va[22:23]\n"
        "  s_load_b128 s[28:31], s[0:1], 0x88    ; H(28), H_k(29), T(30), B(31)\n"
        "  s_load_b128 s[32:35], s[0:1], 0x98    ; n_chunks(32), rq3(33), rk3(34), flags(35)\n"
        "  s_load_b32  s36,      s[0:1], 0xa8    ; scale(36)\n"
        "  s_load_b128 s[40:43], s[0:1], 0xb0    ; q_nb1(40), q_nb2(41), q_nb3(42), k_nb1(43)\n"
        "  s_load_b64  s[44:45], s[0:1], 0xc0    ; k_nb2(44), k_nb3(45)\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  s_lshl_b32 s53, s2, 6                 ; t0 = c * 64\n"
        "  s_mul_i32 s55, s4, s28\n  s_add_u32 s55, s55, s3\n  s_mul_i32 s55, s55, s32\n  s_add_u32 s55, s55, s2\n"
        "  s_lshl_b32 s64, s55, 8\n   s_lshr_b32 s65, s55, 24\n  s_add_u32 s16, s16, s64\n  s_addc_u32 s17, s17, s65\n"
        "  s_lshl_b32 s64, s55, 15\n  s_lshr_b32 s65, s55, 17\n  s_add_u32 s20, s20, s64\n  s_addc_u32 s21, s21, s65\n"
        "  s_lshl_b32 s64, s55, 16\n  s_lshr_b32 s65, s55, 16\n  s_add_u32 s22, s22, s64\n  s_addc_u32 s23, s23, s65\n",
        LDS_BYTES);
    out += buf;

    emit_g11_adv_hb(out, "wyo11", "q", 8, 3, 29, 4, 33, 40, 42, 64, 65, 66);
    emit_g11_adv_hb(out, "wyo11", "k", 10, 3, 29, 4, 34, 43, 45, 64, 65, 66);
    std::snprintf(buf, sizeof(buf),
        "  ; Thread geometry (v96..v111)\n"
        "  s_mov_b32         s63, %d\n"
        "  v_lshrrev_b32_e32 v97,  5, v96        ; wave (0..3)\n"
        "  v_and_b32_e32     v98,  31, v96       ; lane\n"
        "  v_and_b32_e32     v99,  15, v98       ; lane16\n"
        "  v_bfe_u32         v100, v98, 4, 1     ; half\n"
        "  v_lshlrev_b32_e32 v101, 4, v97\n  v_add_nc_u32_e32 v102, v101, v99\n"
        "  v_mul_lo_u32      v102, v102, s63     ; a_rd\n"
        "  v_mul_lo_u32      v103, v99, s63      ; b_rd\n"
        "  v_add_nc_u32_e32  v104, v101, v100    ; w_row0 = wave*16 + half\n"
        "  v_lshrrev_b32_e32 v105, 3, v96        ; r_base\n"
        "  v_and_b32_e32     v106, 7, v96\n  v_lshlrev_b32_e32 v106, 3, v106 ; c_base\n"
        "  v_mul_lo_u32      v107, v105, s63\n  v_lshlrev_b32_e32 v109, 1, v106\n  v_add_nc_u32_e32 v107, v107, v109\n"
        "  v_mul_lo_u32      v108, v106, s63\n  v_lshlrev_b32_e32 v109, 1, v105\n  v_add_nc_u32_e32 v108, v108, v109\n\n"
        "  ; Load G[0..63] -> G_OFF and exp(G[0..63]) -> EG_OFF\n"
        "  v_cmp_gt_u32_e32 vcc_lo, 64, v96\n"
        "  s_and_saveexec_b32 s61, vcc_lo\n"
        "  s_cbranch_execz .Lwyo11_gdn\n"
        "  v_lshlrev_b32_e32 v80, 2, v96\n"
        "  global_load_b32 v81, v80, s[16:17]\n  s_waitcnt vmcnt(0)\n"
        "  ds_store_b32 v80, v81 offset:%d\n"
        "  v_mul_f32_e32 v82, 0x3fb8aa3b, v81\n  v_exp_f32_e32 v82, v82\n"
        "  ds_store_b32 v80, v82 offset:%d\n"
        ".Lwyo11_gdn:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n",
        GDN11_F16_STRIDE, G_OFF, EG_OFF);
    out += buf;

    // 1. P = tril((Q @ K^T) * exp(G_r - G_c)) -> v[0:31], then store P_f16 -> A_OFF!
    for (int i = 0; i < 32; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }
    for (int half = 0; half < 2; ++half) {
        emit_g11_load_64x64_f16(out, "wyo11", half ? "q1" : "q0", 8, 41, 53, 30,
                                half * 64, A_OFF, -1, false,
                                105, 106, 107, 108, 80, 61);
        emit_g11_load_64x64_f16(out, "wyo11", half ? "k1" : "k0", 10, 44, 53, 30,
                                half * 64, B_OFF, -1, false,
                                105, 106, 107, 108, 80, 61);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        emit_g11_wmma_64x64(out, 0, 102, A_OFF, 103, B_OFF, 64, 72);
        out += "  s_barrier\n";
    }
    // Scale lower triangle (r >= c!) and store P_f16 into A_OFF (stride 144 B)
    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v80, %d, v104\n"
            "  v_lshlrev_b32_e32 v81, 2, v80\n"
            "  ds_load_b32 v82, v81 offset:%d\n"
            "  v_mul_lo_u32      v84, v80, s63\n"
            "  v_lshlrev_b32_e32 v85, 1, v99\n"
            "  v_add_nc_u32_e32  v84, v84, v85\n"
            "  v_lshlrev_b32_e32 v83, 2, v99\n"
            "  s_waitcnt lgkmcnt(0)\n",
            r * 2, G_OFF);
        out += buf;
        for (int ct = 0; ct < 4; ++ct) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b32 v86, v83 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_sub_f32_e32 v86, v82, v86\n"
                "  v_mul_f32_e32 v86, 0x3fb8aa3b, v86\n"
                "  v_exp_f32_e32 v86, v86\n"
                "  v_mul_f32_e32 v86, v%d, v86\n"
                "  v_add_nc_u32_e32 v87, %d, v99\n"
                "  v_cmp_ge_u32_e32 vcc_lo, v80, v87\n"
                "  v_mov_b32_e32 v88, 0\n"
                "  v_cndmask_b32_e32 v86, v88, v86, vcc_lo\n"
                "  v_cvt_f16_f32_e32 v86, v86\n"
                "  ds_store_b16 v84, v86 offset:%d\n",
                G_OFF + ct * 64, ct * 8 + r, ct * 16, A_OFF + ct * 32);
            out += buf;
        }
    }
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n";

    // 2. O = P @ Unew + Q_g @ M^T -> v[0:63] (jh=0 in v[0:31], jh=1 in v[32:63])
    for (int i = 0; i < 64; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }
    out += "  s_mov_b32 s58, 512\n  s_mov_b32 s57, 0\n  s_mov_b32 s56, 64\n";
    for (int jh = 0; jh < 2; ++jh) {
        emit_g11_load_64x64_f16(out, "wyo11", jh ? "un1" : "un0", 20, 58, 57, 56,
                                jh * 64, B_OFF, -1, true,
                                105, 106, 107, 108, 80, 61);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        emit_g11_wmma_64x64(out, jh * 32, 102, A_OFF, 103, B_OFF, 64, 72);
        out += "  s_barrier\n";
    }
    out += "  s_mov_b32 s56, 128\n";
    for (int ih = 0; ih < 2; ++ih) {
        emit_g11_load_64x64_f16(out, "wyo11", ih ? "qg1" : "qg0", 8, 41, 53, 30,
                                ih * 64, A_OFF, EG_OFF, false,
                                105, 106, 107, 108, 80, 61);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        for (int jh = 0; jh < 2; ++jh) {
            std::snprintf(buf, sizeof(buf), "  s_mov_b32 s57, %d\n", jh * 64);
            out += buf;
            char mtag[8];
            std::snprintf(mtag, sizeof(mtag), "m%d%d", ih, jh);
            emit_g11_load_64x64_f16(out, "wyo11", mtag, 22, 58, 57, 56,
                                    ih * 64, B_OFF, -1, false,
                                    105, 106, 107, 108, 80, 61);
            out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
            emit_g11_wmma_64x64(out, jh * 32, 102, A_OFF, 103, B_OFF, 64, 72);
            out += "  s_barrier\n";
        }
    }

    // 3. Scale O by s36 and store dst[t, h, b, 0..127] (row t = t0 + w_row0 + r*2 < T)
    out += "  s_mul_i32 s66, s4, s30\n"
           "  v_lshlrev_b32_e32 v89, 2, v99\n";
    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v80, %d, v104\n"
            "  v_add_nc_u32_e32 v81, s53, v80\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s30, v81\n"
            "  s_and_saveexec_b32 s61, vcc_lo\n"
            "  s_cbranch_execz .Lwyo11_st_%d\n"
            "  v_add_nc_u32_e32 v81, s66, v81\n"
            "  v_mul_lo_u32     v81, v81, s28\n"
            "  v_add_nc_u32_e32 v81, s3, v81\n"
            "  v_lshlrev_b32_e32 v82, 9, v81\n"
            "  v_lshrrev_b32_e32 v83, 23, v81\n"
            "  v_add_co_u32     v82, vcc_lo, s12, v82\n"
            "  v_add_co_ci_u32_e32 v83, vcc_lo, s13, v83, vcc_lo\n"
            "  v_add_co_u32     v82, vcc_lo, v82, v89\n"
            "  v_add_co_ci_u32_e32 v83, vcc_lo, 0, v83, vcc_lo\n",
            r * 2, r);
        out += buf;
        for (int jh = 0; jh < 2; ++jh) {
            for (int ct = 0; ct < 4; ++ct) {
                std::snprintf(buf, sizeof(buf),
                    "  v_mul_f32_e32 v84, s36, v%d\n"
                    "  global_store_b32 v[82:83], v84, off offset:%d\n",
                    jh * 32 + ct * 8 + r, jh * 256 + ct * 64);
                out += buf;
            }
        }
        std::snprintf(buf, sizeof(buf),
            ".Lwyo11_st_%d:\n  s_mov_b32 exec_lo, s61\n", r);
        out += buf;
    }
    out += "  s_endpgm\n.end_kernel\n\n";
}

// =============================================================================
// 4. lightning_indexer_wmma_gfx11:
//    Native GFX11 Wave32 F16 WMMA tiled Lightning Indexer (32_Q x 64_K, D<=128)
//    with exact F16 -inf mask-block early skip!
//    Shares ka_lightning_indexer_mfma_t (112 B) with GFX9 MFMA kernel.
//    grid = { ceil(n_kv / 64), ceil(n_tokens / 32), n_stream }, WG = 128 (4 waves)
//    LDS = 26256 B (< 32 KiB -> 2 WGs/CU on Strix Halo):
//      +0     .. 17407 : sh_k[64][128] F16, stride 272 B (17408 B)
//      +17408 .. 26111 : sh_q[32][128] F16, stride 272 B (8704 B)
//      +26112 .. 26239 : sh_w[32]      F32               (128 B)
//      +26240 .. 26255 : sh_any[4]     u32               (16 B)
// =============================================================================
static inline void emit_lightning_indexer_wmma_gfx11(std::string & out) {
    constexpr int LI_STRIDE = 272;   // 128*2 + 16 (16B aligned, 0 bank conflicts)
    constexpr int SH_K      = 0;
    constexpr int SH_Q      = 17408; // 64 * 272
    constexpr int SH_W      = 26112; // 17408 + 32 * 272
    constexpr int SH_ANY    = 26240; // 26112 + 128
    constexpr int LDS_BYTES = 26256;
    char buf[4096];

    std::snprintf(buf, sizeof(buf),
        "\n.kernel lightning_indexer_wmma_gfx11\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 88\n"
        "  .sgprs 64\n"
        "  .lds %d\n"
        "  .kernarg_size 112\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 112\n\n"
        "  v_mov_b32_e32 v64, v0                 ; tid (0..127)\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x00    ; q_va[8:9], k_va[10:11]\n"
        "  s_load_b128 s[12:15], s[0:1], 0x10    ; w_va[12:13], m_va[14:15]\n"
        "  s_load_b128 s[16:19], s[0:1], 0x20    ; dst_va[16:17], n_embd(18), n_head(19)\n"
        "  s_load_b128 s[20:23], s[0:1], 0x30    ; k_is_f16(20), nem3(21), nbq1(22), nbq2(23)\n"
        "  s_load_b128 s[24:27], s[0:1], 0x40    ; nbq3(24), nbk2(25), nbk3(26), nbw1(27)\n"
        "  s_load_b128 s[28:31], s[0:1], 0x50    ; nbw3(28), nbm1(29), nbm3(30), nbd1(31)\n"
        "  s_load_b128 s[32:35], s[0:1], 0x60    ; nbd3(32), n_kv(33), n_tokens(34), pad0(35)\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  ; s2 = kv_blk, s3 = tok_blk, s4 = s (stream)\n"
        "  s_lshl_b32 s36, s2, 6                 ; ik0 = kv_blk * 64\n"
        "  s_lshl_b32 s37, s3, 5                 ; t0  = tok_blk * 32\n"
        "  s_mov_b32  s38, s4                    ; sm = s %% nem3\n"
        ".Lli11_smod:\n"
        "  s_cmp_ge_u32 s38, s21\n"
        "  s_cbranch_scc0 .Lli11_smod_ok\n"
        "  s_sub_u32 s38, s38, s21\n"
        "  s_branch .Lli11_smod\n"
        ".Lli11_smod_ok:\n"
        "  ; Advance base pointers by stream s (and sm for mask)\n"
        "  s_mul_i32 s40, s4, s24\n  s_mul_hi_u32 s41, s4, s24\n"
        "  s_add_u32 s8,  s8,  s40\n  s_addc_u32 s9,  s9,  s41\n"
        "  s_mul_i32 s40, s4, s26\n  s_mul_hi_u32 s41, s4, s26\n"
        "  s_add_u32 s10, s10, s40\n  s_addc_u32 s11, s11, s41\n"
        "  s_mul_i32 s40, s4, s28\n  s_mul_hi_u32 s41, s4, s28\n"
        "  s_add_u32 s12, s12, s40\n  s_addc_u32 s13, s13, s41\n"
        "  s_mul_i32 s40, s38, s30\n  s_mul_hi_u32 s41, s38, s30\n"
        "  s_add_u32 s14, s14, s40\n  s_addc_u32 s15, s15, s41\n"
        "  s_mul_i32 s40, s4, s32\n  s_mul_hi_u32 s41, s4, s32\n"
        "  s_add_u32 s16, s16, s40\n  s_addc_u32 s17, s17, s41\n"
        "  s_lshr_b32 s39, s18, 4                ; n_kk = n_embd / 16 (1..8)\n\n"
        "  ; Thread geometry: 4 waves = 2(wy: 16Q) x 2(wx: 32K)\n"
        "  s_mov_b32         s44, %d\n"
        "  v_lshrrev_b32_e32 v73, 5, v64         ; wave (0..3)\n"
        "  v_and_b32_e32     v74, 31, v64        ; lane (0..31)\n"
        "  v_and_b32_e32     v65, 15, v74        ; lane16 (0..15)\n"
        "  v_bfe_u32         v75, v74, 4, 1      ; half (0..1)\n"
        "  v_lshrrev_b32_e32 v76, 1, v73         ; wy (0..1)\n"
        "  v_and_b32_e32     v77, 1, v73         ; wx (0..1)\n"
        "  v_lshlrev_b32_e32 v66, 4, v76\n"
        "  v_add_nc_u32_e32  v66, v66, v75       ; row0 = wy*16 + half\n"
        "  v_lshlrev_b32_e32 v67, 5, v77\n"
        "  v_add_nc_u32_e32  v67, v67, v65       ; col0 = wx*32 + lane16\n"
        "  v_lshlrev_b32_e32 v78, 4, v76\n"
        "  v_add_nc_u32_e32  v78, v78, v65\n"
        "  v_mul_lo_u32      v68, v78, s44\n"
        "  v_add_nc_u32_e32  v68, %d, v68        ; q_rd = SH_Q + (wy*16 + lane16)*272\n"
        "  v_mul_lo_u32      v69, v67, s44       ; k_rd = SH_K + (wx*32 + lane16)*272\n"
        "  ; Loader geometry: 16 rows (r_base=tid>>3) x 8 col-chunks (c_base=(tid&7)*16)\n"
        "  v_lshrrev_b32_e32 v70, 3, v64         ; r_base (0..15)\n"
        "  v_and_b32_e32     v71, 7, v64\n"
        "  v_lshlrev_b32_e32 v71, 4, v71         ; c_base (0,16..112)\n"
        "  v_mul_lo_u32      v72, v70, s44\n"
        "  v_lshlrev_b32_e32 v78, 1, v71\n"
        "  v_add_nc_u32_e32  v72, v72, v78       ; lds_wr = r_base*272 + c_base*2\n\n"
        "  ; Step 0: Load mask m[t0+row, ik0+col] -> v[16:31] (F32) and test any_finite\n"
        "  v_mov_b32_e32 v78, 0                  ; any_finite = 0\n",
        LDS_BYTES, LI_STRIDE, SH_Q);
    out += buf;

    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v%d, 0xff800000\n"
            "  v_mov_b32_e32 v%d, 0xff800000\n"
            "  v_add_nc_u32_e32 v79, %d, v66\n"
            "  v_add_nc_u32_e32 v79, s37, v79        ; t = t0 + row0 + %d\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s34, v79     ; t < n_tokens\n"
            "  s_and_saveexec_b32 s48, vcc_lo\n"
            "  s_cbranch_execz .Lli11_m_r%d\n"
            "  v_mul_lo_u32 v80, v79, s29\n  v_mul_hi_u32 v81, v79, s29\n"
            "  v_add_co_u32 v80, vcc_lo, s14, v80\n  v_add_co_ci_u32_e32 v81, vcc_lo, s15, v81, vcc_lo\n",
            16 + r, 24 + r, r * 2, r * 2, r);
        out += buf;
        for (int ct = 0; ct < 2; ++ct) {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32 v82, %d, v67\n"
                "  v_add_nc_u32_e32 v82, s36, v82        ; ik = ik0 + col0 + %d\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s33, v82     ; ik < n_kv\n"
                "  s_and_saveexec_b32 s49, vcc_lo\n"
                "  s_cbranch_execz .Lli11_m_r%d_c%d\n"
                "  v_lshlrev_b32_e32 v83, 1, v82\n"
                "  v_add_co_u32 v84, vcc_lo, v80, v83\n  v_add_co_ci_u32_e32 v85, vcc_lo, 0, v81, vcc_lo\n"
                "  global_load_u16 v86, v[84:85], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cmp_ne_u32_e32 vcc_lo, 0xfc00, v86  ; != -inf f16\n"
                "  v_mov_b32_e32 v87, 1\n"
                "  v_cndmask_b32_e32 v87, 0, v87, vcc_lo\n"
                "  v_or_b32_e32 v78, v78, v87\n"
                "  v_cvt_f32_f16_e32 v%d, v86\n"
                ".Lli11_m_r%d_c%d:\n"
                "  s_mov_b32 exec_lo, s49\n",
                ct * 16, ct * 16, r, ct, 16 + ct * 8 + r, r, ct);
            out += buf;
        }
        std::snprintf(buf, sizeof(buf),
            ".Lli11_m_r%d:\n  s_mov_b32 exec_lo, s48\n", r);
        out += buf;
    }

    // Reduce any_finite across all 4 waves via sh_any[0..3]
    std::snprintf(buf, sizeof(buf),
        "  v_cmp_ne_u32_e32 vcc_lo, 0, v78\n"
        "  s_mov_b32 s46, 0\n"
        "  s_cmp_lg_u32 vcc_lo, 0\n"
        "  s_cselect_b32 s46, 1, 0               ; wave_any\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v74       ; lane == 0\n"
        "  s_and_saveexec_b32 s48, vcc_lo\n"
        "  s_cbranch_execz .Lli11_any_w\n"
        "  v_lshlrev_b32_e32 v79, 2, v73         ; wave * 4\n"
        "  v_mov_b32_e32 v80, s46\n"
        "  ds_store_b32 v79, v80 offset:%d\n"
        ".Lli11_any_w:\n  s_mov_b32 exec_lo, s48\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n"
        "  v_mov_b32_e32 v79, 0\n"
        "  ds_load_b128 v[80:83], v79 offset:%d\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_or_b32_e32 v80, v80, v81\n"
        "  v_or_b32_e32 v82, v82, v83\n"
        "  v_or_b32_e32 v80, v80, v82\n"
        "  v_readfirstlane_b32 s46, v80\n"
        "  s_cmp_eq_u32 s46, 0\n"
        "  s_cbranch_scc0 .Lli11_live\n\n"
        "  ; All-masked (-inf) tile early out: zero total -> add mask -> store\n",
        SH_ANY, SH_ANY);
    out += buf;

    for (int i = 0; i < 16; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, v%d\n", i, 16 + i);
        out += buf;
    }
    out += "  s_branch .Lli11_store\n\n"
           ".Lli11_live:\n"
           "  ; Step 1: Load K[ik0..ik0+63, 0..n_embd-1] ONCE into SH_K (F16, stride 272 B)\n"
           "  v_cmp_gt_u32_e32 vcc_lo, s18, v71     ; c_base < n_embd\n"
           "  s_mov_b32 s47, vcc_lo                 ; mask_c_ok\n"
           "  s_cmp_eq_u32 s20, 0\n"
           "  s_cbranch_scc1 .Lli11_kf32\n";

    // K is F16: 4 rows x 16 F16 (2x global_load_b128) -> SH_K
    out += "  s_and_saveexec_b32 s48, s47\n"
           "  s_cbranch_execz .Lli11_kdone\n";
    for (int p = 0; p < 4; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v48, 0\n  v_mov_b32_e32 v49, 0\n  v_mov_b32_e32 v50, 0\n  v_mov_b32_e32 v51, 0\n"
            "  v_mov_b32_e32 v52, 0\n  v_mov_b32_e32 v53, 0\n  v_mov_b32_e32 v54, 0\n  v_mov_b32_e32 v55, 0\n"
            "  v_add_nc_u32_e32 v79, %d, v70\n"
            "  v_add_nc_u32_e32 v79, s36, v79        ; ik = ik0 + p*16 + r_base\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s33, v79\n"
            "  s_and_saveexec_b32 s49, vcc_lo\n"
            "  s_cbranch_execz .Lli11_kf16_p%d\n"
            "  v_mul_lo_u32 v80, v79, s25\n  v_mul_hi_u32 v81, v79, s25\n"
            "  v_add_co_u32 v80, vcc_lo, s10, v80\n  v_add_co_ci_u32_e32 v81, vcc_lo, s11, v81, vcc_lo\n"
            "  v_lshlrev_b32_e32 v82, 1, v71\n"
            "  v_add_co_u32 v80, vcc_lo, v80, v82\n  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v81, vcc_lo\n"
            "  global_load_b128 v[48:51], v[80:81], off offset:0\n"
            "  global_load_b128 v[52:55], v[80:81], off offset:16\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lli11_kf16_p%d:\n  s_mov_b32 exec_lo, s49\n"
            "  ds_store_b128 v72, v[48:51] offset:%d\n"
            "  ds_store_b128 v72, v[52:55] offset:%d\n",
            p * 16, p, p, SH_K + p * 16 * LI_STRIDE, SH_K + p * 16 * LI_STRIDE + 16);
        out += buf;
    }
    out += "  s_branch .Lli11_kdone\n\n"
           ".Lli11_kf32:\n"
           "  s_and_saveexec_b32 s48, s47\n"
           "  s_cbranch_execz .Lli11_kdone\n";
    for (int p = 0; p < 4; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v48, 0\n  v_mov_b32_e32 v49, 0\n  v_mov_b32_e32 v50, 0\n  v_mov_b32_e32 v51, 0\n"
            "  v_mov_b32_e32 v52, 0\n  v_mov_b32_e32 v53, 0\n  v_mov_b32_e32 v54, 0\n  v_mov_b32_e32 v55, 0\n"
            "  v_mov_b32_e32 v56, 0\n  v_mov_b32_e32 v57, 0\n  v_mov_b32_e32 v58, 0\n  v_mov_b32_e32 v59, 0\n"
            "  v_mov_b32_e32 v60, 0\n  v_mov_b32_e32 v61, 0\n  v_mov_b32_e32 v62, 0\n  v_mov_b32_e32 v63, 0\n"
            "  v_add_nc_u32_e32 v79, %d, v70\n"
            "  v_add_nc_u32_e32 v79, s36, v79\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s33, v79\n"
            "  s_and_saveexec_b32 s49, vcc_lo\n"
            "  s_cbranch_execz .Lli11_kf32_p%d\n"
            "  v_mul_lo_u32 v80, v79, s25\n  v_mul_hi_u32 v81, v79, s25\n"
            "  v_add_co_u32 v80, vcc_lo, s10, v80\n  v_add_co_ci_u32_e32 v81, vcc_lo, s11, v81, vcc_lo\n"
            "  v_lshlrev_b32_e32 v82, 2, v71\n"
            "  v_add_co_u32 v80, vcc_lo, v80, v82\n  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v81, vcc_lo\n"
            "  global_load_b128 v[48:51], v[80:81], off offset:0\n"
            "  global_load_b128 v[52:55], v[80:81], off offset:16\n"
            "  global_load_b128 v[56:59], v[80:81], off offset:32\n"
            "  global_load_b128 v[60:63], v[80:81], off offset:48\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lli11_kf32_p%d:\n  s_mov_b32 exec_lo, s49\n"
            "  v_cvt_pkrtz_f16_f32_e32 v80, v48, v49\n  v_cvt_pkrtz_f16_f32_e32 v81, v50, v51\n"
            "  v_cvt_pkrtz_f16_f32_e32 v82, v52, v53\n  v_cvt_pkrtz_f16_f32_e32 v83, v54, v55\n"
            "  ds_store_b128 v72, v[80:83] offset:%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v80, v56, v57\n  v_cvt_pkrtz_f16_f32_e32 v81, v58, v59\n"
            "  v_cvt_pkrtz_f16_f32_e32 v82, v60, v61\n  v_cvt_pkrtz_f16_f32_e32 v83, v62, v63\n"
            "  ds_store_b128 v72, v[80:83] offset:%d\n",
            p * 16, p, p, SH_K + p * 16 * LI_STRIDE, SH_K + p * 16 * LI_STRIDE + 16);
        out += buf;
    }
    out += ".Lli11_kdone:\n  s_mov_b32 exec_lo, s48\n"
           "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n"
           "  ; Zero total[0..15]\n";
    for (int i = 0; i < 16; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }

    // Step 2: Loop h = 0 .. n_head - 1
    out += "  s_mov_b32 s45, 0                      ; h = 0\n"
           ".Lli11_hloop:\n"
           "  s_cmp_lt_u32 s45, s19\n"
           "  s_cbranch_scc0 .Lli11_hdone\n\n"
           "  ; Load Q[t0..t0+31, h, 0..n_embd-1] (F32 -> F16) into SH_Q\n"
           "  s_and_saveexec_b32 s48, s47\n"
           "  s_cbranch_execz .Lli11_qdone\n";
    for (int p = 0; p < 2; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v48, 0\n  v_mov_b32_e32 v49, 0\n  v_mov_b32_e32 v50, 0\n  v_mov_b32_e32 v51, 0\n"
            "  v_mov_b32_e32 v52, 0\n  v_mov_b32_e32 v53, 0\n  v_mov_b32_e32 v54, 0\n  v_mov_b32_e32 v55, 0\n"
            "  v_mov_b32_e32 v56, 0\n  v_mov_b32_e32 v57, 0\n  v_mov_b32_e32 v58, 0\n  v_mov_b32_e32 v59, 0\n"
            "  v_mov_b32_e32 v60, 0\n  v_mov_b32_e32 v61, 0\n  v_mov_b32_e32 v62, 0\n  v_mov_b32_e32 v63, 0\n"
            "  v_add_nc_u32_e32 v79, %d, v70\n"
            "  v_add_nc_u32_e32 v79, s37, v79        ; t = t0 + p*16 + r_base\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s34, v79\n"
            "  s_and_saveexec_b32 s49, vcc_lo\n"
            "  s_cbranch_execz .Lli11_q_p%d\n"
            "  v_mul_lo_u32 v80, v79, s23\n  v_mul_hi_u32 v81, v79, s23\n"
            "  v_add_co_u32 v80, vcc_lo, s8, v80\n  v_add_co_ci_u32_e32 v81, vcc_lo, s9, v81, vcc_lo\n"
            "  v_lshlrev_b32_e32 v82, 2, v71\n"
            "  v_add_co_u32 v80, vcc_lo, v80, v82\n  v_add_co_ci_u32_e32 v81, vcc_lo, 0, v81, vcc_lo\n"
            "  global_load_b128 v[48:51], v[80:81], off offset:0\n"
            "  global_load_b128 v[52:55], v[80:81], off offset:16\n"
            "  global_load_b128 v[56:59], v[80:81], off offset:32\n"
            "  global_load_b128 v[60:63], v[80:81], off offset:48\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lli11_q_p%d:\n  s_mov_b32 exec_lo, s49\n"
            "  v_cvt_pkrtz_f16_f32_e32 v80, v48, v49\n  v_cvt_pkrtz_f16_f32_e32 v81, v50, v51\n"
            "  v_cvt_pkrtz_f16_f32_e32 v82, v52, v53\n  v_cvt_pkrtz_f16_f32_e32 v83, v54, v55\n"
            "  ds_store_b128 v72, v[80:83] offset:%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v80, v56, v57\n  v_cvt_pkrtz_f16_f32_e32 v81, v58, v59\n"
            "  v_cvt_pkrtz_f16_f32_e32 v82, v60, v61\n  v_cvt_pkrtz_f16_f32_e32 v83, v62, v63\n"
            "  ds_store_b128 v72, v[80:83] offset:%d\n",
            p * 16, p, p, SH_Q + p * 16 * LI_STRIDE, SH_Q + p * 16 * LI_STRIDE + 16);
        out += buf;
    }
    std::snprintf(buf, sizeof(buf),
        ".Lli11_qdone:\n  s_mov_b32 exec_lo, s48\n"
        "  ; Threads 0..31 load w[h, t0..t0+31] -> SH_W\n"
        "  v_cmp_gt_u32_e32 vcc_lo, 32, v64\n"
        "  s_and_saveexec_b32 s48, vcc_lo\n"
        "  s_cbranch_execz .Lli11_wdone\n"
        "  v_mov_b32_e32 v82, 0\n"
        "  v_add_nc_u32_e32 v79, s37, v64        ; t = t0 + tid\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s34, v79\n"
        "  s_and_saveexec_b32 s49, vcc_lo\n"
        "  s_cbranch_execz .Lli11_wld\n"
        "  v_mul_lo_u32 v80, v79, s27\n  v_mul_hi_u32 v81, v79, s27\n"
        "  v_add_co_u32 v80, vcc_lo, s12, v80\n  v_add_co_ci_u32_e32 v81, vcc_lo, s13, v81, vcc_lo\n"
        "  global_load_b32 v82, v[80:81], off\n"
        "  s_waitcnt vmcnt(0)\n"
        ".Lli11_wld:\n  s_mov_b32 exec_lo, s49\n"
        "  v_lshlrev_b32_e32 v79, 2, v64\n"
        "  ds_store_b32 v79, v82 offset:%d\n"
        ".Lli11_wdone:\n  s_mov_b32 exec_lo, s48\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n",
        SH_W);
    out += buf;

    for (int i = 32; i < 48; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  ; WMMA dot product: qk[16x32] = Q[h] @ K^T over kk = 0..n_kk-1\n"
        "  s_mov_b32 s50, 0                      ; kk = 0\n"
        "  v_mov_b32_e32 v84, v68                ; q_ptr = q_rd\n"
        "  v_mov_b32_e32 v85, v69                ; k_ptr = k_rd\n"
        ".Lli11_kk:\n"
        "  s_cmp_lt_u32 s50, s39\n"
        "  s_cbranch_scc0 .Lli11_kk_dn\n"
        "  ds_load_b128 v[48:51], v84 offset:0\n"
        "  ds_load_b128 v[52:55], v84 offset:16\n"
        "  ds_load_b128 v[56:59], v85 offset:0\n"
        "  ds_load_b128 v[60:63], v85 offset:16\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_wmma_f32_16x16x16_f16 v[32:39], v[48:55], v[56:63], v[32:39]\n"
        "  ds_load_b128 v[56:59], v85 offset:%d\n"
        "  ds_load_b128 v[60:63], v85 offset:%d\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_wmma_f32_16x16x16_f16 v[40:47], v[48:55], v[56:63], v[40:47]\n"
        "  v_add_nc_u32_e32 v84, 32, v84\n"
        "  v_add_nc_u32_e32 v85, 32, v85\n"
        "  s_add_u32 s50, s50, 1\n"
        "  s_branch .Lli11_kk\n"
        ".Lli11_kk_dn:\n"
        "  ; Accumulate total += max(qk, 0) * w[h, row]\n"
        "  v_lshlrev_b32_e32 v84, 2, v66         ; row0 * 4\n",
        16 * LI_STRIDE, 16 * LI_STRIDE + 16);
    out += buf;

    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  ds_load_b32 v%d, v84 offset:%d\n", 48 + r, SH_W + r * 8);
        out += buf;
    }
    out += "  s_waitcnt lgkmcnt(0)\n";
    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_max_f32_e32  v%d, 0, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n"
            "  v_max_f32_e32  v%d, 0, v%d\n"
            "  v_fmac_f32_e32 v%d, v%d, v%d\n",
            32 + r, 32 + r, r, 48 + r, 32 + r,
            40 + r, 40 + r, 8 + r, 48 + r, 40 + r);
        out += buf;
    }

    out += "  s_barrier\n"
           "  s_add_u32  s8,  s8,  s22              ; q_va += nbq1\n"
           "  s_addc_u32 s9,  s9,  0\n"
           "  s_add_u32  s12, s12, 4                ; w_va += 4\n"
           "  s_addc_u32 s13, s13, 0\n"
           "  s_add_u32  s45, s45, 1\n"
           "  s_branch .Lli11_hloop\n\n"
           ".Lli11_hdone:\n"
           "  ; Step 3: Add mask m_val[0..15] to total[0..15] and store dst[ik, t, s]\n";
    for (int i = 0; i < 16; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_add_f32_e32 v%d, v%d, v%d\n", i, i, 16 + i);
        out += buf;
    }
    out += ".Lli11_store:\n";
    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v79, %d, v66\n"
            "  v_add_nc_u32_e32 v79, s37, v79\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s34, v79\n"
            "  s_and_saveexec_b32 s48, vcc_lo\n"
            "  s_cbranch_execz .Lli11_st_r%d\n"
            "  v_mul_lo_u32 v80, v79, s31\n  v_mul_hi_u32 v81, v79, s31\n"
            "  v_add_co_u32 v80, vcc_lo, s16, v80\n  v_add_co_ci_u32_e32 v81, vcc_lo, s17, v81, vcc_lo\n",
            r * 2, r);
        out += buf;
        for (int ct = 0; ct < 2; ++ct) {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32 v82, %d, v67\n"
                "  v_add_nc_u32_e32 v82, s36, v82\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s33, v82\n"
                "  s_and_saveexec_b32 s49, vcc_lo\n"
                "  s_cbranch_execz .Lli11_st_r%d_c%d\n"
                "  v_lshlrev_b32_e32 v83, 2, v82\n"
                "  v_add_co_u32 v84, vcc_lo, v80, v83\n  v_add_co_ci_u32_e32 v85, vcc_lo, 0, v81, vcc_lo\n"
                "  global_store_b32 v[84:85], v%d, off\n"
                ".Lli11_st_r%d_c%d:\n  s_mov_b32 exec_lo, s49\n",
                ct * 16, r, ct, ct * 8 + r, r, ct);
            out += buf;
        }
        std::snprintf(buf, sizeof(buf),
            ".Lli11_st_r%d:\n  s_mov_b32 exec_lo, s48\n", r);
        out += buf;
    }
    out += "  s_endpgm\n.end_kernel\n\n";
}

// =============================================================================
// XOR-swizzled [64, 64] F16 LDS helpers (stride = 128 B = 8,192 B/tile, -1 KiB/tile!):
//   swiz(r) = (r & 7) ^ ((r >> 3) & 7), byte_off(r, cb) = r*128 + (((cb>>4) ^ swiz(r)) << 4) + (cb & 15)
//   - 0 bank conflicts on WMMA ds_load_b128 AND row-major ds_store_b128
//   - Reduces transpose ds_store_b16 from 16-way -> 2-way bank conflict!
//   - Optional stash_reg_base: simultaneously stores (scale * X)_f16 into 16 VGPRs (eliminates 2nd K DRAM load!)
//   - Optional nz_reg: accumulates OR of packed F16 bits (& 0x7fff7fff) for exact all-zero tile skip!
// =============================================================================
static inline void emit_g11_load_64x64_f16_xor(std::string & out, const char * pfx, const char * tag,
                                               int s_base_lo, int s_nb2, int s_t0, int s_T,
                                               int col_off_elems, int lds_off, int row_scale_off,
                                               bool transpose,
                                               int v_rb, int v_cb, int v_wrm_xor, int v_wtr_xor,
                                               int vs, int s_ex, int vs_hi, bool use_slc,
                                               int v_addr_tmp, int stash_reg_base = -1, int nz_reg = -1) {
    char buf[3072];
    const char * slc_s = use_slc ? " slc" : "";
    std::snprintf(buf, sizeof(buf),
        "  s_add_u32 s%d, s%d, 64\n"
        "  s_cmp_le_u32 s%d, s%d\n"
        "  s_cbranch_scc0 .L%s_%s_slow\n"
        "  s_cmp_lt_u32 s%d, 0x10000000\n"
        "  s_cbranch_scc0 .L%s_%s_slow\n"
        "  v_add_nc_u32_e32 v%d, s%d, v%d\n"
        "  v_mul_lo_u32  v%d, v%d, s%d\n"
        "  v_mul_hi_u32  v%d, v%d, s%d\n"
        "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
        "  v_add_co_ci_u32_e32 v%d, vcc_lo, s%d, v%d, vcc_lo\n"
        "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
        "  v_add_co_u32  v%d, vcc_lo, v%d, v%d\n"
        "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n"
        "  s_lshl_b32 s%d, s%d, 4\n",
        s_ex, s_t0, s_ex, s_T, pfx, tag,
        s_nb2, pfx, tag,
        vs + 14, s_t0, v_rb,
        vs + 12, vs + 14, s_nb2,
        vs + 13, vs + 14, s_nb2,
        vs + 12, s_base_lo, vs + 12,
        vs + 13, s_base_lo + 1, vs + 13,
        vs + 14, v_cb,
        vs + 12, vs + 12, vs + 14,
        vs + 13, vs + 13,
        s_ex, s_nb2);
    out += buf;
    if (row_scale_off >= 0) {
        std::snprintf(buf, sizeof(buf), "  v_lshlrev_b32_e32 v%d, 2, v%d\n", vs + 14, v_rb);
        out += buf;
    }

    auto emit_store_xor = [&](int vsrc, int p) {
        if (stash_reg_base >= 0) {
            // Mode A: store RAW vsrc->F16 row-major to LDS, AND scale by row_scale_off -> stash_reg_base + p*4!
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n",
                vs+8, vsrc+0, vsrc+1, vs+9, vsrc+2, vsrc+3, vs+10, vsrc+4, vsrc+5, vs+11, vsrc+6, vsrc+7);
            out += buf;
            if (p == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_store_b128 v%d, v[%d:%d] offset:%d\n",
                    v_wrm_xor, vs + 8, vs + 11, lds_off);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32 v%d, %d, v%d\n"
                    "  ds_store_b128 v%d, v[%d:%d] offset:%d\n",
                    v_addr_tmp, p * 32, v_wrm_xor, v_addr_tmp, vs + 8, vs + 11, lds_off + p * 2048);
            }
            out += buf;
            const int sr = stash_reg_base + p * 4;
            std::snprintf(buf, sizeof(buf),
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n",
                vsrc+0, vsrc+0, vs+15, vsrc+1, vsrc+1, vs+15, vsrc+2, vsrc+2, vs+15, vsrc+3, vsrc+3, vs+15,
                vsrc+4, vsrc+4, vs+15, vsrc+5, vsrc+5, vs+15, vsrc+6, vsrc+6, vs+15, vsrc+7, vsrc+7, vs+15,
                sr+0, vsrc+0, vsrc+1, sr+1, vsrc+2, vsrc+3, sr+2, vsrc+4, vsrc+5, sr+3, vsrc+6, vsrc+7);
            out += buf;
            return;
        }
        if (row_scale_off >= 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n"
                "  v_mul_f32_e32 v%d, v%d, v%d\n  v_mul_f32_e32 v%d, v%d, v%d\n",
                vsrc+0, vsrc+0, vs+15, vsrc+1, vsrc+1, vs+15, vsrc+2, vsrc+2, vs+15, vsrc+3, vsrc+3, vs+15,
                vsrc+4, vsrc+4, vs+15, vsrc+5, vsrc+5, vs+15, vsrc+6, vsrc+6, vs+15, vsrc+7, vsrc+7, vs+15);
            out += buf;
        }
        std::snprintf(buf, sizeof(buf),
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v%d, v%d, v%d\n",
            vs+8, vsrc+0, vsrc+1, vs+9, vsrc+2, vsrc+3, vs+10, vsrc+4, vsrc+5, vs+11, vsrc+6, vsrc+7);
        out += buf;
        if (nz_reg >= 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_or_b32_e32 v%d, v%d, v%d\n"
                "  v_or_b32_e32 v%d, v%d, v%d\n"
                "  v_or_b32_e32 v%d, v%d, v%d\n"
                "  v_or_b32_e32 v%d, v%d, v%d\n",
                nz_reg, nz_reg, vs+8, nz_reg, nz_reg, vs+9,
                nz_reg, nz_reg, vs+10, nz_reg, nz_reg, vs+11);
            out += buf;
        }
        if (!transpose) {
            if (p == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_store_b128 v%d, v[%d:%d] offset:%d\n",
                    v_wrm_xor, vs + 8, vs + 11, lds_off);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32 v%d, %d, v%d\n"
                    "  ds_store_b128 v%d, v[%d:%d] offset:%d\n",
                    v_addr_tmp, p * 32, v_wrm_xor, v_addr_tmp, vs + 8, vs + 11, lds_off + p * 2048);
            }
            out += buf;
        } else {
            for (int w = 0; w < 4; ++w) {
                const int x0 = ((p * 2) ^ (w * 2)) << 4;
                const int x1 = ((p * 2) ^ (w * 2 + 1)) << 4;
                if (x0 == 0) {
                    std::snprintf(buf, sizeof(buf),
                        "  ds_store_b16 v%d, v%d offset:%d\n",
                        v_wtr_xor, vs + 8 + w, lds_off + (w * 2) * 128);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_xor_b32_e32 v%d, %d, v%d\n"
                        "  ds_store_b16  v%d, v%d offset:%d\n",
                        v_addr_tmp, x0, v_wtr_xor, v_addr_tmp, vs + 8 + w, lds_off + (w * 2) * 128);
                }
                out += buf;
                if (x1 == 0) {
                    std::snprintf(buf, sizeof(buf),
                        "  ds_store_b16_d16_hi v%d, v%d offset:%d\n",
                        v_wtr_xor, vs + 8 + w, lds_off + (w * 2 + 1) * 128);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_xor_b32_e32       v%d, %d, v%d\n"
                        "  ds_store_b16_d16_hi v%d, v%d offset:%d\n",
                        v_addr_tmp, x1, v_wtr_xor, v_addr_tmp, vs + 8 + w, lds_off + (w * 2 + 1) * 128);
                }
                out += buf;
            }
        }
    };

    for (int grp = 0; grp < 2; ++grp) {
        const int p0 = grp * 2;
        const int p1 = grp * 2 + 1;
        std::snprintf(buf, sizeof(buf),
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
            "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
            "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n",
            vs+0,    vs+3,    vs+12, vs+13, col_off_elems * 4,      slc_s,
            vs+4,    vs+7,    vs+12, vs+13, col_off_elems * 4 + 16, slc_s,
            vs+12,   s_ex,    vs+12,
            vs+13,   vs+13,
            vs_hi+0, vs_hi+3, vs+12, vs+13, col_off_elems * 4,      slc_s,
            vs_hi+4, vs_hi+7, vs+12, vs+13, col_off_elems * 4 + 16, slc_s);
        out += buf;
        if (grp == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
                "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n",
                vs + 12, s_ex, vs + 12, vs + 13, vs + 13);
            out += buf;
        }
        if (row_scale_off >= 0) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b32 v%d, v%d offset:%d\n"
                "  s_waitcnt vmcnt(2) lgkmcnt(0)\n",
                vs + 15, vs + 14, row_scale_off + p0 * 64);
            out += buf;
        } else {
            out += "  s_waitcnt vmcnt(2)\n";
        }
        emit_store_xor(vs, p0);
        if (row_scale_off >= 0) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b32 v%d, v%d offset:%d\n"
                "  s_waitcnt vmcnt(0) lgkmcnt(0)\n",
                vs + 15, vs + 14, row_scale_off + p1 * 64);
            out += buf;
        } else {
            out += "  s_waitcnt vmcnt(0)\n";
        }
        emit_store_xor(vs_hi, p1);
    }
    std::snprintf(buf, sizeof(buf),
        "  s_branch .L%s_%s_done\n.L%s_%s_slow:\n", pfx, tag, pfx, tag);
    out += buf;

    for (int p = 0; p < 4; ++p) {
        std::string sc_load;
        if (row_scale_off >= 0) {
            char tb[256];
            std::snprintf(tb, sizeof(tb),
                "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
                "  ds_load_b32 v%d, v%d offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                vs + 15, vs + 12, vs + 15, vs + 15, row_scale_off);
            sc_load = tb;
        }
        std::snprintf(buf, sizeof(buf),
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v%d, %d, v%d\n"
            "  v_add_nc_u32_e32 v%d, s%d, v%d\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s%d, v%d\n"
            "  s_and_saveexec_b32 s%d, vcc_lo\n"
            "  s_cbranch_execz .L%s_%s_p%d\n"
            "  v_mul_lo_u32  v%d, v%d, s%d\n"
            "  v_mul_hi_u32  v%d, v%d, s%d\n"
            "  v_add_co_u32  v%d, vcc_lo, s%d, v%d\n"
            "  v_add_co_ci_u32_e32 v%d, vcc_lo, s%d, v%d, vcc_lo\n"
            "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
            "  v_add_co_u32  v%d, vcc_lo, v%d, v%d\n"
            "  v_add_co_ci_u32_e32 v%d, vcc_lo, 0, v%d, vcc_lo\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d%s\n"
            ".L%s_%s_p%d:\n"
            "  s_mov_b32 exec_lo, s%d\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s",
            vs+0, vs+1, vs+2, vs+3, vs+4, vs+5, vs+6, vs+7,
            vs+12, p * 16, v_rb,
            vs+13, s_t0, vs+12,
            s_T, vs+13,
            s_ex, pfx, tag, p,
            vs+14, vs+13, s_nb2, vs+15, vs+13, s_nb2,
            vs+14, s_base_lo, vs+14, vs+15, s_base_lo + 1, vs+15,
            vs+13, v_cb,
            vs+14, vs+14, vs+13, vs+15, vs+15,
            vs+0, vs+3, vs+14, vs+15, col_off_elems * 4, slc_s,
            vs+4, vs+7, vs+14, vs+15, col_off_elems * 4 + 16, slc_s,
            pfx, tag, p, s_ex,
            sc_load.c_str());
        out += buf;
        emit_store_xor(vs, p);
    }
    std::snprintf(buf, sizeof(buf), ".L%s_%s_done:\n", pfx, tag);
    out += buf;
}

// Helper: store 16 register-cached packed F16 VGPRs (v[reg_base..reg_base+15]) transposed into XOR-swizzled LDS!
static inline void emit_g11_store_reg_tr_xor(std::string & out, int reg_base, int lds_off,
                                             int v_wtr_xor, int v_addr_tmp) {
    char buf[256];
    for (int p = 0; p < 4; ++p) {
        for (int w = 0; w < 4; ++w) {
            const int sr = reg_base + p * 4 + w;
            const int x0 = ((p * 2) ^ (w * 2)) << 4;
            const int x1 = ((p * 2) ^ (w * 2 + 1)) << 4;
            if (x0 == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_store_b16 v%d, v%d offset:%d\n",
                    v_wtr_xor, sr, lds_off + (w * 2) * 128);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32 v%d, %d, v%d\n"
                    "  ds_store_b16  v%d, v%d offset:%d\n",
                    v_addr_tmp, x0, v_wtr_xor, v_addr_tmp, sr, lds_off + (w * 2) * 128);
            }
            out += buf;
            if (x1 == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_store_b16_d16_hi v%d, v%d offset:%d\n",
                    v_wtr_xor, sr, lds_off + (w * 2 + 1) * 128);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32       v%d, %d, v%d\n"
                    "  ds_store_b16_d16_hi v%d, v%d offset:%d\n",
                    v_addr_tmp, x1, v_wtr_xor, v_addr_tmp, sr, lds_off + (w * 2 + 1) * 128);
            }
            out += buf;
        }
    }
}

// Helper: XOR-swizzled 64x64 WMMA C += A @ B^T (0 bank conflicts, ping-pong B!)
static inline void emit_g11_wmma_64x64_xor(std::string & out, int acc_base,
                                           int v_ard_xor, int a_off, int v_brd_xor, int b_off,
                                           int op_a, int op_b, int op_b2, int v_tmp0, int v_tmp1,
                                           bool is_gfx12 = false) {
    char buf[1024];
    for (int kk = 0; kk < 4; ++kk) {
        const int ak0 = kk * 32;
        const int ak1 = kk * 32 + 16;
        if (is_gfx12) {
            if (ak0 == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                    op_a, op_a + 3, v_ard_xor, a_off);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32 v%d, %d, v%d\n"
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                    v_tmp0, ak0, v_ard_xor,
                    op_a, op_a + 3, v_tmp0, a_off);
            }
            out += buf;
            const int b0_x0 = (0 * 32) ^ ak0;
            if (b0_x0 == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                    "  s_waitcnt lgkmcnt(0)\n",
                    op_b, op_b + 3, v_brd_xor, b_off);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32 v%d, %d, v%d\n"
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                    "  s_waitcnt lgkmcnt(0)\n",
                    v_tmp0, b0_x0, v_brd_xor,
                    op_b, op_b + 3, v_tmp0, b_off);
            }
            out += buf;
            for (int ct = 0; ct < 4; ++ct) {
                const int acc = acc_base + ct * 8;
                const int cur_b = (ct & 1) ? op_b2 : op_b;
                const int nxt_b = (ct & 1) ? op_b : op_b2;
                if (ct < 3) {
                    const int nx0 = ((ct + 1) * 32) ^ ak0;
                    const int noff = b_off + (ct + 1) * 2048;
                    if (nx0 == 0) {
                        std::snprintf(buf, sizeof(buf),
                            "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                            "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                            "  s_waitcnt lgkmcnt(0)\n",
                            nxt_b, nxt_b + 3, v_brd_xor, noff,
                            acc, acc + 7, op_a, op_a + 3, cur_b, cur_b + 3, acc, acc + 7);
                    } else {
                        std::snprintf(buf, sizeof(buf),
                            "  v_xor_b32_e32 v%d, %d, v%d\n"
                            "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                            "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                            "  s_waitcnt lgkmcnt(0)\n",
                            v_tmp0, nx0, v_brd_xor,
                            nxt_b, nxt_b + 3, v_tmp0, noff,
                            acc, acc + 7, op_a, op_a + 3, cur_b, cur_b + 3, acc, acc + 7);
                    }
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n",
                        acc, acc + 7, op_a, op_a + 3, cur_b, cur_b + 3, acc, acc + 7);
                }
                out += buf;
            }
            continue;
        }
        if (ak0 == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                v_tmp1, ak1, v_ard_xor,
                op_a, op_a + 3, v_ard_xor, a_off,
                op_a + 4, op_a + 7, v_tmp1, a_off);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                v_tmp0, ak0, v_ard_xor,
                v_tmp1, ak1, v_ard_xor,
                op_a, op_a + 3, v_tmp0, a_off,
                op_a + 4, op_a + 7, v_tmp1, a_off);
        }
        out += buf;
        const int b0_x0 = (0 * 32) ^ ak0;
        const int b0_x1 = (0 * 32) ^ ak1;
        if (b0_x0 == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                v_tmp1, b0_x1, v_brd_xor,
                op_b, op_b + 3, v_brd_xor, b_off,
                op_b + 4, op_b + 7, v_tmp1, b_off);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                v_tmp0, b0_x0, v_brd_xor,
                v_tmp1, b0_x1, v_brd_xor,
                op_b, op_b + 3, v_tmp0, b_off,
                op_b + 4, op_b + 7, v_tmp1, b_off);
        }
        out += buf;
        for (int ct = 0; ct < 4; ++ct) {
            const int acc = acc_base + ct * 8;
            const int cur_b = (ct & 1) ? op_b2 : op_b;
            const int nxt_b = (ct & 1) ? op_b : op_b2;
            if (ct < 3) {
                const int nx0 = ((ct + 1) * 32) ^ ak0;
                const int nx1 = ((ct + 1) * 32) ^ ak1;
                const int noff = b_off + (ct + 1) * 2048;
                if (nx0 == 0) {
                    std::snprintf(buf, sizeof(buf),
                        "  v_xor_b32_e32 v%d, %d, v%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  s_waitcnt lgkmcnt(0)\n",
                        v_tmp1, nx1, v_brd_xor,
                        nxt_b, nxt_b + 3, v_brd_xor, noff,
                        nxt_b + 4, nxt_b + 7, v_tmp1, noff,
                        acc, acc + 7, op_a, op_a + 7, cur_b, cur_b + 7, acc, acc + 7);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_xor_b32_e32 v%d, %d, v%d\n"
                        "  v_xor_b32_e32 v%d, %d, v%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  s_waitcnt lgkmcnt(0)\n",
                        v_tmp0, nx0, v_brd_xor,
                        v_tmp1, nx1, v_brd_xor,
                        nxt_b, nxt_b + 3, v_tmp0, noff,
                        nxt_b + 4, nxt_b + 7, v_tmp1, noff,
                        acc, acc + 7, op_a, op_a + 7, cur_b, cur_b + 7, acc, acc + 7);
                }
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n",
                    acc, acc + 7, op_a, op_a + 7, cur_b, cur_b + 7, acc, acc + 7);
            }
            out += buf;
        }
    }
}

// Helper: Fused XOR-swizzled dual WMMA P += Q @ K^T AND A += K @ K^T sharing K[ct] in VGPRs!
static inline void emit_g11_wmma_64x64_pa_xor(std::string & out, int p_base, int a_base,
                                              int v_ard_xor, int q_off, int k_off, int v_brd_xor,
                                              int op_q, int op_kw, int op_b0, int op_b1,
                                              int v_tmp0, int v_tmp1, bool is_gfx12 = false) {
    char buf[1024];
    for (int kk = 0; kk < 4; ++kk) {
        const int ak0 = kk * 32;
        const int ak1 = kk * 32 + 16;
        if (is_gfx12) {
            if (ak0 == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                    op_q,  op_q  + 3, v_ard_xor, q_off,
                    op_kw, op_kw + 3, v_ard_xor, k_off);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32 v%d, %d, v%d\n"
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                    v_tmp0, ak0, v_ard_xor,
                    op_q,  op_q  + 3, v_tmp0, q_off,
                    op_kw, op_kw + 3, v_tmp0, k_off);
            }
            out += buf;
            const int b0_x0 = (0 * 32) ^ ak0;
            if (b0_x0 == 0) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                    "  s_waitcnt lgkmcnt(0)\n",
                    op_b0, op_b0 + 3, v_brd_xor, k_off);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_xor_b32_e32 v%d, %d, v%d\n"
                    "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                    "  s_waitcnt lgkmcnt(0)\n",
                    v_tmp0, b0_x0, v_brd_xor,
                    op_b0, op_b0 + 3, v_tmp0, k_off);
            }
            out += buf;
            for (int ct = 0; ct < 4; ++ct) {
                const int pacc = p_base + ct * 8;
                const int aacc = a_base + ct * 8;
                const int cur_b = (ct & 1) ? op_b1 : op_b0;
                const int nxt_b = (ct & 1) ? op_b0 : op_b1;
                if (ct < 3) {
                    const int nx0 = ((ct + 1) * 32) ^ ak0;
                    const int noff = k_off + (ct + 1) * 2048;
                    if (nx0 == 0) {
                        std::snprintf(buf, sizeof(buf),
                            "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                            "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                            "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                            "  s_waitcnt lgkmcnt(0)\n",
                            nxt_b, nxt_b + 3, v_brd_xor, noff,
                            pacc, pacc + 7, op_q,  op_q  + 3, cur_b, cur_b + 3, pacc, pacc + 7,
                            aacc, aacc + 7, op_kw, op_kw + 3, cur_b, cur_b + 3, aacc, aacc + 7);
                    } else {
                        std::snprintf(buf, sizeof(buf),
                            "  v_xor_b32_e32 v%d, %d, v%d\n"
                            "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                            "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                            "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                            "  s_waitcnt lgkmcnt(0)\n",
                            v_tmp0, nx0, v_brd_xor,
                            nxt_b, nxt_b + 3, v_tmp0, noff,
                            pacc, pacc + 7, op_q,  op_q  + 3, cur_b, cur_b + 3, pacc, pacc + 7,
                            aacc, aacc + 7, op_kw, op_kw + 3, cur_b, cur_b + 3, aacc, aacc + 7);
                    }
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n",
                        pacc, pacc + 7, op_q,  op_q  + 3, cur_b, cur_b + 3, pacc, pacc + 7,
                        aacc, aacc + 7, op_kw, op_kw + 3, cur_b, cur_b + 3, aacc, aacc + 7);
                }
                out += buf;
            }
            continue;
        }
        if (ak0 == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                v_tmp1, ak1, v_ard_xor,
                op_q,  op_q  + 3, v_ard_xor, q_off,
                op_q  + 4, op_q  + 7, v_tmp1, q_off,
                op_kw, op_kw + 3, v_ard_xor, k_off,
                op_kw + 4, op_kw + 7, v_tmp1, k_off);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n",
                v_tmp0, ak0, v_ard_xor,
                v_tmp1, ak1, v_ard_xor,
                op_q,  op_q  + 3, v_tmp0, q_off,
                op_q  + 4, op_q  + 7, v_tmp1, q_off,
                op_kw, op_kw + 3, v_tmp0, k_off,
                op_kw + 4, op_kw + 7, v_tmp1, k_off);
        }
        out += buf;
        const int b0_x0 = (0 * 32) ^ ak0;
        const int b0_x1 = (0 * 32) ^ ak1;
        if (b0_x0 == 0) {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                v_tmp1, b0_x1, v_brd_xor,
                op_b0, op_b0 + 3, v_brd_xor, k_off,
                op_b0 + 4, op_b0 + 7, v_tmp1, k_off);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  v_xor_b32_e32 v%d, %d, v%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                v_tmp0, b0_x0, v_brd_xor,
                v_tmp1, b0_x1, v_brd_xor,
                op_b0, op_b0 + 3, v_tmp0, k_off,
                op_b0 + 4, op_b0 + 7, v_tmp1, k_off);
        }
        out += buf;
        for (int ct = 0; ct < 4; ++ct) {
            const int pacc = p_base + ct * 8;
            const int aacc = a_base + ct * 8;
            const int cur_b = (ct & 1) ? op_b1 : op_b0;
            const int nxt_b = (ct & 1) ? op_b0 : op_b1;
            if (ct < 3) {
                const int nx0 = ((ct + 1) * 32) ^ ak0;
                const int nx1 = ((ct + 1) * 32) ^ ak1;
                const int noff = k_off + (ct + 1) * 2048;
                if (nx0 == 0) {
                    std::snprintf(buf, sizeof(buf),
                        "  v_xor_b32_e32 v%d, %d, v%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  s_waitcnt lgkmcnt(0)\n",
                        v_tmp1, nx1, v_brd_xor,
                        nxt_b, nxt_b + 3, v_brd_xor, noff,
                        nxt_b + 4, nxt_b + 7, v_tmp1, noff,
                        pacc, pacc + 7, op_q,  op_q  + 7, cur_b, cur_b + 7, pacc, pacc + 7,
                        aacc, aacc + 7, op_kw, op_kw + 7, cur_b, cur_b + 7, aacc, aacc + 7);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_xor_b32_e32 v%d, %d, v%d\n"
                        "  v_xor_b32_e32 v%d, %d, v%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  ds_load_b128  v[%d:%d], v%d offset:%d\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                        "  s_waitcnt lgkmcnt(0)\n",
                        v_tmp0, nx0, v_brd_xor,
                        v_tmp1, nx1, v_brd_xor,
                        nxt_b, nxt_b + 3, v_tmp0, noff,
                        nxt_b + 4, nxt_b + 7, v_tmp1, noff,
                        pacc, pacc + 7, op_q,  op_q  + 7, cur_b, cur_b + 7, pacc, pacc + 7,
                        aacc, aacc + 7, op_kw, op_kw + 7, cur_b, cur_b + 7, aacc, aacc + 7);
                }
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n"
                    "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n",
                    pacc, pacc + 7, op_q,  op_q  + 7, cur_b, cur_b + 7, pacc, pacc + 7,
                    aacc, aacc + 7, op_kw, op_kw + 7, cur_b, cur_b + 7, aacc, aacc + 7);
            }
            out += buf;
        }
    }
}

// =============================================================================
// 5. gdn_wy_prep_f16_d128_gfx11:
//    Fast 2-kernel F16-scratch Chunked WY Prep (grid = { n_chunks, H, B }, WG = 128)
//    - Generalized diagonal head swizzle h' = (h + c) % H for ALL H (pow2 & non-pow2!)
//    - 20 KiB LDS (20,480 B -> 3 WGs/CU = +50% occupancy!)
//    - Fused P=Q@K^T & A=K@K^T + register-cached (b_eG*K)_f16 (2.5x -> 1.0x K DRAM reads, 50% fewer exp2!)
//    - XOR-swizzled 8 KiB F16 tiles (breaks 16-way transpose LDS bank conflicts!)
//    - Exact all-zero V_half1 fast-skip (skips 16 WMMAs on half-V models like NemoChonk!)
// =============================================================================
static inline void emit_gdn_wy_prep_f16_d128_gfx11(std::string & out, bool is_gfx12 = false) {
    const int row_step = is_gfx12 ? 1 : 2;
    constexpr int T_STRIDE  = 272;   // 64*4 + 16 B (68 dwords -> 0 LDS bank conflicts on b128/b32!)
    constexpr int B_STRIDE  = 192;   // 48*4 B (16*192 = 3072 B, fits cleanly in 20 KiB!)
    constexpr int Q_OFF     = 0;     // 0..8191: [64,64] F16 XOR-swizzled (8192 B)
    constexpr int K_OFF     = 8192;  // 8192..16383: [64,64] F16 XOR-swizzled (8192 B) or store staging
    constexpr int B_OFF     = 17408; // 17408..20479: B_lds[16,48] in Step 4B (3072 B)
    constexpr int G_OFF     = 18432; // 256 B (valid during Steps 1..3; restored via VGPRs after Step 4B!)
    constexpr int BETA_OFF  = 18688; // 256 B
    constexpr int BEG_OFF   = 18944; // 256 B
    constexpr int FLAG_OFF  = 19200; // 4 B (all-zero V_half1 flag in Step 5B)
    constexpr int LDS_BYTES = 20480; // Exact 20 KiB -> 3 WGs/CU (12 waves/CU = 6 waves/SIMD!)
    char buf[4096];

    std::snprintf(buf, sizeof(buf),
        "\n.kernel gdn_wy_prep_f16_d128_gfx11\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 176\n"
        "  .sgprs 80\n"
        "  .lds %d\n"
        "  .kernarg_size 256\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 256\n\n"
        "  v_mov_b32_e32 v48, v0                 ; tid (0..127)\n"
        "  s_load_b64  s[6:7],   s[0:1], 0x00    ; q_va[6:7]\n"
        "  s_load_b64  s[8:9],   s[0:1], 0x08    ; k_va[8:9]\n"
        "  s_load_b64  s[10:11], s[0:1], 0x10    ; v_va[10:11]\n"
        "  s_load_b64  s[12:13], s[0:1], 0x18    ; g_va[12:13]\n"
        "  s_load_b64  s[14:15], s[0:1], 0x20    ; beta_va[14:15]\n"
        "  s_load_b128 s[16:19], s[0:1], 0x40    ; G_va[16:17], W_va[18:19] (F16 16KB/c)\n"
        "  s_load_b128 s[20:23], s[0:1], 0x50    ; U_va[20:21] (F16 16KB/c), P_va[22:23] (F16 8KB/c)\n"
        "  s_load_b128 s[28:31], s[0:1], 0x88    ; H(28), H_k(29), T(30), B(31)\n"
        "  s_load_b128 s[32:35], s[0:1], 0x98    ; n_chunks(32), rq3(33), rk3(34), flags(35)\n"
        "  s_load_b128 s[24:27], s[0:1], 0xb0    ; q_nb1(24), q_nb2(25), q_nb3(26), k_nb1_dup(27)\n"
        "  s_load_b128 s[36:39], s[0:1], 0xbc    ; k_nb1(36), k_nb2(37), k_nb3(38), v_nb1(39)\n"
        "  s_load_b128 s[40:43], s[0:1], 0xcc    ; v_nb2(40), v_nb3(41), g_nb1(42), g_nb2(43)\n"
        "  s_load_b128 s[44:47], s[0:1], 0xdc    ; g_nb3(44), b_nb1(45), b_nb2(46), b_nb3(47)\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  ; Generalized diagonal head swizzle h' = (h + c) %% H for ALL H >= 1 (pow2 & non-pow2!):\n"
        "  ; breaks 16KB/256KB-stride DRAM/L2/MALL bank conflicts across concurrent chunks of the same head!\n"
        "  s_sub_u32    s64, s28, 1\n"
        "  s_and_b32    s65, s28, s64\n"
        "  s_cmp_eq_u32 s65, 0\n"
        "  s_cbranch_scc0 .Lwypf_hswiz_gen\n"
        "  s_add_u32    s3, s3, s2\n"
        "  s_and_b32    s3, s3, s64\n"
        "  s_branch     .Lwypf_hswiz_dn\n"
        ".Lwypf_hswiz_gen:\n"
        "  s_mov_b32    s65, s2\n"
        ".Lwypf_hswiz_lp:\n"
        "  s_cmp_lt_u32 s65, s28\n"
        "  s_cbranch_scc1 .Lwypf_hswiz_add\n"
        "  s_sub_u32    s65, s65, s28\n"
        "  s_branch     .Lwypf_hswiz_lp\n"
        ".Lwypf_hswiz_add:\n"
        "  s_add_u32    s3, s3, s65\n"
        "  s_cmp_ge_u32 s3, s28\n"
        "  s_cbranch_scc0 .Lwypf_hswiz_dn\n"
        "  s_sub_u32    s3, s3, s28\n"
        ".Lwypf_hswiz_dn:\n"
        "  s_lshl_b32 s53, s2, 6                 ; t0 = c * 64\n"
        "  s_mul_i32 s55, s4, s28\n  s_add_u32 s55, s55, s3\n  s_mul_i32 s55, s55, s32\n  s_add_u32 s55, s55, s2\n"
        "  s_lshl_b32 s64, s55, 8\n   s_lshr_b32 s65, s55, 24\n"
        "  s_add_u32 s16, s16, s64\n  s_addc_u32 s17, s17, s65  ; G_va += chunk*256\n"
        "  s_lshl_b32 s64, s55, 14\n  s_lshr_b32 s65, s55, 18\n"
        "  s_add_u32 s18, s18, s64\n  s_addc_u32 s19, s19, s65  ; W_va += chunk*16384 (F16)\n"
        "  s_add_u32 s20, s20, s64\n  s_addc_u32 s21, s21, s65  ; U_va += chunk*16384 (F16)\n"
        "  s_lshl_b32 s64, s55, 13\n  s_lshr_b32 s65, s55, 19\n"
        "  s_add_u32 s22, s22, s64\n  s_addc_u32 s23, s23, s65  ; P_va += chunk*8192 (F16)\n",
        LDS_BYTES);
    out += buf;

    emit_g11_adv_hb(out, "wypf", "q", 6, 3, 29, 4, 33, 24, 26, 64, 65, 66);
    emit_g11_adv_hb(out, "wypf", "k", 8, 3, 29, 4, 34, 36, 38, 64, 65, 66);
    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32 s64, s3, s39\n  s_mul_hi_u32 s65, s3, s39\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_mul_i32 s64, s4, s41\n  s_mul_hi_u32 s65, s4, s41\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_mul_i32 s64, s3, s42\n  s_mul_hi_u32 s65, s3, s42\n  s_add_u32 s12, s12, s64\n  s_addc_u32 s13, s13, s65\n"
        "  s_mul_i32 s64, s4, s44\n  s_mul_hi_u32 s65, s4, s44\n  s_add_u32 s12, s12, s64\n  s_addc_u32 s13, s13, s65\n"
        "  s_mul_i32 s64, s3, s45\n  s_mul_hi_u32 s65, s3, s45\n  s_add_u32 s14, s14, s64\n  s_addc_u32 s15, s15, s65\n"
        "  s_mul_i32 s64, s4, s47\n  s_mul_hi_u32 s65, s4, s47\n  s_add_u32 s14, s14, s64\n  s_addc_u32 s15, s15, s65\n\n"
        "  ; Thread geometry + XOR-swizzled LDS base addresses (stride 128 B, 0 bank conflicts!)\n"
        "  v_lshrrev_b32_e32 v49, 5, v48         ; wave (0..3)\n"
        "  v_and_b32_e32     v50, 31, v48        ; lane (0..31)\n"
        "  v_and_b32_e32     v51, 15, v50        ; lane16 (0..15)\n"
        "  v_bfe_u32         v52, v50, 4, 1      ; half (0..1)\n"
        "  v_lshlrev_b32_e32 v59, 4, v49\n"
        "  v_add_nc_u32_e32  v53, v59, v51       ; a_row = wave*16 + lane16\n"
        "  v_and_b32_e32     v60, 7, v53\n"
        "  v_lshrrev_b32_e32 v61, 3, v53\n"
        "  v_xor_b32_e32     v60, v60, v61       ; swiz(a_row)\n"
        "  v_lshlrev_b32_e32 v53, 7, v53         ; a_row * 128\n"
        "  v_lshl_or_b32     v53, v60, 4, v53    ; v53 = a_rd_xor\n"
        "  v_and_b32_e32     v60, 7, v51\n"
        "  v_lshrrev_b32_e32 v61, 3, v51\n"
        "  v_xor_b32_e32     v60, v60, v61       ; swiz(lane16)\n"
        "  v_lshlrev_b32_e32 v54, 7, v51         ; lane16 * 128\n"
        "  v_lshl_or_b32     v54, v60, 4, v54    ; v54 = b_rd_xor\n"
        "%s"
        "  v_lshrrev_b32_e32 v55, 3, v48         ; r_base (0..15)\n",
        is_gfx12
            ? "  v_lshlrev_b32_e32 v60, 4, v52\n"
              "  v_xor_b32_e32     v53, v53, v60       ; GFX12: XOR half<<4 into a_rd_xor\n"
              "  v_xor_b32_e32     v54, v54, v60       ; GFX12: XOR half<<4 into b_rd_xor\n"
              "  v_lshl_add_u32    v59, v52, 3, v59    ; w_row0 = wave*16 + half*8\n"
            : "  v_add_nc_u32_e32  v59, v59, v52       ; w_row0 = wave*16 + half\n");
    out += buf;
    std::snprintf(buf, sizeof(buf),
        "  v_and_b32_e32     v62, 7, v48         ; k = tid & 7\n"
        "  v_lshlrev_b32_e32 v56, 3, v62         ; c_base = k * 8\n"
        "  v_and_b32_e32     v60, 7, v55         ; r_base & 7\n"
        "  v_lshrrev_b32_e32 v61, 3, v55         ; r_base >> 3\n"
        "  v_xor_b32_e32     v63, v62, v61       ; k ^ (r_base >> 3)\n"
        "  v_xor_b32_e32     v61, v63, v60       ; k ^ (r_base >> 3) ^ (r_base & 7)\n"
        "  v_lshlrev_b32_e32 v57, 7, v55         ; r_base * 128\n"
        "  v_lshl_or_b32     v57, v61, 4, v57    ; v57 = ld_wrm_xor\n"
        "  v_lshlrev_b32_e32 v58, 10, v62        ; k * 1024\n"
        "  v_lshl_or_b32     v58, v63, 4, v58    ; | ((k ^ (r_base>>3)) << 4)\n"
        "  v_lshl_or_b32     v58, v60, 1, v58    ; v58 = ld_wtr_xor\n\n"
        "  ; Step 1: Load g, beta & prefix-sum G[0..63] (save beta in v168 across Step 4B!)\n"
        "  v_mov_b32_e32 v32, 0\n  v_mov_b32_e32 v33, 0\n  v_mov_b32_e32 v168, 0\n"
        "  v_lshlrev_b32_e32 v35, 2, v48\n"
        "  v_cmp_gt_u32_e32 vcc_lo, 64, v48\n"
        "  s_mov_b32 s60, vcc_lo\n"
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwypf_gb0\n"
        "  v_add_nc_u32_e32 v34, s53, v48\n"
        "  v_cmp_gt_u32_e32 vcc_lo, s30, v34\n"
        "  s_and_saveexec_b32 s62, vcc_lo\n"
        "  s_cbranch_execz .Lwypf_gb1\n"
        "  v_mul_lo_u32 v44, v34, s43\n  v_mul_hi_u32 v45, v34, s43\n"
        "  v_add_co_u32 v44, vcc_lo, s12, v44\n  v_add_co_ci_u32_e32 v45, vcc_lo, s13, v45, vcc_lo\n"
        "  global_load_b32 v32, v[44:45], off\n"
        "  v_mul_lo_u32 v44, v34, s46\n  v_mul_hi_u32 v45, v34, s46\n"
        "  v_add_co_u32 v44, vcc_lo, s14, v44\n  v_add_co_ci_u32_e32 v45, vcc_lo, s15, v45, vcc_lo\n"
        "  global_load_b32 v33, v[44:45], off\n"
        "  s_waitcnt vmcnt(0)\n"
        ".Lwypf_gb1:\n  s_mov_b32 exec_lo, s62\n"
        "  v_mov_b32_e32 v168, v33\n"
        "  ds_store_b32 v35, v32 offset:%d\n"
        "  ds_store_b32 v35, v33 offset:%d\n"
        ".Lwypf_gb0:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n",
        G_OFF, BETA_OFF);
    out += buf;

    // Intra-wave lockstep Hillis-Steele prefix sum (Wave 0: 0..31, Wave 1: 32..63 -> 0 barriers!)
    for (int step = 1; step <= 16; step *= 2) {
        std::snprintf(buf, sizeof(buf),
            "  s_and_saveexec_b32 s61, s60\n"
            "  s_cbranch_execz .Lwypf_psw_%d\n"
            "  v_cmp_le_u32_e32 vcc_lo, %d, v50\n"
            "  s_and_saveexec_b32 s62, vcc_lo\n"
            "  s_cbranch_execz .Lwypf_ps_%d\n"
            "  v_subrev_nc_u32_e32 v36, %d, v48\n  v_lshlrev_b32_e32 v36, 2, v36\n"
            "  ds_load_b32 v37, v36 offset:%d\n  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v32, v32, v37\n"
            ".Lwypf_ps_%d:\n  s_mov_b32 exec_lo, s62\n"
            "  ds_store_b32 v35, v32 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            ".Lwypf_psw_%d:\n  s_mov_b32 exec_lo, s61\n",
            step, step, step, step, G_OFF, step, G_OFF, step);
        out += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_barrier\n"
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwypf_gfin\n"
        "  v_cmp_le_u32_e32 vcc_lo, 32, v48\n"
        "  s_and_saveexec_b32 s62, vcc_lo\n"
        "  s_cbranch_execz .Lwypf_w1dn\n"
        "  v_mov_b32_e32 v36, 124\n"
        "  ds_load_b32 v37, v36 offset:%d\n  s_waitcnt lgkmcnt(0)\n"
        "  v_add_f32_e32 v32, v32, v37\n"
        "  ds_store_b32 v35, v32 offset:%d\n"
        ".Lwypf_w1dn:\n  s_mov_b32 exec_lo, s62\n"
        "  global_store_b32 v35, v32, s[16:17]\n"
        "  v_mul_f32_e32 v36, 0x3fb8aa3b, v32\n"
        "  v_exp_f32_e32 v36, v36\n"
        "  v_mul_f32_e32 v36, v33, v36\n"
        "  ds_store_b32 v35, v36 offset:%d\n"
        ".Lwypf_gfin:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n",
        G_OFF, G_OFF, BEG_OFF);
    out += buf;

    // Step 2+3 FUSED: P = Q @ K^T -> v[0:31] AND A = K @ K^T -> v[104:135]
    //   + Register-cache (b_eG * K0)_f16 -> v[136:151] and (b_eG * K1)_f16 -> v[152:167]
    //   (1.0x K DRAM reads instead of 2.5x! 50% fewer K LDS reads! 50% fewer exp2 transcendentals!)
    for (int i = 0; i < 32; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n", i, 104 + i);
        out += buf;
    }
    for (int half = 0; half < 2; ++half) {
        emit_g11_load_64x64_f16_xor(out, "wypf", half ? "pq1" : "pq0", 6, 25, 53, 30,
                                    half * 64, Q_OFF, -1, false,
                                    55, 56, 57, 58, 80, 61, 96, true, 170);
        emit_g11_load_64x64_f16_xor(out, "wypf", half ? "pk1" : "pk0", 8, 37, 53, 30,
                                    half * 64, K_OFF, BEG_OFF, false,
                                    55, 56, 57, 58, 80, 61, 96, true, 170,
                                    half ? 152 : 136);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        emit_g11_wmma_64x64_pa_xor(out, 0, 104, 53, Q_OFF, K_OFF, 54, 64, 88, 72, 80, 170, 171, is_gfx12);
        out += "  s_barrier\n";
    }

    // Fused Step 2+3 Epilogue: compute exp(G_r - G_c) ONCE for both P (tril -> F16 LDS[0..8191] -> P_va)
    // and A (strict tril * beta_r -> in-place v[104:135]), then store A_lds[0..17407]!
    std::snprintf(buf, sizeof(buf),
        "  v_readfirstlane_b32 s64, v49          ; wave (0..3)\n"
        "  s_waitcnt_depctr depctr_va_sdst(0)\n"
        "  v_lshlrev_b32_e32 v89, 7, v59         ; w_row0 * 128\n"
        "  v_lshlrev_b32_e32 v85, 1, v51         ; lane16 * 2\n"
        "  v_add_nc_u32_e32  v89, v89, v85\n"
        "  v_lshlrev_b32_e32 v83, 2, v51         ; lane16 * 4\n"
        "  v_lshlrev_b32_e32 v81, 2, v59         ; w_row0 * 4\n"
        "  v_mov_b32_e32 v88, 0\n"
        "  ds_load_b32 v40, v83 offset:%d\n"
        "  ds_load_b32 v41, v83 offset:%d\n"
        "  ds_load_b32 v42, v83 offset:%d\n"
        "  ds_load_b32 v43, v83 offset:%d\n"
        "  ds_load_b32 v64, v81 offset:%d\n"
        "  ds_load_b32 v65, v81 offset:%d\n"
        "  ds_load_b32 v66, v81 offset:%d\n"
        "  ds_load_b32 v67, v81 offset:%d\n"
        "  ds_load_b32 v68, v81 offset:%d\n"
        "  ds_load_b32 v69, v81 offset:%d\n"
        "  ds_load_b32 v70, v81 offset:%d\n"
        "  ds_load_b32 v71, v81 offset:%d\n"
        "  ds_load_b32 v72, v81 offset:%d\n"
        "  ds_load_b32 v73, v81 offset:%d\n"
        "  ds_load_b32 v74, v81 offset:%d\n"
        "  ds_load_b32 v75, v81 offset:%d\n"
        "  ds_load_b32 v76, v81 offset:%d\n"
        "  ds_load_b32 v77, v81 offset:%d\n"
        "  ds_load_b32 v78, v81 offset:%d\n"
        "  ds_load_b32 v79, v81 offset:%d\n"
        "  s_waitcnt lgkmcnt(0)\n",
        G_OFF, G_OFF + 64, G_OFF + 128, G_OFF + 192,
        G_OFF + 0 * row_step * 4, G_OFF + 1 * row_step * 4, G_OFF + 2 * row_step * 4, G_OFF + 3 * row_step * 4,
        G_OFF + 4 * row_step * 4, G_OFF + 5 * row_step * 4, G_OFF + 6 * row_step * 4, G_OFF + 7 * row_step * 4,
        BETA_OFF + 0 * row_step * 4, BETA_OFF + 1 * row_step * 4, BETA_OFF + 2 * row_step * 4, BETA_OFF + 3 * row_step * 4,
        BETA_OFF + 4 * row_step * 4, BETA_OFF + 5 * row_step * 4, BETA_OFF + 6 * row_step * 4, BETA_OFF + 7 * row_step * 4);
    out += buf;
    for (int ct = 0; ct < 4; ++ct) {
        if (ct > 0) {
            std::snprintf(buf, sizeof(buf),
                "  s_cmp_lt_u32 s64, %d\n"
                "  s_cbranch_scc0 .Lwypf_pa_ct_%d\n",
                ct, ct);
            out += buf;
            for (int r = 0; r < 8; ++r) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_store_b16 v89, v88 offset:%d\n"
                    "  v_mov_b32_e32 v%d, 0\n",
                    r * row_step * 128 + ct * 32, 104 + ct * 8 + r);
                out += buf;
            }
            std::snprintf(buf, sizeof(buf),
                "  s_branch .Lwypf_pa_ctdn_%d\n"
                ".Lwypf_pa_ct_%d:\n",
                ct, ct);
            out += buf;
        }
        for (int r = 0; r < 8; ++r) {
            const int preg = ct * 8 + r;
            const int areg = 104 + ct * 8 + r;
            std::snprintf(buf, sizeof(buf),
                "  v_sub_f32_e32 v86, v%d, v%d\n"
                "  v_mul_f32_e32 v86, 0x3fb8aa3b, v86\n"
                "  v_exp_f32_e32 v86, v86\n"
                "  v_add_nc_u32_e32 v80, %d, v59\n"
                "  v_add_nc_u32_e32 v87, %d, v51\n"
                "  v_mul_f32_e32 v90, v%d, v86\n"
                "  v_cmp_ge_u32_e32 vcc_lo, v80, v87\n"
                "  v_cndmask_b32_e32 v90, v88, v90, vcc_lo\n"
                "  v_cvt_f16_f32_e32 v90, v90\n"
                "  ds_store_b16 v89, v90 offset:%d\n"
                "  v_mul_f32_e32 v86, v%d, v86\n"
                "  v_mul_f32_e32 v86, v%d, v86\n"
                "  v_cmp_gt_u32_e32 vcc_lo, v80, v87\n"
                "  v_cndmask_b32_e32 v%d, v88, v86, vcc_lo\n",
                64 + r, 40 + ct, r * row_step, ct * 16,
                preg, r * row_step * 128 + ct * 32,
                72 + r, areg, areg);
            out += buf;
        }
        if (ct > 0) {
            std::snprintf(buf, sizeof(buf), ".Lwypf_pa_ctdn_%d:\n", ct);
            out += buf;
        }
    }
    out +=
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_lshlrev_b32_e32 v80, 11, v49        ; w * 2048\n"
        "  v_lshlrev_b32_e32 v81, 4,  v50        ; lane * 16\n"
        "  v_add_nc_u32_e32  v80, v80, v81\n"
        "  ds_load_b128 v[0:3],   v80 offset:0\n"
        "  ds_load_b128 v[4:7],   v80 offset:512\n"
        "  ds_load_b128 v[8:11],  v80 offset:1024\n"
        "  ds_load_b128 v[12:15], v80 offset:1536\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  global_store_b128 v80, v[0:3],   s[22:23] offset:0\n"
        "  global_store_b128 v80, v[4:7],   s[22:23] offset:512\n"
        "  global_store_b128 v80, v[8:11],  s[22:23] offset:1024\n"
        "  global_store_b128 v80, v[12:15], s[22:23] offset:1536\n"
        "  s_barrier\n";

    // Write scaled A_lds[0..17407] (stride 272 B = 0 bank conflicts!)
    std::snprintf(buf, sizeof(buf),
        "  s_mov_b32 s66, %d\n"
        "  v_mul_lo_u32      v84, v59, s66       ; w_row0 * T_STRIDE\n"
        "  v_lshlrev_b32_e32 v85, 2, v51\n"
        "  v_add_nc_u32_e32  v84, v84, v85       ; base A_lds addr for r=0\n",
        T_STRIDE);
    out += buf;
    for (int ct = 0; ct < 4; ++ct) {
        for (int r = 0; r < 8; ++r) {
            std::snprintf(buf, sizeof(buf),
                "  ds_store_b32 v84, v%d offset:%d\n",
                104 + ct * 8 + r, r * row_step * T_STRIDE + ct * 64);
            out += buf;
        }
    }
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n";

    // Step 4A: Register-Resident 16x16 Diagonal Block Inversion via v_readlane_b32 (0 LDS stalls, 0 barriers!)
    std::snprintf(buf, sizeof(buf),
        "  v_readfirstlane_b32 s64, v49          ; w (0..3)\n"
        "  s_waitcnt_depctr depctr_va_sdst(0)\n"
        "  s_lshl_b32 s65, s64, 4                ; r0 = w * 16\n"
        "  s_mul_i32  s66, s65, %d               ; r0 * 272\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v52       ; half == 0 (lanes 0..15)\n"
        "  s_and_saveexec_b32 s61, vcc_lo\n"
        "  v_add_nc_u32_e32  v80, s65, v51       ; col = r0 + lane16\n"
        "  v_lshlrev_b32_e32 v81, 2, v80         ; col * 4\n"
        "  v_add_nc_u32_e32  v82, s66, v81       ; addr(r0, col)\n",
        T_STRIDE);
    out += buf;
    for (int rr = 1; rr < 16; ++rr) {
        std::snprintf(buf, sizeof(buf), "  ds_load_b32 v%d, v82 offset:%d\n", rr, rr * T_STRIDE);
        out += buf;
    }
    out += "  v_mov_b32_e32 v83, 0\n"
           "  v_mov_b32_e32 v84, 0x3f800000\n"
           "  v_cmp_eq_u32_e32 vcc_lo, 0, v51\n"
           "  v_cndmask_b32_e32 v16, v83, v84, vcc_lo\n"
           "  s_waitcnt lgkmcnt(0)\n";
    for (int rr = 1; rr < 16; ++rr) {
        std::snprintf(buf, sizeof(buf), "  v_xor_b32_e32 v%d, 0x80000000, v%d\n", rr, rr);
        out += buf;
    }
    for (int rr = 1; rr < 16; ++rr) {
        std::snprintf(buf, sizeof(buf),
            "  v_cmp_eq_u32_e32 vcc_lo, %d, v51\n"
            "  v_cndmask_b32_e32 v%d, v83, v84, vcc_lo\n"
            "  v_readlane_b32 s72, v%d, 0\n",
            rr, 16 + rr, rr);
        out += buf;
        for (int kk = 0; kk < rr; ++kk) {
            const int cur_s = 72 + (kk & 1);
            const int nxt_s = 72 + ((kk + 1) & 1);
            if (kk + 1 < rr) {
                std::snprintf(buf, sizeof(buf),
                    "  v_readlane_b32 s%d, v%d, %d\n"
                    "  v_fmac_f32_e32 v%d, s%d, v%d\n",
                    nxt_s, rr, kk + 1, 16 + rr, cur_s, 16 + kk);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_fmac_f32_e32 v%d, s%d, v%d\n",
                    16 + rr, cur_s, 16 + kk);
            }
            out += buf;
        }
    }
    for (int rr = 0; rr < 16; ++rr) {
        std::snprintf(buf, sizeof(buf), "  ds_store_b32 v82, v%d offset:%d\n", 16 + rr, rr * T_STRIDE);
        out += buf;
    }
    out += "  s_waitcnt lgkmcnt(0)\n"
           "  s_mov_b32 exec_lo, s61\n"
           "  s_barrier\n\n";

    // Step 4B: 3 off-diagonal block rows rb = 1, 2, 3 using compact B_lds[16,48] (B_STRIDE=192 @ B_OFF=17408)
    std::snprintf(buf, sizeof(buf),
        "  v_and_b32_e32 v88, 7, v48             ; tid_c (0..7)\n"
        "  v_lshlrev_b32_e32 v83, 2, v88         ; tid_c * 4\n"
        "  s_mov_b32 s66, %d\n"
        "  s_mov_b32 s67, %d\n"
        "  v_mul_lo_u32 v89, v55, s67            ; r_loc * B_STRIDE (192)\n",
        T_STRIDE, B_STRIDE);
    out += buf;
    for (int rb = 1; rb <= 3; ++rb) {
        const int r0 = rb * 16;
        const int n_q = rb * 2; // 2, 4, 6
        std::snprintf(buf, sizeof(buf),
            "  ; Block row rb=%d (rows %d..%d, cols 0..%d)\n"
            "  v_add_nc_u32_e32 v80, %d, v55\n"
            "  v_mul_lo_u32     v81, v80, s66        ; r * 272\n",
            rb, r0, r0 + 15, r0 - 1, r0);
        out += buf;
        for (int q = 0; q < n_q; ++q) {
            std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", 16 + q);
            out += buf;
        }
        for (int k = 0; k < r0; k += 4) {
            const int n_act = (k / 8) + 1;
            std::snprintf(buf, sizeof(buf), "  ds_load_b128 v[64:67], v81 offset:%d\n", k * 4);
            out += buf;
            for (int q = 0; q < n_act; ++q) {
                for (int j = 0; j < 4; ++j) {
                    std::snprintf(buf, sizeof(buf),
                        "  ds_load_b32 v%d, v83 offset:%d\n",
                        24 + q * 4 + j, (k + j) * T_STRIDE + q * 32);
                    out += buf;
                }
            }
            out += "  s_waitcnt lgkmcnt(0)\n"
                   "  v_xor_b32_e32 v64, 0x80000000, v64\n"
                   "  v_xor_b32_e32 v65, 0x80000000, v65\n"
                   "  v_xor_b32_e32 v66, 0x80000000, v66\n"
                   "  v_xor_b32_e32 v67, 0x80000000, v67\n";
            for (int q = 0; q < n_act; ++q) {
                for (int j = 0; j < 4; ++j) {
                    std::snprintf(buf, sizeof(buf),
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                        16 + q, 64 + j, 24 + q * 4 + j);
                    out += buf;
                }
            }
        }
        out += "  v_add_nc_u32_e32 v85, v89, v83\n";
        for (int q = 0; q < n_q; ++q) {
            std::snprintf(buf, sizeof(buf),
                "  ds_store_b32 v85, v%d offset:%d\n",
                16 + q, B_OFF + q * 32);
            out += buf;
        }
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";

        std::snprintf(buf, sizeof(buf),
            "  ds_load_b128 v[0:3],   v81 offset:%d\n"
            "  ds_load_b128 v[4:7],   v81 offset:%d\n"
            "  ds_load_b128 v[8:11],  v81 offset:%d\n"
            "  ds_load_b128 v[12:15], v81 offset:%d\n",
            r0 * 4, r0 * 4 + 16, r0 * 4 + 32, r0 * 4 + 48);
        out += buf;
        for (int q = 0; q < n_q; ++q) {
            std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", 16 + q);
            out += buf;
        }
        for (int mg = 0; mg < 4; ++mg) {
            for (int q = 0; q < n_q; ++q) {
                for (int j = 0; j < 4; ++j) {
                    std::snprintf(buf, sizeof(buf),
                        "  ds_load_b32 v%d, v83 offset:%d\n",
                        24 + q * 4 + j, B_OFF + (mg * 4 + j) * B_STRIDE + q * 32);
                    out += buf;
                }
            }
            out += "  s_waitcnt lgkmcnt(0)\n";
            for (int q = 0; q < n_q; ++q) {
                for (int j = 0; j < 4; ++j) {
                    std::snprintf(buf, sizeof(buf),
                        "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                        16 + q, mg * 4 + j, 24 + q * 4 + j);
                    out += buf;
                }
            }
        }
        out += "  v_add_nc_u32_e32 v85, v81, v83\n";
        for (int q = 0; q < n_q; ++q) {
            std::snprintf(buf, sizeof(buf),
                "  ds_store_b32 v85, v%d offset:%d\n",
                16 + q, q * 32);
            out += buf;
        }
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
    }

    // Step 4C: Convert T_f32 (0..17407, stride 272B) -> T_f16 XOR-swizzled (0..8191, stride 128B)
    //          AND restore BETA_OFF (18688) from v168 for Step 5B!
    out += "  v_mul_lo_u32      v80, v55, s66\n"
           "  v_lshlrev_b32_e32 v81, 2, v56\n"
           "  v_add_nc_u32_e32  v80, v80, v81\n";
    for (int p = 0; p < 4; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  ds_load_b128 v[%d:%d], v80 offset:%d\n"
            "  ds_load_b128 v[%d:%d], v80 offset:%d\n",
            p * 8, p * 8 + 3, p * 16 * T_STRIDE, p * 8 + 4, p * 8 + 7, p * 16 * T_STRIDE + 16);
        out += buf;
    }
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
    for (int p = 0; p < 4; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  v_cvt_pkrtz_f16_f32_e32 v82, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v83, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v84, v%d, v%d\n"
            "  v_cvt_pkrtz_f16_f32_e32 v85, v%d, v%d\n",
            p*8+0, p*8+1, p*8+2, p*8+3, p*8+4, p*8+5, p*8+6, p*8+7);
        out += buf;
        if (p == 0) {
            out += "  ds_store_b128 v57, v[82:85] offset:0\n";
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_xor_b32_e32 v170, %d, v57\n"
                "  ds_store_b128 v170, v[82:85] offset:%d\n",
                p * 32, p * 2048);
            out += buf;
        }
    }
    std::snprintf(buf, sizeof(buf),
        "  s_and_saveexec_b32 s61, s60\n"
        "  s_cbranch_execz .Lwypf_rstb\n"
        "  v_lshlrev_b32_e32 v80, 2, v48\n"
        "  ds_store_b32 v80, v168 offset:%d\n"
        ".Lwypf_rstb:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n",
        BETA_OFF);
    out += buf;

    // Helper: wave-local LDS coalesce in K_OFF (8192..16383) -> 4x global_store_b128 to W_va or U_va!
    auto emit_store_wu_f16 = [&](int s_dst_lo, int half, bool use_slc) {
        const char * slc_s = use_slc ? " slc" : "";
        out += "  s_barrier\n"
               "  v_lshlrev_b32_e32 v80, 7, v59         ; w_row0 * 128\n"
               "  v_lshlrev_b32_e32 v81, 1, v51         ; lane16 * 2\n"
               "  v_add_nc_u32_e32  v80, v80, v81\n";
        for (int r = 0; r < 8; ++r) {
            for (int ct = 0; ct < 4; ++ct) {
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f16_f32_e32 v82, v%d\n"
                    "  ds_store_b16 v80, v82 offset:%d\n",
                    ct * 8 + r, K_OFF + r * row_step * 128 + ct * 32);
                out += buf;
            }
        }
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshlrev_b32_e32 v80, 11, v49        ; w * 2048\n"
            "  v_lshlrev_b32_e32 v81, 4,  v50        ; lane * 16\n"
            "  v_add_nc_u32_e32  v80, v80, v81\n"
            "  ds_load_b128 v[0:3],   v80 offset:%d\n"
            "  ds_load_b128 v[4:7],   v80 offset:%d\n"
            "  ds_load_b128 v[8:11],  v80 offset:%d\n"
            "  ds_load_b128 v[12:15], v80 offset:%d\n"
            "  v_lshlrev_b32_e32 v82, 4, v49         ; w * 16\n"
            "  v_lshrrev_b32_e32 v83, 3, v50         ; lane >> 3 (0..3)\n"
            "  v_add_nc_u32_e32  v82, v82, v83       ; row0\n"
            "  v_lshlrev_b32_e32 v82, 8, v82         ; row0 * 256\n"
            "  v_and_b32_e32     v83, 7, v50         ; lane & 7\n"
            "  v_lshlrev_b32_e32 v83, 4, v83         ; (lane & 7) * 16\n"
            "  v_add_nc_u32_e32  v82, v82, v83\n"
            "%s"
            "  s_waitcnt lgkmcnt(0)\n"
            "  global_store_b128 v82, v[0:3],   s[%d:%d] offset:0%s\n"
            "  global_store_b128 v82, v[4:7],   s[%d:%d] offset:1024%s\n"
            "  global_store_b128 v82, v[8:11],  s[%d:%d] offset:2048%s\n"
            "  global_store_b128 v82, v[12:15], s[%d:%d] offset:3072%s\n",
            K_OFF, K_OFF + 512, K_OFF + 1024, K_OFF + 1536,
            half ? "  v_add_nc_u32_e32  v82, 128, v82\n" : "",
            s_dst_lo, s_dst_lo + 1, slc_s,
            s_dst_lo, s_dst_lo + 1, slc_s,
            s_dst_lo, s_dst_lo + 1, slc_s,
            s_dst_lo, s_dst_lo + 1, slc_s);
        out += buf;
    };

    // Step 5A: W = T @ (b_eG * K) -> ZERO DRAM LOADS!! Reads register-cached v[136:151] / v[152:167]!
    for (int half = 0; half < 2; ++half) {
        emit_g11_store_reg_tr_xor(out, half ? 152 : 136, K_OFF, 58, 170);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        for (int i = 0; i < 32; ++i) {
            std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
            out += buf;
        }
        emit_g11_wmma_64x64_xor(out, 0, 53, Q_OFF, 54, K_OFF, 64, 72, 80, 170, 171, is_gfx12);
        emit_store_wu_f16(18, half, false);
        out += "  s_barrier\n";
    }

    // Step 5B: U = T @ (beta * V) -> U_va (F16, slc on V load & U store, exact all-zero skip on half=1!)
    for (int half = 0; half < 2; ++half) {
        if (half == 1) {
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_e32 v169, 0\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v48\n"
                "  s_and_saveexec_b32 s61, vcc_lo\n"
                "  s_cbranch_execz .Lwypf_v1fl0\n"
                "  v_mov_b32_e32 v80, 0\n"
                "  ds_store_b32 v80, v169 offset:%d\n"
                ".Lwypf_v1fl0:\n  s_mov_b32 exec_lo, s61\n"
                "  s_waitcnt lgkmcnt(0)\n  s_barrier\n",
                FLAG_OFF);
            out += buf;
        }
        emit_g11_load_64x64_f16_xor(out, "wypf", half ? "vt1" : "vt0", 10, 40, 53, 30,
                                    half * 64, K_OFF, BETA_OFF, true,
                                    55, 56, 57, 58, 80, 61, 96, true, 170,
                                    -1, half ? 169 : -1);
        if (half == 1) {
            std::snprintf(buf, sizeof(buf),
                "  v_and_b32_e32 v169, 0x7fff7fff, v169\n"
                "  v_cmp_ne_u32_e32 vcc_lo, 0, v169\n"
                "  s_waitcnt_depctr depctr_va_sdst(0)\n"
                "  s_cmp_eq_u32 vcc_lo, 0\n"
                "  s_cbranch_scc1 .Lwypf_v1z_w\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v50\n"
                "  s_and_saveexec_b32 s61, vcc_lo\n"
                "  v_mov_b32_e32 v80, 0\n"
                "  v_mov_b32_e32 v81, 1\n"
                "  ds_store_b32 v80, v81 offset:%d\n"
                "  s_mov_b32 exec_lo, s61\n"
                ".Lwypf_v1z_w:\n"
                "  s_waitcnt lgkmcnt(0)\n  s_barrier\n"
                "  v_mov_b32_e32 v80, 0\n"
                "  ds_load_b32 v81, v80 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_readfirstlane_b32 s64, v81\n"
                "  s_waitcnt_depctr depctr_va_sdst(0)\n"
                "  s_cmp_eq_u32 s64, 0\n"
                "  s_cbranch_scc0 .Lwypf_v1_run\n"
                "  v_mov_b32_e32 v0, 0\n  v_mov_b32_e32 v1, 0\n  v_mov_b32_e32 v2, 0\n  v_mov_b32_e32 v3, 0\n"
                "  v_lshlrev_b32_e32 v82, 4, v49\n"
                "  v_lshrrev_b32_e32 v83, 3, v50\n"
                "  v_add_nc_u32_e32  v82, v82, v83\n"
                "  v_lshlrev_b32_e32 v82, 8, v82\n"
                "  v_and_b32_e32     v83, 7, v50\n"
                "  v_lshlrev_b32_e32 v83, 4, v83\n"
                "  v_add_nc_u32_e32  v82, v82, v83\n"
                "  v_add_nc_u32_e32  v82, 128, v82\n"
                "  global_store_b128 v82, v[0:3], s[20:21] offset:0 slc\n"
                "  global_store_b128 v82, v[0:3], s[20:21] offset:1024 slc\n"
                "  global_store_b128 v82, v[0:3], s[20:21] offset:2048 slc\n"
                "  global_store_b128 v82, v[0:3], s[20:21] offset:3072 slc\n"
                "  s_endpgm\n"
                ".Lwypf_v1_run:\n",
                FLAG_OFF, FLAG_OFF);
            out += buf;
        } else {
            out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
        }
        for (int i = 0; i < 32; ++i) {
            std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
            out += buf;
        }
        emit_g11_wmma_64x64_xor(out, 0, 53, Q_OFF, 54, K_OFF, 64, 72, 80, 170, 171, is_gfx12);
        emit_store_wu_f16(20, half, true);
        if (half == 0) out += "  s_barrier\n";
    }
    out += "  s_endpgm\n.end_kernel\n\n";
}

// =============================================================================
// 6. gdn_wy_recur_out_f16_d128_gfx11:
//    Fused Recurrence + Output kernel! grid = { 4, H, B }, WG = 128, LDS = 23552 B
//    - M[j0..j0+31, 0..127] stays 100% resident in v[0:31] across ALL chunks!
//    - ZERO S_all global traffic (67 MB deleted!) & ZERO Unew global traffic (32 MB deleted!)
//    - Reads F16 W, U, P (2x less DRAM than F32!) and shares M_lds between W@M^T & Q_g@M^T!
// =============================================================================
static inline void emit_gdn_wy_recur_out_f16_d128_gfx11(std::string & out, bool is_gfx12 = false) {
    const int row_step = is_gfx12 ? 1 : 2;
    constexpr int A0_OFF    = 0;     // [64,64] F16 stride 144 B (9216 B)
    constexpr int A1_OFF    = 9216;  // [64,64] F16 stride 144 B (9216 B)
    constexpr int M_OFF     = 18432; // [32,64] F16 stride 144 B (4608 B)
    constexpr int KSC_OFF   = 23040; // 256 B: exp(G_last - G[t])
    constexpr int EG_OFF    = 23296; // 256 B: exp(G[t])
    constexpr int LDS_BYTES = 23552; // < 32 KiB -> 2 WGs/CU
    char buf[4096];

    std::snprintf(buf, sizeof(buf),
        "\n.kernel gdn_wy_recur_out_f16_d128_gfx11\n"
        "  .workgroup_id x y z\n"
        "  .vgprs 120\n"
        "  .sgprs 80\n"
        "  .lds %d\n"
        "  .kernarg_size 256\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 256\n\n"
        "  v_mov_b32_e32 v48, v0                 ; tid (0..127)\n"
        "  s_load_b64  s[6:7],   s[0:1], 0x00    ; q_va[6:7]\n"
        "  s_load_b64  s[8:9],   s[0:1], 0x08    ; k_va[8:9]\n"
        "  s_load_b64  s[10:11], s[0:1], 0x28    ; st_va[10:11]\n"
        "  s_load_b128 s[12:15], s[0:1], 0x30    ; dst_va[12:13], s_out_va[14:15]\n"
        "  s_load_b128 s[16:19], s[0:1], 0x40    ; G_va[16:17], W_va[18:19] (F16)\n"
        "  s_load_b128 s[20:23], s[0:1], 0x50    ; U_va[20:21] (F16), P_va[22:23] (F16)\n"
        "  s_load_b128 s[28:31], s[0:1], 0x88    ; H(28), H_k(29), T(30), B(31)\n"
        "  s_load_b128 s[32:35], s[0:1], 0x98    ; n_chunks(32), rq3(33), rk3(34), flags(35)\n"
        "  s_load_b64  s[36:37], s[0:1], 0xa8    ; scale(36), st_seq_stride(37)\n"
        "  s_load_b64  s[38:39], s[0:1], 0xb0    ; q_nb1(38), q_nb2(39)\n"
        "  s_load_b64  s[40:41], s[0:1], 0xb8    ; q_nb3(40), k_nb1(41)\n"
        "  s_load_b64  s[42:43], s[0:1], 0xc0    ; k_nb2(42), k_nb3(43)\n"
        "  s_waitcnt lgkmcnt(0)\n\n"
        "  s_lshl_b32 s52, s2, 5                 ; j0 = j_tile * 32\n",
        LDS_BYTES);
    out += buf;

    emit_g11_adv_hb(out, "wyro", "q", 6, 3, 29, 4, 33, 38, 40, 64, 65, 66);
    emit_g11_adv_hb(out, "wyro", "k", 8, 3, 29, 4, 34, 41, 43, 64, 65, 66);
    std::snprintf(buf, sizeof(buf),
        "  ; Advance st_va (s[10:11]) and s_out_va (s[14:15])\n"
        "  s_mul_i32 s64, s4, s37\n  s_mul_hi_u32 s65, s4, s37\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_lshl_b32 s64, s3, 16\n  s_lshr_b32 s65, s3, 16\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, s65\n"
        "  s_lshl_b32 s64, s52, 9\n  s_add_u32 s10, s10, s64\n  s_addc_u32 s11, s11, 0\n"
        "  s_mul_i32 s55, s4, s28\n  s_add_u32 s55, s55, s3\n"
        "  s_lshl_b32 s64, s55, 16\n  s_lshr_b32 s65, s55, 16\n  s_add_u32 s14, s14, s64\n  s_addc_u32 s15, s15, s65\n"
        "  s_lshl_b32 s64, s52, 9\n  s_add_u32 s14, s14, s64\n  s_addc_u32 s15, s15, 0\n"
        "  ; Advance G_va, W_va (F16 16KB/c), U_va (F16 16KB/c + j0*2), P_va (F16 8KB/c)\n"
        "  s_mul_i32 s55, s55, s32\n"
        "  s_lshl_b32 s64, s55, 8\n   s_lshr_b32 s65, s55, 24\n  s_add_u32 s16, s16, s64\n  s_addc_u32 s17, s17, s65\n"
        "  s_lshl_b32 s64, s55, 14\n  s_lshr_b32 s65, s55, 18\n  s_add_u32 s18, s18, s64\n  s_addc_u32 s19, s19, s65\n"
        "  s_add_u32 s20, s20, s64\n  s_addc_u32 s21, s21, s65\n"
        "  s_lshl_b32 s64, s52, 1\n   s_add_u32 s20, s20, s64\n  s_addc_u32 s21, s21, 0\n"
        "  s_lshl_b32 s64, s55, 13\n  s_lshr_b32 s65, s55, 19\n  s_add_u32 s22, s22, s64\n  s_addc_u32 s23, s23, s65\n"
        "  ; Pre-offset dst_va by j0 * 4 (s52 << 2) and compute b*T -> s54\n"
        "  s_lshl_b32 s64, s52, 2\n   s_add_u32 s12, s12, s64\n  s_addc_u32 s13, s13, 0\n"
        "  s_mul_i32 s54, s4, s30                ; b * T\n\n"
        "  ; Thread geometry (v48..v63)\n"
        "  s_mov_b32         s63, %d\n"
        "  v_lshrrev_b32_e32 v49, 5, v48         ; wave (0..3)\n"
        "  v_and_b32_e32     v50, 31, v48        ; lane\n"
        "  v_and_b32_e32     v51, 15, v50        ; lane16\n"
        "  v_bfe_u32         v52, v50, 4, 1      ; half\n"
        "  v_lshrrev_b32_e32 v60, 1, v49         ; wj (0..1)\n"
        "  v_and_b32_e32     v61, 1, v49         ; wi (0..1)\n"
        "  v_readfirstlane_b32 s59, v61          ; s59 = wi (0 or 1)\n"
        "  v_lshlrev_b32_e32 v62, 4, v60\n  %s ; j_loc0\n"
        "  v_lshlrev_b32_e32 v53, 9, v62\n  v_lshlrev_b32_e32 v63, 8, v61\n  v_add_nc_u32_e32 v53, v53, v63\n"
        "  v_lshlrev_b32_e32 v63, 2, v51\n  v_add_nc_u32_e32 v53, v53, v63 ; m_glob_off0\n"
        "  v_mul_lo_u32      v54, v62, s63\n  v_lshlrev_b32_e32 v63, 1, v51\n  v_add_nc_u32_e32 v54, v54, v63\n"
        "  v_add_nc_u32_e32  v54, %d, v54        ; m_lds_wr\n"
        "  v_lshrrev_b32_e32 v55, 3, v48\n"
        "  v_and_b32_e32     v56, 7, v48\n  v_lshlrev_b32_e32 v56, 3, v56\n"
        "  v_mul_lo_u32      v57, v55, s63\n  v_lshlrev_b32_e32 v63, 1, v56\n  v_add_nc_u32_e32 v57, v57, v63\n"
        "  v_mul_lo_u32      v58, v56, s63\n  v_lshlrev_b32_e32 v63, 1, v55\n  v_add_nc_u32_e32 v58, v58, v63\n"
        "  v_lshlrev_b32_e32 v59, 4, v49\n  v_add_nc_u32_e32 v59, v59, v51\n  v_mul_lo_u32 v59, v59, s63\n"
        "  v_lshlrev_b32_e32 v63, 4, v60\n  v_add_nc_u32_e32 v63, v63, v51\n  v_mul_lo_u32 v61, v63, s63\n  v_add_nc_u32_e32 v61, %d, v61\n"
        "  v_and_b32_e32     v62, 1, v49\n  v_lshlrev_b32_e32 v62, 6, v62\n  v_add_nc_u32_e32 v62, v62, v51\n  v_mul_lo_u32 v62, v62, s63\n"
        "  v_mul_lo_u32      v60, v51, s63\n  v_add_nc_u32_e32 v60, %d, v60\n"
        "%s"
        "  v_lshlrev_b32_e32 v63, 4, v49\n  %s ; w_row0\n\n"
        "  ; Load initial state M[j0..j0+31, 0..127] -> v[0:31]\n",
        GDN11_F16_STRIDE,
        is_gfx12 ? "v_lshl_add_u32 v62, v52, 3, v62" : "v_add_nc_u32_e32 v62, v62, v52",
        M_OFF, M_OFF, M_OFF,
        is_gfx12
            ? "  v_lshl_add_u32 v59, v52, 4, v59\n"
              "  v_lshl_add_u32 v60, v52, 4, v60\n"
              "  v_lshl_add_u32 v61, v52, 4, v61\n"
              "  v_lshl_add_u32 v62, v52, 4, v62\n"
            : "",
        is_gfx12 ? "v_lshl_add_u32 v63, v52, 3, v63" : "v_add_nc_u32_e32 v63, v63, v52");
    out += buf;

    if (is_gfx12) {
        for (int bi = 0; bi < 4; ++bi) {
            for (int r = 0; r < 8; ++r) {
                std::snprintf(buf, sizeof(buf),
                    "  global_load_b32 v%d, v53, s[10:11] offset:%d slc\n",
                    bi * 8 + r, r * 512 + bi * 64);
                out += buf;
            }
        }
    } else {
        out += "  v_add_nc_u32_e32 v96, 4096, v53\n";
        for (int bi = 0; bi < 4; ++bi) {
            for (int r = 0; r < 8; ++r) {
                std::snprintf(buf, sizeof(buf),
                    "  global_load_b32 v%d, v%d, s[10:11] offset:%d slc\n",
                    bi * 8 + r, (r < 4) ? 53 : 96, (r & 3) * 1024 + bi * 64);
                out += buf;
            }
        }
    }
    out += "  s_waitcnt vmcnt(0)\n"
           "  s_mov_b32 s56, 0                      ; c = 0\n"
           ".Lwyro_clp:\n"
           "  s_cmp_lt_u32 s56, s32\n  s_cbranch_scc0 .Lwyro_cdone\n"
           "  s_lshl_b32 s53, s56, 6                ; t0 = c * 64\n\n";

    // A) Load G[0..63] -> EG_OFF (exp(G[t])), KSC_OFF (exp(G_last - G[t])), s58 = exp(G_last)
    std::snprintf(buf, sizeof(buf),
        "  s_load_b32 s57, s[16:17], 0xfc\n"
        "  v_cmp_gt_u32_e32 vcc_lo, 64, v48\n"
        "  s_and_saveexec_b32 s61, vcc_lo\n"
        "  s_cbranch_execz .Lwyro_gdn\n"
        "  v_lshlrev_b32_e32 v96, 2, v48\n"
        "  global_load_b32 v97, v96, s[16:17]\n"
        "  s_waitcnt vmcnt(0) lgkmcnt(0)\n"
        "  v_mul_f32_e32 v98, 0x3fb8aa3b, v97\n  v_exp_f32_e32 v98, v98\n"
        "  ds_store_b32 v96, v98 offset:%d\n"
        "  v_sub_f32_e32 v98, s57, v97\n"
        "  v_mul_f32_e32 v98, 0x3fb8aa3b, v98\n  v_exp_f32_e32 v98, v98\n"
        "  ds_store_b32 v96, v98 offset:%d\n"
        ".Lwyro_gdn:\n  s_mov_b32 exec_lo, s61\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n"
        "  v_mov_b32_e32 v98, s57\n"
        "  v_mul_f32_e32 v98, 0x3fb8aa3b, v98\n  v_exp_f32_e32 v98, v98\n"
        "  v_readfirstlane_b32 s58, v98          ; exp(G_last)\n\n"
        "  ; B) Zero WS (v[32:47]) and O (v[80:95]), then shared M_lds pass for W@M^T AND Q_g@M^T!\n",
        EG_OFF, KSC_OFF);
    out += buf;

    for (int i = 32; i < 48; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }
    for (int i = 80; i < 96; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        out += buf;
    }

    for (int half = 0; half < 2; ++half) {
        // Issue ALL 4x global_load_b128 for W_half (F16!) into v[64:79], then hide M_half cvt+ds_store_b16 behind W DRAM!
        std::snprintf(buf, sizeof(buf),
            "  v_lshlrev_b32_e32 v96, 8, v55\n"
            "  v_lshlrev_b32_e32 v97, 1, v56\n"
            "  v_add_nc_u32_e32  v96, v96, v97\n"
            "%s"
            "  v_add_nc_u32_e32  v97, 4096, v96\n"
            "  v_add_nc_u32_e32  v98, 8192, v96\n"
            "  v_add_nc_u32_e32  v99, 12288, v96\n"
            "  global_load_b128  v[64:67], v96, s[18:19]\n"
            "  global_load_b128  v[68:71], v97, s[18:19]\n"
            "  global_load_b128  v[72:75], v98, s[18:19]\n"
            "  global_load_b128  v[76:79], v99, s[18:19]\n"
            "  s_cmp_eq_u32 s59, %d\n  s_cbranch_scc0 .Lwyro_mh_%d\n",
            half ? "  v_add_nc_u32_e32  v96, 128, v96\n" : "",
            half, half);
        out += buf;
        for (int bi = 0; bi < 4; ++bi) {
            for (int r = 0; r < 8; ++r) {
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f16_f32_e32 v96, v%d\n"
                    "  ds_store_b16 v54, v96 offset:%d\n",
                    bi * 8 + r, r * row_step * GDN11_F16_STRIDE + bi * 32);
                out += buf;
            }
        }
        std::snprintf(buf, sizeof(buf),
            ".Lwyro_mh_%d:\n"
            "  s_waitcnt vmcnt(0)\n"
            "  ds_store_b128 v57, v[64:67] offset:%d\n"
            "  ds_store_b128 v57, v[68:71] offset:%d\n"
            "  ds_store_b128 v57, v[72:75] offset:%d\n"
            "  ds_store_b128 v57, v[76:79] offset:%d\n",
            half,
            A0_OFF,
            A0_OFF + 16 * GDN11_F16_STRIDE,
            A0_OFF + 32 * GDN11_F16_STRIDE,
            A0_OFF + 48 * GDN11_F16_STRIDE);
        out += buf;
        // Load Q_g_half (F32 * EG_OFF -> F16) -> A1_OFF (9216..18431) via 2-pass pipelined loader!
        emit_g11_load_64x64_f16(out, "wyro", half ? "qg1" : "qg0", 6, 39, 53, 30,
                                half * 64, A1_OFF, EG_OFF, false,
                                55, 56, 57, 58, 96, 61, 112, false);
        out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";

        // Back-to-back WMMA sharing M_lds, W & Q_g: 50% less LDS traffic + 100% overlapped loads!
        for (int kk = 0; kk < 4; ++kk) {
            if (is_gfx12) {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128 v[64:67],   v59 offset:%d\n"
                    "  ds_load_b128 v[72:75],   v60 offset:%d\n"
                    "  ds_load_b128 v[96:99],   v59 offset:%d\n"
                    "  ds_load_b128 v[104:107], v60 offset:%d\n"
                    "  s_waitcnt lgkmcnt(2)\n"
                    "  v_wmma_f32_16x16x16_f16 v[32:39], v[64:67], v[72:75], v[32:39]\n"
                    "  s_waitcnt lgkmcnt(1)\n"
                    "  v_wmma_f32_16x16x16_f16 v[80:87], v[96:99], v[72:75], v[80:87]\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[40:47], v[64:67], v[104:107], v[40:47]\n"
                    "  v_wmma_f32_16x16x16_f16 v[88:95], v[96:99], v[104:107], v[88:95]\n",
                    A0_OFF + kk * 32,
                    kk * 32,
                    A1_OFF + kk * 32,
                    2304 + kk * 32);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  ds_load_b128 v[64:67],   v59 offset:%d\n"
                    "  ds_load_b128 v[68:71],   v59 offset:%d\n"
                    "  ds_load_b128 v[72:75],   v60 offset:%d\n"
                    "  ds_load_b128 v[76:79],   v60 offset:%d\n"
                    "  ds_load_b128 v[96:99],   v59 offset:%d\n"
                    "  ds_load_b128 v[100:103], v59 offset:%d\n"
                    "  ds_load_b128 v[104:107], v60 offset:%d\n"
                    "  ds_load_b128 v[108:111], v60 offset:%d\n"
                    "  s_waitcnt lgkmcnt(4)\n"
                    "  v_wmma_f32_16x16x16_f16 v[32:39], v[64:71], v[72:79], v[32:39]\n"
                    "  s_waitcnt lgkmcnt(2)\n"
                    "  v_wmma_f32_16x16x16_f16 v[80:87], v[96:103], v[72:79], v[80:87]\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  v_wmma_f32_16x16x16_f16 v[40:47], v[64:71], v[104:111], v[40:47]\n"
                    "  v_wmma_f32_16x16x16_f16 v[88:95], v[96:103], v[104:111], v[88:95]\n",
                    A0_OFF + kk * 32, A0_OFF + kk * 32 + 16,
                    kk * 32, kk * 32 + 16,
                    A1_OFF + kk * 32, A1_OFF + kk * 32 + 16,
                    2304 + kk * 32, 2304 + kk * 32 + 16);
            }
            out += buf;
        }
        out += "  s_barrier\n";
    }

    // C) Coalesced 2x b128 U load (slc) + 4x b128 P load in ONE batch!
    //    Hide wave-local U_new = U - WS -> M_OFF behind P's 4 DRAM loads (ZERO extra barriers!)
    std::snprintf(buf, sizeof(buf),
        "  ; Wave-local coalesced U[w*16..w*16+15, j0..j0+31] F16 load (2x global_load_b128 slc)\n"
        "  v_lshrrev_b32_e32 v96, 2, v50         ; ur = lane >> 2 (0..7)\n"
        "  v_and_b32_e32     v97, 3, v50         ; uc_idx = lane & 3 (0..3)\n"
        "  v_lshlrev_b32_e32 v98, 4, v49         ; w * 16\n"
        "  v_add_nc_u32_e32  v96, v98, v96       ; w*16 + ur\n"
        "  v_lshlrev_b32_e32 v96, 8, v96         ; * 256 (U F16 row stride)\n"
        "  v_lshl_add_u32    v96, v97, 4, v96    ; + uc_idx * 16\n"
        "  global_load_b128  v[64:67], v96, s[20:21] offset:0 slc\n"
        "  global_load_b128  v[68:71], v96, s[20:21] offset:2048 slc\n"
        "  ; Issue ALL 4x global_load_b128 of P[c] (stride 128 B) into v[100:115] in parallel!\n"
        "  v_lshlrev_b32_e32 v98, 7, v55         ; v_rb * 128\n"
        "  v_lshl_add_u32    v98, v56, 1, v98    ; + v_cb * 2\n"
        "  v_add_nc_u32_e32  v99, 4096, v98\n"
        "  global_load_b128  v[100:103], v98, s[22:23] offset:0\n"
        "  global_load_b128  v[104:107], v98, s[22:23] offset:2048\n"
        "  global_load_b128  v[108:111], v99, s[22:23] offset:0\n"
        "  global_load_b128  v[112:115], v99, s[22:23] offset:2048\n"
        "  ; Prepare wave-local U staging in A1_OFF + w*1024 and U_new^T write addr in M_OFF\n"
        "  v_lshlrev_b32_e32 v96, 10, v49        ; w * 1024\n"
        "  v_lshl_add_u32    v97, v50, 4, v96\n"
        "  v_add_nc_u32_e32  v97, %d, v97        ; u_lds_wr = A1_OFF + w*1024 + lane*16\n"
        "  v_lshl_add_u32    v96, v52, %d, v96   ; w*1024 + half*(64 or 512)\n"
        "  v_lshl_add_u32    v96, v51, 1, v96    ; + lane16*2\n"
        "  v_add_nc_u32_e32  v96, %d, v96        ; u_lds_rd\n"
        "  v_mul_lo_u32      v98, v51, s63\n"
        "  v_lshl_add_u32    v98, v63, 1, v98\n"
        "  v_add_nc_u32_e32  v98, %d, v98        ; unewT_lds_wr0\n"
        "  s_waitcnt vmcnt(4)\n"
        "  ds_store_b128     v97, v[64:67] offset:0\n"
        "  ds_store_b128     v97, v[68:71] offset:512\n"
        "  s_waitcnt lgkmcnt(0)\n",
        A1_OFF, is_gfx12 ? 9 : 6, A1_OFF, M_OFF);
    out += buf;
    for (int ct = 0; ct < 2; ++ct) {
        for (int r = 0; r < 8; ++r) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_u16 v%d, v96 offset:%d\n",
                64 + ct * 8 + r, r * row_step * 64 + ct * 32);
            out += buf;
        }
    }
    out += "  s_waitcnt lgkmcnt(0)\n";
    for (int ct = 0; ct < 2; ++ct) {
        for (int r = 0; r < 8; ++r) {
            const int ureg = 64 + ct * 8 + r;
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_sub_f32_e32     v%d, v%d, v%d\n"
                "  v_cvt_f16_f32_e32 v%d, v%d\n"
                "  ds_store_b16 v98, v%d offset:%d\n",
                ureg, ureg, ureg, ureg, 32 + ct * 8 + r, ureg, ureg, ureg,
                ct * 2304 + r * row_step * 2);
            out += buf;
        }
    }
    std::snprintf(buf, sizeof(buf),
        "  s_waitcnt vmcnt(0)\n"
        "  ds_store_b128 v57, v[100:103] offset:%d\n"
        "  ds_store_b128 v57, v[104:107] offset:%d\n"
        "  ds_store_b128 v57, v[108:111] offset:%d\n"
        "  ds_store_b128 v57, v[112:115] offset:%d\n"
        "  s_waitcnt lgkmcnt(0)\n  s_barrier\n\n"
        "  ; D) O += P[c] @ U_new (reusing U_new^T in M_lds!) -> wave-local LDS coalesce -> 4x global_store_b128 slc!\n",
        A0_OFF,
        A0_OFF + 16 * GDN11_F16_STRIDE,
        A0_OFF + 32 * GDN11_F16_STRIDE,
        A0_OFF + 48 * GDN11_F16_STRIDE);
    out += buf;

    for (int kk = 0; kk < 4; ++kk) {
        if (is_gfx12) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[64:67],   v59 offset:%d\n"
                "  ds_load_b128 v[72:75],   v60 offset:%d\n"
                "  ds_load_b128 v[96:99],   v60 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_f32_16x16x16_f16 v[80:87], v[64:67], v[72:75], v[80:87]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[88:95], v[64:67], v[96:99], v[88:95]\n",
                A0_OFF + kk * 32,
                kk * 32,
                2304 + kk * 32);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[64:67],   v59 offset:%d\n"
                "  ds_load_b128 v[68:71],   v59 offset:%d\n"
                "  ds_load_b128 v[72:75],   v60 offset:%d\n"
                "  ds_load_b128 v[76:79],   v60 offset:%d\n"
                "  ds_load_b128 v[96:99],   v60 offset:%d\n"
                "  ds_load_b128 v[100:103], v60 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n"
                "  v_wmma_f32_16x16x16_f16 v[80:87], v[64:71], v[72:79], v[80:87]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[88:95], v[64:71], v[96:103], v[88:95]\n",
                A0_OFF + kk * 32, A0_OFF + kk * 32 + 16,
                kk * 32, kk * 32 + 16,
                2304 + kk * 32, 2304 + kk * 32 + 16);
        }
        out += buf;
    }

    // Wave-local LDS coalesce O[80:95]*scale in A1_OFF + w*2048 -> 4x global_store_b128 slc (0 barriers!)
    std::snprintf(buf, sizeof(buf),
        "  v_lshlrev_b32_e32 v96, 11, v49        ; w * 2048\n"
        "  v_lshl_add_u32    v97, v52, %d, v96   ; w*2048 + half*(128 or 1024)\n"
        "  v_lshl_add_u32    v97, v51, 2, v97    ; + lane16*4\n"
        "  v_add_nc_u32_e32  v97, %d, v97        ; o_lds_wr\n",
        is_gfx12 ? 10 : 7, A1_OFF);
    out += buf;
    for (int r = 0; r < 8; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32 v100, s36, v%d\n"
            "  v_mul_f32_e32 v101, s36, v%d\n"
            "  ds_store_b32  v97, v100 offset:%d\n"
            "  ds_store_b32  v97, v101 offset:%d\n",
            80 + r, 88 + r, r * row_step * 128, r * row_step * 128 + 64);
        out += buf;
    }
    std::snprintf(buf, sizeof(buf),
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_lshl_add_u32    v98, v50, 4, v96\n"
        "  v_add_nc_u32_e32  v98, %d, v98        ; o_lds_rd = A1_OFF + w*2048 + lane*16\n"
        "  ds_load_b128      v[64:67], v98 offset:0\n"
        "  ds_load_b128      v[68:71], v98 offset:512\n"
        "  ds_load_b128      v[72:75], v98 offset:1024\n"
        "  ds_load_b128      v[76:79], v98 offset:1536\n"
        "  v_lshrrev_b32_e32 v104, 3, v50        ; sr = lane >> 3 (0..3)\n"
        "  v_and_b32_e32     v105, 7, v50\n"
        "  v_lshlrev_b32_e32 v105, 4, v105       ; sc = (lane & 7) * 16\n"
        "  v_lshl_add_u32    v106, v49, 4, v104  ; w*16 + sr\n"
        "  s_add_u32 s64, s53, 64\n"
        "  s_cmp_le_u32 s64, s30\n"
        "  s_cbranch_scc0 .Lwyro_st_slow\n"
        "  v_add_nc_u32_e32  v97, s53, v106      ; t0 + w*16 + sr\n"
        "  v_add_nc_u32_e32  v97, s54, v97       ; b*T + t\n"
        "  v_mul_lo_u32      v97, v97, s28       ; * H\n"
        "  v_add_nc_u32_e32  v97, s3,  v97       ; + h\n"
        "  v_lshlrev_b32_e32 v98, 9,  v97\n"
        "  v_lshrrev_b32_e32 v99, 23, v97\n"
        "  v_add_co_u32      v98, vcc_lo, s12, v98\n"
        "  v_add_co_ci_u32_e32 v99, vcc_lo, s13, v99, vcc_lo\n"
        "  v_add_co_u32      v98, vcc_lo, v98, v105\n"
        "  v_add_co_ci_u32_e32 v99, vcc_lo, 0, v99, vcc_lo\n"
        "  s_lshl_b32 s64, s28, 11               ; 4 * H * 512 (lo)\n"
        "  s_lshr_b32 s65, s28, 21               ; 4 * H * 512 (hi)\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  global_store_b128 v[98:99], v[64:67], off slc\n"
        "  v_add_co_u32      v98, vcc_lo, s64, v98\n"
        "  v_add_co_ci_u32_e32 v99, vcc_lo, s65, v99, vcc_lo\n"
        "  global_store_b128 v[98:99], v[68:71], off slc\n"
        "  v_add_co_u32      v98, vcc_lo, s64, v98\n"
        "  v_add_co_ci_u32_e32 v99, vcc_lo, s65, v99, vcc_lo\n"
        "  global_store_b128 v[98:99], v[72:75], off slc\n"
        "  v_add_co_u32      v98, vcc_lo, s64, v98\n"
        "  v_add_co_ci_u32_e32 v99, vcc_lo, s65, v99, vcc_lo\n"
        "  global_store_b128 v[98:99], v[76:79], off slc\n"
        "  s_branch .Lwyro_st_done\n.Lwyro_st_slow:\n"
        "  s_waitcnt lgkmcnt(0)\n",
        A1_OFF);
    out += buf;
    for (int p = 0; p < 4; ++p) {
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v96, %d, v106\n"
            "  v_add_nc_u32_e32  v97, s53, v96\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s30, v97\n"
            "  s_and_saveexec_b32 s61, vcc_lo\n"
            "  s_cbranch_execz .Lwyro_st_%d\n"
            "  v_add_nc_u32_e32  v97, s54, v97\n"
            "  v_mul_lo_u32      v97, v97, s28\n"
            "  v_add_nc_u32_e32  v97, s3,  v97\n"
            "  v_lshlrev_b32_e32 v98, 9,  v97\n"
            "  v_lshrrev_b32_e32 v99, 23, v97\n"
            "  v_add_co_u32      v98, vcc_lo, s12, v98\n"
            "  v_add_co_ci_u32_e32 v99, vcc_lo, s13, v99, vcc_lo\n"
            "  v_add_co_u32      v98, vcc_lo, v98, v105\n"
            "  v_add_co_ci_u32_e32 v99, vcc_lo, 0, v99, vcc_lo\n"
            "  global_store_b128 v[98:99], v[%d:%d], off slc\n"
            ".Lwyro_st_%d:\n  s_mov_b32 exec_lo, s61\n",
            p * 4, p, 64 + p * 4, 67 + p * 4, p);
        out += buf;
    }
    out += ".Lwyro_st_done:\n";

    // E) Decay M *= exp(G_last), load K_dec^T[128, 64] -> A0/A1 (2-pass pipelined!), M += U_new^T @ K_dec!
    for (int i = 0; i < 32; ++i) {
        std::snprintf(buf, sizeof(buf), "  v_mul_f32_e32 v%d, s58, v%d\n", i, i);
        out += buf;
    }
    out += "  s_barrier\n";
    emit_g11_load_64x64_f16(out, "wyro", "kd0", 8, 42, 53, 30, 0,  A0_OFF, KSC_OFF, true, 55, 56, 57, 58, 96, 61, 112, false);
    emit_g11_load_64x64_f16(out, "wyro", "kd1", 8, 42, 53, 30, 64, A1_OFF, KSC_OFF, true, 55, 56, 57, 58, 96, 61, 112, false);
    out += "  s_waitcnt lgkmcnt(0)\n  s_barrier\n";
    for (int kk = 0; kk < 4; ++kk) {
        if (is_gfx12) {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[64:67], v61 offset:%d\n"
                "  ds_load_b128 v[72:75], v62 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                kk * 32, kk * 32);
            out += buf;
            for (int bi = 0; bi < 4; ++bi) {
                const int cur_b = (bi & 1) ? 96 : 72;
                const int nxt_b = (bi & 1) ? 72 : 96;
                if (bi < 3) {
                    std::snprintf(buf, sizeof(buf),
                        "  ds_load_b128 v[%d:%d], v62 offset:%d\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[64:67], v[%d:%d], v[%d:%d]\n"
                        "  s_waitcnt lgkmcnt(0)\n",
                        nxt_b, nxt_b + 3, (bi + 1) * 2304 + kk * 32,
                        bi * 8, bi * 8 + 7, cur_b, cur_b + 3, bi * 8, bi * 8 + 7);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[64:67], v[%d:%d], v[%d:%d]\n",
                        bi * 8, bi * 8 + 7, cur_b, cur_b + 3, bi * 8, bi * 8 + 7);
                }
                out += buf;
            }
        } else {
            std::snprintf(buf, sizeof(buf),
                "  ds_load_b128 v[64:67], v61 offset:%d\n"
                "  ds_load_b128 v[68:71], v61 offset:%d\n"
                "  ds_load_b128 v[72:75], v62 offset:%d\n"
                "  ds_load_b128 v[76:79], v62 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n",
                kk * 32, kk * 32 + 16,
                kk * 32, kk * 32 + 16);
            out += buf;
            for (int bi = 0; bi < 4; ++bi) {
                const int cur_b = (bi & 1) ? 96 : 72;
                const int nxt_b = (bi & 1) ? 72 : 96;
                if (bi < 3) {
                    std::snprintf(buf, sizeof(buf),
                        "  ds_load_b128 v[%d:%d], v62 offset:%d\n"
                        "  ds_load_b128 v[%d:%d], v62 offset:%d\n"
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[64:71], v[%d:%d], v[%d:%d]\n"
                        "  s_waitcnt lgkmcnt(0)\n",
                        nxt_b, nxt_b + 3, (bi + 1) * 2304 + kk * 32,
                        nxt_b + 4, nxt_b + 7, (bi + 1) * 2304 + kk * 32 + 16,
                        bi * 8, bi * 8 + 7, cur_b, cur_b + 7, bi * 8, bi * 8 + 7);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_wmma_f32_16x16x16_f16 v[%d:%d], v[64:71], v[%d:%d], v[%d:%d]\n",
                        bi * 8, bi * 8 + 7, cur_b, cur_b + 7, bi * 8, bi * 8 + 7);
                }
                out += buf;
            }
        }
    }
    out +=
        "  s_barrier\n"
        "  s_add_u32 s16, s16, 256\n   s_addc_u32 s17, s17, 0\n"
        "  s_add_u32 s18, s18, 16384\n s_addc_u32 s19, s19, 0\n"
        "  s_add_u32 s20, s20, 16384\n s_addc_u32 s21, s21, 0\n"
        "  s_add_u32 s22, s22, 8192\n  s_addc_u32 s23, s23, 0\n"
        "  s_add_u32 s56, s56, 1\n"
        "  s_branch .Lwyro_clp\n\n"
        ".Lwyro_cdone:\n"
        "  ; Store final state M -> s_out_va (s[14:15])\n";
    if (is_gfx12) {
        for (int bi = 0; bi < 4; ++bi) {
            for (int r = 0; r < 8; ++r) {
                std::snprintf(buf, sizeof(buf),
                    "  global_store_b32 v53, v%d, s[14:15] offset:%d slc\n",
                    bi * 8 + r, r * 512 + bi * 64);
                out += buf;
            }
        }
    } else {
        out += "  v_add_nc_u32_e32 v96, 4096, v53\n";
        for (int bi = 0; bi < 4; ++bi) {
            for (int r = 0; r < 8; ++r) {
                std::snprintf(buf, sizeof(buf),
                    "  global_store_b32 v%d, v%d, s[14:15] offset:%d slc\n",
                    (r < 4) ? 53 : 96, bi * 8 + r, (r & 3) * 1024 + bi * 64);
                out += buf;
            }
        }
    }
    out += "  s_endpgm\n.end_kernel\n\n";
}

inline void append_gfx11_gdn_kernels(std::string & out, bool is_gfx12 = false) {
    if (!is_gfx12) {
        emit_gdn_wy_prep_d128_gfx11(out);
        emit_gdn_wy_recur_d128_gfx11(out);
        emit_gdn_wy_out_d128_gfx11(out);
        emit_lightning_indexer_wmma_gfx11(out);
    }
    emit_gdn_wy_prep_f16_d128_gfx11(out, is_gfx12);
    emit_gdn_wy_recur_out_f16_d128_gfx11(out, is_gfx12);
}

} // namespace ggml_kiln
