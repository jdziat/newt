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
// Uses scratch VGPRs v[vs..vs+15], SGPR s_ex.
static inline void emit_g11_load_64x64_f16(std::string & out, const char * pfx, const char * tag,
                                           int s_base_lo, int s_nb2, int s_t0, int s_T,
                                           int col_off_elems, int lds_off, int row_scale_off,
                                           bool transpose,
                                           int v_rb, int v_cb, int v_wrm, int v_wtr,
                                           int vs, int s_ex) {
    for (int p = 0; p < 4; ++p) {
        char buf[3072];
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
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d\n"
            "  global_load_b128 v[%d:%d], v[%d:%d], off offset:%d\n"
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
            vs+0, vs+3, vs+14, vs+15, col_off_elems * 4,
            vs+4, vs+7, vs+14, vs+15, col_off_elems * 4 + 16,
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
}

// Helper: 64x64 WMMA C += A @ B^T (A[64,64] at a_off, B[64,64] at b_off, stride 144 B).
// WG=128 (4 waves): wave w owns 16 rows x 64 cols (4 tiles = 32 VGPRs at acc_base..acc_base+31).
// Uses operand VGPRs v[op_a..op_a+7] and v[op_b..op_b+7].
static inline void emit_g11_wmma_64x64(std::string & out, int acc_base,
                                       int v_ard, int a_off, int v_brd, int b_off,
                                       int op_a, int op_b) {
    for (int kk = 0; kk < 4; ++kk) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  ds_load_b128 v[%d:%d], v%d offset:%d\n"
            "  ds_load_b128 v[%d:%d], v%d offset:%d\n",
            op_a, op_a + 3, v_ard, a_off + kk * 32,
            op_a + 4, op_a + 7, v_ard, a_off + kk * 32 + 16);
        out += buf;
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

inline void append_gfx11_gdn_kernels(std::string & out) {
    emit_gdn_wy_prep_d128_gfx11(out);
    emit_gdn_wy_recur_d128_gfx11(out);
    emit_gdn_wy_out_d128_gfx11(out);
}

} // namespace ggml_kiln
