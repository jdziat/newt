#pragma once

// High-performance GFX11 AMDGCN quantized MatMul kernels for Zaya 1.5, Qwen4 Model-D & DeepSeek-V4.1:
// - qtip_mul_mat_r4:      16 rows/WG bit-parallel QTIP4B (R=4, L<=12), 4 KB sh_cb in LDS, dense + MoE _ID
// - qtip_mul_mat_r2:      16 rows/WG bit-parallel QTIP2B (R=2, L<=12), 4 KB sh_cb in LDS, dense + MoE _ID
// - flute_lut_mul_mat:    16 rows/WG SRAM-LUT FLUTE (4-bit & 2-bit), 4 KB sh_lut in LDS, optional SVDQuant L1@Z
// - svdquant_l2_f32:      SVDQuant low-rank projection Z = X @ L2^T for FLUTE rank > 0
// - sparse_csr_mul_mat_f32: SpQR sparse CSR outlier projection (F16 or F32 values, dense + MoE _ID)

#include <cstdint>
#include <cstdio>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_qtip_fast_t {
    uint64_t p_va;         // 0:  packed_bits U32 words (4-byte aligned rows)
    uint64_t s_va;         // 8:  scales F16
    uint64_t i_va;         // 16: init_states U16
    uint64_t cb_va;        // 24: codebook F32 [1 << L]
    uint64_t x_va;         // 32: activations F32
    uint64_t ids_va;       // 40: optional expert ids I32 [n_used, n_tok]
    uint64_t dst_va;       // 48: output F32 [d_out, n_used, n_tok]
    uint32_t d_out;        // 56
    uint32_t n_words;      // 60: d_in >> 3 (R=4) or d_in >> 4 (R=2)
    uint32_t wpg_shift;    // 64: log2(words_per_grp)
    uint32_t wpg_mask;     // 68: words_per_grp - 1
    uint32_t cb_size;      // 72: 1 << L
    uint32_t state_mask;   // 76: (1 << L) - 1
    uint32_t flags;        // 80: bit0=is_id, bit1=use_sh_cb (L <= 10)
    uint32_t n_expert;     // 84
    uint32_t n_x;          // 88: src_x->ne[1] (1 or n_used)
    uint32_t p_nb1;        // 92
    uint32_t p_nb2;        // 96
    uint32_t s_nb1;        // 100
    uint32_t s_nb2;        // 104
    uint32_t i_nb1;        // 108
    uint32_t i_nb2;        // 112
    uint32_t x_nb1;        // 116
    uint32_t x_nb2;        // 120
    uint32_t ids_nb0;      // 124
    uint32_t ids_nb1;      // 128
    uint32_t dst_nb1;      // 132
    uint32_t dst_nb2;      // 136
    uint32_t pad0;         // 140
    uint64_t rp_va;        // 144: optional SpQR CSR row_ptr I32
    uint64_t ci_va;        // 152: optional SpQR CSR col_idx I32
    uint64_t cv_va;        // 160: optional SpQR CSR val F16 or F32
    uint64_t bias_va;      // 168: optional lb.bias F32 or F16 [d_out(, n_expert)]
    uint32_t bias_nb1;     // 176: byte stride between experts (0 for dense)
    uint32_t pad1;         // 180
};
static_assert(sizeof(ka_qtip_fast_t) == 184, "ka_qtip_fast_t size");

struct alignas(8) ka_flute_fast_t {
    uint64_t p_va;         // 0:  packed U32 words (4-byte aligned rows)
    uint64_t s_va;         // 8:  scales F16
    uint64_t lut_va;       // 16: vec_lut F32 [256 * vals_per_byte]
    uint64_t x_va;         // 24: activations F32
    uint64_t ids_va;       // 32: optional expert ids I32
    uint64_t l1_va;        // 40: optional SVDQuant L1 F16 [rank, d_out(, n_expert)]
    uint64_t z_va;         // 48: optional SVDQuant Z F32 [rank, n_used, n_tok]
    uint64_t dst_va;       // 56: output F32 [d_out, n_used, n_tok]
    uint32_t d_out;        // 64
    uint32_t n_words;      // 68: d_in >> 3 (4-bit) or d_in >> 4 (2-bit)
    uint32_t wpg_shift;    // 72: log2(words_per_grp)
    uint32_t flags;        // 76: bit0=is_4bit, bit1=is_id, bit2=has_csr, bit3=csr_f16
    uint32_t rank;         // 80: 0 if no SVDQuant
    uint32_t n_used;       // 84
    uint32_t n_expert;     // 88
    uint32_t n_x;          // 92
    uint32_t p_nb1;        // 96
    uint32_t p_nb2;        // 100
    uint32_t s_nb1;        // 104
    uint32_t s_nb2;        // 108
    uint32_t x_nb1;        // 112
    uint32_t x_nb2;        // 116
    uint32_t ids_nb0;      // 120
    uint32_t ids_nb1;      // 124
    uint32_t l1_nb1;       // 128
    uint32_t l1_nb2;       // 132
    uint32_t dst_nb1;      // 136
    uint32_t dst_nb2;      // 140
    uint64_t rp_va;        // 144: optional SpQR CSR row_ptr I32
    uint64_t ci_va;        // 152: optional SpQR CSR col_idx I32
    uint64_t cv_va;        // 160: optional SpQR CSR val F16 or F32
};
static_assert(sizeof(ka_flute_fast_t) == 168, "ka_flute_fast_t size");

struct alignas(8) ka_svdquant_l2_t {
    uint64_t x_va;         // 0:  F32 [d_in, ...]
    uint64_t l2_va;        // 8:  F16 [d_in, rank(, n_expert)]
    uint64_t ids_va;       // 16: optional I32 [n_used, n_tok]
    uint64_t z_va;         // 24: F32 [rank, n_used, n_tok]
    uint32_t d_in;         // 32
    uint32_t rank;         // 36
    uint32_t n_used;       // 40
    uint32_t n_expert;     // 44
    uint32_t n_x;          // 48
    uint32_t is_id;        // 52
    uint32_t x_nb1;        // 56
    uint32_t x_nb2;        // 60
    uint32_t l2_nb1;       // 64
    uint32_t l2_nb2;       // 68
    uint32_t ids_nb0;      // 72
    uint32_t ids_nb1;      // 76
};
static_assert(sizeof(ka_svdquant_l2_t) == 80, "ka_svdquant_l2_t size");

struct alignas(8) ka_sparse_csr_t {
    uint64_t rp_va;        // 0:  I32 row_ptr [n_expert * d_out + 1]
    uint64_t ci_va;        // 8:  I32 col_idx [nnz]
    uint64_t cv_va;        // 16: F16 or F32 val [nnz]
    uint64_t x_va;         // 24: F32 [d_in, ...]
    uint64_t ids_va;       // 32: optional I32 [n_used, n_tok]
    uint64_t dst_va;       // 40: F32 [d_out, n_used, n_tok]
    uint32_t d_out;        // 48
    uint32_t n_expert;     // 52
    uint32_t n_x;          // 56
    uint32_t flags;        // 60: bit0=is_id, bit1=val_f16
    uint32_t x_nb1;        // 64
    uint32_t x_nb2;        // 68
    uint32_t ids_nb0;      // 72
    uint32_t ids_nb1;      // 76
    uint32_t dst_nb1;      // 80
    uint32_t dst_nb2;      // 84
};
static_assert(sizeof(ka_sparse_csr_t) == 88, "ka_sparse_csr_t size");

struct alignas(8) ka_super_expert_route_t {
    uint64_t ids_va;       // 0:  I32 [n_used, n_tok]
    uint64_t se_va;        // 8:  I32 [n_se]
    uint64_t dst_va;       // 16: I32 [n_used, n_tok] (mode=0) or F32 [1, n_used, n_tok] (mode=1)
    uint32_t n_used;       // 24
    uint32_t n_se;         // 28
    uint32_t ids_nb0;      // 32
    uint32_t ids_nb1;      // 36
    uint32_t dst_nb_s;     // 40: mode==0 ? dst->nb[0] : dst->nb[1]
    uint32_t dst_nb_t;     // 44: mode==0 ? dst->nb[1] : dst->nb[2]
    uint32_t mode;         // 48: 0=slot map (I32), 1=mask (F32)
    uint32_t pad0;         // 52
};
static_assert(sizeof(ka_super_expert_route_t) == 56, "ka_super_expert_route_t size");

struct alignas(8) ka_super_expert_blend_t {
    uint64_t ids_va;       // 0:  I32 [n_used, n_tok]
    uint64_t se_va;        // 8:  I32 [n_se]
    uint64_t y_se_va;      // 16: F32 [d_out, n_used, n_tok]
    uint64_t y_low_va;     // 24: F32 [d_out, n_used, n_tok]
    uint64_t dst_va;       // 32: F32 [d_out, n_used, n_tok]
    uint32_t d_out;        // 40
    uint32_t n_se;         // 44
    uint32_t ids_nb0;      // 48
    uint32_t ids_nb1;      // 52
    uint32_t y_nb1;        // 56
    uint32_t y_nb2;        // 60
};
static_assert(sizeof(ka_super_expert_blend_t) == 64, "ka_super_expert_blend_t size");

struct alignas(8) ka_zaya_res_scale_t {
    uint64_t h_va;         // 0
    uint64_t r_va;         // 8
    uint64_t hb_va;        // 16
    uint64_t hs_va;        // 24
    uint64_t rb_va;        // 32
    uint64_t rs_va;        // 40
    uint64_t dst_va;       // 48
    uint32_t ne0;          // 56
    uint32_t nb1;          // 60
};
static_assert(sizeof(ka_zaya_res_scale_t) == 64, "ka_zaya_res_scale_t size");

struct alignas(8) ka_moe_plan_t {
    uint64_t ids_va;       // 0: I32 [n_used, n_tok]
    uint64_t tasks_va;     // 8: moe_task_t[max_tasks] (40 bytes/task)
    uint32_t n_used;       // 16
    uint32_t n_tok;        // 20
    uint32_t n_expert;     // 24
    uint32_t max_tasks;    // 28
    uint32_t ids_nb0;      // 32
    uint32_t ids_nb1;      // 36
};
static_assert(sizeof(ka_moe_plan_t) == 40, "ka_moe_plan_t size");

// Helper: emit QTIP bit-parallel kernel for R=4 (8 weights/u32) or R=2 (16 weights/u32).
// Workgroup: 128 threads = 4 wave32s (lx = tid&31, ry = tid>>5), RPT = 4 rows/thread = 16 rows/WG.
// Grid: { ceil(d_out/16), n_used, n_tok }.
// LDS: 4096 B sh_cb[1024] (zero sh_w LDS; cross-lane w_prev uses ds_bpermute_b32!).
inline void append_qtip_fast_kernel(std::string & s, const char * name, int R) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 64
  .sgprs 68
  .lds 4096
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; i_va, cb_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, ids_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_va
  s_load_b128 s[24:27], s[0:1], 0x38      ; d_out, n_words, wpg_shift, wpg_mask
  s_load_b128 s[28:31], s[0:1], 0x48      ; cb_size, state_mask, flags, n_expert
  s_load_b128 s[32:35], s[0:1], 0x58      ; n_x, p_nb1, p_nb2, s_nb1
  s_load_b128 s[36:39], s[0:1], 0x68      ; s_nb2, i_nb1, i_nb2, x_nb1
  s_load_b128 s[40:43], s[0:1], 0x78      ; x_nb2, ids_nb0, ids_nb1, dst_nb1
  s_load_b64  s[44:45], s[0:1], 0x88      ; dst_nb2, pad0
  s_waitcnt lgkmcnt(0)

  ; s2 = tile, s3 = slot, s4 = tok
  ; Load codebook into sh_cb[0..cb_size-1] BEFORE any early exit so barrier is uniform!
  s_and_b32    s46, s30, 2                ; use_sh_cb (L <= 10)
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(nocb_ld
  v_mov_b32_e32 v1, v0
)ASM" + pfx + R"ASM(cb_loop:
  v_cmp_gt_u32_e32 vcc_lo, s28, v1
  s_and_saveexec_b32 s47, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(cb_done
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s47
  v_add_nc_u32_e32  v1, 128, v1
  s_branch )ASM" + pfx + R"ASM(cb_loop
)ASM" + pfx + R"ASM(cb_done:
  s_mov_b32 exec_lo, s47
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM" + pfx + R"ASM(nocb_ld:

  ; Compute dst_col = dst_va + slot*dst_nb1 + tok*dst_nb2 -> s[20:21]
  s_mul_i32    s48, s3, s43
  s_mul_hi_u32 s49, s3, s43
  s_add_u32    s20, s20, s48
  s_addc_u32   s21, s21, s49
  s_mul_i32    s48, s4, s44
  s_mul_hi_u32 s49, s4, s44
  s_add_u32    s20, s20, s48
  s_addc_u32   s21, s21, s49

  ; r0_base = tile * 16 -> s50; ry = tid >> 5 -> v9; lx = tid & 31 -> v10
  s_lshl_b32        s50, s2, 4
  v_lshrrev_b32_e32 v9,  5,  v0           ; ry (0..3)
  v_and_b32_e32     v10, 31, v0           ; lx (0..31)
  v_add_nc_u32_e32  v11, s50, v9          ; r0 = tile*16 + ry

  ; Expert lookup if is_id (flags & 1)
  s_mov_b32    s51, 0                     ; e = 0
  s_and_b32    s48, s30, 1
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(dense_x

  ; Load expert id = *(int32*)(ids + slot*ids_nb0 + tok*ids_nb1) -> s51
  s_mul_i32    s48, s3, s41
  s_mul_i32    s49, s4, s42
  s_add_u32    s48, s48, s49
  s_load_b32   s51, s[18:19], s48
  s_waitcnt lgkmcnt(0)
  ; Unsigned compare >= n_expert catches both negative and >= n_expert!
  s_cmp_ge_u32 s51, s31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out

  ; x_ptr = x_va + tok*x_nb2 + (n_x > 1 ? slot*x_nb1 : 0)
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(id_no_xslot
  s_mul_i32    s48, s3, s39
  s_mul_hi_u32 s49, s3, s39
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
)ASM" + pfx + R"ASM(id_no_xslot:
  s_mul_i32    s48, s4, s40
  s_mul_hi_u32 s49, s4, s40
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49

  ; Advance p_va, s_va, i_va by expert e (s51)
  s_mul_i32    s48, s51, s34
  s_mul_hi_u32 s49, s51, s34
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s51, s36
  s_mul_hi_u32 s49, s51, s36
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_mul_i32    s48, s51, s38
  s_mul_hi_u32 s49, s51, s38
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_branch )ASM" + pfx + R"ASM(x_ready

)ASM" + pfx + R"ASM(dense_x:
  s_mul_i32    s48, s4, s39
  s_mul_hi_u32 s49, s4, s39
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49

)ASM" + pfx + R"ASM(x_ready:
  ; Save expert e in s62, e * d_out in s60 and scalar r0 in s61 for CSR/bias epilogues!
  s_mov_b32 s62, s51
  s_mul_i32 s60, s51, s24
  ; Hoist clamped per-row byte offsets into SGPRs (ry is uniform per wave32!):
  ;   s[31:34] = p_off[0..3], s[35:38] = s_off[0..3], s[39:42] = i_off[0..3]
  ; Save strides s33=p_nb1, s35=s_nb1, s37=i_nb1 into s57..s59 first!
  s_mov_b32 s57, s33
  s_mov_b32 s58, s35
  s_mov_b32 s59, s37
  v_readfirstlane_b32 s48, v11            ; r0 (scalar per wave32)
  s_mov_b32 s61, s48
  s_sub_u32 s49, s24, 1                   ; d_out - 1
  s_min_u32 s51, s48, s49
  s_mul_i32 s31, s51, s57
  s_mul_i32 s35, s51, s58
  s_mul_i32 s39, s51, s59
  s_add_u32 s51, s48, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s32, s51, s57
  s_mul_i32 s36, s51, s58
  s_mul_i32 s40, s51, s59
  s_add_u32 s51, s48, 8
  s_min_u32 s51, s51, s49
  s_mul_i32 s33, s51, s57
  s_mul_i32 s37, s51, s58
  s_mul_i32 s41, s51, s59
  s_add_u32 s51, s48, 12
  s_min_u32 s51, s51, s49
  s_mul_i32 s34, s51, s57
  s_mul_i32 s38, s51, s58
  s_mul_i32 s42, s51, s59

  ; Constants for R=2 bit-pair reversal and byte-offset mask (state_mask << 2)
  s_mov_b32  s57, 0xaaaaaaaa
  s_mov_b32  s58, 0x55555555
  s_lshl_b32 s59, s29, 2

  v_mov_b32_e32 v1, 0                     ; acc[0]
  v_mov_b32_e32 v2, 0                     ; acc[1]
  v_mov_b32_e32 v3, 0                     ; acc[2]
  v_mov_b32_e32 v4, 0                     ; acc[3]

  ; bpermute address for previous lane: ((lx - 1) & 31) << 2 -> v53
  v_subrev_nc_u32_e32 v53, 1, v10
  v_and_b32_e32       v53, 31, v53
  v_lshlrev_b32_e32   v53, 2,  v53

  s_mov_b32 s52, 0
)ASM" + pfx + R"ASM(wloop:
  s_cmp_lt_u32 s52, s25
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce

  v_add_nc_u32_e32 v12, s52, v10          ; wi = wi_base + lx
  v_cmp_gt_u32_e32 vcc_lo, s25, v12       ; w_valid = wi < n_words
  s_mov_b32 s53, vcc_lo                   ; save w_valid mask

  ; g = wi >> wpg_shift -> v13; pos_in_grp = wi & wpg_mask -> v14; g_byte = g * 2 -> v15; wi*4 -> v32
  v_lshrrev_b32_e32 v13, s26, v12
  v_and_b32_e32     v14, s27, v12
  v_lshlrev_b32_e32 v15, 1,   v13
  v_lshlrev_b32_e32 v32, 2,   v12

  ; Issue x + all 4 row packed word loads + all 4 row scale loads together under w_valid!
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  s_and_saveexec_b32 s54, s53
  s_cbranch_execz )ASM" + pfx + R"ASM(after_loads
)ASM";
    if (R == 4) {
        s += R"ASM(  v_lshlrev_b32_e32 v13, 5, v12           ; wi * 32
  global_load_b128  v[16:19], v13, s[16:17]
  global_load_b128  v[20:23], v13, s[16:17] offset:16
)ASM";
    } else {
        s += R"ASM(  v_lshlrev_b32_e32 v13, 6, v12           ; wi * 64
  global_load_b128  v[16:19], v13, s[16:17]
  global_load_b128  v[20:23], v13, s[16:17] offset:16
  global_load_b128  v[24:27], v13, s[16:17] offset:32
  global_load_b128  v[28:31], v13, s[16:17] offset:48
)ASM";
    }
    s += R"ASM(  v_mov_b32_e32 v58, 0
  v_mov_b32_e32 v59, 0
  v_mov_b32_e32 v60, 0
  v_mov_b32_e32 v61, 0
)ASM";
    for (int m = 0; m < 4; ++m) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v34, s%d, v32\n"
            "  global_load_b32   v%d, v34, s[8:9]\n"
            "  v_add_nc_u32_e32  v34, s%d, v15\n"
            "  global_load_u16   v%d, v34, s[10:11]\n",
            31 + m, 5 + m, 35 + m, 48 + m);
        s += buf;
    }
    s += "  ; Hoist all 4 row init_states loads into the SAME global_load batch (zero serial DRAM stalls!)\n"
         "  v_cmp_eq_u32_e32  vcc_lo, 0, v14\n"
         "  s_and_saveexec_b32 s55, vcc_lo\n"
         "  s_cbranch_execz   " + pfx + "no_init_ld\n";
    for (int m = 0; m < 4; ++m) {
        char ibuf[160];
        std::snprintf(ibuf, sizeof(ibuf),
            "  v_add_nc_u32_e32  v34, s%d, v15\n"
            "  global_load_u16   v%d, v34, s[12:13]\n",
            39 + m, 58 + m);
        s += ibuf;
    }
    s += pfx + "no_init_ld:\n"
         "  s_mov_b32 exec_lo, s55\n" +
         pfx + R"ASM(after_loads:
  s_mov_b32 exec_lo, s54
  s_waitcnt vmcnt(0)
  ; Pack init_states (u16) into upper 16 bits of v[48:51] (lower 16 bits = f16 scale)
  v_lshl_or_b32   v48, v58, 16, v48
  v_lshl_or_b32   v49, v59, 16, v49
  v_lshl_or_b32   v50, v60, 16, v50
  v_lshl_or_b32   v51, v61, 16, v51
)ASM";
    if (R == 2) {
        // Bit-pair reverse all 4 rows in place so v[5:8] hold (s0, s1, ..., s15) MSB-to-LSB.
        // Cross-lane bpermute then delivers ready-to-use r_prev with zero reversal loop!
        for (int m = 0; m < 4; ++m) {
            char rb[256];
            std::snprintf(rb, sizeof(rb),
                "  v_bfrev_b32_e32   v%d, v%d\n"
                "  v_and_b32_e32     v34, s57, v%d\n"
                "  v_lshrrev_b32_e32 v34, 1,   v34\n"
                "  v_and_b32_e32     v%d, s58, v%d\n"
                "  v_lshl_or_b32     v%d, v%d, 1, v34\n",
                5 + m, 5 + m, 5 + m, 5 + m, 5 + m, 5 + m, 5 + m);
            s += rb;
        }
    }
    s += R"ASM(  ; Batch all 4 cross-lane w_prev bpermutes before ONE lgkmcnt(0) wait!
  ds_bpermute_b32 v54, v53, v5
  ds_bpermute_b32 v55, v53, v6
  ds_bpermute_b32 v56, v53, v7
  ds_bpermute_b32 v57, v53, v8
  s_waitcnt lgkmcnt(0)
)ASM";

    // Decode each of the 4 rows (ZERO multiplies, ZERO sh_w LDS, ILP-16 pipelined LDS for R=2!)
    for (int m = 0; m < 4; ++m) {
        std::string mlbl = pfx + "dec" + std::to_string(m);
        char hdr[2048];
        std::snprintf(hdr, sizeof(hdr),
            "  ; --- Row m=%d ---\n"
            "  s_and_saveexec_b32 s54, s53\n"
            "  s_cbranch_execz   %s_end\n"
            "  v_cvt_f32_f16_e32 v35, v%d\n"
            "  v_mov_b32_e32     v36, v%d\n"
            "  v_cmp_eq_u32_e32  vcc_lo, 0, v14\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  s_cbranch_execz   %s_prev\n"
            "  v_lshrrev_b32_e32 v36, 16, v%d\n"
            "  v_and_b32_e32     v36, s29, v36\n"
            "%s_prev:\n"
            "  s_xor_b32         exec_lo, s55, exec_lo\n"
            "  s_cbranch_execz   %s_st_ok\n"
            "  v_cmp_eq_u32_e32  vcc_lo, 0, v10\n"
            "  s_and_saveexec_b32 s56, vcc_lo\n"
            "  s_cbranch_execz   %s_wprev_ok\n"
            "  v_add_nc_u32_e32  v34, s%d, v32\n"
            "  v_subrev_nc_u32_e32 v34, 4, v34\n"
            "  global_load_b32   v37, v34, s[8:9]\n"
            "  s_waitcnt vmcnt(0)\n",
            m, mlbl.c_str(), 48 + m, 54 + m, mlbl.c_str(), 48 + m,
            mlbl.c_str(), mlbl.c_str(), mlbl.c_str(), 31 + m);
        s += hdr;

        if (R == 4) {
            s += "  v_mov_b32_e32     v36, v37\n";
            s += mlbl + "_wprev_ok:\n";
            s += "  s_mov_b32         exec_lo, s56\n";
            s += R"ASM(  v_lshrrev_b32_e32 v37, 20, v36
  v_and_b32_e32     v36, 15, v37
  v_bfe_u32         v38, v37, 4, 4
  v_lshl_or_b32     v36, v36, 4, v38
  v_bfe_u32         v38, v37, 8, 4
  v_lshl_or_b32     v36, v36, 4, v38
  v_and_b32_e32     v36, s29, v36
)ASM";
        } else {
            // Only lane 0 (pos_in_grp != 0) needs bit-pair reversal of hoisted w_prev!
            s += R"ASM(  v_bfrev_b32_e32   v36, v37
  v_and_b32_e32     v38, s57, v36
  v_lshrrev_b32_e32 v38, 1,   v38
  v_and_b32_e32     v36, s58, v36
  v_lshl_or_b32     v36, v36, 1, v38
)ASM";
            s += mlbl + "_wprev_ok:\n";
            s += "  s_mov_b32         exec_lo, s56\n";
        }

        s += mlbl + "_st_ok:\n";
        s += "  s_mov_b32         exec_lo, s55\n";
        s += "  v_mov_b32_e32     v39, 0\n";    // gsum = 0

        if (R == 2) {
            // Helper to emit independent 2-op byte-offset calculation for symbol k (0..15)
            // using r_prev=v36, r=v(5+m), s59=(state_mask << 2). Works for ALL L <= 12!
            auto emit_r2_addr = [&](int dst_v, int k) {
                char step[160];
                if (k <= 4) {
                    std::snprintf(step, sizeof(step),
                        "  v_alignbit_b32    v%d, v36, v%d, %d\n"
                        "  v_and_b32_e32     v%d, s59, v%d\n",
                        dst_v, 5 + m, 28 - k * 2, dst_v, dst_v);
                } else if (k <= 13) {
                    std::snprintf(step, sizeof(step),
                        "  v_lshrrev_b32_e32 v%d, %d, v%d\n"
                        "  v_and_b32_e32     v%d, s59, v%d\n",
                        dst_v, 28 - k * 2, 5 + m, dst_v, dst_v);
                } else if (k == 14) {
                    std::snprintf(step, sizeof(step),
                        "  v_and_b32_e32     v%d, s59, v%d\n",
                        dst_v, 5 + m);
                } else {
                    std::snprintf(step, sizeof(step),
                        "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
                        "  v_and_b32_e32     v%d, s59, v%d\n",
                        dst_v, 5 + m, dst_v, dst_v);
                }
                s += step;
            };

            // Fast pipelined 8-wide double-buffered LDS path for L <= 10 (s46 != 0)
            static const int kB0[8] = { 40, 41, 42, 43, 44, 45, 46, 47 };
            static const int kB1[8] = { 58, 59, 60, 61, 62, 63, 52, 33 };
            s += "  s_cmp_eq_u32      s46, 0\n";
            s += "  s_cbranch_scc1    " + mlbl + "_gcb_all\n";
            for (int k = 0; k < 8; ++k) emit_r2_addr(kB0[k], k);
            for (int k = 0; k < 8; ++k) {
                char ld[64];
                std::snprintf(ld, sizeof(ld), "  ds_load_b32       v%d, v%d\n", kB0[k], kB0[k]);
                s += ld;
            }
            for (int k = 0; k < 8; ++k) emit_r2_addr(kB1[k], 8 + k);
            // Issue burst 1 BEFORE waiting so burst 0 and burst 1 pipeline back-to-back!
            for (int k = 0; k < 8; ++k) {
                char ld[64];
                std::snprintf(ld, sizeof(ld), "  ds_load_b32       v%d, v%d\n", kB1[k], kB1[k]);
                s += ld;
            }
            s += "  s_waitcnt lgkmcnt(8)\n";
            for (int k = 0; k < 8; ++k) {
                char fma[64];
                std::snprintf(fma, sizeof(fma), "  v_fmac_f32_e32    v39, v%d, v%d\n", 16 + k, kB0[k]);
                s += fma;
            }
            s += "  s_waitcnt lgkmcnt(0)\n";
            for (int k = 0; k < 8; ++k) {
                char fma[64];
                std::snprintf(fma, sizeof(fma), "  v_fmac_f32_e32    v39, v%d, v%d\n", 24 + k, kB1[k]);
                s += fma;
            }
            s += "  s_branch          " + mlbl + "_scale\n";
            s += mlbl + "_gcb_all:\n";

            // Global codebook fallback for L > 10 (L <= 12): 8-wide bursts using same bit-pair-rev addresses!
            for (int b = 0; b < 2; ++b) {
                for (int k = 0; k < 8; ++k) emit_r2_addr(kB0[k], b * 8 + k);
                for (int k = 0; k < 8; ++k) {
                    char ld[64];
                    std::snprintf(ld, sizeof(ld), "  global_load_b32   v%d, v%d, s[14:15]\n", kB1[k], kB0[k]);
                    s += ld;
                }
                s += "  s_waitcnt vmcnt(0)\n";
                for (int k = 0; k < 8; ++k) {
                    char fma[64];
                    std::snprintf(fma, sizeof(fma), "  v_fmac_f32_e32    v39, v%d, v%d\n", 16 + b * 8 + k, kB1[k]);
                    s += fma;
                }
            }
        } else {
            // R=4: 2 x 4-wide bursts
            const int n_bursts = 2;
            const int sym_bits = 4;
            const int sym_mask = 15;
            for (int b = 0; b < n_bursts; ++b) {
                std::string blbl = mlbl + "_b" + std::to_string(b);
                for (int k = 0; k < 4; ++k) {
                    int sh = (b * 4 + k) * sym_bits;
                    char step[256];
                    if (sh == 0) {
                        std::snprintf(step, sizeof(step),
                            "  v_and_b32_e32     v38, %d, v%d\n"
                            "  v_lshl_or_b32     v36, v36, %d, v38\n"
                            "  v_and_b32_e32     v%d, s29, v36\n"
                            "  v_lshlrev_b32_e32 v%d, 2, v%d\n",
                            sym_mask, 5 + m, sym_bits, 40 + k, 40 + k, 40 + k);
                    } else {
                        std::snprintf(step, sizeof(step),
                            "  v_bfe_u32         v38, v%d, %d, %d\n"
                            "  v_lshl_or_b32     v36, v36, %d, v38\n"
                            "  v_and_b32_e32     v%d, s29, v36\n"
                            "  v_lshlrev_b32_e32 v%d, 2, v%d\n",
                            5 + m, sh, sym_bits, sym_bits, 40 + k, 40 + k, 40 + k);
                    }
                    s += step;
                }
                char ldb[1024];
                std::snprintf(ldb, sizeof(ldb),
                    "  s_cmp_eq_u32      s46, 0\n"
                    "  s_cbranch_scc1    %s_gcb\n"
                    "  ds_load_b32       v44, v40\n"
                    "  ds_load_b32       v45, v41\n"
                    "  ds_load_b32       v46, v42\n"
                    "  ds_load_b32       v47, v43\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  s_branch          %s_dot\n"
                    "%s_gcb:\n"
                    "  global_load_b32   v44, v40, s[14:15]\n"
                    "  global_load_b32   v45, v41, s[14:15]\n"
                    "  global_load_b32   v46, v42, s[14:15]\n"
                    "  global_load_b32   v47, v43, s[14:15]\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "%s_dot:\n"
                    "  v_fmac_f32_e32    v39, v%d, v44\n"
                    "  v_fmac_f32_e32    v39, v%d, v45\n"
                    "  v_fmac_f32_e32    v39, v%d, v46\n"
                    "  v_fmac_f32_e32    v39, v%d, v47\n",
                    blbl.c_str(), blbl.c_str(), blbl.c_str(), blbl.c_str(),
                    16 + b * 4 + 0, 16 + b * 4 + 1, 16 + b * 4 + 2, 16 + b * 4 + 3);
                s += ldb;
            }
        }
        char tail[192];
        std::snprintf(tail, sizeof(tail),
            "%s_scale:\n"
            "  v_fmac_f32_e32    v%d, v35, v39\n"
            "%s_end:\n"
            "  s_mov_b32         exec_lo, s54\n",
            mlbl.c_str(), 1 + m, mlbl.c_str());
        s += tail;
    }

    s += R"ASM(
  s_add_u32 s52, s52, 32
  s_branch )ASM" + pfx + R"ASM(wloop

)ASM" + pfx + R"ASM(reduce:
  ; Optional fused SpQR CSR epilogue (flags bit 2 = has_csr, bit 3 = csr_f16)
  ; All 32 lanes of each wave32 share row r = s61 + m*4, so rp[e*d_out + r..r+1] is scalar!
  s_and_b32    s48, s30, 4
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(do_red
  s_load_b128  s[8:11],  s[0:1], 0x90     ; rp_va, ci_va
  s_load_b64   s[12:13], s[0:1], 0xa0     ; cv_va
  s_and_b32    s49, s30, 8                ; csr_f16
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int m = 0; m < 4; ++m) {
        std::string clbl = pfx + "csr" + std::to_string(m);
        char cbuf[1536];
        std::snprintf(cbuf, sizeof(cbuf),
            "  s_add_u32    s31, s61, %d\n"
            "  s_cmp_lt_u32 s31, s24\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  s_add_u32    s31, s60, s31\n"
            "  s_lshl_b32   s31, s31, 2\n"
            "  s_load_b64   s[32:33], s[8:9], s31\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_cmp_lt_u32 s32, s33\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  v_add_nc_u32_e32 v12, s32, v10\n"
            "%s_lp:\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s33, v12\n"
            "  s_and_saveexec_b32 s54, vcc_lo\n"
            "  s_cbranch_execz %s_br\n"
            "  v_lshlrev_b32_e32 v13, 2, v12\n"
            "  global_load_b32   v14, v13, s[10:11]\n"
            "  s_cmp_eq_u32 s49, 0\n"
            "  s_cbranch_scc1 %s_f32\n"
            "  v_lshlrev_b32_e32 v15, 1, v12\n"
            "  global_load_u16   v16, v15, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v16, v16\n"
            "  s_branch %s_x\n"
            "%s_f32:\n"
            "  global_load_b32   v16, v13, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s_x:\n"
            "  v_lshlrev_b32_e32 v14, 2, v14\n"
            "  global_load_b32   v17, v14, s[16:17]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32    v%d, v16, v17\n"
            "  s_mov_b32 exec_lo, s54\n"
            "  v_add_nc_u32_e32  v12, 32, v12\n"
            "  s_branch %s_lp\n"
            "%s_br:\n"
            "  s_mov_b32 exec_lo, s54\n"
            "%s_dn:\n",
            m * 4, clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
            clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
            1 + m, clbl.c_str(), clbl.c_str(), clbl.c_str());
        s += cbuf;
    }
    s += pfx + R"ASM(do_red:
  ; Pipelined 4-row wave32 butterfly reduction (barrier-free!)
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v40, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v41, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v42, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v43, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v40\n";
        s += "  v_add_f32_e32 v2, v2, v41\n";
        s += "  v_add_f32_e32 v3, v3, v42\n";
        s += "  v_add_f32_e32 v4, v4, v43\n";
    }

    s += R"ASM(
  ; Lane 0 of each wave adds optional lb.bias (flags & 16) and writes its 4 rows: r0 + 0, +4, +8, +12
  v_cmp_eq_u32_e32  vcc_lo, 0, v10
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_and_b32    s51, s30, 16
  s_cmp_eq_u32 s51, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(nobias_init
  s_load_b64   s[8:9], s[0:1], 0xa8       ; bias_va
  s_load_b32   s10,    s[0:1], 0xb0       ; bias_nb1
  s_and_b32    s52,    s30,    32         ; bias_f16
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s48, s62, s10
  s_mul_hi_u32 s49, s62, s10
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
)ASM" + pfx + R"ASM(nobias_init:
)ASM";
    for (int m = 0; m < 4; ++m) {
        std::string blbl = pfx + "bs" + std::to_string(m);
        char stbuf[768];
        std::snprintf(stbuf, sizeof(stbuf),
            "  v_add_nc_u32_e32  v33, %d, v11\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s24, v33\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v34, 2, v33\n"
            "  s_cmp_eq_u32      s51, 0\n"
            "  s_cbranch_scc1    %s_st\n"
            "  s_cmp_eq_u32      s52, 0\n"
            "  s_cbranch_scc1    %s_f32\n"
            "  v_lshlrev_b32_e32 v35, 1, v33\n"
            "  global_load_u16   v35, v35, s[8:9]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v35, v35\n"
            "  s_branch          %s_add\n"
            "%s_f32:\n"
            "  global_load_b32   v35, v34, s[8:9]\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s_add:\n"
            "  v_add_f32_e32     v%d, v%d, v35\n"
            "%s_st:\n"
            "  global_store_b32  v34, v%d, s[20:21]\n"
            "  s_mov_b32         exec_lo, s55\n",
            m * 4, blbl.c_str(), blbl.c_str(), blbl.c_str(),
            blbl.c_str(), blbl.c_str(), 1 + m, 1 + m, blbl.c_str(), 1 + m);
        s += stbuf;
    }
    s += "  s_branch " + pfx + "exit\n";

    s += pfx + R"ASM(zero_out:
  v_cmp_eq_u32_e32  vcc_lo, 0, v10
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32     v1, 0
)ASM";
    for (int m = 0; m < 4; ++m) {
        char zbuf[256];
        std::snprintf(zbuf, sizeof(zbuf),
            "  v_add_nc_u32_e32  v33, %d, v11\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s24, v33\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v34, 2, v33\n"
            "  global_store_b32  v34, v1, s[20:21]\n"
            "  s_mov_b32         exec_lo, s55\n",
            m * 4);
        s += zbuf;
    }
    s += pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_quant_kernels(std::string & s, bool is_gfx12 = false) {
    append_qtip_fast_kernel(s, "qtip_mul_mat_r4", 4);
    append_qtip_fast_kernel(s, "qtip_mul_mat_r2", 2);

    // =========================================================================
    // flute_lut_mul_mat: 16 rows/WG, 128 threads (4 wave32s), 4096 B sh_lut in LDS
    //   Supports 4-bit (8 vals/u32, 512-float LUT) & 2-bit (16 vals/u32, 1024-float LUT),
    //   both dense & MoE _ID, and optional SVDQuant L1 @ Z epilogue.
    //   Grid: { ceil(d_out/16), n_used, n_tok }.
    // =========================================================================
    s += R"ASM(
.kernel flute_lut_mul_mat
  .workgroup_id x y z
  .vgprs 56
  .sgprs 64
  .lds 4096
  .kernarg_size 168
  .max_workgroup_size 128
  .arg by_value 0 168

  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; lut_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; ids_va, l1_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; z_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_out, n_words, wpg_shift, flags
  s_load_b128 s[28:31], s[0:1], 0x50      ; rank, n_used, n_expert, n_x
  s_load_b128 s[32:35], s[0:1], 0x60      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; l1_nb1, l1_nb2, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Load LUT into sh_lut unconditionally before any early exit!
  ; is_4bit (flags&1): 512 floats (2048 B) = 128 threads x b128 (1 load!);
  ; else (2-bit):     1024 floats (4096 B) = 128 threads x 2 b128 loads!
  s_and_b32         s44, s27, 1           ; is_4bit
  v_lshlrev_b32_e32 v1,  4,   v0          ; tid * 16 B
  global_load_b128  v[40:43], v1, s[12:13]
  s_cmp_eq_u32      s44, 0
  s_cbranch_scc1    .Lfl_lut_2b
  s_waitcnt         vmcnt(0)
  ds_store_b128     v1, v[40:43]
  s_branch          .Lfl_lut_done
.Lfl_lut_2b:
  global_load_b128  v[44:47], v1, s[12:13] offset:2048
  s_waitcnt         vmcnt(0)
  ds_store_b128     v1, v[40:43]
  ds_store_b128     v1, v[44:47] offset:2048
.Lfl_lut_done:
  s_waitcnt         lgkmcnt(0)
  s_barrier

  ; dst_col = dst_va + slot*dst_nb1 + tok*dst_nb2 -> s[22:23]
  s_mul_i32    s48, s3, s42
  s_mul_hi_u32 s49, s3, s42
  s_add_u32    s22, s22, s48
  s_addc_u32   s23, s23, s49
  s_mul_i32    s48, s4, s43
  s_mul_hi_u32 s49, s4, s43
  s_add_u32    s22, s22, s48
  s_addc_u32   s23, s23, s49

  s_lshl_b32        s50, s2, 4            ; tile * 16
  v_lshrrev_b32_e32 v9,  5,  v0           ; ry
  v_and_b32_e32     v10, 31, v0           ; lx
  v_add_nc_u32_e32  v11, s50, v9          ; r0 = tile*16 + ry

  ; Expert lookup if is_id (flags & 2)
  s_mov_b32    s51, 0
  s_and_b32    s48, s27, 2
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lfl_dense_x

  s_mul_i32    s48, s3, s38
  s_mul_i32    s49, s4, s39
  s_add_u32    s48, s48, s49
  s_load_b32   s51, s[16:17], s48
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s51, s30
  s_cbranch_scc1 .Lfl_zero_out

  s_cmp_gt_u32 s31, 1
  s_cbranch_scc0 .Lfl_id_no_xs
  s_mul_i32    s48, s3, s36
  s_mul_hi_u32 s49, s3, s36
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
.Lfl_id_no_xs:
  s_mul_i32    s48, s4, s37
  s_mul_hi_u32 s49, s4, s37
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49

  s_mul_i32    s48, s51, s33              ; e * p_nb2
  s_mul_hi_u32 s49, s51, s33
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s51, s35              ; e * s_nb2
  s_mul_hi_u32 s49, s51, s35
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_mul_i32    s48, s51, s41              ; e * l1_nb2
  s_mul_hi_u32 s49, s51, s41
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49
  s_branch .Lfl_x_ready

.Lfl_dense_x:
  s_mul_i32    s48, s4, s36
  s_mul_hi_u32 s49, s4, s36
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49

.Lfl_x_ready:
  ; Save e * d_out in s60 and scalar r0 in s61 for optional fused SpQR CSR epilogue!
  s_mul_i32 s60, s51, s24
  ; Hoist clamped per-row byte offsets into SGPRs (ry is uniform per wave32!):
  ;   s[32:35] = p_off[0..3], s[36:39] = s_off[0..3] (save p_nb1=s32, s_nb1=s34 into s57, s58)
  s_mov_b32 s57, s32
  s_mov_b32 s58, s34
  v_readfirstlane_b32 s48, v11
  s_mov_b32 s61, s48
  s_sub_u32 s49, s24, 1
  s_min_u32 s51, s48, s49
  s_mul_i32 s32, s51, s57
  s_mul_i32 s36, s51, s58
  s_add_u32 s51, s48, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s33, s51, s57
  s_mul_i32 s37, s51, s58
  s_add_u32 s51, s48, 8
  s_min_u32 s51, s51, s49
  s_mul_i32 s34, s51, s57
  s_mul_i32 s38, s51, s58
  s_add_u32 s51, s48, 12
  s_min_u32 s51, s51, s49
  s_mul_i32 s35, s51, s57
  s_mul_i32 s39, s51, s58

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  s_mov_b32 s52, 0                        ; wi_base = 0
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lfl_2bit_loop

  ; === 4-BIT FAST WORD LOOP (8 vals/u32 -> 256 vals/iter per wave32, ZERO mul/branch per row!) ===
.Lfl_4bit_loop:
  s_cmp_lt_u32 s52, s25
  s_cbranch_scc0 .Lfl_svdq

  v_add_nc_u32_e32 v12, s52, v10          ; wi
  v_cmp_gt_u32_e32 vcc_lo, s25, v12       ; w_valid
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl_4next

  v_lshlrev_b32_e32 v13, 5, v12           ; wi * 32
  global_load_b128  v[16:19], v13, s[14:15]
  global_load_b128  v[20:23], v13, s[14:15] offset:16
  v_lshrrev_b32_e32 v15, s26, v12
  v_lshlrev_b32_e32 v15, 1,   v15         ; g_byte
  v_lshlrev_b32_e32 v32, 2,   v12         ; wi * 4
)ASM";
    for (int m = 0; m < 4; ++m) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v34, s%d, v32\n"
            "  global_load_b32   v%d, v34, s[8:9]\n"
            "  v_add_nc_u32_e32  v34, s%d, v15\n"
            "  global_load_u16   v%d, v34, s[10:11]\n",
            32 + m, 5 + m, 36 + m, 24 + m);
        s += buf;
    }
    s += "  s_waitcnt vmcnt(0)\n";
    // Double-buffered ds_load_b64 across rows m=0..3: v[40:47] for even rows, v[48:55] for odd rows!
    // Pre-issue row 0 LDS loads first, then overlap row m+1 LDS loads with row m FMAs!
    auto emit_fl4_ds = [&](int m) {
        int dst_base = (m & 1) ? 48 : 40;
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32     v34, 0xff, v%d\n"
            "  v_bfe_u32         v35, v%d, 8,  8\n"
            "  v_bfe_u32         v36, v%d, 16, 8\n"
            "  v_lshrrev_b32_e32 v37, 24,  v%d\n"
            "  v_lshlrev_b32_e32 v34, 3,   v34\n"
            "  v_lshlrev_b32_e32 v35, 3,   v35\n"
            "  v_lshlrev_b32_e32 v36, 3,   v36\n"
            "  v_lshlrev_b32_e32 v37, 3,   v37\n"
            "  ds_load_b64       v[%d:%d], v34\n"
            "  ds_load_b64       v[%d:%d], v35\n"
            "  ds_load_b64       v[%d:%d], v36\n"
            "  ds_load_b64       v[%d:%d], v37\n",
            5 + m, 5 + m, 5 + m, 5 + m,
            dst_base + 0, dst_base + 1, dst_base + 2, dst_base + 3,
            dst_base + 4, dst_base + 5, dst_base + 6, dst_base + 7);
        s += buf;
    };
    emit_fl4_ds(0);
    for (int m = 0; m < 4; ++m) {
        if (m + 1 < 4) {
            emit_fl4_ds(m + 1);
            s += "  s_waitcnt lgkmcnt(4)\n";
        } else {
            s += "  s_waitcnt lgkmcnt(0)\n";
        }
        int rb = (m & 1) ? 48 : 40;
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  v_cvt_f32_f16_e32 v38, v%d\n"
            "  v_mul_f32_e32     v39, v16, v%d\n"
            "  v_fmac_f32_e32    v39, v17, v%d\n"
            "  v_fmac_f32_e32    v39, v18, v%d\n"
            "  v_fmac_f32_e32    v39, v19, v%d\n"
            "  v_fmac_f32_e32    v39, v20, v%d\n"
            "  v_fmac_f32_e32    v39, v21, v%d\n"
            "  v_fmac_f32_e32    v39, v22, v%d\n"
            "  v_fmac_f32_e32    v39, v23, v%d\n"
            "  v_fmac_f32_e32    v%d, v38, v39\n",
            24 + m, rb+0, rb+1, rb+2, rb+3, rb+4, rb+5, rb+6, rb+7, 1 + m);
        s += buf;
    }
    s += R"ASM(.Lfl_4next:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 32
  s_branch .Lfl_4bit_loop

  ; === 2-BIT FAST WORD LOOP (16 vals/u32 -> 512 vals/iter per wave32, ZERO mul/branch per row!) ===
.Lfl_2bit_loop:
  s_cmp_lt_u32 s52, s25
  s_cbranch_scc0 .Lfl_svdq

  v_add_nc_u32_e32 v12, s52, v10
  v_cmp_gt_u32_e32 vcc_lo, s25, v12
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl_2next

  v_lshlrev_b32_e32 v13, 6, v12           ; wi * 64
  global_load_b128  v[16:19], v13, s[14:15]
  global_load_b128  v[20:23], v13, s[14:15] offset:16
  global_load_b128  v[24:27], v13, s[14:15] offset:32
  global_load_b128  v[28:31], v13, s[14:15] offset:48
  v_lshrrev_b32_e32 v15, s26, v12
  v_lshlrev_b32_e32 v15, 1,   v15
  v_lshlrev_b32_e32 v32, 2,   v12
)ASM";
    for (int m = 0; m < 4; ++m) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v34, s%d, v32\n"
            "  global_load_b32   v%d, v34, s[8:9]\n"
            "  v_add_nc_u32_e32  v34, s%d, v15\n"
            "  global_load_u16   v%d, v34, s[10:11]\n",
            32 + m, 5 + m, 36 + m, 48 + m);
        s += buf;
    }
    s += "  s_waitcnt vmcnt(0)\n";
    for (int m = 0; m < 4; ++m) {
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32     v34, 0xff, v%d\n"
            "  v_bfe_u32         v35, v%d, 8,  8\n"
            "  v_bfe_u32         v36, v%d, 16, 8\n"
            "  v_lshrrev_b32_e32 v37, 24,  v%d\n"
            "  v_lshlrev_b32_e32 v34, 4,   v34\n"
            "  v_lshlrev_b32_e32 v35, 4,   v35\n"
            "  v_lshlrev_b32_e32 v36, 4,   v36\n"
            "  v_lshlrev_b32_e32 v37, 4,   v37\n"
            "  ds_load_b128      v[40:43], v34\n"
            "  ds_load_b128      v[44:47], v35\n"
            "  v_cvt_f32_f16_e32 v38, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_mul_f32_e32     v39, v16, v40\n"
            "  v_fmac_f32_e32    v39, v17, v41\n"
            "  v_fmac_f32_e32    v39, v18, v42\n"
            "  v_fmac_f32_e32    v39, v19, v43\n"
            "  v_fmac_f32_e32    v39, v20, v44\n"
            "  v_fmac_f32_e32    v39, v21, v45\n"
            "  v_fmac_f32_e32    v39, v22, v46\n"
            "  v_fmac_f32_e32    v39, v23, v47\n"
            "  ds_load_b128      v[40:43], v36\n"
            "  ds_load_b128      v[44:47], v37\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_fmac_f32_e32    v39, v24, v40\n"
            "  v_fmac_f32_e32    v39, v25, v41\n"
            "  v_fmac_f32_e32    v39, v26, v42\n"
            "  v_fmac_f32_e32    v39, v27, v43\n"
            "  v_fmac_f32_e32    v39, v28, v44\n"
            "  v_fmac_f32_e32    v39, v29, v45\n"
            "  v_fmac_f32_e32    v39, v30, v46\n"
            "  v_fmac_f32_e32    v39, v31, v47\n"
            "  v_fmac_f32_e32    v%d, v38, v39\n",
            5 + m, 5 + m, 5 + m, 5 + m, 48 + m, 1 + m);
        s += buf;
    }
    s += R"ASM(.Lfl_2next:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 32
  s_branch .Lfl_2bit_loop

.Lfl_svdq:
  ; Optional SVDQuant L1 @ Z epilogue (when rank > 0) — 4-row parallel loads!
  s_cmp_gt_u32 s28, 0
  s_cbranch_scc0 .Lfl_csr
  ; gc = tok * n_used + slot -> s55; z_ptr = z_va + gc * rank * 4 -> s[20:21]
  s_mul_i32    s55, s4,  s29
  s_add_u32    s55, s55, s3
  s_mul_i32    s56, s55, s28
  s_lshl_b32   s57, s56, 2
  s_lshr_b32   s58, s56, 30
  s_add_u32    s20, s20, s57
  s_addc_u32   s21, s21, s58
  ; Hoist clamped L1 row byte offsets into s[32:35]
  s_sub_u32    s49, s24, 1
  s_min_u32    s55, s61, s49
  s_mul_i32    s32, s55, s40
  s_add_u32    s55, s61, 4
  s_min_u32    s55, s55, s49
  s_mul_i32    s33, s55, s40
  s_add_u32    s55, s61, 8
  s_min_u32    s55, s55, s49
  s_mul_i32    s34, s55, s40
  s_add_u32    s55, s61, 12
  s_min_u32    s55, s55, s49
  s_mul_i32    s35, s55, s40

  v_mov_b32_e32 v12, v10                  ; j = lx
.Lfl_svdq_loop:
  v_cmp_gt_u32_e32 vcc_lo, s28, v12       ; j < rank
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl_svdq_done
  v_lshlrev_b32_e32 v13, 2, v12
  v_lshlrev_b32_e32 v15, 1, v12           ; j * 2
  global_load_b32   v14, v13, s[20:21]    ; zj
  v_add_nc_u32_e32  v34, s32, v15
  global_load_u16   v35, v34, s[18:19]
  v_add_nc_u32_e32  v34, s33, v15
  global_load_u16   v36, v34, s[18:19]
  v_add_nc_u32_e32  v34, s34, v15
  global_load_u16   v37, v34, s[18:19]
  v_add_nc_u32_e32  v34, s35, v15
  global_load_u16   v38, v34, s[18:19]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v35, v35
  v_cvt_f32_f16_e32 v36, v36
  v_cvt_f32_f16_e32 v37, v37
  v_cvt_f32_f16_e32 v38, v38
  v_fmac_f32_e32    v1,  v14, v35
  v_fmac_f32_e32    v2,  v14, v36
  v_fmac_f32_e32    v3,  v14, v37
  v_fmac_f32_e32    v4,  v14, v38
  s_mov_b32 exec_lo, s54
  v_add_nc_u32_e32 v12, 32, v12
  s_branch .Lfl_svdq_loop
.Lfl_svdq_done:
  s_mov_b32 exec_lo, s54

.Lfl_csr:
  ; Optional fused SpQR CSR epilogue (flags bit 2 = has_csr, bit 3 = csr_f16)
  s_and_b32    s48, s27, 4
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lfl_reduce
  s_load_b128  s[8:11],  s[0:1], 0x90     ; rp_va, ci_va
  s_load_b64   s[12:13], s[0:1], 0xa0     ; cv_va
  s_and_b32    s49, s27, 8                ; csr_f16
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int m = 0; m < 4; ++m) {
        std::string clbl = ".Lfl_c" + std::to_string(m);
        char cbuf[1536];
        std::snprintf(cbuf, sizeof(cbuf),
            "  s_add_u32    s31, s61, %d\n"
            "  s_cmp_lt_u32 s31, s24\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  s_add_u32    s31, s60, s31\n"
            "  s_lshl_b32   s31, s31, 2\n"
            "  s_load_b64   s[32:33], s[8:9], s31\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_cmp_lt_u32 s32, s33\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  v_add_nc_u32_e32 v12, s32, v10\n"
            "%s_lp:\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s33, v12\n"
            "  s_and_saveexec_b32 s54, vcc_lo\n"
            "  s_cbranch_execz %s_br\n"
            "  v_lshlrev_b32_e32 v13, 2, v12\n"
            "  global_load_b32   v14, v13, s[10:11]\n"
            "  s_cmp_eq_u32 s49, 0\n"
            "  s_cbranch_scc1 %s_f32\n"
            "  v_lshlrev_b32_e32 v15, 1, v12\n"
            "  global_load_u16   v16, v15, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v16, v16\n"
            "  s_branch %s_x\n"
            "%s_f32:\n"
            "  global_load_b32   v16, v13, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s_x:\n"
            "  v_lshlrev_b32_e32 v14, 2, v14\n"
            "  global_load_b32   v17, v14, s[14:15]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32    v%d, v16, v17\n"
            "  s_mov_b32 exec_lo, s54\n"
            "  v_add_nc_u32_e32  v12, 32, v12\n"
            "  s_branch %s_lp\n"
            "%s_br:\n"
            "  s_mov_b32 exec_lo, s54\n"
            "%s_dn:\n",
            m * 4, clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
            clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
            1 + m, clbl.c_str(), clbl.c_str(), clbl.c_str());
        s += cbuf;
    }
    s += R"ASM(.Lfl_reduce:
)ASM";
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v40, v1 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v41, v2 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v42, v3 offset:"; s += kSwiz[st]; s += "\n";
        s += "  ds_swizzle_b32 v43, v4 offset:"; s += kSwiz[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v40\n";
        s += "  v_add_f32_e32 v2, v2, v41\n";
        s += "  v_add_f32_e32 v3, v3, v42\n";
        s += "  v_add_f32_e32 v4, v4, v43\n";
    }
    s += R"ASM(
  v_cmp_eq_u32_e32  vcc_lo, 0, v10
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl_exit
)ASM";
    for (int m = 0; m < 4; ++m) {
        char stbuf[256];
        std::snprintf(stbuf, sizeof(stbuf),
            "  v_add_nc_u32_e32  v33, %d, v11\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s24, v33\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v34, 2, v33\n"
            "  global_store_b32  v34, v%d, s[22:23]\n"
            "  s_mov_b32         exec_lo, s55\n",
            m * 4, 1 + m);
        s += stbuf;
    }
    s += R"ASM(  s_branch .Lfl_exit

.Lfl_zero_out:
  v_cmp_eq_u32_e32  vcc_lo, 0, v10
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl_exit
  v_mov_b32_e32     v1, 0
)ASM";
    for (int m = 0; m < 4; ++m) {
        char zbuf[256];
        std::snprintf(zbuf, sizeof(zbuf),
            "  v_add_nc_u32_e32  v33, %d, v11\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s24, v33\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v34, 2, v33\n"
            "  global_store_b32  v34, v1, s[22:23]\n"
            "  s_mov_b32         exec_lo, s55\n",
            m * 4);
        s += zbuf;
    }
    s += R"ASM(.Lfl_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // flute_lut_mul_mat_6b: 4 rows/WG, 128 threads (4 wave32s), 256 B sh_lut in LDS
    //   Supports 6-bit FLUTE (4 vals per 3 bytes, 64-float LUT),
    //   both dense & MoE _ID, optional SVDQuant L1 @ Z, and optional fused SpQR CSR.
    //   Uses ka_flute_fast_t: n_words = d_in/4 (quads), wpg_shift = log2(group_size/4).
    //   Grid: { ceil(d_out/4), n_used, n_tok }.
    // =========================================================================
    s += R"ASM(
.kernel flute_lut_mul_mat_6b
  .workgroup_id x y z
  .vgprs 32
  .sgprs 64
  .lds 256
  .kernarg_size 168
  .max_workgroup_size 128
  .arg by_value 0 168

  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; lut_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; ids_va, l1_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; z_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_out, n_quads, qpg_shift, flags
  s_load_b128 s[28:31], s[0:1], 0x50      ; rank, n_used, n_expert, n_x
  s_load_b128 s[32:35], s[0:1], 0x60      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; l1_nb1, l1_nb2, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Cooperatively load 64 F32 LUT entries (256 B) into LDS[0..255]
  v_cmp_gt_u32_e32 vcc_lo, 64, v0
  s_and_saveexec_b32 s44, vcc_lo
  s_cbranch_execz .Lfl6_lut_dn
  v_lshlrev_b32_e32 v1, 2, v0
  global_load_b32   v2, v1, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v1, v2
.Lfl6_lut_dn:
  s_mov_b32 exec_lo, s44
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; dst_col = dst_va + slot*dst_nb1 + tok*dst_nb2 -> s[22:23]
  s_mul_i32    s48, s3, s42
  s_mul_hi_u32 s49, s3, s42
  s_add_u32    s22, s22, s48
  s_addc_u32   s23, s23, s49
  s_mul_i32    s48, s4, s43
  s_mul_hi_u32 s49, s4, s43
  s_add_u32    s22, s22, s48
  s_addc_u32   s23, s23, s49

  ; Wave row r = wg_x * 4 + (tid >> 5) -> s61; lane lx = tid & 31 -> v10
  v_lshrrev_b32_e32 v9,  5,  v0           ; ry (uniform per wave32)
  v_and_b32_e32     v10, 31, v0           ; lx (0..31)
  v_readfirstlane_b32 s50, v9
  s_lshl_b32        s61, s2, 2
  s_add_u32         s61, s61, s50         ; r
  s_cmp_lt_u32      s61, s24              ; r < d_out?
  s_cbranch_scc0    .Lfl6_exit

  ; Expert lookup if is_id (flags & 2)
  s_mov_b32    s51, 0
  s_and_b32    s48, s27, 2
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lfl6_dense_x

  s_mul_i32    s48, s3, s38
  s_mul_i32    s49, s4, s39
  s_add_u32    s48, s48, s49
  s_load_b32   s51, s[16:17], s48
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s51, s30
  s_cbranch_scc1 .Lfl6_zero_out

  s_cmp_gt_u32 s31, 1
  s_cbranch_scc0 .Lfl6_id_no_xs
  s_mul_i32    s48, s3, s36
  s_mul_hi_u32 s49, s3, s36
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
.Lfl6_id_no_xs:
  s_mul_i32    s48, s4, s37
  s_mul_hi_u32 s49, s4, s37
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49

  s_mul_i32    s48, s51, s33              ; e * p_nb2
  s_mul_hi_u32 s49, s51, s33
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s51, s35              ; e * s_nb2
  s_mul_hi_u32 s49, s51, s35
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_mul_i32    s48, s51, s41              ; e * l1_nb2
  s_mul_hi_u32 s49, s51, s41
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49
  s_branch .Lfl6_x_ready

.Lfl6_dense_x:
  s_mul_i32    s48, s4, s36
  s_mul_hi_u32 s49, s4, s36
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49

.Lfl6_x_ready:
  ; Advance p_va += r*p_nb1, s_va += r*s_nb1, save e*d_out in s60
  s_mul_i32    s60, s51, s24
  s_mul_i32    s48, s61, s32
  s_mul_hi_u32 s49, s61, s32
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s61, s34
  s_mul_hi_u32 s49, s61, s34
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49

  v_mov_b32_e32 v1, 0                     ; acc = 0.0f
  s_mov_b32     s52, 0                    ; q_base = 0
.Lfl6_qloop:
  s_cmp_lt_u32 s52, s25                   ; q_base < n_quads
  s_cbranch_scc0 .Lfl6_svdq
  v_add_nc_u32_e32 v12, s52, v10          ; q = q_base + lx
  v_cmp_gt_u32_e32 vcc_lo, s25, v12       ; q < n_quads
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl6_qnext

  v_mul_lo_u32      v13, v12, 3           ; b_off = q * 3
  v_lshrrev_b32_e32 v14, s26, v12         ; g = q >> qpg_shift
  v_lshlrev_b32_e32 v14, 1,   v14         ; g * 2
  v_lshlrev_b32_e32 v15, 4,   v12         ; q * 16 (4 floats of x)
  global_load_u8    v20, v13, s[8:9]   offset:0
  global_load_u8    v21, v13, s[8:9]   offset:1
  global_load_u8    v22, v13, s[8:9]   offset:2
  global_load_u16   v23, v14, s[10:11]
  global_load_b128  v[16:19], v15, s[14:15]
  s_waitcnt vmcnt(0)

  v_lshl_or_b32     v20, v21, 8,  v20
  v_lshl_or_b32     v20, v22, 16, v20     ; v24 = b0 | (b1<<8) | (b2<<16)
  v_and_b32_e32     v24, 63, v20
  v_bfe_u32         v25, v20, 6,  6
  v_bfe_u32         v26, v20, 12, 6
  v_bfe_u32         v27, v20, 18, 6
  v_lshlrev_b32_e32 v24, 2, v24
  v_lshlrev_b32_e32 v25, 2, v25
  v_lshlrev_b32_e32 v26, 2, v26
  v_lshlrev_b32_e32 v27, 2, v27
  ds_load_b32       v24, v24
  ds_load_b32       v25, v25
  ds_load_b32       v26, v26
  ds_load_b32       v27, v27
  v_cvt_f32_f16_e32 v23, v23              ; scale
  s_waitcnt lgkmcnt(0)

  v_mul_f32_e32     v28, v16, v24
  v_fmac_f32_e32    v28, v17, v25
  v_fmac_f32_e32    v28, v18, v26
  v_fmac_f32_e32    v28, v19, v27
  v_fmac_f32_e32    v1,  v23, v28
.Lfl6_qnext:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 32
  s_branch .Lfl6_qloop

.Lfl6_svdq:
  s_cmp_gt_u32 s28, 0
  s_cbranch_scc0 .Lfl6_csr
  s_mul_i32    s55, s4,  s29
  s_add_u32    s55, s55, s3
  s_mul_i32    s56, s55, s28
  s_lshl_b32   s57, s56, 2
  s_lshr_b32   s58, s56, 30
  s_add_u32    s20, s20, s57
  s_addc_u32   s21, s21, s58
  s_mul_i32    s48, s61, s40              ; r * l1_nb1
  s_mul_hi_u32 s49, s61, s40
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49
  v_mov_b32_e32 v12, v10
.Lfl6_svdq_lp:
  v_cmp_gt_u32_e32 vcc_lo, s28, v12
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl6_svdq_dn
  v_lshlrev_b32_e32 v13, 2, v12
  v_lshlrev_b32_e32 v15, 1, v12
  global_load_b32   v14, v13, s[20:21]
  global_load_u16   v16, v15, s[18:19]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  v_fmac_f32_e32    v1,  v14, v16
  s_mov_b32 exec_lo, s54
  v_add_nc_u32_e32 v12, 32, v12
  s_branch .Lfl6_svdq_lp
.Lfl6_svdq_dn:
  s_mov_b32 exec_lo, s54

.Lfl6_csr:
  s_and_b32    s48, s27, 4
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lfl6_reduce
  s_load_b128  s[8:11],  s[0:1], 0x90     ; rp_va, ci_va
  s_load_b64   s[12:13], s[0:1], 0xa0     ; cv_va
  s_and_b32    s49, s27, 8                ; csr_f16
  s_waitcnt lgkmcnt(0)
  s_add_u32    s31, s60, s61
  s_lshl_b32   s31, s31, 2
  s_load_b64   s[32:33], s[8:9], s31
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s32, s33
  s_cbranch_scc0 .Lfl6_reduce
  v_add_nc_u32_e32 v12, s32, v10
.Lfl6_csr_lp:
  v_cmp_gt_u32_e32 vcc_lo, s33, v12
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl6_csr_br
  v_lshlrev_b32_e32 v13, 2, v12
  global_load_b32   v14, v13, s[10:11]
  s_cmp_eq_u32 s49, 0
  s_cbranch_scc1 .Lfl6_csr_f32
  v_lshlrev_b32_e32 v15, 1, v12
  global_load_u16   v16, v15, s[12:13]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  s_branch .Lfl6_csr_x
.Lfl6_csr_f32:
  global_load_b32   v16, v13, s[12:13]
  s_waitcnt vmcnt(0)
.Lfl6_csr_x:
  v_lshlrev_b32_e32 v14, 2, v14
  global_load_b32   v17, v14, s[14:15]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32    v1,  v16, v17
  s_mov_b32 exec_lo, s54
  v_add_nc_u32_e32  v12, 32, v12
  s_branch .Lfl6_csr_lp
.Lfl6_csr_br:
  s_mov_b32 exec_lo, s54

.Lfl6_reduce:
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

  v_cmp_eq_u32_e32 vcc_lo, 0, v10
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl6_exit
  s_lshl_b32       s48, s61, 2
  v_mov_b32_e32    v3,  s48
  global_store_b32 v3,  v1, s[22:23]
  s_branch .Lfl6_exit

.Lfl6_zero_out:
  v_cmp_eq_u32_e32 vcc_lo, 0, v10
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfl6_exit
  v_mov_b32_e32    v1,  0
  s_lshl_b32       s48, s61, 2
  v_mov_b32_e32    v3,  s48
  global_store_b32 v3,  v1, s[22:23]

.Lfl6_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // svdquant_l2_f32: grid = { rank, n_used, n_tok }, wg = { 256, 1, 1 }
    //   Z[(tok*n_used + slot)*rank + j] = dot(X, L2[e, j, :])
    //   8 wave32s per WG (1024 elements/iter) with 32 B LDS cross-wave reduce.
    // =========================================================================
    s += R"ASM(
.kernel svdquant_l2_f32
  .workgroup_id x y z
  .vgprs 20
  .sgprs 40
  .lds 32
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; x_va, l2_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids_va, z_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; d_in, rank, n_used, n_expert
  s_load_b128 s[20:23], s[0:1], 0x30      ; n_x, is_id, x_nb1, x_nb2
  s_load_b128 s[24:27], s[0:1], 0x40      ; l2_nb1, l2_nb2, ids_nb0, ids_nb1
  s_waitcnt lgkmcnt(0)

  ; s2 = j, s3 = slot, s4 = tok
  ; z_off = ((tok*n_used + slot)*rank + j) * 4 -> s28
  s_mul_i32    s28, s4,  s18
  s_add_u32    s28, s28, s3
  s_mul_i32    s28, s28, s17
  s_add_u32    s28, s28, s2
  s_lshl_b32   s29, s28, 2
  s_lshr_b32   s30, s28, 30
  s_add_u32    s14, s14, s29
  s_addc_u32   s15, s15, s30

  s_mov_b32    s31, 0                     ; e = 0
  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .Lsv2_dense
  s_mul_i32    s29, s3, s26
  s_mul_i32    s30, s4, s27
  s_add_u32    s29, s29, s30
  s_load_b32   s31, s[12:13], s29
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s31, s19
  s_cbranch_scc1 .Lsv2_zero

  s_cmp_gt_u32 s20, 1
  s_cbranch_scc0 .Lsv2_no_xs
  s_mul_i32    s29, s3, s22
  s_mul_hi_u32 s30, s3, s22
  s_add_u32    s8,  s8, s29
  s_addc_u32   s9,  s9, s30
.Lsv2_no_xs:
  s_mul_i32    s29, s4, s23
  s_mul_hi_u32 s30, s4, s23
  s_add_u32    s8,  s8, s29
  s_addc_u32   s9,  s9, s30
  s_mul_i32    s29, s31, s25
  s_mul_hi_u32 s30, s31, s25
  s_add_u32    s10, s10, s29
  s_addc_u32   s11, s11, s30
  s_branch .Lsv2_row

.Lsv2_dense:
  s_mul_i32    s29, s4, s22
  s_mul_hi_u32 s30, s4, s22
  s_add_u32    s8,  s8, s29
  s_addc_u32   s9,  s9, s30

.Lsv2_row:
  ; l2_row = l2_va + j * l2_nb1
  s_mul_i32    s29, s2, s24
  s_mul_hi_u32 s30, s2, s24
  s_add_u32    s10, s10, s29
  s_addc_u32   s11, s11, s30

  v_mov_b32_e32 v1, 0                     ; acc
  ; 4-wide vectorized fast path (1024 elements/iter across 256 threads)
  s_lshr_b32    s33, s16, 2               ; n4 = d_in >> 2
  v_mov_b32_e32 v2, v0                    ; i4 = tid
.Lsv2_v4loop:
  v_cmp_gt_u32_e32 vcc_lo, s33, v2
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lsv2_v4done
  v_lshlrev_b32_e32 v3, 4, v2             ; i4 * 16 (4 x F32)
  v_lshlrev_b32_e32 v4, 3, v2             ; i4 * 8  (4 x F16)
  global_load_b128  v[5:8],  v3, s[8:9]
  global_load_b64   v[9:10], v4, s[10:11]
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
  s_mov_b32 exec_lo, s32
  v_add_nc_u32_e32  v2, 256, v2
  s_branch .Lsv2_v4loop
.Lsv2_v4done:
  s_mov_b32 exec_lo, s32
  ; Scalar tail for d_in % 4 != 0
  s_lshl_b32    s33, s33, 2               ; k_tail = (d_in & ~3)
  v_add_nc_u32_e32 v2, s33, v0
.Lsv2_loop:
  v_cmp_gt_u32_e32 vcc_lo, s16, v2
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lsv2_red
  v_lshlrev_b32_e32 v3, 2, v2
  v_lshlrev_b32_e32 v4, 1, v2
  global_load_b32   v5, v3, s[8:9]
  global_load_u16   v6, v4, s[10:11]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v6, v6
  v_fmac_f32_e32    v1, v5, v6
  s_mov_b32 exec_lo, s32
  v_add_nc_u32_e32  v2, 256, v2
  s_branch .Lsv2_loop

.Lsv2_red:
  s_mov_b32 exec_lo, s32
  ds_swizzle_b32 v3, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3
  ds_swizzle_b32 v3, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v3

  ; Cross-wave reduction via 32 B LDS (8 waves)
  v_and_b32_e32     v15, 31, v0           ; lx
  v_lshrrev_b32_e32 v16, 5,  v0           ; wid (0..7)
  v_cmp_eq_u32_e32  vcc_lo, 0, v15
  s_and_saveexec_b32 s32, vcc_lo
  v_lshlrev_b32_e32 v17, 2, v16
  ds_store_b32      v17, v1
  s_mov_b32 exec_lo, s32
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lsv2_exit
  v_mov_b32_e32    v3, 0
  ds_load_b128     v[4:7],  v3
  ds_load_b128     v[8:11], v3 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32    v4, v4, v5
  v_add_f32_e32    v6, v6, v7
  v_add_f32_e32    v8, v8, v9
  v_add_f32_e32    v10, v10, v11
  v_add_f32_e32    v4, v4, v6
  v_add_f32_e32    v8, v8, v10
  v_add_f32_e32    v1, v4, v8
  global_store_b32 v3, v1, s[14:15]
  s_branch .Lsv2_exit

.Lsv2_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lsv2_exit
  v_mov_b32_e32    v1, 0
  v_mov_b32_e32    v3, 0
  global_store_b32 v3, v1, s[14:15]
.Lsv2_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // sparse_csr_mul_mat_f32: grid = { ceil(d_out/64), n_used, n_tok }, wg = { 64, 1, 1 }
    //   Supports both dense GGML_OP_SPARSE_CSR_MUL_MAT and MoE GGML_OP_SPARSE_CSR_MUL_MAT_ID.
    // =========================================================================
    s += R"ASM(
.kernel sparse_csr_mul_mat_f32
  .workgroup_id x y z
  .vgprs 14
  .sgprs 44
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_load_b128 s[8:11],  s[0:1], 0x0       ; rp_va, ci_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; cv_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; ids_va, dst_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; d_out, n_expert, n_x, flags
  s_load_b128 s[24:27], s[0:1], 0x40      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b64  s[28:29], s[0:1], 0x50      ; dst_nb1, dst_nb2
  v_lshl_add_u32 v1, s2, 6, v0            ; r = wg_x*64 + tid
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s20, v1        ; r < d_out
  s_and_saveexec_b32 s30, vcc_lo
  s_cbranch_execz .Lcsr_done

  ; dst_col = dst_va + slot*dst_nb1 + tok*dst_nb2 -> s[18:19]
  s_mul_i32    s32, s3, s28
  s_mul_hi_u32 s33, s3, s28
  s_add_u32    s18, s18, s32
  s_addc_u32   s19, s19, s33
  s_mul_i32    s32, s4, s29
  s_mul_hi_u32 s33, s4, s29
  s_add_u32    s18, s18, s32
  s_addc_u32   s19, s19, s33

  s_mov_b32    s31, 0                     ; e = 0
  s_and_b32    s32, s23, 1                ; is_id
  s_cmp_eq_u32 s32, 0
  s_cbranch_scc1 .Lcsr_dense_x

  s_mul_i32    s32, s3, s26
  s_mul_i32    s33, s4, s27
  s_add_u32    s32, s32, s33
  s_load_b32   s31, s[16:17], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s31, s21
  s_cbranch_scc1 .Lcsr_zero

  s_cmp_gt_u32 s22, 1
  s_cbranch_scc0 .Lcsr_no_xs
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
.Lcsr_no_xs:
  s_mul_i32    s32, s4, s25
  s_mul_hi_u32 s33, s4, s25
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_branch .Lcsr_run

.Lcsr_dense_x:
  s_mul_i32    s32, s4, s24
  s_mul_hi_u32 s33, s4, s24
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33

.Lcsr_run:
  ; gr = e * d_out + r; load p0 = rp[gr], p1 = rp[gr + 1]
  s_mul_i32         s34, s31, s20
  v_add_nc_u32_e32  v2,  s34, v1          ; gr
  v_lshlrev_b32_e32 v2,  2,   v2          ; gr * 4
  global_load_b32   v3,  v2,  s[8:9]      ; p0
  global_load_b32   v4,  v2,  s[8:9] offset:4 ; p1
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v5, 0                     ; acc = 0.0f
  s_and_b32     s35, s23, 2               ; val_f16
.Lcsr_ploop:
  v_cmp_lt_u32_e32 vcc_lo, v3, v4         ; p < p1
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lcsr_ploop_done
  v_lshlrev_b32_e32 v6, 2, v3             ; p * 4
  global_load_b32   v7, v6, s[10:11]      ; col = ci[p]
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc1 .Lcsr_val_f32
  v_lshlrev_b32_e32 v8, 1, v3
  global_load_u16   v9, v8, s[12:13]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v9, v9
  s_branch .Lcsr_ldx
.Lcsr_val_f32:
  global_load_b32   v9, v6, s[12:13]
  s_waitcnt vmcnt(0)
.Lcsr_ldx:
  v_lshlrev_b32_e32 v7, 2, v7             ; col * 4
  global_load_b32   v10, v7, s[14:15]     ; x[col]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32    v5, v9, v10
  v_add_nc_u32_e32  v3, 1, v3
  s_mov_b32 exec_lo, s36
  s_branch .Lcsr_ploop

.Lcsr_ploop_done:
  s_mov_b32 exec_lo, s36
  s_branch .Lcsr_store

.Lcsr_zero:
  v_mov_b32_e32 v5, 0
.Lcsr_store:
  v_lshlrev_b32_e32 v2, 2, v1
  global_store_b32  v2, v5, s[18:19]
.Lcsr_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // super_expert_route: grid = { ceil(n_used/64), n_tok, 1 }, wg = { 64, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel super_expert_route
  .workgroup_id x y
  .vgprs 10
  .sgprs 28
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 56

  s_load_b128 s[4:7],   s[0:1], 0x0       ; ids_va, se_va
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst_va
  s_load_b128 s[12:15], s[0:1], 0x18      ; n_used, n_se, ids_nb0, ids_nb1
  s_load_b128 s[16:19], s[0:1], 0x28      ; dst_nb_s, dst_nb_t, mode, pad0
  v_lshl_add_u32 v1, s2, 6, v0            ; s = slot (0..n_used-1)
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s20, vcc_lo
  s_cbranch_execz .Lser_done

  ; ids_t = ids_va + t * ids_nb1; dst_t = dst_va + t * dst_nb_t
  s_mul_i32    s22, s3, s15
  s_mul_hi_u32 s23, s3, s15
  s_add_u32    s4,  s4, s22
  s_addc_u32   s5,  s5, s23
  s_mul_i32    s22, s3, s17
  s_mul_hi_u32 s23, s3, s17
  s_add_u32    s8,  s8, s22
  s_addc_u32   s9,  s9, s23

  v_mul_lo_u32    v2, v1, s14             ; s * ids_nb0
  global_load_b32 v3, v2, s[4:5]          ; e = ids[s, t]
  s_waitcnt vmcnt(0)

  v_mov_b32_e32   v4, -1                  ; match = -1
  s_mov_b32       s24, 0                  ; k = 0
.Lser_kloop:
  s_cmp_lt_u32 s24, s13
  s_cbranch_scc0 .Lser_store
  s_lshl_b32      s25, s24, 2
  s_load_b32      s26, s[6:7], s25        ; se_ptr[k]
  s_waitcnt lgkmcnt(0)
  v_cmp_eq_u32_e32 vcc_lo, s26, v3        ; e == se_ptr[k]
  v_mov_b32_e32   v5, s24
  v_cndmask_b32_e32 v4, v4, v5, vcc_lo    ; if match (first/unique), match = k
  s_add_u32       s24, s24, 1
  s_branch .Lser_kloop

.Lser_store:
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lser_mode0
  ; mode 1: F32 mask = (match >= 0) ? 1.0f : 0.0f
  v_cmp_ne_u32_e32 vcc_lo, -1, v4
  v_mov_b32_e32   v5, 0x3f800000
  v_mov_b32_e32   v6, 0
  v_cndmask_b32_e32 v4, v6, v5, vcc_lo
.Lser_mode0:
  v_mul_lo_u32    v2, v1, s16             ; s * dst_nb_s
  global_store_b32 v2, v4, s[8:9]
.Lser_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 8-Token Batched Dense Prefill Kernels (8x weight & decode reuse!):
    //   - qtip_mul_mat_r4_t8, qtip_mul_mat_r2_t8: grid = { ceil(d_out/8), 1, ceil(n_tok/8) }
    //   - flute_lut_mul_mat_t8 (4-bit & 2-bit + SVDQuant): grid = { ceil(d_out/8), 1, ceil(n_tok/8) }
    // =========================================================================
    for (int R : {4, 2}) {
        const char * kname = (R == 4) ? "qtip_mul_mat_r4_t8" : "qtip_mul_mat_r2_t8";
        const std::string pfx = std::string(".L") + kname + "_";
        const int n_bursts = (R == 4) ? 2 : 4;
        const int sym_bits = R;
        const int sym_mask = (1 << R) - 1;
        const int x_shift  = (R == 4) ? 5 : 6; // 32 B or 64 B per word
        const int n_vals   = (R == 4) ? 8 : 16;

        s += "\n.kernel "; s += kname; s += "\n";
        s += R"ASM(  .workgroup_id x y z
  .vgprs 64
  .sgprs 68
  .lds 4096
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; i_va, cb_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, ids_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_va
  s_load_b128 s[24:27], s[0:1], 0x38      ; d_out, n_words, wpg_shift, wpg_mask
  s_load_b128 s[28:31], s[0:1], 0x48      ; cb_size, state_mask, flags, n_expert
  s_load_b128 s[32:35], s[0:1], 0x58      ; n_x, p_nb1, p_nb2, s_nb1
  s_load_b128 s[36:39], s[0:1], 0x68      ; s_nb2, i_nb1, i_nb2, x_nb1
  s_load_b128 s[40:43], s[0:1], 0x78      ; x_nb2, ids_nb0, ids_nb1, dst_nb1
  s_load_b64  s[44:45], s[0:1], 0x88      ; dst_nb2, n_tok
  s_waitcnt lgkmcnt(0)

  ; Load codebook into sh_cb unconditionally
  s_and_b32    s46, s30, 2
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(nocb
  v_mov_b32_e32 v1, v0
)ASM" + pfx + R"ASM(cb_lp:
  v_cmp_gt_u32_e32 vcc_lo, s28, v1
  s_and_saveexec_b32 s47, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(cb_dn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s47
  v_add_nc_u32_e32  v1, 128, v1
  s_branch )ASM" + pfx + R"ASM(cb_lp
)ASM" + pfx + R"ASM(cb_dn:
  s_mov_b32 exec_lo, s47
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM" + pfx + R"ASM(nocb:

  ; tok_base = wg_z * 8 -> s50; advance x_va & dst_va by tok_base
  s_lshl_b32   s50, s4, 3
  s_mul_i32    s48, s50, s39
  s_mul_hi_u32 s49, s50, s39
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
  s_mul_i32    s48, s50, s44
  s_mul_hi_u32 s49, s50, s44
  s_add_u32    s20, s20, s48
  s_addc_u32   s21, s21, s49

  ; r0 = wg_x * 8 + ry -> v18; lx = tid & 31 -> v17
  s_lshl_b32        s51, s2, 3
  v_lshrrev_b32_e32 v61, 5,  v0
  v_and_b32_e32     v17, 31, v0
  v_add_nc_u32_e32  v18, s51, v61
  v_subrev_nc_u32_e32 v19, 1, v17
  v_and_b32_e32       v19, 31, v19
  v_lshlrev_b32_e32   v19, 2,  v19        ; bperm_addr

  ; Hoist clamped row offsets for r0 and r0+4 into s[31:36]
  s_mov_b32 s57, s33                      ; p_nb1
  s_mov_b32 s58, s35                      ; s_nb1
  s_mov_b32 s59, s37                      ; i_nb1
  v_readfirstlane_b32 s48, v18
  s_sub_u32 s49, s24, 1
  s_min_u32 s51, s48, s49
  s_mul_i32 s31, s51, s57                 ; p_off0
  s_mul_i32 s33, s51, s58                 ; s_off0
  s_mul_i32 s35, s51, s59                 ; i_off0
  s_add_u32 s51, s48, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s32, s51, s57                 ; p_off1
  s_mul_i32 s34, s51, s58                 ; s_off1
  s_mul_i32 s36, s51, s59                 ; i_off1
)ASM";
        for (int i = 1; i <= 16; ++i) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
            s += zb;
        }
        s += "  s_mov_b32 s52, 0\n" + pfx + "wloop:\n"
             "  s_cmp_lt_u32 s52, s25\n"
             "  s_cbranch_scc0 " + pfx + "reduce\n"
             "  v_add_nc_u32_e32 v56, s52, v17\n"
             "  v_cmp_gt_u32_e32 vcc_lo, s25, v56\n"
             "  s_mov_b32 s53, vcc_lo\n"
             "  v_lshrrev_b32_e32 v57, s26, v56\n"
             "  v_and_b32_e32     v58, s27, v56\n"
             "  v_lshlrev_b32_e32 v57, 1,   v57\n"
             "  v_lshlrev_b32_e32 v59, 2,   v56\n"
             "  v_lshlrev_b32_e32 v60, " + std::to_string(x_shift) + ", v56\n"
             "  v_mov_b32_e32 v20, 0\n"
             "  v_mov_b32_e32 v22, 0\n"
             "  s_and_saveexec_b32 s54, s53\n"
             "  s_cbranch_execz " + pfx + "ld_dn\n"
             "  v_add_nc_u32_e32 v61, s31, v59\n"
             "  global_load_b32  v20, v61, s[8:9]\n"
             "  v_add_nc_u32_e32 v61, s33, v57\n"
             "  global_load_u16  v21, v61, s[10:11]\n"
             "  v_add_nc_u32_e32 v61, s32, v59\n"
             "  global_load_b32  v22, v61, s[8:9]\n"
             "  v_add_nc_u32_e32 v61, s34, v57\n"
             "  global_load_u16  v23, v61, s[10:11]\n" +
             pfx + "ld_dn:\n"
             "  s_mov_b32 exec_lo, s54\n"
             "  s_waitcnt vmcnt(0)\n";

        for (int m = 0; m < 2; ++m) {
            std::string mlbl = pfx + "m" + std::to_string(m);
            int vw = (m == 0) ? 20 : 22;
            int vsc = (m == 0) ? 21 : 23;
            char hdr[2048];
            std::snprintf(hdr, sizeof(hdr),
                "  ds_bpermute_b32   v62, v19, v%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz   %s_end\n"
                "  v_cvt_f32_f16_e32 v63, v%d\n"
                "  v_cmp_eq_u32_e32  vcc_lo, 0, v58\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  s_cbranch_execz   %s_prev\n"
                "  v_add_nc_u32_e32  v61, s%d, v57\n"
                "  global_load_u16   v61, v61, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_and_b32_e32     v61, s29, v61\n"
                "%s_prev:\n"
                "  s_xor_b32         exec_lo, s55, exec_lo\n"
                "  s_cbranch_execz   %s_stok\n"
                "  v_cmp_eq_u32_e32  vcc_lo, 0, v17\n"
                "  s_and_saveexec_b32 s56, vcc_lo\n"
                "  s_cbranch_execz   %s_wpok\n"
                "  v_add_nc_u32_e32  v61, s%d, v59\n"
                "  v_subrev_nc_u32_e32 v61, 4, v61\n"
                "  global_load_b32   v62, v61, s[8:9]\n"
                "  s_waitcnt vmcnt(0)\n"
                "%s_wpok:\n"
                "  s_mov_b32         exec_lo, s56\n",
                vw, mlbl.c_str(), vsc, mlbl.c_str(), 35 + m,
                mlbl.c_str(), mlbl.c_str(), mlbl.c_str(), 31 + m, mlbl.c_str());
            s += hdr;
            if (R == 4) {
                s += R"ASM(  v_lshrrev_b32_e32 v62, 20, v62
  v_and_b32_e32     v61, 15, v62
  v_lshlrev_b32_e32 v61, 8,  v61
  v_bfe_u32         v40, v62, 4, 4
  v_lshlrev_b32_e32 v40, 4,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 8, 4
  v_or_b32_e32      v61, v61, v40
  v_and_b32_e32     v61, s29, v61
)ASM";
            } else {
                s += R"ASM(  v_lshrrev_b32_e32 v62, 20, v62
  v_and_b32_e32     v61, 3, v62
  v_lshlrev_b32_e32 v61, 10, v61
  v_bfe_u32         v40, v62, 2, 2
  v_lshlrev_b32_e32 v40, 8,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 4, 2
  v_lshlrev_b32_e32 v40, 6,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 6, 2
  v_lshlrev_b32_e32 v40, 4,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 8, 2
  v_lshlrev_b32_e32 v40, 2,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 10, 2
  v_or_b32_e32      v61, v61, v40
  v_and_b32_e32     v61, s29, v61
)ASM";
            }
            s += mlbl + "_stok:\n  s_mov_b32 exec_lo, s55\n";

            // Decode all n_vals (8 or 16) scaled weights ONCE into v[24 .. 24+n_vals-1]!
            for (int b = 0; b < n_bursts; ++b) {
                std::string blbl = mlbl + "_b" + std::to_string(b);
                for (int k = 0; k < 4; ++k) {
                    int sh = (b * 4 + k) * sym_bits;
                    char step[256];
                    if (sh == 0) {
                        std::snprintf(step, sizeof(step),
                            "  v_and_b32_e32     v62, %d, v%d\n"
                            "  v_lshlrev_b32_e32 v61, %d, v61\n"
                            "  v_or_b32_e32      v61, v61, v62\n"
                            "  v_and_b32_e32     v61, s29, v61\n"
                            "  v_lshlrev_b32_e32 v%d, 2,   v61\n",
                            sym_mask, vw, sym_bits, 40 + k);
                    } else {
                        std::snprintf(step, sizeof(step),
                            "  v_bfe_u32         v62, v%d, %d, %d\n"
                            "  v_lshlrev_b32_e32 v61, %d, v61\n"
                            "  v_or_b32_e32      v61, v61, v62\n"
                            "  v_and_b32_e32     v61, s29, v61\n"
                            "  v_lshlrev_b32_e32 v%d, 2,   v61\n",
                            vw, sh, sym_bits, sym_bits, 40 + k);
                    }
                    s += step;
                }
                int wd = 24 + b * 4;
                char ldb[1024];
                std::snprintf(ldb, sizeof(ldb),
                    "  s_cmp_eq_u32      s46, 0\n"
                    "  s_cbranch_scc1    %s_gcb\n"
                    "  ds_load_b32       v%d, v40\n"
                    "  ds_load_b32       v%d, v41\n"
                    "  ds_load_b32       v%d, v42\n"
                    "  ds_load_b32       v%d, v43\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  s_branch          %s_sc\n"
                    "%s_gcb:\n"
                    "  global_load_b32   v%d, v40, s[14:15]\n"
                    "  global_load_b32   v%d, v41, s[14:15]\n"
                    "  global_load_b32   v%d, v42, s[14:15]\n"
                    "  global_load_b32   v%d, v43, s[14:15]\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "%s_sc:\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n",
                    blbl.c_str(), wd, wd+1, wd+2, wd+3, blbl.c_str(), blbl.c_str(),
                    wd, wd+1, wd+2, wd+3, blbl.c_str(),
                    wd, wd, wd+1, wd+1, wd+2, wd+2, wd+3, wd+3);
                s += ldb;
            }

            // Dot decoded scaled weights v[24..24+n_vals-1] against 8 tokens!
            s += "  s_mov_b32 s48, s16\n  s_mov_b32 s49, s17\n";
            for (int t = 0; t < 8; ++t) {
                char tbuf[1536];
                int acc_r = 1 + m * 8 + t;
                if (t > 0) {
                    std::snprintf(tbuf, sizeof(tbuf),
                        "  s_add_u32 s51, s50, %d\n"
                        "  s_cmp_lt_u32 s51, s45\n"
                        "  s_cbranch_scc0 %s_end\n"
                        "  s_add_u32  s48, s48, s39\n"
                        "  s_addc_u32 s49, s49, 0\n",
                        t, mlbl.c_str());
                    s += tbuf;
                }
                if (R == 4) {
                    s += "  global_load_b128 v[40:43], v60, s[48:49]\n"
                         "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
                         "  s_waitcnt vmcnt(0)\n";
                } else {
                    s += "  global_load_b128 v[40:43], v60, s[48:49]\n"
                         "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
                         "  global_load_b128 v[48:51], v60, s[48:49] offset:32\n"
                         "  global_load_b128 v[52:55], v60, s[48:49] offset:48\n"
                         "  s_waitcnt vmcnt(0)\n";
                }
                for (int v = 0; v < n_vals; ++v) {
                    char fb[64];
                    std::snprintf(fb, sizeof(fb), "  v_fmac_f32_e32 v%d, v%d, v%d\n", acc_r, 24 + v, 40 + v);
                    s += fb;
                }
            }
            s += mlbl + "_end:\n  s_mov_b32 exec_lo, s54\n";
        }

        s += "  s_add_u32 s52, s52, 32\n  s_branch " + pfx + "wloop\n" + pfx + "reduce:\n";
        static const char * kSwizT8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 5; ++st) {
            for (int grp = 0; grp < 2; ++grp) {
                for (int k = 0; k < 8; ++k) {
                    char swb[64];
                    std::snprintf(swb, sizeof(swb), "  ds_swizzle_b32 v%d, v%d offset:%s\n",
                                  40 + k, 1 + grp * 8 + k, kSwizT8[st]);
                    s += swb;
                }
                s += "  s_waitcnt lgkmcnt(0)\n";
                for (int k = 0; k < 8; ++k) {
                    char adb[64];
                    std::snprintf(adb, sizeof(adb), "  v_add_f32_e32 v%d, v%d, v%d\n",
                                  1 + grp * 8 + k, 1 + grp * 8 + k, 40 + k);
                    s += adb;
                }
            }
        }
        s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v17\n"
             "  s_and_saveexec_b32 s54, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "exit\n"
             "  s_mov_b32 s48, s20\n  s_mov_b32 s49, s21\n";
        for (int t = 0; t < 8; ++t) {
            char sb[512];
            if (t > 0) {
                std::snprintf(sb, sizeof(sb),
                    "  s_add_u32 s51, s50, %d\n"
                    "  s_cmp_lt_u32 s51, s45\n"
                    "  s_cbranch_scc0 %sexit\n"
                    "  s_add_u32  s48, s48, s44\n"
                    "  s_addc_u32 s49, s49, 0\n",
                    t, pfx.c_str());
                s += sb;
            }
            std::snprintf(sb, sizeof(sb),
                "  v_cmp_gt_u32_e32 vcc_lo, s24, v18\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  v_lshlrev_b32_e32 v61, 2, v18\n"
                "  global_store_b32 v61, v%d, s[48:49]\n"
                "  s_mov_b32 exec_lo, s55\n"
                "  v_add_nc_u32_e32 v62, 4, v18\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s24, v62\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  v_lshlrev_b32_e32 v61, 2, v62\n"
                "  global_store_b32 v61, v%d, s[48:49]\n"
                "  s_mov_b32 exec_lo, s55\n",
                1 + t, 9 + t);
            s += sb;
        }
        s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
    }

    // =========================================================================
    // flute_lut_mul_mat_t8: 8-token batched dense FLUTE (4-bit & 2-bit + SVDQuant)
    //   grid = { ceil(d_out/8), 1, ceil(n_tok/8) }, wg = { 128, 1, 1 }.
    //   n_tok passed in ka.n_x (offset 0x5c, s31).
    // =========================================================================
    s += R"ASM(
.kernel flute_lut_mul_mat_t8
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 4096
  .kernarg_size 168
  .max_workgroup_size 128
  .arg by_value 0 168

  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; lut_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; ids_va, l1_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; z_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_out, n_words, wpg_shift, flags
  s_load_b128 s[28:31], s[0:1], 0x50      ; rank, n_used, n_expert, n_tok
  s_load_b128 s[32:35], s[0:1], 0x60      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; l1_nb1, l1_nb2, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Load LUT into sh_lut unconditionally
  s_and_b32    s44, s27, 1                ; is_4bit
  s_mov_b32    s45, 1024
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lft8_lcnt
  s_mov_b32    s45, 512
.Lft8_lcnt:
  v_mov_b32_e32 v1, v0
.Lft8_llp:
  v_cmp_gt_u32_e32 vcc_lo, s45, v1
  s_and_saveexec_b32 s46, vcc_lo
  s_cbranch_execz .Lft8_ldn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s46
  v_add_nc_u32_e32  v1, 128, v1
  s_branch .Lft8_llp
.Lft8_ldn:
  s_mov_b32 exec_lo, s46
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; tok_base = wg_z * 8 -> s50; advance x_va & dst_va
  s_lshl_b32   s50, s4, 3
  s_mul_i32    s48, s50, s36
  s_mul_hi_u32 s49, s50, s36
  s_add_u32    s14, s14, s48
  s_addc_u32   s15, s15, s49
  s_mul_i32    s48, s50, s43
  s_mul_hi_u32 s49, s50, s43
  s_add_u32    s22, s22, s48
  s_addc_u32   s23, s23, s49

  s_lshl_b32        s51, s2, 3
  v_lshrrev_b32_e32 v61, 5,  v0
  v_and_b32_e32     v17, 31, v0
  v_add_nc_u32_e32  v18, s51, v61         ; r0 = tile*8 + ry

  ; Hoist clamped row offsets: s32=p_off0, s33=p_off1, s34=s_off0, s35=s_off1
  s_mov_b32 s57, s32
  s_mov_b32 s58, s34
  v_readfirstlane_b32 s48, v18
  s_sub_u32 s49, s24, 1
  s_min_u32 s51, s48, s49
  s_mul_i32 s32, s51, s57
  s_mul_i32 s34, s51, s58
  s_add_u32 s51, s48, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s33, s51, s57
  s_mul_i32 s35, s51, s58
)ASM";
    for (int i = 1; i <= 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(  s_mov_b32 s52, 0
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lft8_2loop

  ; === 4-BIT 8-TOKEN LOOP (decode both rows -> 16 floats in v[24:39], load x_t ONCE per token!) ===
.Lft8_4loop:
  s_cmp_lt_u32 s52, s25
  s_cbranch_scc0 .Lft8_svdq
  v_add_nc_u32_e32 v56, s52, v17
  v_cmp_gt_u32_e32 vcc_lo, s25, v56
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lft8_4next

  v_lshrrev_b32_e32 v57, s26, v56
  v_lshlrev_b32_e32 v57, 1,   v57
  v_lshlrev_b32_e32 v59, 2,   v56
  v_lshlrev_b32_e32 v60, 5,   v56
  v_add_nc_u32_e32  v61, s32, v59
  global_load_b32   v20, v61, s[8:9]
  v_add_nc_u32_e32  v61, s34, v57
  global_load_u16   v21, v61, s[10:11]
  v_add_nc_u32_e32  v61, s33, v59
  global_load_b32   v22, v61, s[8:9]
  v_add_nc_u32_e32  v61, s35, v57
  global_load_u16   v23, v61, s[10:11]
  s_waitcnt vmcnt(0)

  ; Decode row0 -> v[24:31] scaled by sc0, row1 -> v[32:39] scaled by sc1
  v_and_b32_e32     v40, 0xff, v20
  v_bfe_u32         v41, v20, 8,  8
  v_bfe_u32         v42, v20, 16, 8
  v_lshrrev_b32_e32 v43, 24,  v20
  v_lshlrev_b32_e32 v40, 3,   v40
  v_lshlrev_b32_e32 v41, 3,   v41
  v_lshlrev_b32_e32 v42, 3,   v42
  v_lshlrev_b32_e32 v43, 3,   v43
  ds_load_b64       v[24:25], v40
  ds_load_b64       v[26:27], v41
  ds_load_b64       v[28:29], v42
  ds_load_b64       v[30:31], v43
  v_and_b32_e32     v44, 0xff, v22
  v_bfe_u32         v45, v22, 8,  8
  v_bfe_u32         v46, v22, 16, 8
  v_lshrrev_b32_e32 v47, 24,  v22
  v_lshlrev_b32_e32 v44, 3,   v44
  v_lshlrev_b32_e32 v45, 3,   v45
  v_lshlrev_b32_e32 v46, 3,   v46
  v_lshlrev_b32_e32 v47, 3,   v47
  ds_load_b64       v[32:33], v44
  ds_load_b64       v[34:35], v45
  ds_load_b64       v[36:37], v46
  ds_load_b64       v[38:39], v47
  v_cvt_f32_f16_e32 v21, v21
  v_cvt_f32_f16_e32 v23, v23
  s_waitcnt lgkmcnt(4)
  v_mul_f32_e32 v24, v24, v21
  v_mul_f32_e32 v25, v25, v21
  v_mul_f32_e32 v26, v26, v21
  v_mul_f32_e32 v27, v27, v21
  v_mul_f32_e32 v28, v28, v21
  v_mul_f32_e32 v29, v29, v21
  v_mul_f32_e32 v30, v30, v21
  v_mul_f32_e32 v31, v31, v21
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v32, v32, v23
  v_mul_f32_e32 v33, v33, v23
  v_mul_f32_e32 v34, v34, v23
  v_mul_f32_e32 v35, v35, v23
  v_mul_f32_e32 v36, v36, v23
  v_mul_f32_e32 v37, v37, v23
  v_mul_f32_e32 v38, v38, v23
  v_mul_f32_e32 v39, v39, v23

  s_mov_b32 s48, s14
  s_mov_b32 s49, s15
)ASM";
    for (int t = 0; t < 8; ++t) {
        char tb[1024];
        if (t > 0) {
            std::snprintf(tb, sizeof(tb),
                "  s_add_u32 s51, s50, %d\n"
                "  s_cmp_lt_u32 s51, s31\n"
                "  s_cbranch_scc0 .Lft8_4next\n"
                "  s_add_u32  s48, s48, s36\n"
                "  s_addc_u32 s49, s49, 0\n",
                t);
            s += tb;
        }
        s += "  global_load_b128 v[40:43], v60, s[48:49]\n"
             "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
             "  s_waitcnt vmcnt(0)\n";
        for (int v = 0; v < 8; ++v) {
            char fb[128];
            std::snprintf(fb, sizeof(fb),
                "  v_fmac_f32_e32 v%d, v%d, v%d\n"
                "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                1 + t, 24 + v, 40 + v, 9 + t, 32 + v, 40 + v);
            s += fb;
        }
    }
    s += R"ASM(.Lft8_4next:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 32
  s_branch .Lft8_4loop

  ; === 2-BIT 8-TOKEN LOOP (16 vals/u32 per row, decode once -> dot 8 tokens!) ===
.Lft8_2loop:
  s_cmp_lt_u32 s52, s25
  s_cbranch_scc0 .Lft8_svdq
  v_add_nc_u32_e32 v56, s52, v17
  v_cmp_gt_u32_e32 vcc_lo, s25, v56
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lft8_2next

  v_lshrrev_b32_e32 v57, s26, v56
  v_lshlrev_b32_e32 v57, 1,   v57
  v_lshlrev_b32_e32 v59, 2,   v56
  v_lshlrev_b32_e32 v60, 6,   v56
  v_add_nc_u32_e32  v61, s32, v59
  global_load_b32   v20, v61, s[8:9]
  v_add_nc_u32_e32  v61, s34, v57
  global_load_u16   v21, v61, s[10:11]
  v_add_nc_u32_e32  v61, s33, v59
  global_load_b32   v22, v61, s[8:9]
  v_add_nc_u32_e32  v61, s35, v57
  global_load_u16   v23, v61, s[10:11]
  s_waitcnt vmcnt(0)
)ASM";
    for (int m = 0; m < 2; ++m) {
        int vw = (m == 0) ? 20 : 22;
        int vsc = (m == 0) ? 21 : 23;
        std::string mlbl = ".Lft8_2m" + std::to_string(m);
        char db[1024];
        std::snprintf(db, sizeof(db),
            "  v_and_b32_e32     v40, 0xff, v%d\n"
            "  v_bfe_u32         v41, v%d, 8,  8\n"
            "  v_bfe_u32         v42, v%d, 16, 8\n"
            "  v_lshrrev_b32_e32 v43, 24,  v%d\n"
            "  v_lshlrev_b32_e32 v40, 4,   v40\n"
            "  v_lshlrev_b32_e32 v41, 4,   v41\n"
            "  v_lshlrev_b32_e32 v42, 4,   v42\n"
            "  v_lshlrev_b32_e32 v43, 4,   v43\n"
            "  ds_load_b128      v[24:27], v40\n"
            "  ds_load_b128      v[28:31], v41\n"
            "  ds_load_b128      v[32:35], v42\n"
            "  ds_load_b128      v[36:39], v43\n"
            "  v_cvt_f32_f16_e32 v63, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n",
            vw, vw, vw, vw, vsc);
        s += db;
        for (int v = 0; v < 16; ++v) {
            char mb[48];
            std::snprintf(mb, sizeof(mb), "  v_mul_f32_e32 v%d, v%d, v63\n", 24 + v, 24 + v);
            s += mb;
        }
        s += "  s_mov_b32 s48, s14\n  s_mov_b32 s49, s15\n";
        for (int t = 0; t < 8; ++t) {
            char tb[1024];
            if (t > 0) {
                std::snprintf(tb, sizeof(tb),
                    "  s_add_u32 s51, s50, %d\n"
                    "  s_cmp_lt_u32 s51, s31\n"
                    "  s_cbranch_scc0 %s_end\n"
                    "  s_add_u32  s48, s48, s36\n"
                    "  s_addc_u32 s49, s49, 0\n",
                    t, mlbl.c_str());
                s += tb;
            }
            s += "  global_load_b128 v[40:43], v60, s[48:49]\n"
                 "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
                 "  global_load_b128 v[48:51], v60, s[48:49] offset:32\n"
                 "  global_load_b128 v[52:55], v60, s[48:49] offset:48\n"
                 "  s_waitcnt vmcnt(0)\n";
            for (int v = 0; v < 16; ++v) {
                char fb[64];
                std::snprintf(fb, sizeof(fb), "  v_fmac_f32_e32 v%d, v%d, v%d\n", 1 + m * 8 + t, 24 + v, 40 + v);
                s += fb;
            }
        }
        s += mlbl + "_end:\n";
    }
    s += R"ASM(.Lft8_2next:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 32
  s_branch .Lft8_2loop

.Lft8_svdq:
  s_cmp_gt_u32 s28, 0
  s_cbranch_scc0 .Lft8_reduce
  ; z_ptr = z_va + tok_base * rank * 4 -> s[20:21]; z_stride = rank * 4 -> s56
  s_mul_i32    s55, s50, s28
  s_lshl_b32   s56, s28, 2
  s_lshl_b32   s48, s55, 2
  s_lshr_b32   s49, s55, 30
  s_add_u32    s20, s20, s48
  s_addc_u32   s21, s21, s49
  ; l1_off0, l1_off1 -> s57, s58
  v_readfirstlane_b32 s48, v18
  s_sub_u32 s49, s24, 1
  s_min_u32 s51, s48, s49
  s_mul_i32 s57, s51, s40
  s_add_u32 s51, s48, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s58, s51, s40
  v_mov_b32_e32 v56, v17
.Lft8_svlp:
  v_cmp_gt_u32_e32 vcc_lo, s28, v56
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lft8_svdn
  v_lshlrev_b32_e32 v57, 1, v56
  v_lshlrev_b32_e32 v58, 2, v56
  v_add_nc_u32_e32  v59, s57, v57
  global_load_u16   v24, v59, s[18:19]
  v_add_nc_u32_e32  v59, s58, v57
  global_load_u16   v25, v59, s[18:19]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v25, v25
  s_mov_b32 s48, s20
  s_mov_b32 s49, s21
)ASM";
    for (int t = 0; t < 8; ++t) {
        char svb[384];
        if (t > 0) {
            std::snprintf(svb, sizeof(svb),
                "  s_add_u32 s51, s50, %d\n"
                "  s_cmp_lt_u32 s51, s31\n"
                "  s_cbranch_scc0 .Lft8_svnx\n"
                "  s_add_u32  s48, s48, s56\n"
                "  s_addc_u32 s49, s49, 0\n",
                t);
            s += svb;
        }
        std::snprintf(svb, sizeof(svb),
            "  global_load_b32 v26, v58, s[48:49]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32 v%d, v24, v26\n"
            "  v_fmac_f32_e32 v%d, v25, v26\n",
            1 + t, 9 + t);
        s += svb;
    }
    s += R"ASM(.Lft8_svnx:
  s_mov_b32 exec_lo, s54
  v_add_nc_u32_e32 v56, 32, v56
  s_branch .Lft8_svlp
.Lft8_svdn:
  s_mov_b32 exec_lo, s54

.Lft8_reduce:
)ASM";
    static const char * kSwizFt8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        for (int grp = 0; grp < 2; ++grp) {
            for (int k = 0; k < 8; ++k) {
                char swb[64];
                std::snprintf(swb, sizeof(swb), "  ds_swizzle_b32 v%d, v%d offset:%s\n",
                              40 + k, 1 + grp * 8 + k, kSwizFt8[st]);
                s += swb;
            }
            s += "  s_waitcnt lgkmcnt(0)\n";
            for (int k = 0; k < 8; ++k) {
                char adb[64];
                std::snprintf(adb, sizeof(adb), "  v_add_f32_e32 v%d, v%d, v%d\n",
                              1 + grp * 8 + k, 1 + grp * 8 + k, 40 + k);
                s += adb;
            }
        }
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v17
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lft8_exit
  s_mov_b32 s48, s22
  s_mov_b32 s49, s23
)ASM";
    for (int t = 0; t < 8; ++t) {
        char sb[512];
        if (t > 0) {
            std::snprintf(sb, sizeof(sb),
                "  s_add_u32 s51, s50, %d\n"
                "  s_cmp_lt_u32 s51, s31\n"
                "  s_cbranch_scc0 .Lft8_exit\n"
                "  s_add_u32  s48, s48, s43\n"
                "  s_addc_u32 s49, s49, 0\n",
                t);
            s += sb;
        }
        std::snprintf(sb, sizeof(sb),
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v18\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v61, 2, v18\n"
            "  global_store_b32 v61, v%d, s[48:49]\n"
            "  s_mov_b32 exec_lo, s55\n"
            "  v_add_nc_u32_e32 v62, 4, v18\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v62\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v61, 2, v62\n"
            "  global_store_b32 v61, v%d, s[48:49]\n"
            "  s_mov_b32 exec_lo, s55\n",
            1 + t, 9 + t);
        s += sb;
    }
    s += R"ASM(.Lft8_exit:
  s_endpgm
.end_kernel

; =========================================================================
; super_expert_blend_f32: fused SUPER_EXPERT_ROUTE(mask) + MUL + SCALE + MUL + ADD
;   dst[r, slot, tok] = is_super_expert(ids[slot, tok]) ? y_se[r, slot, tok] : y_low[r, slot, tok]
;   Vectorized b128 (4 floats/thread = 256 floats/WG) + scalar tail.
;   grid = { ceil(d_out/256), n_used, n_tok }, wg = { 64, 1, 1 }
; =========================================================================
.kernel super_expert_blend_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; ids_va, se_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; y_se_va, y_low_va
  s_load_b64  s[16:17], s[0:1], 0x20      ; dst_va
  s_load_b128 s[20:23], s[0:1], 0x28      ; d_out, n_se, ids_nb0, ids_nb1
  s_load_b64  s[24:25], s[0:1], 0x38      ; y_nb1, y_nb2
  v_lshl_add_u32 v1, s2, 6, v0            ; col4 = wg_x * 64 + tid
  v_lshlrev_b32_e32 v1, 2, v1             ; col = col4 * 4
  s_waitcnt lgkmcnt(0)

  ; Scalar lookup e = ids[slot * ids_nb0 + tok * ids_nb1]
  s_mul_i32    s27, s3, s22
  s_mul_i32    s28, s4, s23
  s_add_u32    s27, s27, s28
  s_load_b32   s29, s[8:9], s27
  s_waitcnt lgkmcnt(0)

  ; Scalar search e in se_va[0..n_se-1] -> select y_se (s[12:13]) or y_low (s[14:15]) into s[8:9]
  s_mov_b32    s8, s14
  s_mov_b32    s9, s15
  s_mov_b32    s27, 0
.Lseb_klp:
  s_cmp_lt_u32 s27, s21
  s_cbranch_scc0 .Lseb_copy
  s_lshl_b32   s28, s27, 2
  s_load_b32   s30, s[10:11], s28
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, s30
  s_cbranch_scc0 .Lseb_knx
  s_mov_b32    s8, s12
  s_mov_b32    s9, s13
  s_branch .Lseb_copy
.Lseb_knx:
  s_add_u32    s27, s27, 1
  s_branch .Lseb_klp

.Lseb_copy:
  ; Advance src (s[8:9]) and dst (s[16:17]) by slot*y_nb1 + tok*y_nb2
  s_mul_i32    s27, s3, s24
  s_mul_hi_u32 s28, s3, s24
  s_add_u32    s8,  s8,  s27
  s_addc_u32   s9,  s9,  s28
  s_add_u32    s16, s16, s27
  s_addc_u32   s17, s17, s28
  s_mul_i32    s27, s4, s25
  s_mul_hi_u32 s28, s4, s25
  s_add_u32    s8,  s8,  s27
  s_addc_u32   s9,  s9,  s28
  s_add_u32    s16, s16, s27
  s_addc_u32   s17, s17, s28

  ; Fast b128 path: col + 4 <= d_out
  v_add_nc_u32_e32 v8, 4, v1
  v_cmp_ge_u32_e32 vcc_lo, s20, v8
  s_and_saveexec_b32 s26, vcc_lo
  s_cbranch_execz .Lseb_tail_chk
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b128  v[4:7], v2, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7], s[16:17]
.Lseb_tail_chk:
  s_mov_b32 exec_lo, s26
  v_cmp_gt_u32_e32 vcc_lo, s20, v1
  v_cmp_lt_u32_e64 s31, s20, v8
  s_and_b32 s31, s31, vcc_lo
  s_and_saveexec_b32 s26, s31
  s_cbranch_execz .Lseb_done
.Lseb_tail_lp:
  v_cmp_gt_u32_e32 vcc_lo, s20, v1
  s_and_saveexec_b32 s31, vcc_lo
  s_cbranch_execz .Lseb_done
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v4, v2, s[8:9]
  s_waitcnt vmcnt(0)
  global_store_b32  v2, v4, s[16:17]
  s_mov_b32 exec_lo, s31
  v_add_nc_u32_e32 v1, 1, v1
  s_branch .Lseb_tail_lp
.Lseb_done:
  s_endpgm
.end_kernel

; =========================================================================
; zaya_res_scale_f32: fused (h + hb)*hs + (r + rb)*rs
;   grid = { ceil(ne0/64), n_tok, 1 }, wg = { 64, 1, 1 }
; =========================================================================
.kernel zaya_res_scale_f32
  .workgroup_id x y
  .vgprs 12
  .sgprs 28
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; h_va, r_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; hb_va, hs_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; rb_va, rs_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_va
  s_load_b64  s[22:23], s[0:1], 0x38      ; ne0, nb1
  v_lshl_add_u32 v1, s2, 6, v0            ; col
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s22, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lzrs_done

  s_mul_i32    s25, s3, s23
  s_mul_hi_u32 s26, s3, s23
  s_add_u32    s8,  s8,  s25
  s_addc_u32   s9,  s9,  s26
  s_add_u32    s10, s10, s25
  s_addc_u32   s11, s11, s26
  s_add_u32    s20, s20, s25
  s_addc_u32   s21, s21, s26

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[8:9]          ; h
  global_load_b32 v5, v2, s[12:13]        ; hb
  global_load_b32 v6, v2, s[14:15]        ; hs
  global_load_b32 v4, v2, s[10:11]        ; r
  global_load_b32 v7, v2, s[16:17]        ; rb
  global_load_b32 v8, v2, s[18:19]        ; rs
  s_waitcnt vmcnt(3)

  v_add_f32_e32   v3, v3, v5              ; h + hb
  v_mul_f32_e32   v3, v3, v6              ; (h + hb) * hs
  s_waitcnt vmcnt(0)
  v_add_f32_e32   v4, v4, v7              ; r + rb
  v_fmac_f32_e32  v3, v4, v8              ; + (r + rb) * rs
  global_store_b32 v2, v3, s[20:21]
.Lzrs_done:
  s_endpgm
.end_kernel

; =========================================================================
; moe_plan_t8: 1-WG GPU planner grouping (slot, tok) pairs by expert into
;   8-pair tasks (40 bytes/task: { expert, count, pair[8] }, pair=(tok<<8)|slot).
;   Supports n_expert <= 1024, n_used <= 256. grid = {1,1,1}, wg = {64,1,1}.
; =========================================================================
.kernel moe_plan_t8
  .workgroup_id x
  .vgprs 8
  .sgprs 40
  .lds 8464
  .kernarg_size 40
  .max_workgroup_size 64
  .arg by_value 0 40

  s_load_b128 s[8:11],  s[0:1], 0x0       ; ids_va, tasks_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; n_used, n_tok, n_expert(|0x80000000=skip_inv), max_tasks
  s_load_b64  s[16:17], s[0:1], 0x20      ; ids_nb0, ids_nb1
  s_waitcnt lgkmcnt(0)

  s_lshr_b32    s35, s14, 31              ; skip_invalid flag
  s_and_b32     s14, s14, 0x7fffffff      ; real n_expert

  ; Phase 1a (64 lanes): zero tasks[i].count (byte off i*40 + 4)
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 0
.Lmpl_zlp:
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lmpl_zdn
  v_mul_lo_u32      v3, v1, 40
  v_add_nc_u32_e32  v3, 4,  v3
  global_store_b32  v3, v2, s[10:11]
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lmpl_zlp
.Lmpl_zdn:
  s_mov_b32 exec_lo, s18

  ; Phase 1b (64 lanes): init LDS[b*8 + 4] = 8 for b = 0..n_expert
  s_add_u32     s19, s14, 1               ; n_buckets = n_expert + 1
  v_mov_b32_e32 v1, v0
  v_mov_b32_e32 v2, 8
.Lmpl_ilp:
  v_cmp_gt_u32_e32 vcc_lo, s19, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lmpl_idn
  v_lshlrev_b32_e32 v3, 3, v1
  ds_store_b32      v3, v2 offset:4
  s_mov_b32 exec_lo, s18
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lmpl_ilp
.Lmpl_idn:
  s_mov_b32 exec_lo, s18
  s_waitcnt vmcnt(0) lgkmcnt(0)
  s_waitcnt_vscnt null, 0
  s_barrier

  ; Fast contiguous path (ids_nb0 == 4 && ids_nb1 == n_used*4): 64-thread parallel LDS batching!
  s_cmp_eq_u32 s16, 4
  s_cbranch_scc0 .Lmpl_slow
  s_lshl_b32   s36, s12, 2
  s_cmp_eq_u32 s17, s36
  s_cbranch_scc0 .Lmpl_slow

  s_mul_i32    s36, s12, s13              ; total = n_used * n_tok
  s_mov_b32    s20, 0
  s_mov_b32    s21, 0
  s_mov_b32    s23, 0
  s_mov_b32    s37, 0
.Lmpl_blp:
  s_cmp_lt_u32 s37, s36
  s_cbranch_scc0 .Lmpl_fin
  v_add_nc_u32_e32 v1, s37, v0
  v_cmp_gt_u32_e32 vcc_lo, s36, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lmpl_bld_dn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v4, 2, v0
  ds_store_b32      v4, v3 offset:8208
.Lmpl_bld_dn:
  s_mov_b32 exec_lo, s18
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_sub_u32  s38, s36, s37
  s_min_u32  s38, s38, 64
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lmpl_bnx
  s_mov_b32  s39, 0
.Lmpl_klp:
  s_cmp_lt_u32 s39, s38
  s_cbranch_scc0 .Lmpl_bnx
  s_lshl_b32    s24, s39, 2
  v_mov_b32_e32 v1,  s24
  ds_load_b32   v2,  v1 offset:8208
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s25, v2             ; e
  s_min_u32  s26, s25, s14
  s_cmp_lt_u32 s25, s14
  s_cbranch_scc1 .Lmpl_feok
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lmpl_fadv
.Lmpl_feok:
  s_lshl_b32 s27, s26, 3
  v_mov_b32_e32 v1, s27
  ds_load_b64   v[2:3], v1
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s28, v2
  v_readfirstlane_b32 s29, v3
  s_cmp_eq_u32 s29, 8
  s_cbranch_scc0 .Lmpl_fhas
  s_mov_b32  s28, s20
  s_add_u32  s20, s20, 1
  s_mov_b32  s29, 0
  s_mov_b32  s30, -1
  s_cmp_lt_u32 s26, s14
  s_cbranch_scc0 .Lmpl_finv
  s_mov_b32  s30, s26
.Lmpl_finv:
  s_mul_i32     s31, s28, 40
  v_mov_b32_e32 v4, s31
  v_mov_b32_e32 v5, s30
  global_store_b32 v4, v5, s[10:11]
.Lmpl_fhas:
  s_mul_i32  s31, s28, 40
  s_lshl_b32 s30, s21, 8
  s_or_b32   s30, s30, s23
  s_lshl_b32 s32, s29, 2
  s_add_u32  s32, s32, 8
  s_add_u32  s32, s31, s32
  v_mov_b32_e32 v4, s32
  v_mov_b32_e32 v5, s30
  global_store_b32 v4, v5, s[10:11]
  s_add_u32  s29, s29, 1
  s_add_u32  s32, s31, 4
  v_mov_b32_e32 v4, s32
  v_mov_b32_e32 v5, s29
  global_store_b32 v4, v5, s[10:11]
  v_mov_b32_e32 v2, s28
  v_mov_b32_e32 v3, s29
  ds_store_b64  v1, v[2:3]
  s_waitcnt lgkmcnt(0)
.Lmpl_fadv:
  s_add_u32  s23, s23, 1
  s_cmp_lt_u32 s23, s12
  s_cbranch_scc1 .Lmpl_fknx
  s_mov_b32  s23, 0
  s_add_u32  s21, s21, 1
.Lmpl_fknx:
  s_add_u32  s39, s39, 1
  s_branch .Lmpl_klp
.Lmpl_bnx:
  s_mov_b32 exec_lo, s18
  s_barrier
  s_add_u32 s37, s37, 64
  s_branch .Lmpl_blp

.Lmpl_slow:
  ; Phase 2 (lane 0 only — 100% deterministic, zero atomics!)
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lmpl_done

  s_mov_b32 s20, 0                        ; next_task = 0
  s_mov_b32 s21, 0                        ; tok = 0
.Lmpl_tlp:
  s_cmp_lt_u32 s21, s13
  s_cbranch_scc0 .Lmpl_fin
  s_mul_i32 s22, s21, s17                 ; tok * ids_nb1
  s_mov_b32 s23, 0                        ; slot = 0
.Lmpl_slp:
  s_cmp_lt_u32 s23, s12
  s_cbranch_scc0 .Lmpl_tnx
  s_mul_i32  s24, s23, s16
  s_add_u32  s24, s22, s24
  s_load_b32 s25, s[8:9], s24             ; e
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s25, s14
  s_cbranch_scc1 .Lmpl_seok
  s_cmp_eq_u32 s35, 0
  s_cbranch_scc0 .Lmpl_snx
.Lmpl_seok:
  ; bucket = min_u32(e, n_expert)
  s_min_u32  s26, s25, s14
  s_lshl_b32 s27, s26, 3                  ; lds_off = bucket * 8
  v_mov_b32_e32 v1, s27
  ds_load_b32   v2, v1                    ; tidx
  ds_load_b32   v3, v1 offset:4           ; fill
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s28, v2             ; tidx
  v_readfirstlane_b32 s29, v3             ; fill

  s_cmp_eq_u32 s29, 8
  s_cbranch_scc0 .Lmpl_has_t
  s_mov_b32  s28, s20                     ; tidx = next_task
  s_add_u32  s20, s20, 1                  ; next_task++
  s_mov_b32  s29, 0                       ; fill = 0
  s_mov_b32  s30, -1                      ; 0xFFFFFFFF if invalid
  s_cmp_lt_u32 s26, s14
  s_cbranch_scc0 .Lmpl_inv_e
  s_mov_b32  s30, s26
.Lmpl_inv_e:
  s_mul_i32     s31, s28, 40
  v_mov_b32_e32 v4, s31
  v_mov_b32_e32 v5, s30
  global_store_b32 v4, v5, s[10:11]       ; tasks[tidx].expert = expert
.Lmpl_has_t:
  s_mul_i32  s31, s28, 40                 ; task_off = tidx * 40
  s_lshl_b32 s30, s21, 8
  s_or_b32   s30, s30, s23                ; pair = (tok << 8) | slot
  s_lshl_b32 s32, s29, 2
  s_add_u32  s32, s32, 8
  s_add_u32  s32, s31, s32                ; task_off + 8 + fill*4
  v_mov_b32_e32 v4, s32
  v_mov_b32_e32 v5, s30
  global_store_b32 v4, v5, s[10:11]       ; tasks[tidx].pair[fill] = pair

  s_add_u32  s29, s29, 1                  ; fill++
  s_add_u32  s32, s31, 4                  ; task_off + 4
  v_mov_b32_e32 v4, s32
  v_mov_b32_e32 v5, s29
  global_store_b32 v4, v5, s[10:11]       ; tasks[tidx].count = fill

  v_mov_b32_e32 v2, s28
  v_mov_b32_e32 v3, s29
  ds_store_b32  v1, v2
  ds_store_b32  v1, v3 offset:4
  s_waitcnt lgkmcnt(0)
.Lmpl_snx:
  s_add_u32 s23, s23, 1
  s_branch .Lmpl_slp
.Lmpl_tnx:
  s_add_u32 s21, s21, 1
  s_branch .Lmpl_tlp
.Lmpl_fin:
  s_waitcnt vmcnt(0)
.Lmpl_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // flute_lut_mul_mat_id_t8: 8-token expert-batched MoE FLUTE (4-bit & 2-bit
    //   + SVDQuant + optional fused SpQR CSR!), reading moe_task_t from ids_va!
    //   grid = { ceil(d_out/8), 1, max_tasks }, wg = { 128, 1, 1 }.
    // =========================================================================
    s += R"ASM(
.kernel flute_lut_mul_mat_id_t8
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 4096
  .kernarg_size 168
  .max_workgroup_size 128
  .arg by_value 0 168

  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; lut_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; tasks_va, l1_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; z_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_out, n_words, wpg_shift, flags
  s_load_b128 s[28:31], s[0:1], 0x50      ; rank, n_used, n_expert, n_x
  s_load_b128 s[32:35], s[0:1], 0x60      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; l1_nb1, l1_nb2, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Advance tasks_va (s[16:17]) by wg_z * 40 and read { expert (s46), count (s45) }
  s_mul_i32    s48, s4, 40
  s_mul_hi_u32 s49, s4, 40
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
  s_load_b64   s[46:47], s[16:17], 0x0    ; s46=expert, s47=count
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s45, s47                   ; count
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lfti8_exit

  ; r0 = wg_x * 8 + ry -> v18; lx = tid & 31 -> v17
  s_lshl_b32        s51, s2, 3
  v_lshrrev_b32_e32 v61, 5,  v0
  v_and_b32_e32     v17, 31, v0
  v_add_nc_u32_e32  v18, s51, v61
  v_readfirstlane_b32 s47, v18            ; scalar r0 per wave32

  ; Invalid expert (0xFFFFFFFF): zero dst for all pairs in task and exit!
  s_cmp_ge_u32 s46, s30
  s_cbranch_scc1 .Lfti8_zero

  ; Uniform 1-shot b128 LUT load into sh_lut
  s_and_b32         s44, s27, 1           ; is_4bit
  v_lshlrev_b32_e32 v1,  4,   v0
  global_load_b128  v[40:43], v1, s[12:13]
  s_cmp_eq_u32      s44, 0
  s_cbranch_scc1    .Lfti8_lut2
  s_waitcnt         vmcnt(0)
  ds_store_b128     v1, v[40:43]
  s_branch          .Lfti8_lutdn
.Lfti8_lut2:
  global_load_b128  v[44:47], v1, s[12:13] offset:2048
  s_waitcnt         vmcnt(0)
  ds_store_b128     v1, v[40:43]
  ds_store_b128     v1, v[44:47] offset:2048
.Lfti8_lutdn:
  s_waitcnt         lgkmcnt(0)
  s_barrier

  ; Advance p_va, s_va, l1_va by expert (s46)
  s_mul_i32    s48, s46, s33
  s_mul_hi_u32 s49, s46, s33
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s35
  s_mul_hi_u32 s49, s46, s35
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_mul_i32    s48, s46, s41
  s_mul_hi_u32 s49, s46, s41
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49

  ; Zero x_nb1 (s36) when n_x <= 1 so inner loop is branch-free!
  s_cmp_gt_u32 s31, 1
  s_cbranch_scc1 .Lfti8_xnb_ok
  s_mov_b32    s36, 0
.Lfti8_xnb_ok:

  ; Hoist clamped row offsets: s32=p_off0, s33=p_off1, s34=s_off0, s35=s_off1
  s_mov_b32 s57, s32
  s_mov_b32 s58, s34
  s_sub_u32 s49, s24, 1
  s_min_u32 s51, s47, s49
  s_mul_i32 s32, s51, s57
  s_mul_i32 s34, s51, s58
  s_add_u32 s51, s47, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s33, s51, s57
  s_mul_i32 s35, s51, s58
)ASM";
    for (int i = 1; i <= 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(  s_mov_b32 s52, 0
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lfti8_2loop

.Lfti8_4loop:
  s_cmp_lt_u32 s52, s25
  s_cbranch_scc0 .Lfti8_svdq
  v_add_nc_u32_e32 v56, s52, v17
  v_cmp_gt_u32_e32 vcc_lo, s25, v56
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfti8_4next

  v_lshrrev_b32_e32 v57, s26, v56
  v_lshlrev_b32_e32 v57, 1,   v57
  v_lshlrev_b32_e32 v59, 2,   v56
  v_lshlrev_b32_e32 v60, 5,   v56
  v_add_nc_u32_e32  v61, s32, v59
  global_load_b32   v20, v61, s[8:9]
  v_add_nc_u32_e32  v61, s34, v57
  global_load_u16   v21, v61, s[10:11]
  v_add_nc_u32_e32  v61, s33, v59
  global_load_b32   v22, v61, s[8:9]
  v_add_nc_u32_e32  v61, s35, v57
  global_load_u16   v23, v61, s[10:11]
  s_waitcnt vmcnt(0)

  v_and_b32_e32     v40, 0xff, v20
  v_bfe_u32         v41, v20, 8,  8
  v_bfe_u32         v42, v20, 16, 8
  v_lshrrev_b32_e32 v43, 24,  v20
  v_lshlrev_b32_e32 v40, 3,   v40
  v_lshlrev_b32_e32 v41, 3,   v41
  v_lshlrev_b32_e32 v42, 3,   v42
  v_lshlrev_b32_e32 v43, 3,   v43
  ds_load_b64       v[24:25], v40
  ds_load_b64       v[26:27], v41
  ds_load_b64       v[28:29], v42
  ds_load_b64       v[30:31], v43
  v_and_b32_e32     v44, 0xff, v22
  v_bfe_u32         v45, v22, 8,  8
  v_bfe_u32         v46, v22, 16, 8
  v_lshrrev_b32_e32 v47, 24,  v22
  v_lshlrev_b32_e32 v44, 3,   v44
  v_lshlrev_b32_e32 v45, 3,   v45
  v_lshlrev_b32_e32 v46, 3,   v46
  v_lshlrev_b32_e32 v47, 3,   v47
  ds_load_b64       v[32:33], v44
  ds_load_b64       v[34:35], v45
  ds_load_b64       v[36:37], v46
  ds_load_b64       v[38:39], v47
  v_cvt_f32_f16_e32 v21, v21
  v_cvt_f32_f16_e32 v23, v23
  s_waitcnt lgkmcnt(4)
  v_mul_f32_e32 v24, v24, v21
  v_mul_f32_e32 v25, v25, v21
  v_mul_f32_e32 v26, v26, v21
  v_mul_f32_e32 v27, v27, v21
  v_mul_f32_e32 v28, v28, v21
  v_mul_f32_e32 v29, v29, v21
  v_mul_f32_e32 v30, v30, v21
  v_mul_f32_e32 v31, v31, v21
  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32 v32, v32, v23
  v_mul_f32_e32 v33, v33, v23
  v_mul_f32_e32 v34, v34, v23
  v_mul_f32_e32 v35, v35, v23
  v_mul_f32_e32 v36, v36, v23
  v_mul_f32_e32 v37, v37, v23
  v_mul_f32_e32 v38, v38, v23
  v_mul_f32_e32 v39, v39, v23
)ASM";
    for (int t = 0; t < 8; ++t) {
        char tb[1024];
        std::snprintf(tb, sizeof(tb),
            "%s"
            "  s_load_b32 s50, s[16:17], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32    s48, s51, s37\n"
            "  s_mul_hi_u32 s49, s51, s37\n"
            "  s_add_u32    s48, s14, s48\n"
            "  s_addc_u32   s49, s15, s49\n"
            "  s_mul_i32    s55, s50, s36\n"
            "  s_mul_hi_u32 s56, s50, s36\n"
            "  s_add_u32    s48, s48, s55\n"
            "  s_addc_u32   s49, s49, s56\n"
            "  global_load_b128 v[40:43], v60, s[48:49]\n"
            "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
            "  s_waitcnt vmcnt(0)\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lfti8_4next\n").c_str() : "",
            8 + t * 4);
        s += tb;
        for (int v = 0; v < 8; ++v) {
            char fb[128];
            std::snprintf(fb, sizeof(fb),
                "  v_fmac_f32_e32 v%d, v%d, v%d\n"
                "  v_fmac_f32_e32 v%d, v%d, v%d\n",
                1 + t, 24 + v, 40 + v, 9 + t, 32 + v, 40 + v);
            s += fb;
        }
    }
    s += R"ASM(.Lfti8_4next:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 32
  s_branch .Lfti8_4loop

.Lfti8_2loop:
  s_cmp_lt_u32 s52, s25
  s_cbranch_scc0 .Lfti8_svdq
  v_add_nc_u32_e32 v56, s52, v17
  v_cmp_gt_u32_e32 vcc_lo, s25, v56
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfti8_2next

  v_lshrrev_b32_e32 v57, s26, v56
  v_lshlrev_b32_e32 v57, 1,   v57
  v_lshlrev_b32_e32 v59, 2,   v56
  v_lshlrev_b32_e32 v60, 6,   v56
  v_add_nc_u32_e32  v61, s32, v59
  global_load_b32   v20, v61, s[8:9]
  v_add_nc_u32_e32  v61, s34, v57
  global_load_u16   v21, v61, s[10:11]
  v_add_nc_u32_e32  v61, s33, v59
  global_load_b32   v22, v61, s[8:9]
  v_add_nc_u32_e32  v61, s35, v57
  global_load_u16   v23, v61, s[10:11]
  s_waitcnt vmcnt(0)
)ASM";
    for (int m = 0; m < 2; ++m) {
        int vw = (m == 0) ? 20 : 22;
        int vsc = (m == 0) ? 21 : 23;
        std::string mlbl = ".Lfti8_2m" + std::to_string(m);
        char db[1024];
        std::snprintf(db, sizeof(db),
            "  v_and_b32_e32     v40, 0xff, v%d\n"
            "  v_bfe_u32         v41, v%d, 8,  8\n"
            "  v_bfe_u32         v42, v%d, 16, 8\n"
            "  v_lshrrev_b32_e32 v43, 24,  v%d\n"
            "  v_lshlrev_b32_e32 v40, 4,   v40\n"
            "  v_lshlrev_b32_e32 v41, 4,   v41\n"
            "  v_lshlrev_b32_e32 v42, 4,   v42\n"
            "  v_lshlrev_b32_e32 v43, 4,   v43\n"
            "  ds_load_b128      v[24:27], v40\n"
            "  ds_load_b128      v[28:31], v41\n"
            "  ds_load_b128      v[32:35], v42\n"
            "  ds_load_b128      v[36:39], v43\n"
            "  v_cvt_f32_f16_e32 v63, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n",
            vw, vw, vw, vw, vsc);
        s += db;
        for (int v = 0; v < 16; ++v) {
            char mb[48];
            std::snprintf(mb, sizeof(mb), "  v_mul_f32_e32 v%d, v%d, v63\n", 24 + v, 24 + v);
            s += mb;
        }
        for (int t = 0; t < 8; ++t) {
            char tb[1024];
            std::snprintf(tb, sizeof(tb),
                "%s"
                "  s_load_b32 s50, s[16:17], %d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_lshr_b32 s51, s50, 8\n"
                "  s_and_b32  s50, s50, 0xff\n"
                "  s_mul_i32    s48, s51, s37\n"
                "  s_mul_hi_u32 s49, s51, s37\n"
                "  s_add_u32    s48, s14, s48\n"
                "  s_addc_u32   s49, s15, s49\n"
                "  s_mul_i32    s55, s50, s36\n"
                "  s_mul_hi_u32 s56, s50, s36\n"
                "  s_add_u32    s48, s48, s55\n"
                "  s_addc_u32   s49, s49, s56\n"
                "  global_load_b128 v[40:43], v60, s[48:49]\n"
                "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
                "  global_load_b128 v[48:51], v60, s[48:49] offset:32\n"
                "  global_load_b128 v[52:55], v60, s[48:49] offset:48\n"
                "  s_waitcnt vmcnt(0)\n",
                (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 " + mlbl + "_end\n").c_str() : "",
                8 + t * 4);
            s += tb;
            for (int v = 0; v < 16; ++v) {
                char fb[64];
                std::snprintf(fb, sizeof(fb), "  v_fmac_f32_e32 v%d, v%d, v%d\n", 1 + m * 8 + t, 24 + v, 40 + v);
                s += fb;
            }
        }
        s += mlbl + "_end:\n";
    }
    s += R"ASM(.Lfti8_2next:
  s_mov_b32 exec_lo, s54
  s_add_u32 s52, s52, 32
  s_branch .Lfti8_2loop

.Lfti8_svdq:
  s_cmp_gt_u32 s28, 0
  s_cbranch_scc0 .Lfti8_csr
  ; l1_off0, l1_off1 -> s57, s58
  s_sub_u32 s49, s24, 1
  s_min_u32 s51, s47, s49
  s_mul_i32 s57, s51, s40
  s_add_u32 s51, s47, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s58, s51, s40
  v_mov_b32_e32 v56, v17
.Lfti8_svlp:
  v_cmp_gt_u32_e32 vcc_lo, s28, v56
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfti8_svdn
  v_lshlrev_b32_e32 v57, 1, v56
  v_lshlrev_b32_e32 v58, 2, v56
  v_add_nc_u32_e32  v59, s57, v57
  global_load_u16   v24, v59, s[18:19]
  v_add_nc_u32_e32  v59, s58, v57
  global_load_u16   v25, v59, s[18:19]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v25, v25
)ASM";
    for (int t = 0; t < 8; ++t) {
        char svb[1024];
        std::snprintf(svb, sizeof(svb),
            "%s"
            "  s_load_b32 s50, s[16:17], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32  s55, s51, s29\n"
            "  s_add_u32  s55, s55, s50\n"
            "  s_mul_i32  s55, s55, s28\n"
            "  s_lshl_b32 s48, s55, 2\n"
            "  s_lshr_b32 s49, s55, 30\n"
            "  s_add_u32  s48, s20, s48\n"
            "  s_addc_u32 s49, s21, s49\n"
            "  global_load_b32 v26, v58, s[48:49]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32 v%d, v24, v26\n"
            "  v_fmac_f32_e32 v%d, v25, v26\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lfti8_svnx\n").c_str() : "",
            8 + t * 4, 1 + t, 9 + t);
        s += svb;
    }
    s += R"ASM(.Lfti8_svnx:
  s_mov_b32 exec_lo, s54
  v_add_nc_u32_e32 v56, 32, v56
  s_branch .Lfti8_svlp
.Lfti8_svdn:
  s_mov_b32 exec_lo, s54

.Lfti8_csr:
  ; Optional fused SpQR CSR epilogue with 8x CSR weight/index reuse!
  s_and_b32    s55, s27, 4
  s_cmp_eq_u32 s55, 0
  s_cbranch_scc1 .Lfti8_reduce
  s_load_b128  s[8:11],  s[0:1], 0x90     ; rp_va, ci_va
  s_load_b64   s[12:13], s[0:1], 0xa0     ; cv_va
  s_and_b32    s59, s27, 8                ; csr_f16
  s_mul_i32    s60, s46, s24              ; e * d_out
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int m = 0; m < 2; ++m) {
        std::string clbl = ".Lfti8_c" + std::to_string(m);
        char cbuf[1024];
        std::snprintf(cbuf, sizeof(cbuf),
            "  s_add_u32    s55, s47, %d\n"
            "  s_cmp_lt_u32 s55, s24\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  s_add_u32    s55, s60, s55\n"
            "  s_lshl_b32   s55, s55, 2\n"
            "  s_load_b64   s[32:33], s[8:9], s55\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_cmp_lt_u32 s32, s33\n"
            "  s_cbranch_scc0 %s_dn\n"
            "  v_add_nc_u32_e32 v56, s32, v17\n"
            "%s_lp:\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s33, v56\n"
            "  s_and_saveexec_b32 s54, vcc_lo\n"
            "  s_cbranch_execz %s_br\n"
            "  v_lshlrev_b32_e32 v57, 2, v56\n"
            "  global_load_b32   v58, v57, s[10:11]\n"
            "  s_cmp_eq_u32 s59, 0\n"
            "  s_cbranch_scc1 %s_f32\n"
            "  v_lshlrev_b32_e32 v59, 1, v56\n"
            "  global_load_u16   v24, v59, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v24, v24\n"
            "  s_branch %s_x\n"
            "%s_f32:\n"
            "  global_load_b32   v24, v57, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "%s_x:\n"
            "  v_lshlrev_b32_e32 v58, 2, v58\n",
            m * 4, clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
            clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str());
        s += cbuf;
        for (int t = 0; t < 8; ++t) {
            char tb[1024];
            std::snprintf(tb, sizeof(tb),
                "%s"
                "  s_load_b32 s50, s[16:17], %d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_lshr_b32 s51, s50, 8\n"
                "  s_and_b32  s50, s50, 0xff\n"
                "  s_mul_i32    s48, s51, s37\n"
                "  s_mul_hi_u32 s49, s51, s37\n"
                "  s_add_u32    s48, s14, s48\n"
                "  s_addc_u32   s49, s15, s49\n"
                "  s_mul_i32    s55, s50, s36\n"
                "  s_mul_hi_u32 s56, s50, s36\n"
                "  s_add_u32    s48, s48, s55\n"
                "  s_addc_u32   s49, s49, s56\n"
                "  global_load_b32 v25, v58, s[48:49]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32 v%d, v24, v25\n",
                (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 " + clbl + "_nx\n").c_str() : "",
                8 + t * 4, 1 + m * 8 + t);
            s += tb;
        }
        s += clbl + "_nx:\n  s_mov_b32 exec_lo, s54\n  v_add_nc_u32_e32 v56, 32, v56\n  s_branch " + clbl + "_lp\n" +
             clbl + "_br:\n  s_mov_b32 exec_lo, s54\n" + clbl + "_dn:\n";
    }
    s += ".Lfti8_reduce:\n";
    for (int st = 0; st < 5; ++st) {
        for (int grp = 0; grp < 2; ++grp) {
            for (int k = 0; k < 8; ++k) {
                char swb[64];
                std::snprintf(swb, sizeof(swb), "  ds_swizzle_b32 v%d, v%d offset:%s\n",
                              40 + k, 1 + grp * 8 + k, kSwizFt8[st]);
                s += swb;
            }
            s += "  s_waitcnt lgkmcnt(0)\n";
            for (int k = 0; k < 8; ++k) {
                char adb[64];
                std::snprintf(adb, sizeof(adb), "  v_add_f32_e32 v%d, v%d, v%d\n",
                              1 + grp * 8 + k, 1 + grp * 8 + k, 40 + k);
                s += adb;
            }
        }
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v17
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfti8_exit
)ASM";
    for (int t = 0; t < 8; ++t) {
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s50, s[16:17], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32    s48, s50, s42\n"
            "  s_mul_hi_u32 s49, s50, s42\n"
            "  s_add_u32    s48, s22, s48\n"
            "  s_addc_u32   s49, s23, s49\n"
            "  s_mul_i32    s55, s51, s43\n"
            "  s_mul_hi_u32 s56, s51, s43\n"
            "  s_add_u32    s48, s48, s55\n"
            "  s_addc_u32   s49, s49, s56\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v18\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v61, 2, v18\n"
            "  global_store_b32 v61, v%d, s[48:49]\n"
            "  s_mov_b32 exec_lo, s55\n"
            "  v_add_nc_u32_e32 v62, 4, v18\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v62\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v61, 2, v62\n"
            "  global_store_b32 v61, v%d, s[48:49]\n"
            "  s_mov_b32 exec_lo, s55\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lfti8_exit\n").c_str() : "",
            8 + t * 4, 1 + t, 9 + t);
        s += sb;
    }
    s += R"ASM(  s_branch .Lfti8_exit
.Lfti8_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v17
  s_and_saveexec_b32 s54, vcc_lo
  s_cbranch_execz .Lfti8_exit
  v_mov_b32_e32 v1, 0
)ASM";
    for (int t = 0; t < 8; ++t) {
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s50, s[16:17], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s51, s50, 8\n"
            "  s_and_b32  s50, s50, 0xff\n"
            "  s_mul_i32    s48, s50, s42\n"
            "  s_mul_hi_u32 s49, s50, s42\n"
            "  s_add_u32    s48, s22, s48\n"
            "  s_addc_u32   s49, s23, s49\n"
            "  s_mul_i32    s55, s51, s43\n"
            "  s_mul_hi_u32 s56, s51, s43\n"
            "  s_add_u32    s48, s48, s55\n"
            "  s_addc_u32   s49, s49, s56\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v18\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v61, 2, v18\n"
            "  global_store_b32 v61, v1, s[48:49]\n"
            "  s_mov_b32 exec_lo, s55\n"
            "  v_add_nc_u32_e32 v62, 4, v18\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v62\n"
            "  s_and_saveexec_b32 s55, vcc_lo\n"
            "  v_lshlrev_b32_e32 v61, 2, v62\n"
            "  global_store_b32 v61, v1, s[48:49]\n"
            "  s_mov_b32 exec_lo, s55\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 .Lfti8_exit\n").c_str() : "",
            8 + t * 4);
        s += sb;
    }
    s += R"ASM(.Lfti8_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // qtip_mul_mat_r4_id_t8 & qtip_mul_mat_r2_id_t8: 8-token expert-batched MoE
    //   QTIP (R=4 and R=2) + optional fused SpQR CSR, reading moe_task_t from ids_va!
    //   grid = { ceil(d_out/8), 1, max_tasks }, wg = { 128, 1, 1 }.
    // =========================================================================
    for (int R : {4, 2}) {
        const char * kname = (R == 4) ? "qtip_mul_mat_r4_id_t8" : "qtip_mul_mat_r2_id_t8";
        const std::string pfx = std::string(".L") + kname + "_";
        const int n_bursts = (R == 4) ? 2 : 4;
        const int sym_bits = R;
        const int sym_mask = (1 << R) - 1;
        const int x_shift  = (R == 4) ? 5 : 6;
        const int n_vals   = (R == 4) ? 8 : 16;

        s += "\n.kernel "; s += kname; s += "\n";
        s += R"ASM(  .workgroup_id x y z
  .vgprs 64
  .sgprs 68
  .lds 4096
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; i_va, cb_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, tasks_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_va
  s_load_b128 s[24:27], s[0:1], 0x38      ; d_out, n_words, wpg_shift, wpg_mask
  s_load_b128 s[28:31], s[0:1], 0x48      ; cb_size, state_mask, flags, n_expert
  s_load_b128 s[32:35], s[0:1], 0x58      ; n_x, p_nb1, p_nb2, s_nb1
  s_load_b128 s[36:39], s[0:1], 0x68      ; s_nb2, i_nb1, i_nb2, x_nb1
  s_load_b128 s[40:43], s[0:1], 0x78      ; x_nb2, ids_nb0, ids_nb1, dst_nb1
  s_load_b64  s[44:45], s[0:1], 0x88      ; dst_nb2, pad0
  s_waitcnt lgkmcnt(0)

  ; Advance tasks_va (s[18:19]) by wg_z * 40 and read { expert (s50), count (s45) }
  s_mul_i32    s48, s4, 40
  s_mul_hi_u32 s49, s4, 40
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49
  s_load_b64   s[50:51], s[18:19], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s45, s51                   ; count
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_lshl_b32        s51, s2, 3
  v_lshrrev_b32_e32 v61, 5,  v0
  v_and_b32_e32     v17, 31, v0
  v_add_nc_u32_e32  v18, s51, v61
  v_readfirstlane_b32 s60, v18            ; scalar r0 per wave32

  s_cmp_ge_u32 s50, s31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero

  ; Uniform codebook load into sh_cb (L <= 10)
  s_and_b32    s46, s30, 2
  s_cmp_eq_u32 s46, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(nocb
  v_mov_b32_e32 v1, v0
)ASM" + pfx + R"ASM(cb_lp:
  v_cmp_gt_u32_e32 vcc_lo, s28, v1
  s_and_saveexec_b32 s47, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(cb_dn
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[14:15]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s47
  v_add_nc_u32_e32  v1, 128, v1
  s_branch )ASM" + pfx + R"ASM(cb_lp
)ASM" + pfx + R"ASM(cb_dn:
  s_mov_b32 exec_lo, s47
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM" + pfx + R"ASM(nocb:

  ; Advance p_va, s_va, i_va by expert (s50)
  s_mul_i32    s48, s50, s34
  s_mul_hi_u32 s49, s50, s34
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s50, s36
  s_mul_hi_u32 s49, s50, s36
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_mul_i32    s48, s50, s38
  s_mul_hi_u32 s49, s50, s38
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49
  s_mov_b32    s61, s50                   ; save expert in s61!

  ; Zero x_nb1 (s39) if n_x <= 1
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(xnbok
  s_mov_b32    s39, 0
)ASM" + pfx + R"ASM(xnbok:

  v_subrev_nc_u32_e32 v19, 1, v17
  v_and_b32_e32       v19, 31, v19
  v_lshlrev_b32_e32   v19, 2,  v19        ; bperm_addr

  ; Hoist clamped row offsets for r0 and r0+4 into s[31:36]
  s_mov_b32 s57, s33                      ; p_nb1
  s_mov_b32 s58, s35                      ; s_nb1
  s_mov_b32 s59, s37                      ; i_nb1
  s_sub_u32 s49, s24, 1
  s_min_u32 s51, s60, s49
  s_mul_i32 s31, s51, s57
  s_mul_i32 s33, s51, s58
  s_mul_i32 s35, s51, s59
  s_add_u32 s51, s60, 4
  s_min_u32 s51, s51, s49
  s_mul_i32 s32, s51, s57
  s_mul_i32 s34, s51, s58
  s_mul_i32 s36, s51, s59
)ASM";
        for (int i = 1; i <= 16; ++i) {
            char zb[32];
            std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
            s += zb;
        }
        s += "  s_mov_b32 s52, 0\n" + pfx + "wloop:\n"
             "  s_cmp_lt_u32 s52, s25\n"
             "  s_cbranch_scc0 " + pfx + "csr\n"
             "  v_add_nc_u32_e32 v56, s52, v17\n"
             "  v_cmp_gt_u32_e32 vcc_lo, s25, v56\n"
             "  s_mov_b32 s53, vcc_lo\n"
             "  v_lshrrev_b32_e32 v57, s26, v56\n"
             "  v_and_b32_e32     v58, s27, v56\n"
             "  v_lshlrev_b32_e32 v57, 1,   v57\n"
             "  v_lshlrev_b32_e32 v59, 2,   v56\n"
             "  v_lshlrev_b32_e32 v60, " + std::to_string(x_shift) + ", v56\n"
             "  v_mov_b32_e32 v20, 0\n"
             "  v_mov_b32_e32 v22, 0\n"
             "  s_and_saveexec_b32 s54, s53\n"
             "  s_cbranch_execz " + pfx + "ld_dn\n"
             "  v_add_nc_u32_e32 v61, s31, v59\n"
             "  global_load_b32  v20, v61, s[8:9]\n"
             "  v_add_nc_u32_e32 v61, s33, v57\n"
             "  global_load_u16  v21, v61, s[10:11]\n"
             "  v_add_nc_u32_e32 v61, s32, v59\n"
             "  global_load_b32  v22, v61, s[8:9]\n"
             "  v_add_nc_u32_e32 v61, s34, v57\n"
             "  global_load_u16  v23, v61, s[10:11]\n" +
             pfx + "ld_dn:\n"
             "  s_mov_b32 exec_lo, s54\n"
             "  s_waitcnt vmcnt(0)\n";

        for (int m = 0; m < 2; ++m) {
            std::string mlbl = pfx + "m" + std::to_string(m);
            int vw = (m == 0) ? 20 : 22;
            int vsc = (m == 0) ? 21 : 23;
            char hdr[2048];
            std::snprintf(hdr, sizeof(hdr),
                "  ds_bpermute_b32   v62, v19, v%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_and_saveexec_b32 s54, s53\n"
                "  s_cbranch_execz   %s_end\n"
                "  v_cvt_f32_f16_e32 v63, v%d\n"
                "  v_cmp_eq_u32_e32  vcc_lo, 0, v58\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  s_cbranch_execz   %s_prev\n"
                "  v_add_nc_u32_e32  v61, s%d, v57\n"
                "  global_load_u16   v61, v61, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_and_b32_e32     v61, s29, v61\n"
                "%s_prev:\n"
                "  s_xor_b32         exec_lo, s55, exec_lo\n"
                "  s_cbranch_execz   %s_stok\n"
                "  v_cmp_eq_u32_e32  vcc_lo, 0, v17\n"
                "  s_and_saveexec_b32 s56, vcc_lo\n"
                "  s_cbranch_execz   %s_wpok\n"
                "  v_add_nc_u32_e32  v61, s%d, v59\n"
                "  v_subrev_nc_u32_e32 v61, 4, v61\n"
                "  global_load_b32   v62, v61, s[8:9]\n"
                "  s_waitcnt vmcnt(0)\n"
                "%s_wpok:\n"
                "  s_mov_b32         exec_lo, s56\n",
                vw, mlbl.c_str(), vsc, mlbl.c_str(), 35 + m,
                mlbl.c_str(), mlbl.c_str(), mlbl.c_str(), 31 + m, mlbl.c_str());
            s += hdr;
            if (R == 4) {
                s += R"ASM(  v_lshrrev_b32_e32 v62, 20, v62
  v_and_b32_e32     v61, 15, v62
  v_lshlrev_b32_e32 v61, 8,  v61
  v_bfe_u32         v40, v62, 4, 4
  v_lshlrev_b32_e32 v40, 4,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 8, 4
  v_or_b32_e32      v61, v61, v40
  v_and_b32_e32     v61, s29, v61
)ASM";
            } else {
                s += R"ASM(  v_lshrrev_b32_e32 v62, 20, v62
  v_and_b32_e32     v61, 3, v62
  v_lshlrev_b32_e32 v61, 10, v61
  v_bfe_u32         v40, v62, 2, 2
  v_lshlrev_b32_e32 v40, 8,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 4, 2
  v_lshlrev_b32_e32 v40, 6,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 6, 2
  v_lshlrev_b32_e32 v40, 4,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 8, 2
  v_lshlrev_b32_e32 v40, 2,  v40
  v_or_b32_e32      v61, v61, v40
  v_bfe_u32         v40, v62, 10, 2
  v_or_b32_e32      v61, v61, v40
  v_and_b32_e32     v61, s29, v61
)ASM";
            }
            s += mlbl + "_stok:\n  s_mov_b32 exec_lo, s55\n";

            for (int b = 0; b < n_bursts; ++b) {
                std::string blbl = mlbl + "_b" + std::to_string(b);
                for (int k = 0; k < 4; ++k) {
                    int sh = (b * 4 + k) * sym_bits;
                    char step[256];
                    if (sh == 0) {
                        std::snprintf(step, sizeof(step),
                            "  v_and_b32_e32     v62, %d, v%d\n"
                            "  v_lshlrev_b32_e32 v61, %d, v61\n"
                            "  v_or_b32_e32      v61, v61, v62\n"
                            "  v_and_b32_e32     v61, s29, v61\n"
                            "  v_lshlrev_b32_e32 v%d, 2,   v61\n",
                            sym_mask, vw, sym_bits, 40 + k);
                    } else {
                        std::snprintf(step, sizeof(step),
                            "  v_bfe_u32         v62, v%d, %d, %d\n"
                            "  v_lshlrev_b32_e32 v61, %d, v61\n"
                            "  v_or_b32_e32      v61, v61, v62\n"
                            "  v_and_b32_e32     v61, s29, v61\n"
                            "  v_lshlrev_b32_e32 v%d, 2,   v61\n",
                            vw, sh, sym_bits, sym_bits, 40 + k);
                    }
                    s += step;
                }
                int wd = 24 + b * 4;
                char ldb[1024];
                std::snprintf(ldb, sizeof(ldb),
                    "  s_cmp_eq_u32      s46, 0\n"
                    "  s_cbranch_scc1    %s_gcb\n"
                    "  ds_load_b32       v%d, v40\n"
                    "  ds_load_b32       v%d, v41\n"
                    "  ds_load_b32       v%d, v42\n"
                    "  ds_load_b32       v%d, v43\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  s_branch          %s_sc\n"
                    "%s_gcb:\n"
                    "  global_load_b32   v%d, v40, s[14:15]\n"
                    "  global_load_b32   v%d, v41, s[14:15]\n"
                    "  global_load_b32   v%d, v42, s[14:15]\n"
                    "  global_load_b32   v%d, v43, s[14:15]\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "%s_sc:\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n"
                    "  v_mul_f32_e32     v%d, v%d, v63\n",
                    blbl.c_str(), wd, wd+1, wd+2, wd+3, blbl.c_str(), blbl.c_str(),
                    wd, wd+1, wd+2, wd+3, blbl.c_str(),
                    wd, wd, wd+1, wd+1, wd+2, wd+2, wd+3, wd+3);
                s += ldb;
            }

            for (int t = 0; t < 8; ++t) {
                char tbuf[1024];
                std::snprintf(tbuf, sizeof(tbuf),
                    "%s"
                    "  s_load_b32 s50, s[18:19], %d\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  s_lshr_b32 s51, s50, 8\n"
                    "  s_and_b32  s50, s50, 0xff\n"
                    "  s_mul_i32    s48, s51, s40\n"
                    "  s_mul_hi_u32 s49, s51, s40\n"
                    "  s_add_u32    s48, s16, s48\n"
                    "  s_addc_u32   s49, s17, s49\n"
                    "  s_mul_i32    s55, s50, s39\n"
                    "  s_mul_hi_u32 s56, s50, s39\n"
                    "  s_add_u32    s48, s48, s55\n"
                    "  s_addc_u32   s49, s49, s56\n",
                    (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 " + mlbl + "_end\n").c_str() : "",
                    8 + t * 4);
                s += tbuf;
                if (R == 4) {
                    s += "  global_load_b128 v[40:43], v60, s[48:49]\n"
                         "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
                         "  s_waitcnt vmcnt(0)\n";
                } else {
                    s += "  global_load_b128 v[40:43], v60, s[48:49]\n"
                         "  global_load_b128 v[44:47], v60, s[48:49] offset:16\n"
                         "  global_load_b128 v[48:51], v60, s[48:49] offset:32\n"
                         "  global_load_b128 v[52:55], v60, s[48:49] offset:48\n"
                         "  s_waitcnt vmcnt(0)\n";
                }
                for (int v = 0; v < n_vals; ++v) {
                    char fb[64];
                    std::snprintf(fb, sizeof(fb), "  v_fmac_f32_e32 v%d, v%d, v%d\n", 1 + m * 8 + t, 24 + v, 40 + v);
                    s += fb;
                }
            }
            s += mlbl + "_end:\n  s_mov_b32 exec_lo, s54\n";
        }
        s += "  s_add_u32 s52, s52, 32\n  s_branch " + pfx + "wloop\n" +
             pfx + "csr:\n"
             "  s_and_b32    s55, s30, 4\n"
             "  s_cmp_eq_u32 s55, 0\n"
             "  s_cbranch_scc1 " + pfx + "reduce\n"
             "  s_load_b128  s[8:11],  s[0:1], 0x90\n"
             "  s_load_b64   s[12:13], s[0:1], 0xa0\n"
             "  s_and_b32    s59, s30, 8\n"
             "  s_mul_i32    s61, s61, s24\n"
             "  s_waitcnt lgkmcnt(0)\n";
        for (int m = 0; m < 2; ++m) {
            std::string clbl = pfx + "c" + std::to_string(m);
            char cbuf[1024];
            std::snprintf(cbuf, sizeof(cbuf),
                "  s_add_u32    s55, s60, %d\n"
                "  s_cmp_lt_u32 s55, s24\n"
                "  s_cbranch_scc0 %s_dn\n"
                "  s_add_u32    s55, s61, s55\n"
                "  s_lshl_b32   s55, s55, 2\n"
                "  s_load_b64   s[32:33], s[8:9], s55\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_cmp_lt_u32 s32, s33\n"
                "  s_cbranch_scc0 %s_dn\n"
                "  v_add_nc_u32_e32 v56, s32, v17\n"
                "%s_lp:\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s33, v56\n"
                "  s_and_saveexec_b32 s54, vcc_lo\n"
                "  s_cbranch_execz %s_br\n"
                "  v_lshlrev_b32_e32 v57, 2, v56\n"
                "  global_load_b32   v58, v57, s[10:11]\n"
                "  s_cmp_eq_u32 s59, 0\n"
                "  s_cbranch_scc1 %s_f32\n"
                "  v_lshlrev_b32_e32 v59, 1, v56\n"
                "  global_load_u16   v24, v59, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cvt_f32_f16_e32 v24, v24\n"
                "  s_branch %s_x\n"
                "%s_f32:\n"
                "  global_load_b32   v24, v57, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "%s_x:\n"
                "  v_lshlrev_b32_e32 v58, 2, v58\n",
                m * 4, clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str(),
                clbl.c_str(), clbl.c_str(), clbl.c_str(), clbl.c_str());
            s += cbuf;
            for (int t = 0; t < 8; ++t) {
                char tb[1024];
                std::snprintf(tb, sizeof(tb),
                    "%s"
                    "  s_load_b32 s50, s[18:19], %d\n"
                    "  s_waitcnt lgkmcnt(0)\n"
                    "  s_lshr_b32 s51, s50, 8\n"
                    "  s_and_b32  s50, s50, 0xff\n"
                    "  s_mul_i32    s48, s51, s40\n"
                    "  s_mul_hi_u32 s49, s51, s40\n"
                    "  s_add_u32    s48, s16, s48\n"
                    "  s_addc_u32   s49, s17, s49\n"
                    "  s_mul_i32    s55, s50, s39\n"
                    "  s_mul_hi_u32 s56, s50, s39\n"
                    "  s_add_u32    s48, s48, s55\n"
                    "  s_addc_u32   s49, s49, s56\n"
                    "  global_load_b32 v25, v58, s[48:49]\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "  v_fmac_f32_e32 v%d, v24, v25\n",
                    (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 " + clbl + "_nx\n").c_str() : "",
                    8 + t * 4, 1 + m * 8 + t);
                s += tb;
            }
            s += clbl + "_nx:\n  s_mov_b32 exec_lo, s54\n  v_add_nc_u32_e32 v56, 32, v56\n  s_branch " + clbl + "_lp\n" +
                 clbl + "_br:\n  s_mov_b32 exec_lo, s54\n" + clbl + "_dn:\n";
        }
        s += pfx + "reduce:\n";
        for (int st = 0; st < 5; ++st) {
            for (int grp = 0; grp < 2; ++grp) {
                for (int k = 0; k < 8; ++k) {
                    char swb[64];
                    std::snprintf(swb, sizeof(swb), "  ds_swizzle_b32 v%d, v%d offset:%s\n",
                                  40 + k, 1 + grp * 8 + k, kSwizFt8[st]);
                    s += swb;
                }
                s += "  s_waitcnt lgkmcnt(0)\n";
                for (int k = 0; k < 8; ++k) {
                    char adb[64];
                    std::snprintf(adb, sizeof(adb), "  v_add_f32_e32 v%d, v%d, v%d\n",
                                  1 + grp * 8 + k, 1 + grp * 8 + k, 40 + k);
                    s += adb;
                }
            }
        }
        s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v17\n"
             "  s_and_saveexec_b32 s54, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "exit\n";
        for (int t = 0; t < 8; ++t) {
            char sb[1024];
            std::snprintf(sb, sizeof(sb),
                "%s"
                "  s_load_b32 s50, s[18:19], %d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_lshr_b32 s51, s50, 8\n"
                "  s_and_b32  s50, s50, 0xff\n"
                "  s_mul_i32    s48, s50, s43\n"
                "  s_mul_hi_u32 s49, s50, s43\n"
                "  s_add_u32    s48, s20, s48\n"
                "  s_addc_u32   s49, s21, s49\n"
                "  s_mul_i32    s55, s51, s44\n"
                "  s_mul_hi_u32 s56, s51, s44\n"
                "  s_add_u32    s48, s48, s55\n"
                "  s_addc_u32   s49, s49, s56\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s24, v18\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  v_lshlrev_b32_e32 v61, 2, v18\n"
                "  global_store_b32 v61, v%d, s[48:49]\n"
                "  s_mov_b32 exec_lo, s55\n"
                "  v_add_nc_u32_e32 v62, 4, v18\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s24, v62\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  v_lshlrev_b32_e32 v61, 2, v62\n"
                "  global_store_b32 v61, v%d, s[48:49]\n"
                "  s_mov_b32 exec_lo, s55\n",
                (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 " + pfx + "exit\n").c_str() : "",
                8 + t * 4, 1 + t, 9 + t);
            s += sb;
        }
        s += "  s_branch " + pfx + "exit\n" +
             pfx + "zero:\n"
             "  v_cmp_eq_u32_e32 vcc_lo, 0, v17\n"
             "  s_and_saveexec_b32 s54, vcc_lo\n"
             "  s_cbranch_execz " + pfx + "exit\n"
             "  v_mov_b32_e32 v1, 0\n";
        for (int t = 0; t < 8; ++t) {
            char sb[1024];
            std::snprintf(sb, sizeof(sb),
                "%s"
                "  s_load_b32 s50, s[18:19], %d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  s_lshr_b32 s51, s50, 8\n"
                "  s_and_b32  s50, s50, 0xff\n"
                "  s_mul_i32    s48, s50, s43\n"
                "  s_mul_hi_u32 s49, s50, s43\n"
                "  s_add_u32    s48, s20, s48\n"
                "  s_addc_u32   s49, s21, s49\n"
                "  s_mul_i32    s55, s51, s44\n"
                "  s_mul_hi_u32 s56, s51, s44\n"
                "  s_add_u32    s48, s48, s55\n"
                "  s_addc_u32   s49, s49, s56\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s24, v18\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  v_lshlrev_b32_e32 v61, 2, v18\n"
                "  global_store_b32 v61, v1, s[48:49]\n"
                "  s_mov_b32 exec_lo, s55\n"
                "  v_add_nc_u32_e32 v62, 4, v18\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s24, v62\n"
                "  s_and_saveexec_b32 s55, vcc_lo\n"
                "  v_lshlrev_b32_e32 v61, 2, v62\n"
                "  global_store_b32 v61, v1, s[48:49]\n"
                "  s_mov_b32 exec_lo, s55\n",
                (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s45\n  s_cbranch_scc0 " + pfx + "exit\n").c_str() : "",
                8 + t * 4);
            s += sb;
        }
        s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
    }

    // =========================================================================
    // flute_lut_mul_mat_id_wmma: GFX11 WMMA 64x16x16 MoE FLUTE4B GEMM!
    //   Uses moe_plan_t16 (16 pairs/task, 72 B/task), 128 threads (4 waves),
    //   6,144 B LDS:
    //     0..2047:    sh_lut[256][2] (4-bit FLUTE LUT, 2048 B)
    //     2048..5119: sh_W[64][24]   (FP16 weights, stride 48 B)
    //     5120..5887: sh_X[16][24]   (FP16 activations, stride 48 B)
    //     5888..5951: sh_pairs[16]   (packed (tok<<8)|slot)
    //   Supports 4-bit FLUTE (n_words % 2 == 0), SVDQuant L1*z via WMMA
    //   (rank % 16 == 0), and fused SpQR CSR epilogue!
    //   grid = { ceil(d_out/64), 1, max_tasks16 }, wg = { 128, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel flute_lut_mul_mat_id_wmma
  .workgroup_id x y z
  .vgprs 80
  .sgprs 64
  .lds 14976
  .kernarg_size 168
  .max_workgroup_size 128
  .arg by_value 0 168

  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; lut_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; tasks32_va, l1_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; z_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_out, n_words, wpg_shift, flags
  s_load_b128 s[28:31], s[0:1], 0x50      ; rank, n_used, n_expert, n_x
  s_load_b128 s[32:35], s[0:1], 0x60      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; l1_nb1, l1_nb2, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s44, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s44, s24
  s_cbranch_scc1 .Lfwm_exit

  ; Dense (flags bit 1 == 0): expert=0, t_base=wg_z*32, count=min(32, n_tok - t_base), n_tok in s31
  s_and_b32    s48, s27, 2
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lfwm_dense_hdr

  ; MoE: task_base = tasks32_va + wg_z * 136 -> s[16:17]
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s16, s16, s48
  s_addc_u32   s17, s17, s49
  s_load_b64   s[46:47], s[16:17], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s45, s47
  s_cmp_eq_u32 s45, 0
  s_cbranch_scc1 .Lfwm_exit

  ; Load 512 F32 LUT and pack into 1024 B FP16x2 sh_lut[0..1023]
  v_lshlrev_b32_e32 v1, 4, v56
  global_load_b128  v[40:43], v1, s[12:13]

  ; Cache sh_pairs[0..count-1] into LDS 14848..14975 (threads 0..31)
  v_cmp_gt_u32_e32 vcc_lo, s45, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_pairs_ld_done
  v_lshlrev_b32_e32 v2, 2, v56
  v_add_nc_u32_e32  v3, 8, v2
  global_load_b32   v4, v3, s[16:17]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v4 offset:14848
.Lfwm_pairs_ld_done:
  s_mov_b32 exec_lo, s50
  s_branch .Lfwm_lut_st

.Lfwm_dense_hdr:
  s_lshl_b32   s48, s4, 5                 ; t_base = wg_z * 32
  s_cmp_ge_u32 s48, s31                   ; t_base >= n_tok
  s_cbranch_scc1 .Lfwm_exit
  s_sub_u32    s45, s31, s48
  s_min_u32    s45, s45, 32               ; count = min(32, n_tok - t_base)
  s_mov_b32    s46, 0                     ; expert = 0
  s_mov_b32    s36, 0                     ; x_nb1 = 0 for dense

  ; Load 512 F32 LUT and pack into 1024 B FP16x2 sh_lut[0..1023]
  v_lshlrev_b32_e32 v1, 4, v56
  global_load_b128  v[40:43], v1, s[12:13]

  ; Synthesize sh_pairs[0..count-1] = ((t_base + tid) << 8) into LDS 14848..14975
  v_cmp_gt_u32_e32 vcc_lo, s45, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_dense_pairs_dn
  v_lshlrev_b32_e32 v2, 2, v56
  v_add_nc_u32_e32  v3, s48, v56
  v_lshlrev_b32_e32 v4, 8, v3
  ds_store_b32      v2, v4 offset:14848
.Lfwm_dense_pairs_dn:
  s_mov_b32 exec_lo, s50

.Lfwm_lut_st:
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v40, v40, v41
  v_cvt_pkrtz_f16_f32_e32 v41, v42, v43
  v_lshlrev_b32_e32 v1, 3, v56
  ds_store_b64 v1, v[40:41]
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert -> zero dst and exit
  s_cmp_ge_u32 s46, s30
  s_cbranch_scc1 .Lfwm_zero

  ; Advance p_va, s_va, l1_va by expert (s46)
  s_mul_i32    s48, s46, s33
  s_mul_hi_u32 s49, s46, s33
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s35
  s_mul_hi_u32 s49, s46, s35
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_mul_i32    s48, s46, s41
  s_mul_hi_u32 s49, s46, s41
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49

  ; Zero x_nb1 if n_x <= 1
  s_cmp_gt_u32 s31, 1
  s_cbranch_scc1 .Lfwm_xnb_ok
  s_mov_b32    s36, 0
.Lfwm_xnb_ok:

  ; 16-row strides: s[54:55] = 16*p_nb1, s[56:57] = 16*s_nb1
  s_lshl_b32 s54, s32, 4
  s_lshr_b32 s55, s32, 28
  s_lshl_b32 s56, s34, 4
  s_lshr_b32 s57, s34, 28

  ; Zero 16 WMMA accumulators: v[0:7] (tokens 0..15), v[8:15] (tokens 16..31)
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zbuf[32];
        std::snprintf(zbuf, sizeof(zbuf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zbuf;
    }
    s += R"ASM(
  ; Coalesced loader mapping: 128 threads = 16 rows x 8 lanes/row (8 u32 words = 64 weights/row!)
  v_lshrrev_b32_e32 v40, 3, v56           ; lr0 = tid >> 3 (0..15)
  v_and_b32_e32     v41, 7, v56           ; lk  = tid & 7  (0..7)
  v_add_nc_u32_e32  v46, s44, v40         ; n_global0 = n_base + lr0

  ; p_row0_ptr = p_exp + n_global0 * p_nb1 -> v[42:43]
  v_mul_lo_u32      v51, v46, s32
  v_mul_hi_u32      v52, v46, s32
  v_add_co_u32      v42, vcc_lo, s8, v51
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v52, vcc_lo

  ; s_row0_ptr = s_exp + n_global0 * s_nb1 -> v[44:45]
  v_mul_lo_u32      v51, v46, s34
  v_mul_hi_u32      v52, v46, s34
  v_add_co_u32      v44, vcc_lo, s10, v51
  v_add_co_ci_u32_e32 v45, vcc_lo, s11, v52, vcc_lo

  ; LDS write offsets (stride 144 B): sh_W @ 1024, sh_X @ 10240
  v_mul_lo_u32      v47, v40, 144
  v_lshlrev_b32_e32 v51, 4,   v41
  v_add_nc_u32_e32  v47, v47, v51
  v_add_nc_u32_e32  v48, 10240, v47       ; lds_x_wr (pass 0: +0, pass 1: +2304)
  v_add_nc_u32_e32  v47, 1024,  v47       ; lds_w_wr (pass p: +p*2304)

  ; Precompute x_row0_ptr (tok lr0) -> v[54:55] and x_row1_ptr (tok lr0+16) -> v[64:65]
  v_mov_b32_e32 v54, s14
  v_mov_b32_e32 v55, s15
  v_cmp_gt_u32_e32 vcc_lo, s45, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_xptr0_done
  v_lshlrev_b32_e32 v51, 2, v40
  ds_load_b32       v51, v51 offset:14848
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v52, 8, v51           ; tok
  v_and_b32_e32     v53, 255, v51         ; slot
  v_mul_lo_u32      v51, v52, s37
  v_mul_hi_u32      v52, v52, s37
  v_add_co_u32      v54, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v52, vcc_lo
  v_mul_lo_u32      v51, v53, s36
  v_mul_hi_u32      v52, v53, s36
  v_add_co_u32      v54, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v52, vcc_lo
.Lfwm_xptr0_done:
  s_mov_b32 exec_lo, s50

  v_mov_b32_e32 v64, s14
  v_mov_b32_e32 v65, s15
  v_add_nc_u32_e32 v53, 16, v40           ; lr0 + 16
  v_cmp_gt_u32_e32 vcc_lo, s45, v53
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_xptr1_done
  v_lshlrev_b32_e32 v51, 2, v53
  ds_load_b32       v51, v51 offset:14848
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v52, 8, v51
  v_and_b32_e32     v53, 255, v51
  v_mul_lo_u32      v51, v52, s37
  v_mul_hi_u32      v52, v52, s37
  v_add_co_u32      v64, vcc_lo, v64, v51
  v_add_co_ci_u32_e32 v65, vcc_lo, v65, v52, vcc_lo
  v_mul_lo_u32      v51, v53, s36
  v_mul_hi_u32      v52, v53, s36
  v_add_co_u32      v64, vcc_lo, v64, v51
  v_add_co_ci_u32_e32 v65, vcc_lo, v65, v52, vcc_lo
.Lfwm_xptr1_done:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA read offsets: wave = tid >> 5 (0..3), col = tid & 15
  v_and_b32_e32     v51, 15, v56
  v_lshrrev_b32_e32 v52, 5,  v56
  v_lshlrev_b32_e32 v52, 4,  v52
  v_add_nc_u32_e32  v52, v52, v51
  v_mul_lo_u32      v49, v52, 144
  v_add_nc_u32_e32  v49, 1024,  v49       ; w_rd (substep kk: +kk*32)
  v_mul_lo_u32      v50, v51, 144
  v_add_nc_u32_e32  v50, 10240, v50       ; x0_rd (X0: +kk*32, X1: +2304+kk*32)
)ASM";
    if (is_gfx12) {
        s += R"ASM(  v_bfe_u32         v51, v56, 4, 1
  v_lshlrev_b32_e32 v51, 4,   v51
  v_add_nc_u32_e32  v49, v49, v51
  v_add_nc_u32_e32  v50, v50, v51
)ASM";
    }
    s += R"ASM(

  ; --- Main FLUTE4B WMMA loop: 8 words (64 elements) per step -> 8 WMMAs/barrier! ---
  s_mov_b32 s48, 0                        ; w0 = 0
.Lfwm_kloop:
  s_cmp_lt_u32 s48, s25
  s_cbranch_scc0 .Lfwm_svdq

  v_add_nc_u32_e32  v58, s48, v41         ; w = w0 + lk
  v_cmp_gt_u32_e32  vcc_lo, s25, v58      ; w < n_words
  s_mov_b32         s58, vcc_lo           ; w_valid

  ; Issue ALL 4 passes of W (4x b32 packed + 4x u16 scale = 8 global loads in flight!)
  v_lshlrev_b32_e32 v51, 2, v58           ; w * 4
  v_add_co_u32      v66, vcc_lo, v42, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v43, vcc_lo
  v_lshrrev_b32_e32 v52, s26, v58         ; w >> wpg_shift
  v_lshlrev_b32_e32 v52, 1,   v52         ; * 2 bytes
  v_add_co_u32      v68, vcc_lo, v44, v52
  v_add_co_ci_u32_e32 v69, vcc_lo, 0, v45, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        char lbuf[512];
        std::snprintf(lbuf, sizeof(lbuf),
            "  v_add_nc_u32_e32 v53, %d, v46\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v53\n"
            "  s_and_b32 s%d, vcc_lo, s58\n"
            "  s_and_saveexec_b32 s50, s%d\n"
            "  s_cbranch_execz .Lfwm_wld_%d\n"
            "  global_load_b32 v%d, v[66:67], off\n"
            "  global_load_u16 v%d, v[68:69], off\n"
            ".Lfwm_wld_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            p * 16, 59 + p, 59 + p, p, 32 + p, 36 + p, p);
        s += lbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v66, vcc_lo, s54, v66\n"
                 "  v_add_co_ci_u32_e32 v67, vcc_lo, s55, v67, vcc_lo\n"
                 "  v_add_co_u32 v68, vcc_lo, s56, v68\n"
                 "  v_add_co_ci_u32_e32 v69, vcc_lo, s57, v69, vcc_lo\n";
        }
    }
    s += R"ASM(  s_waitcnt vmcnt(0)

  ; Overlap X0 + X1 global loads with the 4-pass FLUTE4B LUT dequant!
  v_lshlrev_b32_e32 v51, 5, v58           ; w * 32 bytes (8 floats)
  v_cmp_gt_u32_e32  vcc_lo, s45, v40
  s_and_b32         s52, vcc_lo, s58
  s_and_saveexec_b32 s50, s52
  s_cbranch_execz .Lfwm_x0_ld_sk
  v_add_co_u32      v66, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v55, vcc_lo
  global_load_b128  v[60:63], v[66:67], off
  global_load_b128  v[72:75], v[66:67], off offset:16
.Lfwm_x0_ld_sk:
  s_mov_b32 exec_lo, s50

  s_mov_b32 s53, 0
  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lfwm_x1_ld_sk
  v_add_nc_u32_e32  v53, 16, v40
  v_cmp_gt_u32_e32  vcc_lo, s45, v53
  s_and_b32         s53, vcc_lo, s58
  s_and_saveexec_b32 s50, s53
  s_cbranch_execz .Lfwm_x1_ld_sk
  v_add_co_u32      v66, vcc_lo, v64, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo
  global_load_b128  v[68:71], v[66:67], off
  global_load_b128  v[76:79], v[66:67], off offset:16
.Lfwm_x1_ld_sk:
  s_mov_b32 exec_lo, s50
)ASM";
    for (int p = 0; p < 4; ++p) {
        char dbuf[1024];
        std::snprintf(dbuf, sizeof(dbuf),
            "  v_mov_b32_e32 v28, 0\n"
            "  v_mov_b32_e32 v29, 0\n"
            "  v_mov_b32_e32 v30, 0\n"
            "  v_mov_b32_e32 v31, 0\n"
            "  s_and_saveexec_b32 s50, s%d\n"
            "  s_cbranch_execz .Lfwm_wdq_%d\n"
            "  v_and_b32_e32     v24, 0xff, v%d\n"
            "  v_bfe_u32         v25, v%d, 8,  8\n"
            "  v_bfe_u32         v26, v%d, 16, 8\n"
            "  v_lshrrev_b32_e32 v27, 24,  v%d\n"
            "  v_lshlrev_b32_e32 v24, 2,   v24\n"
            "  v_lshlrev_b32_e32 v25, 2,   v25\n"
            "  v_lshlrev_b32_e32 v26, 2,   v26\n"
            "  v_lshlrev_b32_e32 v27, 2,   v27\n"
            "  ds_load_b32       v28, v24\n"
            "  ds_load_b32       v29, v25\n"
            "  ds_load_b32       v30, v26\n"
            "  ds_load_b32       v31, v27\n"
            "  v_pack_b32_f16    v57, v%d, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_pk_mul_f16      v28, v28, v57\n"
            "  v_pk_mul_f16      v29, v29, v57\n"
            "  v_pk_mul_f16      v30, v30, v57\n"
            "  v_pk_mul_f16      v31, v31, v57\n"
            ".Lfwm_wdq_%d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  ds_store_b128 v47, v[28:31] offset:%d\n",
            59 + p, p, 32 + p, 32 + p, 32 + p, 32 + p, 36 + p, 36 + p, p, p * 2304);
        s += dbuf;
    }

    s += R"ASM(
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  s_and_saveexec_b32 s50, s52
  v_cvt_pkrtz_f16_f32_e32 v32, v60, v61
  v_cvt_pkrtz_f16_f32_e32 v33, v62, v63
  v_cvt_pkrtz_f16_f32_e32 v34, v72, v73
  v_cvt_pkrtz_f16_f32_e32 v35, v74, v75
  s_mov_b32 exec_lo, s50
  ds_store_b128 v48, v[32:35] offset:0

  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lfwm_x1_st_sk
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s50, s53
  v_cvt_pkrtz_f16_f32_e32 v36, v68, v69
  v_cvt_pkrtz_f16_f32_e32 v37, v70, v71
  v_cvt_pkrtz_f16_f32_e32 v38, v76, v77
  v_cvt_pkrtz_f16_f32_e32 v39, v78, v79
  s_mov_b32 exec_lo, s50
  ds_store_b128 v48, v[36:39] offset:2304
.Lfwm_x1_st_sk:

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    // 4 K-substeps (kk = 0, 16, 32, 48) x 2 WMMAs = 8 WMMAs per barrier!
    for (int kk = 0; kk < 4; ++kk) {
        const int off0 = kk * 32;
        const int off1 = off0 + 16;
        const int x1_0 = 2304 + off0;
        const int x1_1 = 2304 + off1;
        char wbuf[768];
        if (is_gfx12) {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v49 offset:%d\n"
                "  ds_load_b128 v[24:27], v50 offset:%d\n"
                "  s_cmp_gt_u32 s45, 16\n"
                "  s_cbranch_scc0 .Lfwm_kk16_%d\n"
                "  ds_load_b128 v[32:35], v50 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[16:19], v[8:15]\n"
                "  s_branch .Lfwm_kk_%d\n"
                ".Lfwm_kk16_%d:\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                ".Lfwm_kk_%d:\n",
                off0, off0, kk, x1_0, kk, kk, kk);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v49 offset:%d\n"
                "  ds_load_b128 v[20:23], v49 offset:%d\n"
                "  ds_load_b128 v[24:27], v50 offset:%d\n"
                "  ds_load_b128 v[28:31], v50 offset:%d\n"
                "  ds_load_b128 v[32:35], v50 offset:%d\n"
                "  ds_load_b128 v[36:39], v50 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7],  v[24:31], v[16:23], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[32:39], v[16:23], v[8:15]\n",
                off0, off1, off0, off1, x1_0, x1_1);
        }
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s48, s48, 8
  s_branch .Lfwm_kloop

.Lfwm_svdq:
  ; --- Optional SVDQuant L1 * z via WMMA (rank > 0, rank % 16 == 0) ---
  s_cmp_gt_u32 s28, 0
  s_cbranch_scc0 .Lfwm_store

  ; l1_row0_ptr = l1_exp + n_global0 * l1_nb1 -> v[42:43]; s[54:55] = 16*l1_nb1
  s_lshl_b32 s54, s40, 4
  s_lshr_b32 s55, s40, 28
  v_mul_lo_u32      v51, v46, s40
  v_mul_hi_u32      v52, v46, s40
  v_add_co_u32      v42, vcc_lo, s18, v51
  v_add_co_ci_u32_e32 v43, vcc_lo, s19, v52, vcc_lo

  ; z_row0_ptr (tok lr0) -> v[54:55], z_row1_ptr (tok lr0+16) -> v[64:65]
  v_mov_b32_e32 v54, s20
  v_mov_b32_e32 v55, s21
  v_cmp_gt_u32_e32 vcc_lo, s45, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_zptr0_done
  v_lshlrev_b32_e32 v51, 2, v40
  ds_load_b32       v51, v51 offset:14848
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v52, 8, v51
  v_and_b32_e32     v53, 255, v51
  v_mul_lo_u32      v51, v52, s29
  v_add_nc_u32_e32  v51, v51, v53
  v_mul_lo_u32      v52, v51, s28
  v_mul_hi_u32      v53, v51, s28
  v_lshlrev_b32_e32 v51, 2, v52
  v_lshrrev_b32_e32 v58, 30, v52
  v_lshlrev_b32_e32 v53, 2, v53
  v_or_b32_e32      v53, v53, v58
  v_add_co_u32      v54, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v53, vcc_lo
.Lfwm_zptr0_done:
  s_mov_b32 exec_lo, s50

  v_mov_b32_e32 v64, s20
  v_mov_b32_e32 v65, s21
  v_add_nc_u32_e32 v53, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s45, v53
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_zptr1_done
  v_lshlrev_b32_e32 v51, 2, v53
  ds_load_b32       v51, v51 offset:14848
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v52, 8, v51
  v_and_b32_e32     v53, 255, v51
  v_mul_lo_u32      v51, v52, s29
  v_add_nc_u32_e32  v51, v51, v53
  v_mul_lo_u32      v52, v51, s28
  v_mul_hi_u32      v53, v51, s28
  v_lshlrev_b32_e32 v51, 2, v52
  v_lshrrev_b32_e32 v58, 30, v52
  v_lshlrev_b32_e32 v53, 2, v53
  v_or_b32_e32      v53, v53, v58
  v_add_co_u32      v64, vcc_lo, v64, v51
  v_add_co_ci_u32_e32 v65, vcc_lo, v65, v53, vcc_lo
.Lfwm_zptr1_done:
  s_mov_b32 exec_lo, s50

  v_lshlrev_b32_e32 v72, 3, v41           ; lk * 8 (0..56)
  s_mov_b32 s48, 0                        ; r0 = 0
.Lfwm_rloop:
  s_cmp_lt_u32 s48, s28
  s_cbranch_scc0 .Lfwm_store
  v_add_nc_u32_e32  v58, s48, v72         ; r_elem = r0 + lk*8
  ; Only lk < 2 active for each 16-elem step (or lk < 8 if rank >= 64; r_elem < min(r0+16, rank)!)
  s_add_u32         s52, s48, 16
  s_min_u32         s52, s52, s28
  v_cmp_gt_u32_e32  vcc_lo, s52, v58
  s_mov_b32         s58, vcc_lo           ; r_valid (only lk in 0..1)

  ; Load L1 (4 passes x 16 rows -> v[24:39])
  v_lshlrev_b32_e32 v51, 1, v58           ; r_elem * 2
  v_add_co_u32      v66, vcc_lo, v42, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v43, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        const int vr = 24 + p * 4;
        char rbuf[512];
        std::snprintf(rbuf, sizeof(rbuf),
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v53, %d, v46\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v53\n"
            "  s_and_b32 s59, vcc_lo, s58\n"
            "  s_and_saveexec_b32 s50, s59\n"
            "  s_cbranch_execz .Lfwm_l1_%d\n"
            "  global_load_b128 v[%d:%d], v[66:67], off\n"
            ".Lfwm_l1_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            vr, vr + 1, vr + 2, vr + 3, p * 16, p, vr, vr + 3, p);
        s += rbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v66, vcc_lo, s54, v66\n"
                 "  v_add_co_ci_u32_e32 v67, vcc_lo, s55, v67, vcc_lo\n";
        }
    }
    s += R"ASM(  s_waitcnt vmcnt(0)
  s_and_saveexec_b32 s50, s58
  ds_store_b128 v47, v[24:27] offset:0
  ds_store_b128 v47, v[28:31] offset:2304
  ds_store_b128 v47, v[32:35] offset:4608
  ds_store_b128 v47, v[36:39] offset:6912
  s_mov_b32 exec_lo, s50

  ; Load z (2 passes x 16 tokens -> sh_X)
  v_lshlrev_b32_e32 v51, 2, v58           ; r_elem * 4
  v_cmp_gt_u32_e32  vcc_lo, s45, v40
  s_and_b32         s59, vcc_lo, s58
  s_and_saveexec_b32 s50, s59
  s_cbranch_execz .Lfwm_z0_sk
  v_add_co_u32      v66, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v55, vcc_lo
  global_load_b128  v[16:19], v[66:67], off
  global_load_b128  v[20:23], v[66:67], off offset:16
.Lfwm_z0_sk:
  s_mov_b32 exec_lo, s50

  v_add_nc_u32_e32  v53, 16, v40
  v_cmp_gt_u32_e32  vcc_lo, s45, v53
  s_and_b32         s60, vcc_lo, s58
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz .Lfwm_z1_sk
  v_add_co_u32      v66, vcc_lo, v64, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo
  global_load_b128  v[24:27], v[66:67], off
  global_load_b128  v[28:31], v[66:67], off offset:16
.Lfwm_z1_sk:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  s_and_saveexec_b32 s50, s59
  v_cvt_pkrtz_f16_f32_e32 v32, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v33, v18, v19
  v_cvt_pkrtz_f16_f32_e32 v34, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v35, v22, v23
  s_mov_b32 exec_lo, s50
  s_and_saveexec_b32 s50, s58
  ds_store_b128 v48, v[32:35] offset:0
  s_mov_b32 exec_lo, s50

  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s50, s60
  v_cvt_pkrtz_f16_f32_e32 v36, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v37, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v38, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v39, v30, v31
  s_mov_b32 exec_lo, s50
  s_and_saveexec_b32 s50, s58
  ds_store_b128 v48, v[36:39] offset:2304
  s_mov_b32 exec_lo, s50

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    if (is_gfx12) {
        s += R"ASM(  ds_load_b128 v[16:19], v49 offset:0
  ds_load_b128 v[24:27], v50 offset:0
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]
  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lfwm_r_sk1
  ds_load_b128 v[24:27], v50 offset:2304
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[8:15], v[24:27], v[16:19], v[8:15]
.Lfwm_r_sk1:
)ASM";
    } else {
        s += R"ASM(  ds_load_b128 v[16:19], v49 offset:0
  ds_load_b128 v[20:23], v49 offset:16
  ds_load_b128 v[24:27], v50 offset:0
  ds_load_b128 v[28:31], v50 offset:16
  ds_load_b128 v[32:35], v50 offset:2304
  ds_load_b128 v[36:39], v50 offset:2320
  s_waitcnt lgkmcnt(2)
  v_wmma_f32_16x16x16_f16 v[0:7],  v[24:31], v[16:23], v[0:7]
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[8:15], v[32:39], v[16:23], v[8:15]
)ASM";
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s48, s48, 16
  s_branch .Lfwm_rloop

.Lfwm_store:
  ; Lane mapping: n_out = n_base + wave*16 + (tid&15)
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s44, v40         ; n_out
  v_bfe_u32         v41, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(

  v_cmp_gt_u32_e32 vcc_lo, s24, v40       ; n_out < d_out
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_exit
  v_lshlrev_b32_e32 v42, 2, v40           ; n_out * 4

  ; Optional SpQR CSR setup (flags & 4): load rp_va, ci_va, cv_va + [s0, s1] per lane
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  s_and_b32     s55, s27, 4
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Lfwm_no_csr_init
  s_load_b128   s[8:11],  s[0:1], 0x90    ; rp_va, ci_va
  s_load_b64    s[12:13], s[0:1], 0xa0    ; cv_va
  s_and_b32     s56, s27, 8               ; csr_f16
  s_mul_i32     s57, s46, s24             ; e * d_out
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v43, s57, v40
  v_lshlrev_b32_e32 v43, 2,   v43
  global_load_b64   v[52:53], v43, s[8:9] ; s0=v52, s1=v53
  s_waitcnt vmcnt(0)
.Lfwm_no_csr_init:
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s45, 16\n  s_cbranch_scc1 .Lfwm_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = is_gfx12 ? (h * 16 + r) : (h * 16 + r * 2);
            char sbuf[4096];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s45, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lfwm_st_sk_%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:14848\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  s_cmp_eq_u32 s55, 0\n"
                "  s_cbranch_scc1 .Lfwm_st_nocsr_%d\n"
                "  v_cmp_lt_u32_e32 vcc_lo, v52, v53\n"
                "  s_and_saveexec_b32 s52, vcc_lo\n"
                "  s_cbranch_execz .Lfwm_st_csrdn_%d\n"
                "  v_mul_lo_u32      v47, v45, s37\n"
                "  v_mul_hi_u32      v48, v45, s37\n"
                "  v_add_co_u32      v54, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v55, vcc_lo, s15, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s36\n"
                "  v_mul_hi_u32      v48, v46, s36\n"
                "  v_add_co_u32      v54, vcc_lo, v54, v47\n"
                "  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v48, vcc_lo\n"
                "  v_mov_b32_e32     v58, v52\n"
                ".Lfwm_csrlp_%d:\n"
                "  v_cmp_lt_u32_e32  vcc_lo, v58, v53\n"
                "  s_and_saveexec_b32 s53, vcc_lo\n"
                "  s_cbranch_execz   .Lfwm_csrbr_%d\n"
                "  v_lshlrev_b32_e32 v59, 2, v58\n"
                "  global_load_b32   v60, v59, s[10:11]\n"
                "  s_cmp_eq_u32      s56, 0\n"
                "  s_cbranch_scc1    .Lfwm_csrf32_%d\n"
                "  v_lshlrev_b32_e32 v61, 1, v58\n"
                "  global_load_u16   v62, v61, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cvt_f32_f16_e32 v62, v62\n"
                "  s_branch          .Lfwm_csrx_%d\n"
                ".Lfwm_csrf32_%d:\n"
                "  global_load_b32   v62, v59, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                ".Lfwm_csrx_%d:\n"
                "  v_lshlrev_b32_e32 v60, 2, v60\n"
                "  v_add_co_u32      v47, vcc_lo, v54, v60\n"
                "  v_add_co_ci_u32_e32 v48, vcc_lo, 0, v55, vcc_lo\n"
                "  global_load_b32   v63, v[47:48], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32    v%d, v62, v63\n"
                "  v_add_nc_u32_e32  v58, 1, v58\n"
                "  s_mov_b32         exec_lo, s53\n"
                "  s_branch          .Lfwm_csrlp_%d\n"
                ".Lfwm_csrbr_%d:\n"
                "  s_mov_b32         exec_lo, s53\n"
                ".Lfwm_st_csrdn_%d:\n"
                "  s_mov_b32         exec_lo, s52\n"
                ".Lfwm_st_nocsr_%d:\n"
                "  v_mul_lo_u32      v47, v45, s43\n"
                "  v_mul_hi_u32      v48, v45, s43\n"
                "  v_add_co_u32      v49, vcc_lo, s22, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s23, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s42\n"
                "  v_mul_hi_u32      v48, v46, s42\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_store_b32  v[49:50], v%d, off\n"
                ".Lfwm_st_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(  s_endpgm

.Lfwm_zero:
  v_cmp_gt_u32_e32 vcc_lo, 64, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm_exit
  v_add_nc_u32_e32 v40, s44, v56
  v_cmp_gt_u32_e32 vcc_lo, s24, v40
  s_and_saveexec_b32 s51, vcc_lo
  s_cbranch_execz .Lfwm_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s48, 0
.Lfwm_zloop:
  s_cmp_lt_u32 s48, s45
  s_cbranch_scc0 .Lfwm_exit
  s_lshl_b32    s49, s48, 2
  v_mov_b32_e32 v44, s49
  ds_load_b32   v44, v44 offset:14848
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s43
  v_mul_hi_u32      v48, v45, s43
  v_add_co_u32      v49, vcc_lo, s22, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s23, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s42
  v_mul_hi_u32      v48, v46, s42
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s48, s48, 1
  s_branch .Lfwm_zloop

.Lfwm_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // qtip_mul_mat_r2_id_wmma: GFX11/GFX12 WMMA 64x32x64 MoE/dense QTIP 2-bit (R=2, L<=10) GEMM!
    //   Uses moe_plan_t32 (32 pairs/task, 136 B/task), 128 threads (4 waves),
    //   16,000 B LDS (4 WGs/CU on GFX12):
    //     0..2047:      sh_cb[1024]  (FP16 codebook, L <= 10)
    //     2048..11263:  sh_W[64][72] (FP16 weights, stride 144 B)
    //     11264..15871: sh_X[32][72] (FP16 activations, stride 144 B)
    //     15872..15999: sh_pairs[32] (packed (tok<<8)|slot)
    //   128 threads = 32 rows x 4 lanes/row (4 u32 words = 64 weights/row):
    //     - Bit-pair-reversed ILP-16 trellis decode + ds_load_u16 + v_pk_mul_f16!
    //     - Optional fused SpQR CSR + lb.bias epilogues!
    //   Requires R == 2, L <= 10, n_words % 4 == 0.
    //   grid = { ceil(d_out/64), 1, max_tasks32 }, wg = { 128, 1, 1 }.
    // =========================================================================
    s += R"ASM(
.kernel qtip_mul_mat_r2_id_wmma
  .workgroup_id x y z
  .vgprs 80
  .sgprs 68
  .lds 16000
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; i_va, cb_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, tasks32_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_va
  s_load_b128 s[24:27], s[0:1], 0x38      ; d_out, n_words, wpg_shift, wpg_mask
  s_load_b128 s[28:31], s[0:1], 0x48      ; cb_size, state_mask, flags, n_expert
  s_load_b128 s[32:35], s[0:1], 0x58      ; n_x, p_nb1, p_nb2, s_nb1
  s_load_b128 s[36:39], s[0:1], 0x68      ; s_nb2, i_nb1, i_nb2, x_nb1
  s_load_b128 s[40:43], s[0:1], 0x78      ; x_nb2, ids_nb0, ids_nb1, dst_nb1
  s_load_b64  s[44:45], s[0:1], 0x88      ; dst_nb2, pad0
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s22, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s22, s24
  s_cbranch_scc1 .Lqwm_exit

  ; Dense (flags bit 0 == 0): expert=0, t_base=wg_z*32, count=min(32, n_tok - t_base), n_tok in s45
  s_and_b32    s48, s30, 1
  s_cmp_eq_u32 s48, 0
  s_cbranch_scc1 .Lqwm_dense_hdr

  ; MoE: task_base = tasks32_va + wg_z * 136 -> s[18:19]
  s_mul_i32    s48, s4, 136
  s_mul_hi_u32 s49, s4, 136
  s_add_u32    s18, s18, s48
  s_addc_u32   s19, s19, s49
  s_load_b64   s[46:47], s[18:19], 0x0    ; s46 = expert, s47 = count (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s47, 0
  s_cbranch_scc1 .Lqwm_exit
  s_branch .Lqwm_cb_start

.Lqwm_dense_hdr:
  s_lshl_b32   s48, s4, 5                 ; t_base = wg_z * 32
  s_cmp_ge_u32 s48, s45                   ; t_base >= n_tok
  s_cbranch_scc1 .Lqwm_exit
  s_sub_u32    s47, s45, s48
  s_min_u32    s47, s47, 32               ; count = min(32, n_tok - t_base)
  s_mov_b32    s46, 0                     ; expert = 0
  s_mov_b32    s39, 0                     ; x_nb1 = 0 for dense

.Lqwm_cb_start:
  ; Load codebook sh_cb[0..cb_size-1] as FP16 into LDS 0..2047 (pairs of F32 -> packed FP16x2)
  s_lshr_b32    s49, s28, 1               ; n_pairs = cb_size >> 1
  v_mov_b32_e32 v1, v56
.Lqwm_cb_lp:
  v_cmp_gt_u32_e32 vcc_lo, s49, v1
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm_cb_dn
  v_lshlrev_b32_e32 v2, 3, v1             ; pair_idx * 8 B
  global_load_b64   v[3:4], v2, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v3, v3, v4
  v_lshlrev_b32_e32 v2, 2, v1             ; pair_idx * 4 B in LDS
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s50
  v_add_nc_u32_e32  v1, 128, v1
  s_branch .Lqwm_cb_lp
.Lqwm_cb_dn:
  s_mov_b32 exec_lo, s50

  ; Cache sh_pairs[0..count-1] into LDS 15872..15999 (threads 0..31)
  s_and_b32    s49, s30, 1
  s_cmp_eq_u32 s49, 0
  s_cbranch_scc1 .Lqwm_dense_pairs

  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm_pairs_dn
  v_lshlrev_b32_e32 v2, 2, v56
  v_add_nc_u32_e32  v3, 8, v2
  global_load_b32   v4, v3, s[18:19]
  s_waitcnt vmcnt(0)
  ds_store_b32      v2, v4 offset:15872
  s_branch .Lqwm_pairs_dn

.Lqwm_dense_pairs:
  v_cmp_gt_u32_e32 vcc_lo, s47, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm_pairs_dn
  v_lshlrev_b32_e32 v2, 2, v56
  v_add_nc_u32_e32  v3, s48, v56
  v_lshlrev_b32_e32 v4, 8, v3
  ds_store_b32      v2, v4 offset:15872
.Lqwm_pairs_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert -> zero dst and exit
  s_cmp_ge_u32 s46, s31
  s_cbranch_scc1 .Lqwm_zero

  ; Advance p_va, s_va, i_va by expert (s46)
  s_mul_i32    s48, s46, s34
  s_mul_hi_u32 s49, s46, s34
  s_add_u32    s8,  s8,  s48
  s_addc_u32   s9,  s9,  s49
  s_mul_i32    s48, s46, s36
  s_mul_hi_u32 s49, s46, s36
  s_add_u32    s10, s10, s48
  s_addc_u32   s11, s11, s49
  s_mul_i32    s48, s46, s38
  s_mul_hi_u32 s49, s46, s38
  s_add_u32    s12, s12, s48
  s_addc_u32   s13, s13, s49

  ; Zero x_nb1 (s39) if n_x <= 1
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc1 .Lqwm_xnb_ok
  s_mov_b32    s39, 0
.Lqwm_xnb_ok:

  ; 32-row strides: s[54:55]=32*p_nb1, s[56:57]=32*s_nb1, s[58:59]=32*i_nb1
  s_lshl_b32 s54, s33, 5
  s_lshr_b32 s55, s33, 27
  s_lshl_b32 s56, s35, 5
  s_lshr_b32 s57, s35, 27
  s_lshl_b32 s58, s37, 5
  s_lshr_b32 s59, s37, 27

  ; Bit-pair reversal constants + FP16 byte-offset mask (state_mask << 1)
  s_mov_b32  s62, 0xaaaaaaaa
  s_mov_b32  s63, 0x55555555
  s_lshl_b32 s64, s29, 1

  ; Zero 16 WMMA accumulators v[0:15]
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zbuf[32];
        std::snprintf(zbuf, sizeof(zbuf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zbuf;
    }
    s += R"ASM(
  ; Coalesced loader: 128 threads = 32 rows x 4 lanes/row (4 u32 words = 64 weights/row!)
  v_lshrrev_b32_e32 v40, 2, v56           ; lr0 = tid >> 2 (0..31)
  v_and_b32_e32     v41, 3, v56           ; lk  = tid & 3  (0..3)
  v_add_nc_u32_e32  v46, s22, v40         ; n_global0 = n_base + lr0

  ; bperm_addr for w_prev from (lane - 1) & 31 -> v57
  v_and_b32_e32       v51, 31, v56
  v_subrev_nc_u32_e32 v57, 1,  v51
  v_and_b32_e32       v57, 31, v57
  v_lshlrev_b32_e32   v57, 2,  v57

  ; Row-0 pointers: p_row0 -> v[42:43], s_row0 -> v[44:45], i_row0 -> v[64:65]
  v_mul_lo_u32      v51, v46, s33
  v_mul_hi_u32      v52, v46, s33
  v_add_co_u32      v42, vcc_lo, s8, v51
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v52, vcc_lo

  v_mul_lo_u32      v51, v46, s35
  v_mul_hi_u32      v52, v46, s35
  v_add_co_u32      v44, vcc_lo, s10, v51
  v_add_co_ci_u32_e32 v45, vcc_lo, s11, v52, vcc_lo

  v_mul_lo_u32      v51, v46, s37
  v_mul_hi_u32      v52, v46, s37
  v_add_co_u32      v64, vcc_lo, s12, v51
  v_add_co_ci_u32_e32 v65, vcc_lo, s13, v52, vcc_lo

  ; LDS write offsets (stride 144 B): sh_W @ 2048 (pass 1: +4608), sh_X @ 11264
  v_mul_lo_u32      v47, v40, 144
  v_lshlrev_b32_e32 v51, 5,   v41         ; lk * 32 B (16 FP16s)
  v_add_nc_u32_e32  v47, v47, v51
  v_add_nc_u32_e32  v48, 11264, v47       ; lds_x_wr
  v_add_nc_u32_e32  v47, 2048,  v47       ; lds_w_wr

  ; Precompute x_row_ptr for token lr0 (0..31) -> v[54:55] (ONE pass covers all 32 tokens!)
  v_mov_b32_e32 v54, s16
  v_mov_b32_e32 v55, s17
  v_cmp_gt_u32_e32 vcc_lo, s47, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm_xptr_dn
  v_lshlrev_b32_e32 v51, 2, v40
  ds_load_b32       v51, v51 offset:15872
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v52, 8,   v51         ; tok
  v_and_b32_e32     v53, 255, v51         ; slot
  v_mul_lo_u32      v51, v52, s40         ; tok * x_nb2
  v_mul_hi_u32      v52, v52, s40
  v_add_co_u32      v54, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v52, vcc_lo
  v_mul_lo_u32      v51, v53, s39         ; slot * x_nb1 (0 if n_x <= 1)
  v_mul_hi_u32      v52, v53, s39
  v_add_co_u32      v54, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v52, vcc_lo
.Lqwm_xptr_dn:
  s_mov_b32 exec_lo, s50

  ; Wave WMMA read offsets: wave = tid >> 5 (0..3), col = tid & 15
  v_and_b32_e32     v51, 15, v56
  v_lshrrev_b32_e32 v52, 5,  v56
  v_lshlrev_b32_e32 v52, 4,  v52
  v_add_nc_u32_e32  v52, v52, v51
  v_mul_lo_u32      v49, v52, 144
  v_add_nc_u32_e32  v49, 2048,  v49       ; w_rd
  v_mul_lo_u32      v50, v51, 144
  v_add_nc_u32_e32  v50, 11264, v50       ; x0_rd (x1_rd is +2304)
)ASM";
    if (is_gfx12) {
        s += R"ASM(  v_bfe_u32         v51, v56, 4, 1
  v_lshlrev_b32_e32 v51, 4,   v51
  v_add_nc_u32_e32  v49, v49, v51
  v_add_nc_u32_e32  v50, v50, v51
)ASM";
    }
    s += R"ASM(

  ; --- Main QTIP R=2 WMMA loop: 4 words (64 weights) per step -> 8 WMMAs/barrier! ---
  s_mov_b32 s48, 0                        ; w0 = 0
.Lqwm_kloop:
  s_cmp_lt_u32 s48, s25
  s_cbranch_scc0 .Lqwm_store

  v_add_nc_u32_e32  v58, s48, v41         ; w = w0 + lk (n_words % 4 == 0 -> always < n_words!)
  v_lshrrev_b32_e32 v59, s26, v58         ; w >> wpg_shift
  v_lshlrev_b32_e32 v59, 1,   v59         ; grp_off_bytes (2 B/group)
  v_and_b32_e32     v60, s27, v58         ; in_grp_w = w & wpg_mask
  v_lshlrev_b32_e32 v61, 2,   v58         ; w_byte_off = w * 4
  v_lshlrev_b32_e32 v62, 6,   v58         ; x_k_off = w * 64 B (16 floats)

  ; Cur pointers for pass 0 (advanced by 32*nb1 for pass 1)
  v_add_co_u32      v66, vcc_lo, v42, v61
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v43, vcc_lo
  v_add_co_u32      v68, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v69, vcc_lo, 0, v45, vcc_lo
  v_add_co_u32      v70, vcc_lo, v64, v59
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v65, vcc_lo

  ; Issue BOTH pass 0 and pass 1 W packed+scale+init+wprev loads before ONE vmcnt(0) wait!
  v_cmp_ne_u32_e32 vcc_lo, 0, v60         ; in_grp_w != 0
  s_mov_b32        s52, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v60         ; in_grp_w == 0
  s_mov_b32        s51, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v41         ; lk == 0
  s_and_b32        s52, vcc_lo, s52       ; lk == 0 && in_grp_w != 0

  v_cmp_gt_u32_e32 vcc_lo, s24, v46
  s_mov_b32        s60, vcc_lo
  v_mov_b32_e32    v32, 0
  v_mov_b32_e32    v33, 0
  v_mov_b32_e32    v36, 0
  v_mov_b32_e32    v37, 0
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz  .Lqwm_p0_lddn
  global_load_b32  v32, v[66:67], off
  global_load_u16  v33, v[68:69], off
  s_and_saveexec_b32 s53, s51
  s_cbranch_execz  .Lqwm_p0_i_sk
  global_load_u16  v36, v[70:71], off
.Lqwm_p0_i_sk:
  s_mov_b32 exec_lo, s53
  s_and_saveexec_b32 s53, s52
  s_cbranch_execz  .Lqwm_p0_wp_sk
  v_add_co_u32        v51, vcc_lo, -4, v66
  v_add_co_ci_u32_e32 v52, vcc_lo, -1, v67, vcc_lo
  global_load_b32  v37, v[51:52], off
.Lqwm_p0_wp_sk:
  s_mov_b32 exec_lo, s53
.Lqwm_p0_lddn:
  s_mov_b32 exec_lo, s50

  v_add_co_u32      v75, vcc_lo, s54, v66
  v_add_co_ci_u32_e32 v76, vcc_lo, s55, v67, vcc_lo
  v_add_co_u32      v77, vcc_lo, s56, v68
  v_add_co_ci_u32_e32 v78, vcc_lo, s57, v69, vcc_lo
  v_add_co_u32      v70, vcc_lo, s58, v70
  v_add_co_ci_u32_e32 v71, vcc_lo, s59, v71, vcc_lo
  v_add_nc_u32_e32  v51, 32, v46
  v_cmp_gt_u32_e32  vcc_lo, s24, v51
  s_mov_b32         s61, vcc_lo
  v_mov_b32_e32     v72, 0
  v_mov_b32_e32     v73, 0
  v_mov_b32_e32     v38, 0
  v_mov_b32_e32     v79, 0
  s_and_saveexec_b32 s50, s61
  s_cbranch_execz   .Lqwm_p1_lddn
  global_load_b32   v72, v[75:76], off
  global_load_u16   v73, v[77:78], off
  s_and_saveexec_b32 s53, s51
  s_cbranch_execz   .Lqwm_p1_i_sk
  global_load_u16   v38, v[70:71], off
.Lqwm_p1_i_sk:
  s_mov_b32 exec_lo, s53
  s_and_saveexec_b32 s53, s52
  s_cbranch_execz   .Lqwm_p1_wp_sk
  v_add_co_u32        v51, vcc_lo, -4, v75
  v_add_co_ci_u32_e32 v52, vcc_lo, -1, v76, vcc_lo
  global_load_b32   v79, v[51:52], off
.Lqwm_p1_wp_sk:
  s_mov_b32 exec_lo, s53
.Lqwm_p1_lddn:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  ; Bit-pair reverse v32 (pass 0) and v72 (pass 1) in place
  v_bfrev_b32_e32   v32, v32
  v_and_b32_e32     v51, s62, v32
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v32, s63, v32
  v_lshl_or_b32     v32, v32, 1, v51

  v_bfrev_b32_e32   v72, v72
  v_and_b32_e32     v51, s62, v72
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v72, s63, v72
  v_lshl_or_b32     v72, v72, 1, v51

  ; Cross-lane bpermute delivers ready-to-use r_prev into v34/v74 for lk=1..3
  ds_bpermute_b32   v34, v57, v32
  ds_bpermute_b32   v74, v57, v72
  s_waitcnt lgkmcnt(0)

  ; For lk==0 && in_grp_w!=0: bit-pair reverse hoisted w_prev (v37/v79) -> v34/v74
  s_and_saveexec_b32 s50, s52
  s_cbranch_execz   .Lqwm_wp_rev_dn
  v_bfrev_b32_e32   v34, v37
  v_and_b32_e32     v51, s62, v34
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v34, s63, v34
  v_lshl_or_b32     v34, v34, 1, v51
  v_bfrev_b32_e32   v74, v79
  v_and_b32_e32     v51, s62, v74
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v74, s63, v74
  v_lshl_or_b32     v74, v74, 1, v51
.Lqwm_wp_rev_dn:
  s_mov_b32 exec_lo, s50

  ; For in_grp_w==0: use init_state (v36/v38) directly as r_prev in v34/v74
  s_and_saveexec_b32 s50, s51
  v_and_b32_e32     v34, s29, v36
  v_and_b32_e32     v74, s29, v38
  s_mov_b32 exec_lo, s50
)ASM";
    for (int p = 0; p < 2; ++p) {
        const std::string plbl = ".Lqwm_p" + std::to_string(p);
        const int vw   = (p == 0) ? 32 : 72;
        const int vsc  = (p == 0) ? 33 : 73;
        const int vwp  = (p == 0) ? 34 : 74;
        const int smsk = (p == 0) ? 60 : 61;
        static const int kH0[8] = { 16, 17, 18, 19, 20, 21, 22, 23 };
        static const int kH1[8] = { 24, 25, 26, 27, 36, 37, 38, 39 };
        auto emit_wm_addr = [&](int dst_v, int k) {
            char step[160];
            if (k <= 3) {
                std::snprintf(step, sizeof(step),
                    "  v_alignbit_b32    v%d, v%d, v%d, %d\n"
                    "  v_and_b32_e32     v%d, s64, v%d\n",
                    dst_v, vwp, vw, 29 - k * 2, dst_v, dst_v);
            } else if (k <= 14) {
                std::snprintf(step, sizeof(step),
                    "  v_lshrrev_b32_e32 v%d, %d, v%d\n"
                    "  v_and_b32_e32     v%d, s64, v%d\n",
                    dst_v, 29 - k * 2, vw, dst_v, dst_v);
            } else {
                std::snprintf(step, sizeof(step),
                    "  v_lshlrev_b32_e32 v%d, 1, v%d\n"
                    "  v_and_b32_e32     v%d, s64, v%d\n",
                    dst_v, vw, dst_v, dst_v);
            }
            s += step;
        };
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf),
            "  v_mov_b32_e32    v28, 0\n  v_mov_b32_e32    v29, 0\n  v_mov_b32_e32    v30, 0\n  v_mov_b32_e32    v31, 0\n"
            "  v_mov_b32_e32    v16, 0\n  v_mov_b32_e32    v17, 0\n  v_mov_b32_e32    v18, 0\n  v_mov_b32_e32    v19, 0\n"
            "  s_and_saveexec_b32 s50, s%d\n"
            "  s_cbranch_execz  %s_st\n"
            "  v_pack_b32_f16   v66, v%d, v%d\n",
            smsk, plbl.c_str(), vsc, vsc);
        s += pbuf;
        for (int k = 0; k < 8; ++k) emit_wm_addr(kH0[k], k);
        for (int k = 0; k < 8; ++k) {
            char ld[64];
            std::snprintf(ld, sizeof(ld), "  ds_load_u16       v%d, v%d\n", kH0[k], kH0[k]);
            s += ld;
        }
        for (int k = 0; k < 8; ++k) emit_wm_addr(kH1[k], 8 + k);
        for (int k = 0; k < 8; ++k) {
            char ld[64];
            std::snprintf(ld, sizeof(ld), "  ds_load_u16       v%d, v%d\n", kH1[k], kH1[k]);
            s += ld;
        }
        s += "  s_waitcnt lgkmcnt(8)\n"
             "  v_pack_b32_f16    v28, v16, v17\n"
             "  v_pack_b32_f16    v29, v18, v19\n"
             "  v_pack_b32_f16    v30, v20, v21\n"
             "  v_pack_b32_f16    v31, v22, v23\n"
             "  v_pk_mul_f16      v28, v28, v66\n"
             "  v_pk_mul_f16      v29, v29, v66\n"
             "  v_pk_mul_f16      v30, v30, v66\n"
             "  v_pk_mul_f16      v31, v31, v66\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_pack_b32_f16    v16, v24, v25\n"
             "  v_pack_b32_f16    v17, v26, v27\n"
             "  v_pack_b32_f16    v18, v36, v37\n"
             "  v_pack_b32_f16    v19, v38, v39\n"
             "  v_pk_mul_f16      v16, v16, v66\n"
             "  v_pk_mul_f16      v17, v17, v66\n"
             "  v_pk_mul_f16      v18, v18, v66\n"
             "  v_pk_mul_f16      v19, v19, v66\n";
        char st[256];
        std::snprintf(st, sizeof(st),
            "%s_st:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  ds_store_b128 v47, v[28:31] offset:%d\n"
            "  ds_store_b128 v47, v[16:19] offset:%d\n",
            plbl.c_str(), p * 4608, p * 4608 + 16);
        s += st;
    }
    s += R"ASM(
  ; ONE pass X load: 32 tokens x 64 F32 -> FP16 in sh_X (4x b128 in flight per lane!)
  v_cmp_gt_u32_e32  vcc_lo, s47, v40
  s_mov_b32         s60, vcc_lo
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz .Lqwm_x_sk
  v_add_co_u32      v66, vcc_lo, v54, v62
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v55, vcc_lo
  global_load_b128  v[16:19], v[66:67], off
  global_load_b128  v[20:23], v[66:67], off offset:16
  global_load_b128  v[24:27], v[66:67], off offset:32
  global_load_b128  v[28:31], v[66:67], off offset:48
.Lqwm_x_sk:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s50, s60
  v_cvt_pkrtz_f16_f32_e32 v32, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v33, v18, v19
  v_cvt_pkrtz_f16_f32_e32 v34, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v35, v22, v23
  v_cvt_pkrtz_f16_f32_e32 v36, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v37, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v38, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v39, v30, v31
  s_mov_b32 exec_lo, s50
  ds_store_b128 v48, v[32:35] offset:0
  ds_store_b128 v48, v[36:39] offset:16

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        const int off0 = kk * 32;
        const int off1 = off0 + 16;
        const int x1_0 = 2304 + off0;
        const int x1_1 = 2304 + off1;
        char wbuf[768];
        if (is_gfx12) {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v49 offset:%d\n"
                "  ds_load_b128 v[24:27], v50 offset:%d\n"
                "  s_cmp_gt_u32 s47, 16\n"
                "  s_cbranch_scc0 .Lqwm_kk16_%d\n"
                "  ds_load_b128 v[32:35], v50 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[16:19], v[8:15]\n"
                "  s_branch .Lqwm_kk%d\n"
                ".Lqwm_kk16_%d:\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                ".Lqwm_kk%d:\n",
                off0, off0, kk, x1_0, kk, kk, kk);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v49 offset:%d\n"
                "  ds_load_b128 v[20:23], v49 offset:%d\n"
                "  ds_load_b128 v[24:27], v50 offset:%d\n"
                "  ds_load_b128 v[28:31], v50 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n"
                "  s_cmp_gt_u32 s47, 16\n"
                "  s_cbranch_scc0 .Lqwm_kk%d\n"
                "  ds_load_b128 v[24:27], v50 offset:%d\n"
                "  ds_load_b128 v[28:31], v50 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:31], v[16:23], v[8:15]\n"
                ".Lqwm_kk%d:\n",
                off0, off1, off0, off1, kk, x1_0, x1_1, kk);
        }
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s48, s48, 4
  s_branch .Lqwm_kloop

.Lqwm_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s22, v40         ; n_out
  v_bfe_u32         v41, v56, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(

  v_cmp_gt_u32_e32 vcc_lo, s24, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm_exit
  v_lshlrev_b32_e32 v42, 2, v40

  ; Optional SpQR CSR setup (flags & 4)
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  s_and_b32     s55, s30, 4
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Lqwm_no_csr_init
  s_load_b128   s[8:11],  s[0:1], 0x90    ; rp_va, ci_va
  s_load_b64    s[12:13], s[0:1], 0xa0    ; cv_va
  s_and_b32     s56, s30, 8               ; csr_f16
  s_mul_i32     s57, s46, s24             ; e * d_out
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32  v43, s57, v40
  v_lshlrev_b32_e32 v43, 2,   v43
  global_load_b64   v[52:53], v43, s[8:9]
  s_waitcnt vmcnt(0)
.Lqwm_no_csr_init:
  ; Optional lb.bias preload (flags & 16, bit 5 = f16) into v57
  v_mov_b32_e32 v57, 0
  s_and_b32     s58, s30, 16
  s_cmp_eq_u32  s58, 0
  s_cbranch_scc1 .Lqwm_no_bias_init
  s_load_b64    s[14:15], s[0:1], 0xa8    ; bias_va
  s_load_b32    s58,      s[0:1], 0xb0    ; bias_nb1
  s_and_b32     s59,      s30,    32      ; bias_f16
  s_waitcnt lgkmcnt(0)
  s_mul_i32     s60, s46, s58
  s_mul_hi_u32  s61, s46, s58
  s_add_u32     s14, s14, s60
  s_addc_u32    s15, s15, s61
  s_cmp_eq_u32  s59, 0
  s_cbranch_scc1 .Lqwm_bias_f32
  v_lshlrev_b32_e32 v43, 1, v40
  global_load_u16   v57, v43, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v57, v57
  s_branch .Lqwm_no_bias_init
.Lqwm_bias_f32:
  global_load_b32   v57, v42, s[14:15]
  s_waitcnt vmcnt(0)
.Lqwm_no_bias_init:
)ASM";
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            s += "  s_cmp_le_u32 s47, 16\n  s_cbranch_scc1 .Lqwm_exit\n";
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = is_gfx12 ? (h * 16 + r) : (h * 16 + r * 2);
            char sbuf[4096];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lqwm_st_sk_%d\n"
                "  v_lshlrev_b32_e32 v44, 2, v43\n"
                "  ds_load_b32      v44, v44 offset:15872\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_lshrrev_b32_e32 v45, 8, v44\n"
                "  v_and_b32_e32     v46, 255, v44\n"
                "  s_cmp_eq_u32 s55, 0\n"
                "  s_cbranch_scc1 .Lqwm_st_nocsr_%d\n"
                "  v_cmp_lt_u32_e32 vcc_lo, v52, v53\n"
                "  s_and_saveexec_b32 s52, vcc_lo\n"
                "  s_cbranch_execz .Lqwm_st_csrdn_%d\n"
                "  v_mul_lo_u32      v47, v45, s40\n"
                "  v_mul_hi_u32      v48, v45, s40\n"
                "  v_add_co_u32      v54, vcc_lo, s16, v47\n"
                "  v_add_co_ci_u32_e32 v55, vcc_lo, s17, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s39\n"
                "  v_mul_hi_u32      v48, v46, s39\n"
                "  v_add_co_u32      v54, vcc_lo, v54, v47\n"
                "  v_add_co_ci_u32_e32 v55, vcc_lo, v55, v48, vcc_lo\n"
                "  v_mov_b32_e32     v58, v52\n"
                ".Lqwm_csrlp_%d:\n"
                "  v_cmp_lt_u32_e32  vcc_lo, v58, v53\n"
                "  s_and_saveexec_b32 s53, vcc_lo\n"
                "  s_cbranch_execz   .Lqwm_csrbr_%d\n"
                "  v_lshlrev_b32_e32 v59, 2, v58\n"
                "  global_load_b32   v60, v59, s[10:11]\n"
                "  s_cmp_eq_u32      s56, 0\n"
                "  s_cbranch_scc1    .Lqwm_csrf32_%d\n"
                "  v_lshlrev_b32_e32 v61, 1, v58\n"
                "  global_load_u16   v62, v61, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cvt_f32_f16_e32 v62, v62\n"
                "  s_branch          .Lqwm_csrx_%d\n"
                ".Lqwm_csrf32_%d:\n"
                "  global_load_b32   v62, v59, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                ".Lqwm_csrx_%d:\n"
                "  v_lshlrev_b32_e32 v60, 2, v60\n"
                "  v_add_co_u32      v47, vcc_lo, v54, v60\n"
                "  v_add_co_ci_u32_e32 v48, vcc_lo, 0, v55, vcc_lo\n"
                "  global_load_b32   v63, v[47:48], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32    v%d, v62, v63\n"
                "  v_add_nc_u32_e32  v58, 1, v58\n"
                "  s_mov_b32         exec_lo, s53\n"
                "  s_branch          .Lqwm_csrlp_%d\n"
                ".Lqwm_csrbr_%d:\n"
                "  s_mov_b32         exec_lo, s53\n"
                ".Lqwm_st_csrdn_%d:\n"
                "  s_mov_b32         exec_lo, s52\n"
                ".Lqwm_st_nocsr_%d:\n"
                "  v_add_f32_e32     v%d, v%d, v57\n"
                "  v_mul_lo_u32      v47, v45, s44\n"
                "  v_mul_hi_u32      v48, v45, s44\n"
                "  v_add_co_u32      v49, vcc_lo, s20, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s21, v48, vcc_lo\n"
                "  v_mul_lo_u32      v47, v46, s43\n"
                "  v_mul_hi_u32      v48, v46, s43\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_store_b32  v[49:50], v%d, off\n"
                ".Lqwm_st_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(  s_endpgm

.Lqwm_zero:
  v_cmp_gt_u32_e32 vcc_lo, 64, v56
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm_exit
  v_add_nc_u32_e32 v40, s22, v56
  v_cmp_gt_u32_e32 vcc_lo, s24, v40
  s_and_saveexec_b32 s51, vcc_lo
  s_cbranch_execz .Lqwm_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s48, 0
.Lqwm_zloop:
  s_cmp_lt_u32 s48, s47
  s_cbranch_scc0 .Lqwm_exit
  s_lshl_b32    s49, s48, 2
  v_mov_b32_e32 v44, s49
  ds_load_b32   v44, v44 offset:15872
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s44
  v_mul_hi_u32      v48, v45, s44
  v_add_co_u32      v49, vcc_lo, s20, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s21, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s43
  v_mul_hi_u32      v48, v46, s43
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s48, s48, 1
  s_branch .Lqwm_zloop

.Lqwm_exit:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // flute_lut_mul_mat_wmma_m64: GFX12-only 64x64x64 dense FLUTE 4-bit WMMA GEMM!
    //   Cuts weight reads and LUT dequant passes in HALF for n_tok >= 33.
    //   LDS = 19,456 B (3 WGs/CU on GFX12):
    //     0..1023:      sh_lut[256]   (1,024 B packed FP16x2)
    //     1024..10239:  sh_W[64][72]  (9,216 B, stride 144 B)
    //     10240..19455: sh_X[64][72]  (9,216 B, stride 144 B: X0..X3 @ +0,+2304,+4608,+6912)
    //   grid = { ceil(d_out/64), 1, ceil(n_tok/64) }, wg = { 128, 1, 1 }.
    // =========================================================================
    if (!is_gfx12) {
        s += "\n.kernel flute_lut_mul_mat_wmma_m16\n  .workgroup_id x y z\n  .vgprs 4\n  .sgprs 16\n  .kernarg_size 168\n  .max_workgroup_size 64\n  .arg by_value 0 168\n  s_endpgm\n.end_kernel\n";
        s += "\n.kernel flute_lut_mul_mat_wmma_m64\n  .workgroup_id x y z\n  .vgprs 4\n  .sgprs 16\n  .kernarg_size 168\n  .max_workgroup_size 128\n  .arg by_value 0 168\n  s_endpgm\n.end_kernel\n";
        s += "\n.kernel qtip_mul_mat_r2_wmma_m16\n  .workgroup_id x y z\n  .vgprs 4\n  .sgprs 16\n  .kernarg_size 184\n  .max_workgroup_size 64\n  .arg by_value 0 184\n  s_endpgm\n.end_kernel\n";
        s += "\n.kernel qtip_mul_mat_r2_wmma_m64\n  .workgroup_id x y z\n  .vgprs 4\n  .sgprs 16\n  .kernarg_size 184\n  .max_workgroup_size 128\n  .arg by_value 0 184\n  s_endpgm\n.end_kernel\n";
        return;
    }

    // =========================================================================
    // flute_lut_mul_mat_wmma_m16: GFX12-only 2-wave 32x16x64 dense FLUTE 4-bit WMMA
    //   High-occupancy small-M GEMM for speculative verify (n_tok = 4..16).
    //   LDS = 7,936 B (8 WGs/CU on GFX12):
    //     0..1023:     sh_lut[256]  (1,024 B packed FP16x2)
    //     1024..5631:  sh_W[32][72] (4,608 B, stride 144 B)
    //     5632..7935:  sh_X[16][72] (2,304 B, stride 144 B)
    //   grid = { ceil(d_out/32), 1, ceil(n_tok/16) }, wg = { 64, 1, 1 }.
    // =========================================================================
    s += R"ASM(
.kernel flute_lut_mul_mat_wmma_m16
  .workgroup_id x y z
  .vgprs 80
  .sgprs 68
  .lds 7936
  .kernarg_size 168
  .max_workgroup_size 64
  .arg by_value 0 168

  v_mov_b32_e32 v56, v0                   ; save tid (0..63)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; lut_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; tasks_va, l1_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; z_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_out, n_words, wpg_shift, flags
  s_load_b128 s[28:31], s[0:1], 0x50      ; rank, n_used, n_expert, n_tok
  s_load_b128 s[32:35], s[0:1], 0x60      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; l1_nb1, l1_nb2, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s44, s2, 5                 ; n_base = wg_x * 32
  s_cmp_ge_u32 s44, s24
  s_cbranch_scc1 .Lfwm16_exit

  s_lshl_b32   s46, s4, 4                 ; t_base = wg_z * 16
  s_cmp_ge_u32 s46, s31
  s_cbranch_scc1 .Lfwm16_exit
  s_sub_u32    s45, s31, s46
  s_min_u32    s45, s45, 16               ; count = min(16, n_tok - t_base)

  ; Load 512 F32 LUT (64 threads x 32 B) and pack into 1024 B FP16x2 sh_lut[0..1023]
  v_lshlrev_b32_e32 v1, 5, v56
  global_load_b128  v[40:43], v1, s[12:13]
  global_load_b128  v[44:47], v1, s[12:13] offset:16
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v40, v40, v41
  v_cvt_pkrtz_f16_f32_e32 v41, v42, v43
  v_cvt_pkrtz_f16_f32_e32 v42, v44, v45
  v_cvt_pkrtz_f16_f32_e32 v43, v46, v47
  v_lshlrev_b32_e32 v1, 4, v56
  ds_store_b128 v1, v[40:43]
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 8-row strides: s[54:55]=8*p_nb1, s[56:57]=8*s_nb1, s[64:65]=8*x_nb2
  s_lshl_b32 s54, s32, 3
  s_lshr_b32 s55, s32, 29
  s_lshl_b32 s56, s34, 3
  s_lshr_b32 s57, s34, 29
  s_lshl_b32 s64, s37, 3
  s_lshr_b32 s65, s37, 29
)ASM";
    for (int i = 0; i < 8; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced loader: 64 threads = 8 rows x 8 lanes/row (8 u32 words = 64 weights/row)
  v_lshrrev_b32_e32 v40, 3, v56           ; lr0 = tid >> 3 (0..7)
  v_and_b32_e32     v41, 7, v56           ; lk  = tid & 7  (0..7)
  v_add_nc_u32_e32  v46, s44, v40         ; n_global0 = n_base + lr0

  ; p_row0 -> v[42:43], s_row0 -> v[44:45]
  v_mul_lo_u32      v51, v46, s32
  v_mul_hi_u32      v52, v46, s32
  v_add_co_u32      v42, vcc_lo, s8, v51
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v52, vcc_lo
  v_mul_lo_u32      v51, v46, s34
  v_mul_hi_u32      v52, v46, s34
  v_add_co_u32      v44, vcc_lo, s10, v51
  v_add_co_ci_u32_e32 v45, vcc_lo, s11, v52, vcc_lo

  ; x_row0 = x_va + (t_base + lr0) * x_nb2 -> v[54:55], x_row1 = x_row0 + 8*x_nb2 -> v[64:65]
  v_add_nc_u32_e32  v51, s46, v40
  v_mul_lo_u32      v52, v51, s37
  v_mul_hi_u32      v53, v51, s37
  v_add_co_u32      v54, vcc_lo, s14, v52
  v_add_co_ci_u32_e32 v55, vcc_lo, s15, v53, vcc_lo
  v_add_co_u32      v64, vcc_lo, s64, v54
  v_add_co_ci_u32_e32 v65, vcc_lo, s65, v55, vcc_lo

  ; LDS write offsets (stride 144 B): sh_W @ 1024, sh_X @ 5632
  v_mul_lo_u32      v47, v40, 144
  v_lshlrev_b32_e32 v51, 4,   v41
  v_add_nc_u32_e32  v47, v47, v51
  v_add_nc_u32_e32  v48, 5632, v47        ; lds_x_wr (pass 0: +0, pass 1: +1152)
  v_add_nc_u32_e32  v47, 1024, v47        ; lds_w_wr (pass p: +p*1152)

  ; GFX12 Wave WMMA read offsets: wave = tid >> 5 (0..1), col = tid & 15, half = (tid >> 4) & 1
  v_and_b32_e32     v51, 15, v56
  v_lshrrev_b32_e32 v52, 5,  v56
  v_lshlrev_b32_e32 v52, 4,  v52
  v_add_nc_u32_e32  v52, v52, v51
  v_mul_lo_u32      v49, v52, 144
  v_add_nc_u32_e32  v49, 1024, v49        ; w_rd
  v_mul_lo_u32      v50, v51, 144
  v_add_nc_u32_e32  v50, 5632, v50        ; x_rd
  v_bfe_u32         v51, v56, 4, 1
  v_lshlrev_b32_e32 v51, 4,   v51
  v_add_nc_u32_e32  v49, v49, v51
  v_add_nc_u32_e32  v50, v50, v51

  ; --- Main FLUTE4B 32x16x64 WMMA loop: 8 words (64 elems) -> 4 WMMAs/barrier ---
  s_mov_b32 s48, 0                        ; w0 = 0
.Lfwm16_kloop:
  s_cmp_lt_u32 s48, s25
  s_cbranch_scc0 .Lfwm16_svdq

  v_add_nc_u32_e32  v58, s48, v41         ; w = w0 + lk
  v_cmp_gt_u32_e32  vcc_lo, s25, v58
  s_mov_b32         s58, vcc_lo           ; w_valid

  v_lshlrev_b32_e32 v51, 2, v58
  v_add_co_u32      v66, vcc_lo, v42, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v43, vcc_lo
  v_lshrrev_b32_e32 v52, s26, v58
  v_lshlrev_b32_e32 v52, 1,   v52
  v_add_co_u32      v68, vcc_lo, v44, v52
  v_add_co_ci_u32_e32 v69, vcc_lo, 0, v45, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        char lbuf[512];
        std::snprintf(lbuf, sizeof(lbuf),
            "  v_add_nc_u32_e32 v53, %d, v46\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v53\n"
            "  s_and_b32 s%d, vcc_lo, s58\n"
            "  s_and_saveexec_b32 s50, s%d\n"
            "  s_cbranch_execz .Lfwm16_wld_%d\n"
            "  global_load_b32 v%d, v[66:67], off\n"
            "  global_load_u16 v%d, v[68:69], off\n"
            ".Lfwm16_wld_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            p * 8, 59 + p, 59 + p, p, 32 + p, 36 + p, p);
        s += lbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v66, vcc_lo, s54, v66\n"
                 "  v_add_co_ci_u32_e32 v67, vcc_lo, s55, v67, vcc_lo\n"
                 "  v_add_co_u32 v68, vcc_lo, s56, v68\n"
                 "  v_add_co_ci_u32_e32 v69, vcc_lo, s57, v69, vcc_lo\n";
        }
    }
    s += R"ASM(  s_waitcnt vmcnt(0)

  ; Overlap X0 + X1 loads (tokens 0..15) with 4-pass FP16 LUT dequant
  v_lshlrev_b32_e32 v51, 5, v58           ; w * 32 bytes (8 floats)
  v_cmp_gt_u32_e32  vcc_lo, s45, v40
  s_and_b32         s52, vcc_lo, s58
  s_and_saveexec_b32 s50, s52
  s_cbranch_execz .Lfwm16_x0_sk
  v_add_co_u32      v66, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v55, vcc_lo
  global_load_b128  v[60:63], v[66:67], off
  global_load_b128  v[72:75], v[66:67], off offset:16
.Lfwm16_x0_sk:
  s_mov_b32 exec_lo, s50

  s_mov_b32 s53, 0
  s_cmp_gt_u32 s45, 8
  s_cbranch_scc0 .Lfwm16_x1_sk
  v_add_nc_u32_e32  v53, 8, v40
  v_cmp_gt_u32_e32  vcc_lo, s45, v53
  s_and_b32         s53, vcc_lo, s58
  s_and_saveexec_b32 s50, s53
  s_cbranch_execz .Lfwm16_x1_sk
  v_add_co_u32      v66, vcc_lo, v64, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo
  global_load_b128  v[68:71], v[66:67], off
  global_load_b128  v[76:79], v[66:67], off offset:16
.Lfwm16_x1_sk:
  s_mov_b32 exec_lo, s50
)ASM";
    for (int p = 0; p < 4; ++p) {
        char dbuf[1024];
        std::snprintf(dbuf, sizeof(dbuf),
            "  v_mov_b32_e32 v28, 0\n"
            "  v_mov_b32_e32 v29, 0\n"
            "  v_mov_b32_e32 v30, 0\n"
            "  v_mov_b32_e32 v31, 0\n"
            "  s_and_saveexec_b32 s50, s%d\n"
            "  s_cbranch_execz .Lfwm16_wdq_%d\n"
            "  v_and_b32_e32     v24, 0xff, v%d\n"
            "  v_bfe_u32         v25, v%d, 8,  8\n"
            "  v_bfe_u32         v26, v%d, 16, 8\n"
            "  v_lshrrev_b32_e32 v27, 24,  v%d\n"
            "  v_lshlrev_b32_e32 v24, 2,   v24\n"
            "  v_lshlrev_b32_e32 v25, 2,   v25\n"
            "  v_lshlrev_b32_e32 v26, 2,   v26\n"
            "  v_lshlrev_b32_e32 v27, 2,   v27\n"
            "  ds_load_b32       v28, v24\n"
            "  ds_load_b32       v29, v25\n"
            "  ds_load_b32       v30, v26\n"
            "  ds_load_b32       v31, v27\n"
            "  v_pack_b32_f16    v57, v%d, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_pk_mul_f16      v28, v28, v57\n"
            "  v_pk_mul_f16      v29, v29, v57\n"
            "  v_pk_mul_f16      v30, v30, v57\n"
            "  v_pk_mul_f16      v31, v31, v57\n"
            ".Lfwm16_wdq_%d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  ds_store_b128 v47, v[28:31] offset:%d\n",
            59 + p, p, 32 + p, 32 + p, 32 + p, 32 + p, 36 + p, 36 + p, p, p * 1152);
        s += dbuf;
    }
    s += R"ASM(  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  s_and_saveexec_b32 s50, s52
  v_cvt_pkrtz_f16_f32_e32 v32, v60, v61
  v_cvt_pkrtz_f16_f32_e32 v33, v62, v63
  v_cvt_pkrtz_f16_f32_e32 v34, v72, v73
  v_cvt_pkrtz_f16_f32_e32 v35, v74, v75
  s_mov_b32 exec_lo, s50
  ds_store_b128 v48, v[32:35] offset:0

  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s50, s53
  v_cvt_pkrtz_f16_f32_e32 v36, v68, v69
  v_cvt_pkrtz_f16_f32_e32 v37, v70, v71
  v_cvt_pkrtz_f16_f32_e32 v38, v76, v77
  v_cvt_pkrtz_f16_f32_e32 v39, v78, v79
  s_mov_b32 exec_lo, s50
  ds_store_b128 v48, v[36:39] offset:1152

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        const int off = kk * 32;
        char wbuf[256];
        std::snprintf(wbuf, sizeof(wbuf),
            "  ds_load_b128 v[16:19], v49 offset:%d\n"
            "  ds_load_b128 v[24:27], v50 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n",
            off, off);
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s48, s48, 8
  s_branch .Lfwm16_kloop

.Lfwm16_svdq:
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lfwm16_store

  ; SVDQ low-rank branch: L1 [rank, d_out] F16, Z [rank, n_tok] F32
  s_lshl_b32 s54, s40, 3                  ; 8 * l1_nb1
  s_lshr_b32 s55, s40, 29
  s_lshl_b32 s64, s28, 5                  ; 8 * (rank * 4) = 32 * rank
  s_lshr_b32 s65, s28, 27
  v_mul_lo_u32      v51, v46, s40
  v_mul_hi_u32      v52, v46, s40
  v_add_co_u32      v42, vcc_lo, s18, v51
  v_add_co_ci_u32_e32 v43, vcc_lo, s19, v52, vcc_lo

  s_lshl_b32        s56, s28, 2           ; rank * 4
  v_add_nc_u32_e32  v51, s46, v40
  v_mul_lo_u32      v52, v51, s56
  v_mul_hi_u32      v53, v51, s56
  v_add_co_u32      v54, vcc_lo, s20, v52
  v_add_co_ci_u32_e32 v55, vcc_lo, s21, v53, vcc_lo
  v_add_co_u32      v64, vcc_lo, s64, v54
  v_add_co_ci_u32_e32 v65, vcc_lo, s65, v55, vcc_lo

  v_lshlrev_b32_e32 v72, 3, v41           ; lk * 8
  s_mov_b32 s48, 0
.Lfwm16_rloop:
  s_cmp_lt_u32 s48, s28
  s_cbranch_scc0 .Lfwm16_store
  v_add_nc_u32_e32  v58, s48, v72
  s_add_u32         s52, s48, 16
  s_min_u32         s52, s52, s28
  v_cmp_gt_u32_e32  vcc_lo, s52, v58
  s_mov_b32         s58, vcc_lo           ; r_valid (lk in 0..1)

  v_lshlrev_b32_e32 v51, 1, v58
  v_add_co_u32      v66, vcc_lo, v42, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v43, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        const int vr = 24 + p * 4;
        char rbuf[512];
        std::snprintf(rbuf, sizeof(rbuf),
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v53, %d, v46\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v53\n"
            "  s_and_b32 s59, vcc_lo, s58\n"
            "  s_and_saveexec_b32 s50, s59\n"
            "  s_cbranch_execz .Lfwm16_l1_%d\n"
            "  global_load_b128 v[%d:%d], v[66:67], off\n"
            ".Lfwm16_l1_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            vr, vr + 1, vr + 2, vr + 3, p * 8, p, vr, vr + 3, p);
        s += rbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v66, vcc_lo, s54, v66\n"
                 "  v_add_co_ci_u32_e32 v67, vcc_lo, s55, v67, vcc_lo\n";
        }
    }
    s += R"ASM(  s_waitcnt vmcnt(0)
  s_and_saveexec_b32 s50, s58
  ds_store_b128 v47, v[24:27] offset:0
  ds_store_b128 v47, v[28:31] offset:1152
  ds_store_b128 v47, v[32:35] offset:2304
  ds_store_b128 v47, v[36:39] offset:3456
  s_mov_b32 exec_lo, s50

  v_lshlrev_b32_e32 v51, 2, v58           ; r_elem * 4
  v_cmp_gt_u32_e32  vcc_lo, s45, v40
  s_and_b32         s59, vcc_lo, s58
  s_and_saveexec_b32 s50, s59
  s_cbranch_execz .Lfwm16_z0_sk
  v_add_co_u32      v66, vcc_lo, v54, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v55, vcc_lo
  global_load_b128  v[16:19], v[66:67], off
  global_load_b128  v[20:23], v[66:67], off offset:16
.Lfwm16_z0_sk:
  s_mov_b32 exec_lo, s50

  v_add_nc_u32_e32  v53, 8, v40
  v_cmp_gt_u32_e32  vcc_lo, s45, v53
  s_and_b32         s60, vcc_lo, s58
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz .Lfwm16_z1_sk
  v_add_co_u32      v66, vcc_lo, v64, v51
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v65, vcc_lo
  global_load_b128  v[24:27], v[66:67], off
  global_load_b128  v[28:31], v[66:67], off offset:16
.Lfwm16_z1_sk:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  s_and_saveexec_b32 s50, s59
  v_cvt_pkrtz_f16_f32_e32 v32, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v33, v18, v19
  v_cvt_pkrtz_f16_f32_e32 v34, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v35, v22, v23
  s_mov_b32 exec_lo, s50
  s_and_saveexec_b32 s50, s58
  ds_store_b128 v48, v[32:35] offset:0
  s_mov_b32 exec_lo, s50

  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s50, s60
  v_cvt_pkrtz_f16_f32_e32 v36, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v37, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v38, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v39, v30, v31
  s_mov_b32 exec_lo, s50
  s_and_saveexec_b32 s50, s58
  ds_store_b128 v48, v[36:39] offset:1152
  s_mov_b32 exec_lo, s50

  s_waitcnt lgkmcnt(0)
  s_barrier

  ds_load_b128 v[16:19], v49 offset:0
  ds_load_b128 v[24:27], v50 offset:0
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]
  s_barrier
  s_add_u32 s48, s48, 16
  s_branch .Lfwm16_rloop

.Lfwm16_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s44, v40         ; n_out
  v_bfe_u32         v41, v56, 4, 1
  v_lshlrev_b32_e32 v41, 3,   v41         ; half * 8

  v_cmp_gt_u32_e32 vcc_lo, s24, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm16_exit
  v_lshlrev_b32_e32 v42, 2, v40

  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  s_and_b32     s55, s27, 4
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Lfwm16_no_csr_init
  s_load_b128   s[8:11],  s[0:1], 0x90
  s_load_b64    s[12:13], s[0:1], 0xa0
  s_and_b32     s56, s27, 8
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v43, 2, v40
  global_load_b64   v[52:53], v43, s[8:9]
  s_waitcnt vmcnt(0)
.Lfwm16_no_csr_init:
)ASM";
    for (int r = 0; r < 8; ++r) {
        char sbuf[4096];
        std::snprintf(sbuf, sizeof(sbuf),
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s45, v43\n"
            "  s_and_saveexec_b32 s51, vcc_lo\n"
            "  s_cbranch_execz .Lfwm16_sk_%d\n"
            "  v_add_nc_u32_e32 v45, s46, v43\n"
            "  s_cmp_eq_u32 s55, 0\n"
            "  s_cbranch_scc1 .Lfwm16_nc_%d\n"
            "  v_cmp_lt_u32_e32 vcc_lo, v52, v53\n"
            "  s_and_saveexec_b32 s52, vcc_lo\n"
            "  s_cbranch_execz .Lfwm16_cd_%d\n"
            "  v_mul_lo_u32      v47, v45, s37\n"
            "  v_mul_hi_u32      v48, v45, s37\n"
            "  v_add_co_u32      v54, vcc_lo, s14, v47\n"
            "  v_add_co_ci_u32_e32 v55, vcc_lo, s15, v48, vcc_lo\n"
            "  v_mov_b32_e32     v58, v52\n"
            ".Lfwm16_cl_%d:\n"
            "  v_cmp_lt_u32_e32  vcc_lo, v58, v53\n"
            "  s_and_saveexec_b32 s53, vcc_lo\n"
            "  s_cbranch_execz   .Lfwm16_cb_%d\n"
            "  v_lshlrev_b32_e32 v59, 2, v58\n"
            "  global_load_b32   v60, v59, s[10:11]\n"
            "  s_cmp_eq_u32      s56, 0\n"
            "  s_cbranch_scc1    .Lfwm16_cf_%d\n"
            "  v_lshlrev_b32_e32 v61, 1, v58\n"
            "  global_load_u16   v62, v61, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v62, v62\n"
            "  s_branch          .Lfwm16_cx_%d\n"
            ".Lfwm16_cf_%d:\n"
            "  global_load_b32   v62, v59, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lfwm16_cx_%d:\n"
            "  v_lshlrev_b32_e32 v60, 2, v60\n"
            "  v_add_co_u32      v47, vcc_lo, v54, v60\n"
            "  v_add_co_ci_u32_e32 v48, vcc_lo, 0, v55, vcc_lo\n"
            "  global_load_b32   v63, v[47:48], off\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32    v%d, v62, v63\n"
            "  v_add_nc_u32_e32  v58, 1, v58\n"
            "  s_mov_b32         exec_lo, s53\n"
            "  s_branch          .Lfwm16_cl_%d\n"
            ".Lfwm16_cb_%d:\n"
            "  s_mov_b32         exec_lo, s53\n"
            ".Lfwm16_cd_%d:\n"
            "  s_mov_b32         exec_lo, s52\n"
            ".Lfwm16_nc_%d:\n"
            "  v_mul_lo_u32      v47, v45, s43\n"
            "  v_mul_hi_u32      v48, v45, s43\n"
            "  v_add_co_u32      v49, vcc_lo, s22, v47\n"
            "  v_add_co_ci_u32_e32 v50, vcc_lo, s23, v48, vcc_lo\n"
            "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
            "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
            "  global_store_b32  v[49:50], v%d, off\n"
            ".Lfwm16_sk_%d:\n"
            "  s_mov_b32 exec_lo, s51\n",
            r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r);
        s += sbuf;
    }
    s += R"ASM(.Lfwm16_exit:
  s_endpgm
.end_kernel

.kernel flute_lut_mul_mat_wmma_m64
  .workgroup_id x y z
  .vgprs 96
  .sgprs 68
  .lds 19456
  .kernarg_size 168
  .max_workgroup_size 128
  .arg by_value 0 168

  v_mov_b32_e32 v56, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; lut_va, x_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; tasks_va, l1_va
  s_load_b128 s[20:23], s[0:1], 0x30      ; z_va, dst_va
  s_load_b128 s[24:27], s[0:1], 0x40      ; d_out, n_words, wpg_shift, flags
  s_load_b128 s[28:31], s[0:1], 0x50      ; rank, n_used, n_expert, n_tok
  s_load_b128 s[32:35], s[0:1], 0x60      ; p_nb1, p_nb2, s_nb1, s_nb2
  s_load_b128 s[36:39], s[0:1], 0x70      ; x_nb1, x_nb2, ids_nb0, ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; l1_nb1, l1_nb2, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s44, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s44, s24
  s_cbranch_scc1 .Lfwm64_exit

  s_lshl_b32   s46, s4, 6                 ; t_base = wg_z * 64
  s_cmp_ge_u32 s46, s31
  s_cbranch_scc1 .Lfwm64_exit
  s_sub_u32    s45, s31, s46
  s_min_u32    s45, s45, 64               ; count = min(64, n_tok - t_base)

  ; Load 512 F32 LUT and pack into 1024 B FP16x2 sh_lut[0..1023]
  v_lshlrev_b32_e32 v1, 4, v56
  global_load_b128  v[40:43], v1, s[12:13]
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v40, v40, v41
  v_cvt_pkrtz_f16_f32_e32 v41, v42, v43
  v_lshlrev_b32_e32 v1, 3, v56
  ds_store_b64 v1, v[40:41]
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 16-row strides: s[54:55]=16*p_nb1, s[56:57]=16*s_nb1, s[60:61]=16*x_nb2
  s_lshl_b32 s54, s32, 4
  s_lshr_b32 s55, s32, 28
  s_lshl_b32 s56, s34, 4
  s_lshr_b32 s57, s34, 28
  s_lshl_b32 s60, s37, 4
  s_lshr_b32 s61, s37, 28
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced loader: 128 threads = 16 rows x 8 lanes/row (8 u32 words = 64 elements/row!)
  v_lshrrev_b32_e32 v59, 3, v56           ; lr0 = tid >> 3 (0..15)
  v_and_b32_e32     v60, 7, v56           ; lk  = tid & 7  (0..7)
  v_add_nc_u32_e32  v71, s44, v59         ; n_global0 = n_base + lr0

  ; p_row0 -> v[61:62], s_row0 -> v[63:64]
  v_mul_lo_u32      v78, v71, s32
  v_mul_hi_u32      v79, v71, s32
  v_add_co_u32      v61, vcc_lo, s8, v78
  v_add_co_ci_u32_e32 v62, vcc_lo, s9, v79, vcc_lo
  v_mul_lo_u32      v78, v71, s34
  v_mul_hi_u32      v79, v71, s34
  v_add_co_u32      v63, vcc_lo, s10, v78
  v_add_co_ci_u32_e32 v64, vcc_lo, s11, v79, vcc_lo

  ; x_row0 = x_va + (t_base + lr0) * x_nb2 -> v[65:66]
  v_add_nc_u32_e32  v78, s46, v59
  v_mul_lo_u32      v79, v78, s37
  v_mul_hi_u32      v78, v78, s37
  v_add_co_u32      v65, vcc_lo, s14, v79
  v_add_co_ci_u32_e32 v66, vcc_lo, s15, v78, vcc_lo

  ; LDS write offsets (stride 144 B): sh_W @ 1024, sh_X @ 10240
  v_mul_lo_u32      v67, v59, 144
  v_lshlrev_b32_e32 v78, 4,   v60
  v_add_nc_u32_e32  v67, v67, v78
  v_add_nc_u32_e32  v68, 10240, v67       ; lds_x_wr
  v_add_nc_u32_e32  v67, 1024,  v67       ; lds_w_wr

  ; GFX12 Wave WMMA read offsets: wave = tid >> 5 (0..3), col = tid & 15, half = (tid >> 4) & 1
  v_and_b32_e32     v78, 15, v56
  v_lshrrev_b32_e32 v79, 5,  v56
  v_lshlrev_b32_e32 v79, 4,  v79
  v_add_nc_u32_e32  v79, v79, v78
  v_mul_lo_u32      v69, v79, 144
  v_add_nc_u32_e32  v69, 1024,  v69       ; w_rd
  v_mul_lo_u32      v70, v78, 144
  v_add_nc_u32_e32  v70, 10240, v70       ; x0_rd
  v_bfe_u32         v78, v56, 4, 1
  v_lshlrev_b32_e32 v78, 4,   v78
  v_add_nc_u32_e32  v69, v69, v78
  v_add_nc_u32_e32  v70, v70, v78

  ; --- Main FLUTE4B 64x64x64 WMMA loop: 8 words (64 elems) -> 16 WMMAs/barrier! ---
  s_mov_b32 s48, 0                        ; w0 = 0
.Lfwm64_kloop:
  s_cmp_lt_u32 s48, s25
  s_cbranch_scc0 .Lfwm64_svdq

  v_add_nc_u32_e32  v58, s48, v60         ; w = w0 + lk
  v_cmp_gt_u32_e32  vcc_lo, s25, v58
  s_mov_b32         s58, vcc_lo           ; w_valid

  v_lshlrev_b32_e32 v78, 2, v58           ; w * 4
  v_add_co_u32      v72, vcc_lo, v61, v78
  v_add_co_ci_u32_e32 v73, vcc_lo, 0, v62, vcc_lo
  v_lshrrev_b32_e32 v79, s26, v58         ; w >> wpg_shift
  v_lshlrev_b32_e32 v79, 1,   v79
  v_add_co_u32      v74, vcc_lo, v63, v79
  v_add_co_ci_u32_e32 v75, vcc_lo, 0, v64, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        char lbuf[512];
        std::snprintf(lbuf, sizeof(lbuf),
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v78, %d, v71\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v78\n"
            "  s_and_b32 s59, vcc_lo, s58\n"
            "  s_and_saveexec_b32 s50, s59\n"
            "  s_cbranch_execz .Lfwm64_wld_%d\n"
            "  global_load_b32 v%d, v[72:73], off\n"
            "  global_load_u16 v%d, v[74:75], off\n"
            ".Lfwm64_wld_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            48 + p, 52 + p, p * 16, p, 48 + p, 52 + p, p);
        s += lbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v72, vcc_lo, s54, v72\n"
                 "  v_add_co_ci_u32_e32 v73, vcc_lo, s55, v73, vcc_lo\n"
                 "  v_add_co_u32 v74, vcc_lo, s56, v74\n"
                 "  v_add_co_ci_u32_e32 v75, vcc_lo, s57, v75, vcc_lo\n";
        }
    }
    s += R"ASM(  s_waitcnt vmcnt(0)

  ; Overlap X0 + X1 loads (tokens 0..31) with 4-pass FLUTE4B LUT dequant!
  v_lshlrev_b32_e32 v78, 5, v58           ; w * 32 bytes (8 floats)
  v_add_co_u32      v76, vcc_lo, v65, v78
  v_add_co_ci_u32_e32 v77, vcc_lo, 0, v66, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s45, v59
  s_and_b32         s52, vcc_lo, s58
  s_and_saveexec_b32 s50, s52
  s_cbranch_execz .Lfwm64_x0_sk
  global_load_b128  v[80:83], v[76:77], off
  global_load_b128  v[84:87], v[76:77], off offset:16
.Lfwm64_x0_sk:
  s_mov_b32 exec_lo, s50

  v_add_co_u32      v76, vcc_lo, s60, v76
  v_add_co_ci_u32_e32 v77, vcc_lo, s61, v77, vcc_lo
  s_mov_b32 s53, 0
  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lfwm64_x1_sk
  v_add_nc_u32_e32  v79, 16, v59
  v_cmp_gt_u32_e32  vcc_lo, s45, v79
  s_and_b32         s53, vcc_lo, s58
  s_and_saveexec_b32 s50, s53
  s_cbranch_execz .Lfwm64_x1_sk
  global_load_b128  v[88:91], v[76:77], off
  global_load_b128  v[92:95], v[76:77], off offset:16
.Lfwm64_x1_sk:
  s_mov_b32 exec_lo, s50
)ASM";
    for (int p = 0; p < 4; ++p) {
        char dbuf[1024];
        std::snprintf(dbuf, sizeof(dbuf),
            "  v_and_b32_e32     v40, 255, v%d\n"
            "  v_bfe_u32         v41, v%d, 8,  8\n"
            "  v_bfe_u32         v42, v%d, 16, 8\n"
            "  v_lshrrev_b32_e32 v43, 24,  v%d\n"
            "  v_lshlrev_b32_e32 v40, 2,   v40\n"
            "  v_lshlrev_b32_e32 v41, 2,   v41\n"
            "  v_lshlrev_b32_e32 v42, 2,   v42\n"
            "  v_lshlrev_b32_e32 v43, 2,   v43\n"
            "  ds_load_b32       v44, v40\n"
            "  ds_load_b32       v45, v41\n"
            "  ds_load_b32       v46, v42\n"
            "  ds_load_b32       v47, v43\n"
            "  v_pack_b32_f16    v57, v%d, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_pk_mul_f16      v44, v44, v57\n"
            "  v_pk_mul_f16      v45, v45, v57\n"
            "  v_pk_mul_f16      v46, v46, v57\n"
            "  v_pk_mul_f16      v47, v47, v57\n"
            "  ds_store_b128 v67, v[44:47] offset:%d\n",
            48 + p, 48 + p, 48 + p, 48 + p, 52 + p, 52 + p, p * 2304);
        s += dbuf;
    }
    s += R"ASM(  s_waitcnt vmcnt(0)

  ; Store X0 -> sh_X + 0, X1 -> sh_X + 2304
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  s_and_saveexec_b32 s50, s52
  v_cvt_pkrtz_f16_f32_e32 v44, v80, v81
  v_cvt_pkrtz_f16_f32_e32 v45, v82, v83
  v_cvt_pkrtz_f16_f32_e32 v46, v84, v85
  v_cvt_pkrtz_f16_f32_e32 v47, v86, v87
  s_mov_b32 exec_lo, s50
  ds_store_b128 v68, v[44:47] offset:0

  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lfwm64_x23_done
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  s_and_saveexec_b32 s50, s53
  v_cvt_pkrtz_f16_f32_e32 v44, v88, v89
  v_cvt_pkrtz_f16_f32_e32 v45, v90, v91
  v_cvt_pkrtz_f16_f32_e32 v46, v92, v93
  v_cvt_pkrtz_f16_f32_e32 v47, v94, v95
  s_mov_b32 exec_lo, s50
  ds_store_b128 v68, v[44:47] offset:2304

  ; Load + store X2 (tokens 32..47) and X3 (tokens 48..63) if count > 32
  s_cmp_gt_u32 s45, 32
  s_cbranch_scc0 .Lfwm64_x23_done
  v_add_co_u32      v76, vcc_lo, s60, v76
  v_add_co_ci_u32_e32 v77, vcc_lo, s61, v77, vcc_lo
  v_add_nc_u32_e32  v79, 32, v59
  v_cmp_gt_u32_e32  vcc_lo, s45, v79
  s_and_b32         s62, vcc_lo, s58
  s_and_saveexec_b32 s50, s62
  s_cbranch_execz .Lfwm64_x2_sk
  global_load_b128  v[80:83], v[76:77], off
  global_load_b128  v[84:87], v[76:77], off offset:16
.Lfwm64_x2_sk:
  s_mov_b32 exec_lo, s50

  s_mov_b32 s63, 0
  s_cmp_gt_u32 s45, 48
  s_cbranch_scc0 .Lfwm64_x3_sk
  v_add_co_u32      v76, vcc_lo, s60, v76
  v_add_co_ci_u32_e32 v77, vcc_lo, s61, v77, vcc_lo
  v_add_nc_u32_e32  v79, 48, v59
  v_cmp_gt_u32_e32  vcc_lo, s45, v79
  s_and_b32         s63, vcc_lo, s58
  s_and_saveexec_b32 s50, s63
  s_cbranch_execz .Lfwm64_x3_sk
  global_load_b128  v[88:91], v[76:77], off
  global_load_b128  v[92:95], v[76:77], off offset:16
.Lfwm64_x3_sk:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  s_and_saveexec_b32 s50, s62
  v_cvt_pkrtz_f16_f32_e32 v44, v80, v81
  v_cvt_pkrtz_f16_f32_e32 v45, v82, v83
  v_cvt_pkrtz_f16_f32_e32 v46, v84, v85
  v_cvt_pkrtz_f16_f32_e32 v47, v86, v87
  s_mov_b32 exec_lo, s50
  ds_store_b128 v68, v[44:47] offset:4608

  s_cmp_gt_u32 s45, 48
  s_cbranch_scc0 .Lfwm64_x23_done
  v_mov_b32_e32 v44, 0
  v_mov_b32_e32 v45, 0
  v_mov_b32_e32 v46, 0
  v_mov_b32_e32 v47, 0
  s_and_saveexec_b32 s50, s63
  v_cvt_pkrtz_f16_f32_e32 v44, v88, v89
  v_cvt_pkrtz_f16_f32_e32 v45, v90, v91
  v_cvt_pkrtz_f16_f32_e32 v46, v92, v93
  v_cvt_pkrtz_f16_f32_e32 v47, v94, v95
  s_mov_b32 exec_lo, s50
  ds_store_b128 v68, v[44:47] offset:6912
.Lfwm64_x23_done:

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        const int off = kk * 32;
        char wbuf[1536];
        std::snprintf(wbuf, sizeof(wbuf),
            "  ds_load_b128 v[32:35], v69 offset:%d\n"
            "  ds_load_b128 v[36:39], v70 offset:%d\n"
            "  s_cmp_gt_u32 s45, 16\n"
            "  s_cbranch_scc0 .Lfwm64_k1_%d\n"
            "  ds_load_b128 v[40:43], v70 offset:%d\n"
            "  s_waitcnt lgkmcnt(1)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7], v[36:39], v[32:35], v[0:7]\n"
            "  s_cmp_gt_u32 s45, 32\n"
            "  s_cbranch_scc0 .Lfwm64_k2_%d\n"
            "  ds_load_b128 v[36:39], v70 offset:%d\n"
            "  s_waitcnt lgkmcnt(1)\n"
            "  v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[32:35], v[8:15]\n"
            "  s_cmp_gt_u32 s45, 48\n"
            "  s_cbranch_scc0 .Lfwm64_k3_%d\n"
            "  ds_load_b128 v[40:43], v70 offset:%d\n"
            "  s_waitcnt lgkmcnt(1)\n"
            "  v_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[32:35], v[16:23]\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[24:31], v[40:43], v[32:35], v[24:31]\n"
            "  s_branch .Lfwm64_kd_%d\n"
            ".Lfwm64_k3_%d:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[32:35], v[16:23]\n"
            "  s_branch .Lfwm64_kd_%d\n"
            ".Lfwm64_k2_%d:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[32:35], v[8:15]\n"
            "  s_branch .Lfwm64_kd_%d\n"
            ".Lfwm64_k1_%d:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7], v[36:39], v[32:35], v[0:7]\n"
            ".Lfwm64_kd_%d:\n",
            off, off, kk, 2304 + off, kk, 4608 + off, kk, 6912 + off,
            kk, kk, kk, kk, kk, kk, kk);
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s48, s48, 8
  s_branch .Lfwm64_kloop

.Lfwm64_svdq:
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lfwm64_store

  ; SVDQ low-rank branch: L1 [rank, d_out] F16, Z [rank, n_tok] F32
  s_lshl_b32 s54, s40, 4                  ; 16 * l1_nb1
  s_lshr_b32 s55, s40, 28
  s_lshl_b32 s60, s28, 6                  ; 16 * (rank * 4) = 64 * rank
  s_lshr_b32 s61, s28, 26
  ; l1_row0 = l1_va + n_global0 * l1_nb1 -> v[61:62]
  v_mul_lo_u32      v78, v71, s40
  v_mul_hi_u32      v79, v71, s40
  v_add_co_u32      v61, vcc_lo, s18, v78
  v_add_co_ci_u32_e32 v62, vcc_lo, s19, v79, vcc_lo
  ; z_row0 = z_va + (t_base + lr0) * (rank * 4) -> v[65:66]
  s_lshl_b32        s56, s28, 2
  v_add_nc_u32_e32  v78, s46, v59
  v_mul_lo_u32      v79, v78, s56
  v_mul_hi_u32      v78, v78, s56
  v_add_co_u32      v65, vcc_lo, s20, v79
  v_add_co_ci_u32_e32 v66, vcc_lo, s21, v78, vcc_lo

  v_lshlrev_b32_e32 v57, 3, v60           ; lk * 8
  s_mov_b32 s48, 0                        ; r0 = 0
.Lfwm64_rloop:
  s_cmp_lt_u32 s48, s28
  s_cbranch_scc0 .Lfwm64_store
  v_add_nc_u32_e32  v58, s48, v57         ; r_elem = r0 + lk*8
  s_add_u32         s52, s48, 16
  s_min_u32         s52, s52, s28
  v_cmp_gt_u32_e32  vcc_lo, s52, v58
  s_mov_b32         s58, vcc_lo           ; r_valid (only lk in 0..1)

  v_lshlrev_b32_e32 v78, 1, v58
  v_add_co_u32      v72, vcc_lo, v61, v78
  v_add_co_ci_u32_e32 v73, vcc_lo, 0, v62, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        const int vr = 80 + p * 4;
        char rbuf[512];
        std::snprintf(rbuf, sizeof(rbuf),
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v78, %d, v71\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s24, v78\n"
            "  s_and_b32 s59, vcc_lo, s58\n"
            "  s_and_saveexec_b32 s50, s59\n"
            "  s_cbranch_execz .Lfwm64_l1_%d\n"
            "  global_load_b128 v[%d:%d], v[72:73], off\n"
            ".Lfwm64_l1_%d:\n"
            "  s_mov_b32 exec_lo, s50\n",
            vr, vr + 1, vr + 2, vr + 3, p * 16, p, vr, vr + 3, p);
        s += rbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v72, vcc_lo, s54, v72\n"
                 "  v_add_co_ci_u32_e32 v73, vcc_lo, s55, v73, vcc_lo\n";
        }
    }
    s += R"ASM(  s_waitcnt vmcnt(0)
  s_and_saveexec_b32 s50, s58
  ds_store_b128 v67, v[80:83] offset:0
  ds_store_b128 v67, v[84:87] offset:2304
  ds_store_b128 v67, v[88:91] offset:4608
  ds_store_b128 v67, v[92:95] offset:6912
  s_mov_b32 exec_lo, s50

  ; Load Z (up to 4 passes x 16 tokens -> sh_X)
  v_lshlrev_b32_e32 v78, 2, v58           ; r_elem * 4
  v_add_co_u32      v76, vcc_lo, v65, v78
  v_add_co_ci_u32_e32 v77, vcc_lo, 0, v66, vcc_lo
)ASM";
    for (int zp = 0; zp < 4; ++zp) {
        char zbuf[1024];
        std::snprintf(zbuf, sizeof(zbuf),
            "%s"
            "  v_mov_b32_e32 v80, 0\n  v_mov_b32_e32 v81, 0\n  v_mov_b32_e32 v82, 0\n  v_mov_b32_e32 v83, 0\n"
            "  v_mov_b32_e32 v84, 0\n  v_mov_b32_e32 v85, 0\n  v_mov_b32_e32 v86, 0\n  v_mov_b32_e32 v87, 0\n"
            "  v_add_nc_u32_e32 v79, %d, v59\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s45, v79\n"
            "  s_and_b32 s59, vcc_lo, s58\n"
            "  s_and_saveexec_b32 s50, s59\n"
            "  s_cbranch_execz .Lfwm64_zp_%d\n"
            "  global_load_b128 v[80:83], v[76:77], off\n"
            "  global_load_b128 v[84:87], v[76:77], off offset:16\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lfwm64_zp_%d:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  v_cvt_pkrtz_f16_f32_e32 v44, v80, v81\n"
            "  v_cvt_pkrtz_f16_f32_e32 v45, v82, v83\n"
            "  v_cvt_pkrtz_f16_f32_e32 v46, v84, v85\n"
            "  v_cvt_pkrtz_f16_f32_e32 v47, v86, v87\n"
            "  s_and_saveexec_b32 s50, s58\n"
            "  ds_store_b128 v68, v[44:47] offset:%d\n"
            "  s_mov_b32 exec_lo, s50\n"
            "%s",
            (zp > 0) ? ("  s_cmp_gt_u32 s45, " + std::to_string(zp * 16) + "\n  s_cbranch_scc0 .Lfwm64_zdone\n").c_str() : "",
            zp * 16, zp, zp, zp * 2304,
            (zp < 3) ? "  v_add_co_u32 v76, vcc_lo, s60, v76\n  v_add_co_ci_u32_e32 v77, vcc_lo, s61, v77, vcc_lo\n" : "");
        s += zbuf;
    }
    s += R"ASM(.Lfwm64_zdone:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ds_load_b128 v[32:35], v69 offset:0
  ds_load_b128 v[36:39], v70 offset:0
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[0:7], v[36:39], v[32:35], v[0:7]
  s_cmp_gt_u32 s45, 16
  s_cbranch_scc0 .Lfwm64_rnext
  ds_load_b128 v[36:39], v70 offset:2304
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[8:15], v[36:39], v[32:35], v[8:15]
  s_cmp_gt_u32 s45, 32
  s_cbranch_scc0 .Lfwm64_rnext
  ds_load_b128 v[36:39], v70 offset:4608
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[32:35], v[16:23]
  s_cmp_gt_u32 s45, 48
  s_cbranch_scc0 .Lfwm64_rnext
  ds_load_b128 v[36:39], v70 offset:6912
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[32:35], v[24:31]
.Lfwm64_rnext:
  s_barrier
  s_add_u32 s48, s48, 16
  s_branch .Lfwm64_rloop

.Lfwm64_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s44, v40         ; n_out
  v_bfe_u32         v41, v56, 4, 1        ; half (0 or 1)
  v_lshlrev_b32_e32 v41, 3,   v41         ; half * 8

  v_cmp_gt_u32_e32 vcc_lo, s24, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lfwm64_exit
  v_lshlrev_b32_e32 v42, 2, v40

  ; Optional SpQR CSR setup (flags & 4)
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  s_and_b32     s55, s27, 4
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Lfwm64_no_csr_init
  s_load_b128   s[8:11],  s[0:1], 0x90    ; rp_va, ci_va
  s_load_b64    s[12:13], s[0:1], 0xa0    ; cv_va
  s_and_b32     s56, s27, 8               ; csr_f16
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v43, 2, v40
  global_load_b64   v[52:53], v43, s[8:9]
  s_waitcnt vmcnt(0)
.Lfwm64_no_csr_init:
)ASM";
    for (int h = 0; h < 4; ++h) {
        if (h > 0) {
            char hb[128];
            std::snprintf(hb, sizeof(hb), "  s_cmp_le_u32 s45, %d\n  s_cbranch_scc1 .Lfwm64_exit\n", h * 16);
            s += hb;
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = h * 16 + r;
            char sbuf[4096];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s45, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lfwm64_sk_%d\n"
                "  v_add_nc_u32_e32 v45, s46, v43\n"
                "  s_cmp_eq_u32 s55, 0\n"
                "  s_cbranch_scc1 .Lfwm64_nc_%d\n"
                "  v_cmp_lt_u32_e32 vcc_lo, v52, v53\n"
                "  s_and_saveexec_b32 s52, vcc_lo\n"
                "  s_cbranch_execz .Lfwm64_cd_%d\n"
                "  v_mul_lo_u32      v47, v45, s37\n"
                "  v_mul_hi_u32      v48, v45, s37\n"
                "  v_add_co_u32      v54, vcc_lo, s14, v47\n"
                "  v_add_co_ci_u32_e32 v55, vcc_lo, s15, v48, vcc_lo\n"
                "  v_mov_b32_e32     v58, v52\n"
                ".Lfwm64_cl_%d:\n"
                "  v_cmp_lt_u32_e32  vcc_lo, v58, v53\n"
                "  s_and_saveexec_b32 s53, vcc_lo\n"
                "  s_cbranch_execz   .Lfwm64_cb_%d\n"
                "  v_lshlrev_b32_e32 v59, 2, v58\n"
                "  global_load_b32   v60, v59, s[10:11]\n"
                "  s_cmp_eq_u32      s56, 0\n"
                "  s_cbranch_scc1    .Lfwm64_cf_%d\n"
                "  v_lshlrev_b32_e32 v61, 1, v58\n"
                "  global_load_u16   v62, v61, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cvt_f32_f16_e32 v62, v62\n"
                "  s_branch          .Lfwm64_cx_%d\n"
                ".Lfwm64_cf_%d:\n"
                "  global_load_b32   v62, v59, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                ".Lfwm64_cx_%d:\n"
                "  v_lshlrev_b32_e32 v60, 2, v60\n"
                "  v_add_co_u32      v47, vcc_lo, v54, v60\n"
                "  v_add_co_ci_u32_e32 v48, vcc_lo, 0, v55, vcc_lo\n"
                "  global_load_b32   v63, v[47:48], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32    v%d, v62, v63\n"
                "  v_add_nc_u32_e32  v58, 1, v58\n"
                "  s_mov_b32         exec_lo, s53\n"
                "  s_branch          .Lfwm64_cl_%d\n"
                ".Lfwm64_cb_%d:\n"
                "  s_mov_b32         exec_lo, s53\n"
                ".Lfwm64_cd_%d:\n"
                "  s_mov_b32         exec_lo, s52\n"
                ".Lfwm64_nc_%d:\n"
                "  v_mul_lo_u32      v47, v45, s43\n"
                "  v_mul_hi_u32      v48, v45, s43\n"
                "  v_add_co_u32      v49, vcc_lo, s22, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s23, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_store_b32  v[49:50], v%d, off\n"
                ".Lfwm64_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(.Lfwm64_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; qtip_mul_mat_r2_wmma_m16: GFX12-only 2-wave 32x16x64 dense QTIP 2-bit WMMA
    ;   High-occupancy small-M GEMM for speculative verify (n_tok = 4..16).
    ;   LDS = 8,960 B (7 WGs/CU on GFX12):
    ;     0..2047:     sh_cb[1024]  (2,048 B FP16 codebook)
    ;     2048..6655:  sh_W[32][72] (4,608 B, stride 144 B)
    ;     6656..8959:  sh_X[16][72] (2,304 B, stride 144 B)
    ;   grid = { ceil(d_out/32), 1, ceil(n_tok/16) }, wg = { 64, 1, 1 }.
    ; =========================================================================
.kernel qtip_mul_mat_r2_wmma_m16
  .workgroup_id x y z
  .vgprs 80
  .sgprs 72
  .lds 8960
  .kernarg_size 184
  .max_workgroup_size 64
  .arg by_value 0 184

  v_mov_b32_e32 v56, v0                   ; save tid (0..63)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; i_va, cb_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, tasks_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_va
  s_load_b128 s[24:27], s[0:1], 0x38      ; d_out, n_words, wpg_shift, wpg_mask
  s_load_b128 s[28:31], s[0:1], 0x48      ; cb_size, state_mask, flags, n_expert
  s_load_b128 s[32:35], s[0:1], 0x58      ; n_x, p_nb1, p_nb2, s_nb1
  s_load_b128 s[36:39], s[0:1], 0x68      ; s_nb2, i_nb1, i_nb2, x_nb1
  s_load_b128 s[40:43], s[0:1], 0x78      ; x_nb2, ids_nb0, ids_nb1, dst_nb1
  s_load_b64  s[44:45], s[0:1], 0x88      ; dst_nb2, n_tok
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s22, s2, 5                 ; n_base = wg_x * 32
  s_cmp_ge_u32 s22, s24
  s_cbranch_scc1 .Lqwm16_exit

  s_lshl_b32   s46, s4, 4                 ; t_base = wg_z * 16
  s_cmp_ge_u32 s46, s45
  s_cbranch_scc1 .Lqwm16_exit
  s_sub_u32    s47, s45, s46
  s_min_u32    s47, s47, 16               ; count = min(16, n_tok - t_base)

  ; Load codebook sh_cb[0..cb_size-1] as FP16 into LDS 0..2047
  s_lshr_b32    s49, s28, 1
  v_mov_b32_e32 v1, v56
.Lqwm16_cb_lp:
  v_cmp_gt_u32_e32 vcc_lo, s49, v1
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm16_cb_dn
  v_lshlrev_b32_e32 v2, 3, v1
  global_load_b64   v[3:4], v2, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v3, v3, v4
  v_lshlrev_b32_e32 v2, 2, v1
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s50
  v_add_nc_u32_e32  v1, 64, v1
  s_branch .Lqwm16_cb_lp
.Lqwm16_cb_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 16-row strides: s[54:55]=16*p_nb1, s[56:57]=16*s_nb1, s[58:59]=16*i_nb1
  s_lshl_b32 s54, s33, 4
  s_lshr_b32 s55, s33, 28
  s_lshl_b32 s56, s35, 4
  s_lshr_b32 s57, s35, 28
  s_lshl_b32 s58, s37, 4
  s_lshr_b32 s59, s37, 28

  s_mov_b32  s62, 0xaaaaaaaa
  s_mov_b32  s63, 0x55555555
  s_lshl_b32 s64, s29, 1
)ASM";
    for (int i = 0; i < 8; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced loader: 64 threads = 16 rows x 4 lanes/row (4 u32 words = 64 weights/row)
  v_lshrrev_b32_e32 v40, 2, v56           ; lr0 = tid >> 2 (0..15)
  v_and_b32_e32     v41, 3, v56           ; lk  = tid & 3  (0..3)
  v_add_nc_u32_e32  v46, s22, v40         ; n_global0 = n_base + lr0

  ; bperm_addr for w_prev from (lane - 1) & 31 -> v57
  v_and_b32_e32       v51, 31, v56
  v_subrev_nc_u32_e32 v57, 1,  v51
  v_and_b32_e32       v57, 31, v57
  v_lshlrev_b32_e32   v57, 2,  v57

  v_mul_lo_u32      v51, v46, s33
  v_mul_hi_u32      v52, v46, s33
  v_add_co_u32      v42, vcc_lo, s8, v51
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v52, vcc_lo
  v_mul_lo_u32      v51, v46, s35
  v_mul_hi_u32      v52, v46, s35
  v_add_co_u32      v44, vcc_lo, s10, v51
  v_add_co_ci_u32_e32 v45, vcc_lo, s11, v52, vcc_lo
  v_mul_lo_u32      v51, v46, s37
  v_mul_hi_u32      v52, v46, s37
  v_add_co_u32      v64, vcc_lo, s12, v51
  v_add_co_ci_u32_e32 v65, vcc_lo, s13, v52, vcc_lo

  ; x_row = x_va + (t_base + lr0) * x_nb2 -> v[54:55] (1 pass covers all 16 tokens)
  v_add_nc_u32_e32  v51, s46, v40
  v_mul_lo_u32      v52, v51, s40
  v_mul_hi_u32      v53, v51, s40
  v_add_co_u32      v54, vcc_lo, s16, v52
  v_add_co_ci_u32_e32 v55, vcc_lo, s17, v53, vcc_lo

  ; LDS write offsets (stride 144 B): sh_W @ 2048 (pass 1: +2304), sh_X @ 6656
  v_mul_lo_u32      v47, v40, 144
  v_lshlrev_b32_e32 v51, 5,   v41
  v_add_nc_u32_e32  v47, v47, v51
  v_add_nc_u32_e32  v48, 6656, v47
  v_add_nc_u32_e32  v47, 2048, v47

  ; GFX12 Wave WMMA read offsets (2 waves: wave = tid >> 5, col = tid & 15, half = (tid >> 4) & 1)
  v_and_b32_e32     v51, 15, v56
  v_lshrrev_b32_e32 v52, 5,  v56
  v_lshlrev_b32_e32 v52, 4,  v52
  v_add_nc_u32_e32  v52, v52, v51
  v_mul_lo_u32      v49, v52, 144
  v_add_nc_u32_e32  v49, 2048, v49
  v_mul_lo_u32      v50, v51, 144
  v_add_nc_u32_e32  v50, 6656, v50
  v_bfe_u32         v51, v56, 4, 1
  v_lshlrev_b32_e32 v51, 4,   v51
  v_add_nc_u32_e32  v49, v49, v51
  v_add_nc_u32_e32  v50, v50, v51

  s_mov_b32 s48, 0
.Lqwm16_kloop:
  s_cmp_lt_u32 s48, s25
  s_cbranch_scc0 .Lqwm16_store

  v_add_nc_u32_e32  v58, s48, v41
  v_lshrrev_b32_e32 v59, s26, v58
  v_lshlrev_b32_e32 v59, 1,   v59
  v_and_b32_e32     v60, s27, v58
  v_lshlrev_b32_e32 v61, 2,   v58
  v_lshlrev_b32_e32 v62, 6,   v58

  v_add_co_u32      v66, vcc_lo, v42, v61
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v43, vcc_lo
  v_add_co_u32      v68, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v69, vcc_lo, 0, v45, vcc_lo
  v_add_co_u32      v70, vcc_lo, v64, v59
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v65, vcc_lo

  v_cmp_ne_u32_e32 vcc_lo, 0, v60
  s_mov_b32        s52, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_mov_b32        s51, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v41
  s_and_b32        s52, vcc_lo, s52

  v_cmp_gt_u32_e32 vcc_lo, s24, v46
  s_mov_b32        s60, vcc_lo
  v_mov_b32_e32    v32, 0
  v_mov_b32_e32    v33, 0
  v_mov_b32_e32    v36, 0
  v_mov_b32_e32    v37, 0
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz  .Lqwm16_p0_lddn
  global_load_b32  v32, v[66:67], off
  global_load_u16  v33, v[68:69], off
  s_and_saveexec_b32 s53, s51
  s_cbranch_execz  .Lqwm16_p0_i_sk
  global_load_u16  v36, v[70:71], off
.Lqwm16_p0_i_sk:
  s_mov_b32 exec_lo, s53
  s_and_saveexec_b32 s53, s52
  s_cbranch_execz  .Lqwm16_p0_wp_sk
  v_add_co_u32        v51, vcc_lo, -4, v66
  v_add_co_ci_u32_e32 v52, vcc_lo, -1, v67, vcc_lo
  global_load_b32  v37, v[51:52], off
.Lqwm16_p0_wp_sk:
  s_mov_b32 exec_lo, s53
.Lqwm16_p0_lddn:
  s_mov_b32 exec_lo, s50

  v_add_co_u32      v75, vcc_lo, s54, v66
  v_add_co_ci_u32_e32 v76, vcc_lo, s55, v67, vcc_lo
  v_add_co_u32      v77, vcc_lo, s56, v68
  v_add_co_ci_u32_e32 v78, vcc_lo, s57, v69, vcc_lo
  v_add_co_u32      v70, vcc_lo, s58, v70
  v_add_co_ci_u32_e32 v71, vcc_lo, s59, v71, vcc_lo
  v_add_nc_u32_e32  v51, 16, v46
  v_cmp_gt_u32_e32  vcc_lo, s24, v51
  s_mov_b32         s61, vcc_lo
  v_mov_b32_e32     v72, 0
  v_mov_b32_e32     v73, 0
  v_mov_b32_e32     v38, 0
  v_mov_b32_e32     v79, 0
  s_and_saveexec_b32 s50, s61
  s_cbranch_execz   .Lqwm16_p1_lddn
  global_load_b32   v72, v[75:76], off
  global_load_u16   v73, v[77:78], off
  s_and_saveexec_b32 s53, s51
  s_cbranch_execz   .Lqwm16_p1_i_sk
  global_load_u16   v38, v[70:71], off
.Lqwm16_p1_i_sk:
  s_mov_b32 exec_lo, s53
  s_and_saveexec_b32 s53, s52
  s_cbranch_execz   .Lqwm16_p1_wp_sk
  v_add_co_u32        v51, vcc_lo, -4, v75
  v_add_co_ci_u32_e32 v52, vcc_lo, -1, v76, vcc_lo
  global_load_b32   v79, v[51:52], off
.Lqwm16_p1_wp_sk:
  s_mov_b32 exec_lo, s53
.Lqwm16_p1_lddn:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_bfrev_b32_e32   v32, v32
  v_and_b32_e32     v51, s62, v32
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v32, s63, v32
  v_lshl_or_b32     v32, v32, 1, v51

  v_bfrev_b32_e32   v72, v72
  v_and_b32_e32     v51, s62, v72
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v72, s63, v72
  v_lshl_or_b32     v72, v72, 1, v51

  ds_bpermute_b32   v34, v57, v32
  ds_bpermute_b32   v74, v57, v72
  s_waitcnt lgkmcnt(0)

  s_and_saveexec_b32 s50, s52
  s_cbranch_execz   .Lqwm16_wp_rev_dn
  v_bfrev_b32_e32   v34, v37
  v_and_b32_e32     v51, s62, v34
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v34, s63, v34
  v_lshl_or_b32     v34, v34, 1, v51
  v_bfrev_b32_e32   v74, v79
  v_and_b32_e32     v51, s62, v74
  v_lshrrev_b32_e32 v51, 1,   v51
  v_and_b32_e32     v74, s63, v74
  v_lshl_or_b32     v74, v74, 1, v51
.Lqwm16_wp_rev_dn:
  s_mov_b32 exec_lo, s50

  s_and_saveexec_b32 s50, s51
  v_and_b32_e32     v34, s29, v36
  v_and_b32_e32     v74, s29, v38
  s_mov_b32 exec_lo, s50
)ASM";
    for (int p = 0; p < 2; ++p) {
        const std::string plbl = ".Lqwm16_p" + std::to_string(p);
        const int vw   = (p == 0) ? 32 : 72;
        const int vsc  = (p == 0) ? 33 : 73;
        const int vwp  = (p == 0) ? 34 : 74;
        const int smsk = (p == 0) ? 60 : 61;
        static const int kH0[8] = { 16, 17, 18, 19, 20, 21, 22, 23 };
        static const int kH1[8] = { 24, 25, 26, 27, 36, 37, 38, 39 };
        auto emit_wm16_addr = [&](int dst_v, int k) {
            char step[160];
            if (k <= 3) {
                std::snprintf(step, sizeof(step),
                    "  v_alignbit_b32    v%d, v%d, v%d, %d\n"
                    "  v_and_b32_e32     v%d, s64, v%d\n",
                    dst_v, vwp, vw, 29 - k * 2, dst_v, dst_v);
            } else if (k <= 14) {
                std::snprintf(step, sizeof(step),
                    "  v_lshrrev_b32_e32 v%d, %d, v%d\n"
                    "  v_and_b32_e32     v%d, s64, v%d\n",
                    dst_v, 29 - k * 2, vw, dst_v, dst_v);
            } else {
                std::snprintf(step, sizeof(step),
                    "  v_lshlrev_b32_e32 v%d, 1, v%d\n"
                    "  v_and_b32_e32     v%d, s64, v%d\n",
                    dst_v, vw, dst_v, dst_v);
            }
            s += step;
        };
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf),
            "  v_mov_b32_e32    v28, 0\n  v_mov_b32_e32    v29, 0\n  v_mov_b32_e32    v30, 0\n  v_mov_b32_e32    v31, 0\n"
            "  v_mov_b32_e32    v16, 0\n  v_mov_b32_e32    v17, 0\n  v_mov_b32_e32    v18, 0\n  v_mov_b32_e32    v19, 0\n"
            "  s_and_saveexec_b32 s50, s%d\n"
            "  s_cbranch_execz  %s_st\n"
            "  v_pack_b32_f16   v66, v%d, v%d\n",
            smsk, plbl.c_str(), vsc, vsc);
        s += pbuf;
        for (int k = 0; k < 8; ++k) emit_wm16_addr(kH0[k], k);
        for (int k = 0; k < 8; ++k) {
            char ld[64];
            std::snprintf(ld, sizeof(ld), "  ds_load_u16       v%d, v%d\n", kH0[k], kH0[k]);
            s += ld;
        }
        for (int k = 0; k < 8; ++k) emit_wm16_addr(kH1[k], 8 + k);
        for (int k = 0; k < 8; ++k) {
            char ld[64];
            std::snprintf(ld, sizeof(ld), "  ds_load_u16       v%d, v%d\n", kH1[k], kH1[k]);
            s += ld;
        }
        s += "  s_waitcnt lgkmcnt(8)\n"
             "  v_pack_b32_f16    v28, v16, v17\n"
             "  v_pack_b32_f16    v29, v18, v19\n"
             "  v_pack_b32_f16    v30, v20, v21\n"
             "  v_pack_b32_f16    v31, v22, v23\n"
             "  v_pk_mul_f16      v28, v28, v66\n"
             "  v_pk_mul_f16      v29, v29, v66\n"
             "  v_pk_mul_f16      v30, v30, v66\n"
             "  v_pk_mul_f16      v31, v31, v66\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_pack_b32_f16    v16, v24, v25\n"
             "  v_pack_b32_f16    v17, v26, v27\n"
             "  v_pack_b32_f16    v18, v36, v37\n"
             "  v_pack_b32_f16    v19, v38, v39\n"
             "  v_pk_mul_f16      v16, v16, v66\n"
             "  v_pk_mul_f16      v17, v17, v66\n"
             "  v_pk_mul_f16      v18, v18, v66\n"
             "  v_pk_mul_f16      v19, v19, v66\n";
        char st[256];
        std::snprintf(st, sizeof(st),
            "%s_st:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  ds_store_b128 v47, v[28:31] offset:%d\n"
            "  ds_store_b128 v47, v[16:19] offset:%d\n",
            plbl.c_str(), p * 2304, p * 2304 + 16);
        s += st;
    }
    s += R"ASM(
  ; 1-pass X load: 16 tokens x 64 F32 -> FP16 in sh_X
  v_cmp_gt_u32_e32  vcc_lo, s47, v40
  s_mov_b32         s60, vcc_lo
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz .Lqwm16_x_sk
  v_add_co_u32      v66, vcc_lo, v54, v62
  v_add_co_ci_u32_e32 v67, vcc_lo, 0, v55, vcc_lo
  global_load_b128  v[16:19], v[66:67], off
  global_load_b128  v[20:23], v[66:67], off offset:16
  global_load_b128  v[24:27], v[66:67], off offset:32
  global_load_b128  v[28:31], v[66:67], off offset:48
.Lqwm16_x_sk:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s50, s60
  v_cvt_pkrtz_f16_f32_e32 v32, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v33, v18, v19
  v_cvt_pkrtz_f16_f32_e32 v34, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v35, v22, v23
  v_cvt_pkrtz_f16_f32_e32 v36, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v37, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v38, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v39, v30, v31
  s_mov_b32 exec_lo, s50
  ds_store_b128 v48, v[32:35] offset:0
  ds_store_b128 v48, v[36:39] offset:16

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        const int off = kk * 32;
        char wbuf[256];
        std::snprintf(wbuf, sizeof(wbuf),
            "  ds_load_b128 v[16:19], v49 offset:%d\n"
            "  ds_load_b128 v[24:27], v50 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n",
            off, off);
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s48, s48, 4
  s_branch .Lqwm16_kloop

.Lqwm16_store:
  v_and_b32_e32     v40, 15, v56
  v_lshrrev_b32_e32 v41, 5,  v56
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s22, v40
  v_bfe_u32         v41, v56, 4, 1
  v_lshlrev_b32_e32 v41, 3,   v41

  v_cmp_gt_u32_e32 vcc_lo, s24, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm16_exit
  v_lshlrev_b32_e32 v42, 2, v40

  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  s_and_b32     s55, s30, 4
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Lqwm16_no_csr_init
  s_load_b128   s[8:11],  s[0:1], 0x90
  s_load_b64    s[12:13], s[0:1], 0xa0
  s_and_b32     s56, s30, 8
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v43, 2, v40
  global_load_b64   v[52:53], v43, s[8:9]
  s_waitcnt vmcnt(0)
.Lqwm16_no_csr_init:

  v_mov_b32_e32 v57, 0
  s_and_b32     s58, s30, 16
  s_cmp_eq_u32  s58, 0
  s_cbranch_scc1 .Lqwm16_no_bias_init
  s_load_b64    s[14:15], s[0:1], 0xa8
  s_and_b32     s59,      s30,    32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32  s59, 0
  s_cbranch_scc1 .Lqwm16_bias_f32
  v_lshlrev_b32_e32 v43, 1, v40
  global_load_u16   v57, v43, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v57, v57
  s_branch .Lqwm16_no_bias_init
.Lqwm16_bias_f32:
  global_load_b32   v57, v42, s[14:15]
  s_waitcnt vmcnt(0)
.Lqwm16_no_bias_init:
)ASM";
    for (int r = 0; r < 8; ++r) {
        char sbuf[4096];
        std::snprintf(sbuf, sizeof(sbuf),
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
            "  s_and_saveexec_b32 s51, vcc_lo\n"
            "  s_cbranch_execz .Lqwm16_sk_%d\n"
            "  v_add_nc_u32_e32 v45, s46, v43\n"
            "  s_cmp_eq_u32 s55, 0\n"
            "  s_cbranch_scc1 .Lqwm16_nc_%d\n"
            "  v_cmp_lt_u32_e32 vcc_lo, v52, v53\n"
            "  s_and_saveexec_b32 s52, vcc_lo\n"
            "  s_cbranch_execz .Lqwm16_cd_%d\n"
            "  v_mul_lo_u32      v47, v45, s40\n"
            "  v_mul_hi_u32      v48, v45, s40\n"
            "  v_add_co_u32      v54, vcc_lo, s16, v47\n"
            "  v_add_co_ci_u32_e32 v55, vcc_lo, s17, v48, vcc_lo\n"
            "  v_mov_b32_e32     v58, v52\n"
            ".Lqwm16_cl_%d:\n"
            "  v_cmp_lt_u32_e32  vcc_lo, v58, v53\n"
            "  s_and_saveexec_b32 s53, vcc_lo\n"
            "  s_cbranch_execz   .Lqwm16_cb_%d\n"
            "  v_lshlrev_b32_e32 v59, 2, v58\n"
            "  global_load_b32   v60, v59, s[10:11]\n"
            "  s_cmp_eq_u32      s56, 0\n"
            "  s_cbranch_scc1    .Lqwm16_cf_%d\n"
            "  v_lshlrev_b32_e32 v61, 1, v58\n"
            "  global_load_u16   v62, v61, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v62, v62\n"
            "  s_branch          .Lqwm16_cx_%d\n"
            ".Lqwm16_cf_%d:\n"
            "  global_load_b32   v62, v59, s[12:13]\n"
            "  s_waitcnt vmcnt(0)\n"
            ".Lqwm16_cx_%d:\n"
            "  v_lshlrev_b32_e32 v60, 2, v60\n"
            "  v_add_co_u32      v47, vcc_lo, v54, v60\n"
            "  v_add_co_ci_u32_e32 v48, vcc_lo, 0, v55, vcc_lo\n"
            "  global_load_b32   v63, v[47:48], off\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32    v%d, v62, v63\n"
            "  v_add_nc_u32_e32  v58, 1, v58\n"
            "  s_mov_b32         exec_lo, s53\n"
            "  s_branch          .Lqwm16_cl_%d\n"
            ".Lqwm16_cb_%d:\n"
            "  s_mov_b32         exec_lo, s53\n"
            ".Lqwm16_cd_%d:\n"
            "  s_mov_b32         exec_lo, s52\n"
            ".Lqwm16_nc_%d:\n"
            "  v_add_f32_e32     v%d, v%d, v57\n"
            "  v_mul_lo_u32      v47, v45, s44\n"
            "  v_mul_hi_u32      v48, v45, s44\n"
            "  v_add_co_u32      v49, vcc_lo, s20, v47\n"
            "  v_add_co_ci_u32_e32 v50, vcc_lo, s21, v48, vcc_lo\n"
            "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
            "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
            "  global_store_b32  v[49:50], v%d, off\n"
            ".Lqwm16_sk_%d:\n"
            "  s_mov_b32 exec_lo, s51\n",
            r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r, r);
        s += sbuf;
    }
    s += R"ASM(.Lqwm16_exit:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; qtip_mul_mat_r2_wmma_m64: GFX12-only 64x64x64 dense QTIP 2-bit WMMA GEMM!
    ;   Cuts weight reads and trellis decode passes in HALF for n_tok >= 33.
    ;   LDS = 20,480 B (3 WGs/CU on GFX12):
    ;     0..2047:      sh_cb[1024]   (2,048 B FP16 codebook)
    ;     2048..11263:  sh_W[64][72]  (9,216 B, stride 144 B)
    ;     11264..20479: sh_X[64][72]  (9,216 B, stride 144 B: X0..X1 @ +0, X2..X3 @ +4608)
    ;   grid = { ceil(d_out/64), 1, ceil(n_tok/64) }, wg = { 128, 1, 1 }.
    ; =========================================================================
.kernel qtip_mul_mat_r2_wmma_m64
  .workgroup_id x y z
  .vgprs 96
  .sgprs 72
  .lds 20480
  .kernarg_size 184
  .max_workgroup_size 128
  .arg by_value 0 184

  v_mov_b32_e32 v72, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; p_va, s_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; i_va, cb_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; x_va, tasks_va
  s_load_b64  s[20:21], s[0:1], 0x30      ; dst_va
  s_load_b128 s[24:27], s[0:1], 0x38      ; d_out, n_words, wpg_shift, wpg_mask
  s_load_b128 s[28:31], s[0:1], 0x48      ; cb_size, state_mask, flags, n_expert
  s_load_b128 s[32:35], s[0:1], 0x58      ; n_x, p_nb1, p_nb2, s_nb1
  s_load_b128 s[36:39], s[0:1], 0x68      ; s_nb2, i_nb1, i_nb2, x_nb1
  s_load_b128 s[40:43], s[0:1], 0x78      ; x_nb2, ids_nb0, ids_nb1, dst_nb1
  s_load_b64  s[44:45], s[0:1], 0x88      ; dst_nb2, n_tok
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s22, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s22, s24
  s_cbranch_scc1 .Lqwm64_exit

  s_lshl_b32   s46, s4, 6                 ; t_base = wg_z * 64
  s_cmp_ge_u32 s46, s45
  s_cbranch_scc1 .Lqwm64_exit
  s_sub_u32    s47, s45, s46
  s_min_u32    s47, s47, 64               ; count = min(64, n_tok - t_base)

  ; Load codebook sh_cb[0..cb_size-1] as FP16 into LDS 0..2047
  s_lshr_b32    s49, s28, 1
  v_mov_b32_e32 v1, v72
.Lqwm64_cb_lp:
  v_cmp_gt_u32_e32 vcc_lo, s49, v1
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm64_cb_dn
  v_lshlrev_b32_e32 v2, 3, v1
  global_load_b64   v[3:4], v2, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_pkrtz_f16_f32_e32 v3, v3, v4
  v_lshlrev_b32_e32 v2, 2, v1
  ds_store_b32      v2, v3
  s_mov_b32 exec_lo, s50
  v_add_nc_u32_e32  v1, 128, v1
  s_branch .Lqwm64_cb_lp
.Lqwm64_cb_dn:
  s_mov_b32 exec_lo, s50
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 32-row strides: s[54:55]=32*p_nb1, s[56:57]=32*s_nb1, s[58:59]=32*i_nb1, s[62:63]=32*x_nb2
  s_lshl_b32 s54, s33, 5
  s_lshr_b32 s55, s33, 27
  s_lshl_b32 s56, s35, 5
  s_lshr_b32 s57, s35, 27
  s_lshl_b32 s58, s37, 5
  s_lshr_b32 s59, s37, 27
  s_lshl_b32 s62, s40, 5
  s_lshr_b32 s63, s40, 27

  s_mov_b32  s65, 0xaaaaaaaa
  s_mov_b32  s66, 0x55555555
  s_lshl_b32 s67, s29, 1
)ASM";
    for (int i = 0; i < 32; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced loader: 128 threads = 32 rows x 4 lanes/row
  v_lshrrev_b32_e32 v56, 2, v72           ; lr0 = tid >> 2 (0..31)
  v_and_b32_e32     v57, 3, v72           ; lk  = tid & 3  (0..3)
  v_add_nc_u32_e32  v62, s22, v56         ; n_global0 = n_base + lr0

  ; bperm_addr for w_prev from (lane - 1) & 31 -> v73
  v_and_b32_e32       v67, 31, v72
  v_subrev_nc_u32_e32 v73, 1,  v67
  v_and_b32_e32       v73, 31, v73
  v_lshlrev_b32_e32   v73, 2,  v73

  ; Row-0 pointers: p_row0 -> v[58:59], s_row0 -> v[60:61], i_row0 -> v[80:81]
  v_mul_lo_u32      v67, v62, s33
  v_mul_hi_u32      v68, v62, s33
  v_add_co_u32      v58, vcc_lo, s8, v67
  v_add_co_ci_u32_e32 v59, vcc_lo, s9, v68, vcc_lo
  v_mul_lo_u32      v67, v62, s35
  v_mul_hi_u32      v68, v62, s35
  v_add_co_u32      v60, vcc_lo, s10, v67
  v_add_co_ci_u32_e32 v61, vcc_lo, s11, v68, vcc_lo
  v_mul_lo_u32      v67, v62, s37
  v_mul_hi_u32      v68, v62, s37
  v_add_co_u32      v80, vcc_lo, s12, v67
  v_add_co_ci_u32_e32 v81, vcc_lo, s13, v68, vcc_lo

  ; x_row0 = x_va + (t_base + lr0) * x_nb2 -> v[70:71]
  v_add_nc_u32_e32  v67, s46, v56
  v_mul_lo_u32      v68, v67, s40
  v_mul_hi_u32      v69, v67, s40
  v_add_co_u32      v70, vcc_lo, s16, v68
  v_add_co_ci_u32_e32 v71, vcc_lo, s17, v69, vcc_lo

  ; LDS write offsets (stride 144 B): sh_W @ 2048 (pass 1: +4608), sh_X @ 11264 (pass B: +4608)
  v_mul_lo_u32      v63, v56, 144
  v_lshlrev_b32_e32 v67, 5,   v57
  v_add_nc_u32_e32  v63, v63, v67
  v_add_nc_u32_e32  v64, 11264, v63       ; lds_x_wr
  v_add_nc_u32_e32  v63, 2048,  v63       ; lds_w_wr

  ; GFX12 Wave WMMA read offsets
  v_and_b32_e32     v67, 15, v72
  v_lshrrev_b32_e32 v68, 5,  v72
  v_lshlrev_b32_e32 v68, 4,  v68
  v_add_nc_u32_e32  v68, v68, v67
  v_mul_lo_u32      v65, v68, 144
  v_add_nc_u32_e32  v65, 2048,  v65       ; w_rd
  v_mul_lo_u32      v66, v67, 144
  v_add_nc_u32_e32  v66, 11264, v66       ; x0_rd
  v_bfe_u32         v67, v72, 4, 1
  v_lshlrev_b32_e32 v67, 4,   v67
  v_add_nc_u32_e32  v65, v65, v67
  v_add_nc_u32_e32  v66, v66, v67

  ; --- Main QTIP R=2 64x64x64 WMMA loop: 4 words (64 weights) -> 16 WMMAs/barrier! ---
  s_mov_b32 s48, 0
.Lqwm64_kloop:
  s_cmp_lt_u32 s48, s25
  s_cbranch_scc0 .Lqwm64_store

  v_add_nc_u32_e32  v74, s48, v57         ; w = w0 + lk
  v_lshrrev_b32_e32 v75, s26, v74
  v_lshlrev_b32_e32 v75, 1,   v75         ; grp_off_bytes
  v_and_b32_e32     v76, s27, v74         ; in_grp_w
  v_lshlrev_b32_e32 v77, 2,   v74         ; w_byte_off
  v_lshlrev_b32_e32 v78, 6,   v74         ; x_k_off = w * 64 B

  v_add_co_u32      v82, vcc_lo, v58, v77
  v_add_co_ci_u32_e32 v83, vcc_lo, 0, v59, vcc_lo
  v_add_co_u32      v84, vcc_lo, v60, v75
  v_add_co_ci_u32_e32 v85, vcc_lo, 0, v61, vcc_lo
  v_add_co_u32      v86, vcc_lo, v80, v75
  v_add_co_ci_u32_e32 v87, vcc_lo, 0, v81, vcc_lo

  v_cmp_ne_u32_e32 vcc_lo, 0, v76
  s_mov_b32        s52, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v76
  s_mov_b32        s51, vcc_lo
  v_cmp_eq_u32_e32 vcc_lo, 0, v57
  s_and_b32        s52, vcc_lo, s52

  v_cmp_gt_u32_e32 vcc_lo, s24, v62
  s_mov_b32        s60, vcc_lo
  v_mov_b32_e32    v48, 0
  v_mov_b32_e32    v49, 0
  v_mov_b32_e32    v52, 0
  v_mov_b32_e32    v53, 0
  s_and_saveexec_b32 s50, s60
  s_cbranch_execz  .Lqwm64_p0_lddn
  global_load_b32  v48, v[82:83], off
  global_load_u16  v49, v[84:85], off
  s_and_saveexec_b32 s53, s51
  s_cbranch_execz  .Lqwm64_p0_i_sk
  global_load_u16  v52, v[86:87], off
.Lqwm64_p0_i_sk:
  s_mov_b32 exec_lo, s53
  s_and_saveexec_b32 s53, s52
  s_cbranch_execz  .Lqwm64_p0_wp_sk
  v_add_co_u32        v67, vcc_lo, -4, v82
  v_add_co_ci_u32_e32 v68, vcc_lo, -1, v83, vcc_lo
  global_load_b32  v53, v[67:68], off
.Lqwm64_p0_wp_sk:
  s_mov_b32 exec_lo, s53
.Lqwm64_p0_lddn:
  s_mov_b32 exec_lo, s50

  v_add_co_u32      v91, vcc_lo, s54, v82
  v_add_co_ci_u32_e32 v92, vcc_lo, s55, v83, vcc_lo
  v_add_co_u32      v93, vcc_lo, s56, v84
  v_add_co_ci_u32_e32 v94, vcc_lo, s57, v85, vcc_lo
  v_add_co_u32      v86, vcc_lo, s58, v86
  v_add_co_ci_u32_e32 v87, vcc_lo, s59, v87, vcc_lo
  v_add_nc_u32_e32  v67, 32, v62
  v_cmp_gt_u32_e32  vcc_lo, s24, v67
  s_mov_b32         s61, vcc_lo
  v_mov_b32_e32     v88, 0
  v_mov_b32_e32     v89, 0
  v_mov_b32_e32     v54, 0
  v_mov_b32_e32     v95, 0
  s_and_saveexec_b32 s50, s61
  s_cbranch_execz   .Lqwm64_p1_lddn
  global_load_b32   v88, v[91:92], off
  global_load_u16   v89, v[93:94], off
  s_and_saveexec_b32 s53, s51
  s_cbranch_execz   .Lqwm64_p1_i_sk
  global_load_u16   v54, v[86:87], off
.Lqwm64_p1_i_sk:
  s_mov_b32 exec_lo, s53
  s_and_saveexec_b32 s53, s52
  s_cbranch_execz   .Lqwm64_p1_wp_sk
  v_add_co_u32        v67, vcc_lo, -4, v91
  v_add_co_ci_u32_e32 v68, vcc_lo, -1, v92, vcc_lo
  global_load_b32   v95, v[67:68], off
.Lqwm64_p1_wp_sk:
  s_mov_b32 exec_lo, s53
.Lqwm64_p1_lddn:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_bfrev_b32_e32   v48, v48
  v_and_b32_e32     v67, s65, v48
  v_lshrrev_b32_e32 v67, 1,   v67
  v_and_b32_e32     v48, s66, v48
  v_lshl_or_b32     v48, v48, 1, v67

  v_bfrev_b32_e32   v88, v88
  v_and_b32_e32     v67, s65, v88
  v_lshrrev_b32_e32 v67, 1,   v67
  v_and_b32_e32     v88, s66, v88
  v_lshl_or_b32     v88, v88, 1, v67

  ds_bpermute_b32   v50, v73, v48
  ds_bpermute_b32   v90, v73, v88
  s_waitcnt lgkmcnt(0)

  s_and_saveexec_b32 s50, s52
  s_cbranch_execz   .Lqwm64_wp_rev_dn
  v_bfrev_b32_e32   v50, v53
  v_and_b32_e32     v67, s65, v50
  v_lshrrev_b32_e32 v67, 1,   v67
  v_and_b32_e32     v50, s66, v50
  v_lshl_or_b32     v50, v50, 1, v67
  v_bfrev_b32_e32   v90, v95
  v_and_b32_e32     v67, s65, v90
  v_lshrrev_b32_e32 v67, 1,   v67
  v_and_b32_e32     v90, s66, v90
  v_lshl_or_b32     v90, v90, 1, v67
.Lqwm64_wp_rev_dn:
  s_mov_b32 exec_lo, s50

  s_and_saveexec_b32 s50, s51
  v_and_b32_e32     v50, s29, v52
  v_and_b32_e32     v90, s29, v54
  s_mov_b32 exec_lo, s50
)ASM";
    for (int p = 0; p < 2; ++p) {
        const std::string plbl = ".Lqwm64_p" + std::to_string(p);
        const int vw   = (p == 0) ? 48 : 88;
        const int vsc  = (p == 0) ? 49 : 89;
        const int vwp  = (p == 0) ? 50 : 90;
        const int smsk = (p == 0) ? 60 : 61;
        static const int kH0[8] = { 32, 33, 34, 35, 36, 37, 38, 39 };
        static const int kH1[8] = { 40, 41, 42, 43, 52, 53, 54, 55 };
        auto emit_wm64_addr = [&](int dst_v, int k) {
            char step[160];
            if (k <= 3) {
                std::snprintf(step, sizeof(step),
                    "  v_alignbit_b32    v%d, v%d, v%d, %d\n"
                    "  v_and_b32_e32     v%d, s67, v%d\n",
                    dst_v, vwp, vw, 29 - k * 2, dst_v, dst_v);
            } else if (k <= 14) {
                std::snprintf(step, sizeof(step),
                    "  v_lshrrev_b32_e32 v%d, %d, v%d\n"
                    "  v_and_b32_e32     v%d, s67, v%d\n",
                    dst_v, 29 - k * 2, vw, dst_v, dst_v);
            } else {
                std::snprintf(step, sizeof(step),
                    "  v_lshlrev_b32_e32 v%d, 1, v%d\n"
                    "  v_and_b32_e32     v%d, s67, v%d\n",
                    dst_v, vw, dst_v, dst_v);
            }
            s += step;
        };
        char pbuf[512];
        std::snprintf(pbuf, sizeof(pbuf),
            "  v_mov_b32_e32    v44, 0\n  v_mov_b32_e32    v45, 0\n  v_mov_b32_e32    v46, 0\n  v_mov_b32_e32    v47, 0\n"
            "  v_mov_b32_e32    v32, 0\n  v_mov_b32_e32    v33, 0\n  v_mov_b32_e32    v34, 0\n  v_mov_b32_e32    v35, 0\n"
            "  s_and_saveexec_b32 s50, s%d\n"
            "  s_cbranch_execz  %s_st\n"
            "  v_pack_b32_f16   v82, v%d, v%d\n",
            smsk, plbl.c_str(), vsc, vsc);
        s += pbuf;
        for (int k = 0; k < 8; ++k) emit_wm64_addr(kH0[k], k);
        for (int k = 0; k < 8; ++k) {
            char ld[64];
            std::snprintf(ld, sizeof(ld), "  ds_load_u16       v%d, v%d\n", kH0[k], kH0[k]);
            s += ld;
        }
        for (int k = 0; k < 8; ++k) emit_wm64_addr(kH1[k], 8 + k);
        for (int k = 0; k < 8; ++k) {
            char ld[64];
            std::snprintf(ld, sizeof(ld), "  ds_load_u16       v%d, v%d\n", kH1[k], kH1[k]);
            s += ld;
        }
        s += "  s_waitcnt lgkmcnt(8)\n"
             "  v_pack_b32_f16    v44, v32, v33\n"
             "  v_pack_b32_f16    v45, v34, v35\n"
             "  v_pack_b32_f16    v46, v36, v37\n"
             "  v_pack_b32_f16    v47, v38, v39\n"
             "  v_pk_mul_f16      v44, v44, v82\n"
             "  v_pk_mul_f16      v45, v45, v82\n"
             "  v_pk_mul_f16      v46, v46, v82\n"
             "  v_pk_mul_f16      v47, v47, v82\n"
             "  s_waitcnt lgkmcnt(0)\n"
             "  v_pack_b32_f16    v32, v40, v41\n"
             "  v_pack_b32_f16    v33, v42, v43\n"
             "  v_pack_b32_f16    v34, v52, v53\n"
             "  v_pack_b32_f16    v35, v54, v55\n"
             "  v_pk_mul_f16      v32, v32, v82\n"
             "  v_pk_mul_f16      v33, v33, v82\n"
             "  v_pk_mul_f16      v34, v34, v82\n"
             "  v_pk_mul_f16      v35, v35, v82\n";
        char st[256];
        std::snprintf(st, sizeof(st),
            "%s_st:\n"
            "  s_mov_b32 exec_lo, s50\n"
            "  ds_store_b128 v63, v[44:47] offset:%d\n"
            "  ds_store_b128 v63, v[32:35] offset:%d\n",
            plbl.c_str(), p * 4608, p * 4608 + 16);
        s += st;
    }
    s += R"ASM(
  ; 2-pass X load: Pass A (tokens 0..31 -> sh_X + 0), Pass B (tokens 32..63 -> sh_X + 4608)
  v_add_co_u32      v82, vcc_lo, v70, v78
  v_add_co_ci_u32_e32 v83, vcc_lo, 0, v71, vcc_lo
  v_cmp_gt_u32_e32  vcc_lo, s47, v56
  s_mov_b32         s64, vcc_lo
  s_and_saveexec_b32 s50, s64
  s_cbranch_execz .Lqwm64_xa_sk
  global_load_b128  v[32:35], v[82:83], off
  global_load_b128  v[36:39], v[82:83], off offset:16
  global_load_b128  v[40:43], v[82:83], off offset:32
  global_load_b128  v[44:47], v[82:83], off offset:48
.Lqwm64_xa_sk:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  v_mov_b32_e32 v54, 0
  v_mov_b32_e32 v55, 0
  s_and_saveexec_b32 s50, s64
  v_cvt_pkrtz_f16_f32_e32 v48, v32, v33
  v_cvt_pkrtz_f16_f32_e32 v49, v34, v35
  v_cvt_pkrtz_f16_f32_e32 v50, v36, v37
  v_cvt_pkrtz_f16_f32_e32 v51, v38, v39
  v_cvt_pkrtz_f16_f32_e32 v52, v40, v41
  v_cvt_pkrtz_f16_f32_e32 v53, v42, v43
  v_cvt_pkrtz_f16_f32_e32 v54, v44, v45
  v_cvt_pkrtz_f16_f32_e32 v55, v46, v47
  s_mov_b32 exec_lo, s50
  ds_store_b128 v64, v[48:51] offset:0
  ds_store_b128 v64, v[52:55] offset:16

  s_cmp_gt_u32 s47, 32
  s_cbranch_scc0 .Lqwm64_xb_done
  v_add_co_u32      v82, vcc_lo, s62, v82
  v_add_co_ci_u32_e32 v83, vcc_lo, s63, v83, vcc_lo
  v_add_nc_u32_e32  v67, 32, v56
  v_cmp_gt_u32_e32  vcc_lo, s47, v67
  s_mov_b32         s64, vcc_lo
  s_and_saveexec_b32 s50, s64
  s_cbranch_execz .Lqwm64_xb_sk
  global_load_b128  v[32:35], v[82:83], off
  global_load_b128  v[36:39], v[82:83], off offset:16
  global_load_b128  v[40:43], v[82:83], off offset:32
  global_load_b128  v[44:47], v[82:83], off offset:48
.Lqwm64_xb_sk:
  s_mov_b32 exec_lo, s50
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v48, 0
  v_mov_b32_e32 v49, 0
  v_mov_b32_e32 v50, 0
  v_mov_b32_e32 v51, 0
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  v_mov_b32_e32 v54, 0
  v_mov_b32_e32 v55, 0
  s_and_saveexec_b32 s50, s64
  v_cvt_pkrtz_f16_f32_e32 v48, v32, v33
  v_cvt_pkrtz_f16_f32_e32 v49, v34, v35
  v_cvt_pkrtz_f16_f32_e32 v50, v36, v37
  v_cvt_pkrtz_f16_f32_e32 v51, v38, v39
  v_cvt_pkrtz_f16_f32_e32 v52, v40, v41
  v_cvt_pkrtz_f16_f32_e32 v53, v42, v43
  v_cvt_pkrtz_f16_f32_e32 v54, v44, v45
  v_cvt_pkrtz_f16_f32_e32 v55, v46, v47
  s_mov_b32 exec_lo, s50
  ds_store_b128 v64, v[48:51] offset:4608
  ds_store_b128 v64, v[52:55] offset:4624
.Lqwm64_xb_done:

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        const int off = kk * 32;
        char wbuf[1536];
        std::snprintf(wbuf, sizeof(wbuf),
            "  ds_load_b128 v[32:35], v65 offset:%d\n"
            "  ds_load_b128 v[36:39], v66 offset:%d\n"
            "  s_cmp_gt_u32 s47, 16\n"
            "  s_cbranch_scc0 .Lqwm64_k1_%d\n"
            "  ds_load_b128 v[40:43], v66 offset:%d\n"
            "  s_waitcnt lgkmcnt(1)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7], v[36:39], v[32:35], v[0:7]\n"
            "  s_cmp_gt_u32 s47, 32\n"
            "  s_cbranch_scc0 .Lqwm64_k2_%d\n"
            "  ds_load_b128 v[36:39], v66 offset:%d\n"
            "  s_waitcnt lgkmcnt(1)\n"
            "  v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[32:35], v[8:15]\n"
            "  s_cmp_gt_u32 s47, 48\n"
            "  s_cbranch_scc0 .Lqwm64_k3_%d\n"
            "  ds_load_b128 v[40:43], v66 offset:%d\n"
            "  s_waitcnt lgkmcnt(1)\n"
            "  v_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[32:35], v[16:23]\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[24:31], v[40:43], v[32:35], v[24:31]\n"
            "  s_branch .Lqwm64_kd_%d\n"
            ".Lqwm64_k3_%d:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[32:35], v[16:23]\n"
            "  s_branch .Lqwm64_kd_%d\n"
            ".Lqwm64_k2_%d:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[32:35], v[8:15]\n"
            "  s_branch .Lqwm64_kd_%d\n"
            ".Lqwm64_k1_%d:\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_wmma_f32_16x16x16_f16 v[0:7], v[36:39], v[32:35], v[0:7]\n"
            ".Lqwm64_kd_%d:\n",
            off, off, kk, 2304 + off, kk, 4608 + off, kk, 6912 + off,
            kk, kk, kk, kk, kk, kk, kk);
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s48, s48, 4
  s_branch .Lqwm64_kloop

.Lqwm64_store:
  v_and_b32_e32     v40, 15, v72
  v_lshrrev_b32_e32 v41, 5,  v72
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s22, v40         ; n_out
  v_bfe_u32         v41, v72, 4, 1
  v_lshlrev_b32_e32 v41, 3,   v41         ; half * 8

  v_cmp_gt_u32_e32 vcc_lo, s24, v40
  s_and_saveexec_b32 s50, vcc_lo
  s_cbranch_execz .Lqwm64_exit
  v_lshlrev_b32_e32 v42, 2, v40

  ; Optional SpQR CSR setup (flags & 4)
  v_mov_b32_e32 v52, 0
  v_mov_b32_e32 v53, 0
  s_and_b32     s55, s30, 4
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Lqwm64_no_csr_init
  s_load_b128   s[8:11],  s[0:1], 0x90    ; rp_va, ci_va
  s_load_b64    s[12:13], s[0:1], 0xa0    ; cv_va
  s_and_b32     s56, s30, 8               ; csr_f16
  s_waitcnt lgkmcnt(0)
  v_lshlrev_b32_e32 v43, 2, v40
  global_load_b64   v[52:53], v43, s[8:9]
  s_waitcnt vmcnt(0)
.Lqwm64_no_csr_init:

  v_mov_b32_e32 v74, 0
  s_and_b32     s58, s30, 16
  s_cmp_eq_u32  s58, 0
  s_cbranch_scc1 .Lqwm64_no_bias_init
  s_load_b64    s[14:15], s[0:1], 0xa8
  s_and_b32     s59,      s30,    32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32  s59, 0
  s_cbranch_scc1 .Lqwm64_bias_f32
  v_lshlrev_b32_e32 v43, 1, v40
  global_load_u16   v74, v43, s[14:15]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v74, v74
  s_branch .Lqwm64_no_bias_init
.Lqwm64_bias_f32:
  global_load_b32   v74, v42, s[14:15]
  s_waitcnt vmcnt(0)
.Lqwm64_no_bias_init:
)ASM";
    for (int h = 0; h < 4; ++h) {
        if (h > 0) {
            char hb[128];
            std::snprintf(hb, sizeof(hb), "  s_cmp_le_u32 s47, %d\n  s_cbranch_scc1 .Lqwm64_exit\n", h * 16);
            s += hb;
        }
        for (int r = 0; r < 8; ++r) {
            const int acc = h * 8 + r;
            const int t_off = h * 16 + r;
            char sbuf[4096];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v43, %d, v41\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s47, v43\n"
                "  s_and_saveexec_b32 s51, vcc_lo\n"
                "  s_cbranch_execz .Lqwm64_sk_%d\n"
                "  v_add_nc_u32_e32 v45, s46, v43\n"
                "  s_cmp_eq_u32 s55, 0\n"
                "  s_cbranch_scc1 .Lqwm64_nc_%d\n"
                "  v_cmp_lt_u32_e32 vcc_lo, v52, v53\n"
                "  s_and_saveexec_b32 s52, vcc_lo\n"
                "  s_cbranch_execz .Lqwm64_cd_%d\n"
                "  v_mul_lo_u32      v47, v45, s40\n"
                "  v_mul_hi_u32      v48, v45, s40\n"
                "  v_add_co_u32      v54, vcc_lo, s16, v47\n"
                "  v_add_co_ci_u32_e32 v55, vcc_lo, s17, v48, vcc_lo\n"
                "  v_mov_b32_e32     v58, v52\n"
                ".Lqwm64_cl_%d:\n"
                "  v_cmp_lt_u32_e32  vcc_lo, v58, v53\n"
                "  s_and_saveexec_b32 s53, vcc_lo\n"
                "  s_cbranch_execz   .Lqwm64_cb_%d\n"
                "  v_lshlrev_b32_e32 v59, 2, v58\n"
                "  global_load_b32   v60, v59, s[10:11]\n"
                "  s_cmp_eq_u32      s56, 0\n"
                "  s_cbranch_scc1    .Lqwm64_cf_%d\n"
                "  v_lshlrev_b32_e32 v61, 1, v58\n"
                "  global_load_u16   v62, v61, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cvt_f32_f16_e32 v62, v62\n"
                "  s_branch          .Lqwm64_cx_%d\n"
                ".Lqwm64_cf_%d:\n"
                "  global_load_b32   v62, v59, s[12:13]\n"
                "  s_waitcnt vmcnt(0)\n"
                ".Lqwm64_cx_%d:\n"
                "  v_lshlrev_b32_e32 v60, 2, v60\n"
                "  v_add_co_u32      v47, vcc_lo, v54, v60\n"
                "  v_add_co_ci_u32_e32 v48, vcc_lo, 0, v55, vcc_lo\n"
                "  global_load_b32   v63, v[47:48], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32    v%d, v62, v63\n"
                "  v_add_nc_u32_e32  v58, 1, v58\n"
                "  s_mov_b32         exec_lo, s53\n"
                "  s_branch          .Lqwm64_cl_%d\n"
                ".Lqwm64_cb_%d:\n"
                "  s_mov_b32         exec_lo, s53\n"
                ".Lqwm64_cd_%d:\n"
                "  s_mov_b32         exec_lo, s52\n"
                ".Lqwm64_nc_%d:\n"
                "  v_add_f32_e32     v%d, v%d, v74\n"
                "  v_mul_lo_u32      v47, v45, s44\n"
                "  v_mul_hi_u32      v48, v45, s44\n"
                "  v_add_co_u32      v49, vcc_lo, s20, v47\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, s21, v48, vcc_lo\n"
                "  v_add_co_u32      v49, vcc_lo, v49, v42\n"
                "  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo\n"
                "  global_store_b32  v[49:50], v%d, off\n"
                ".Lqwm64_sk_%d:\n"
                "  s_mov_b32 exec_lo, s51\n",
                t_off, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc, acc);
            s += sbuf;
        }
    }
    s += R"ASM(.Lqwm64_exit:
  s_endpgm
.end_kernel
)ASM";
}

} // namespace ggml_kiln
