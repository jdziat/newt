#pragma once

// =============================================================================
// Llama StateQuant: Fused Quantized Gated DeltaNet KILN Kernels
// Targets:
//   - AMD RDNA3 / RDNA3.5 (gfx1100..gfx1151, Strix Halo) - native Wave32
//   - AMD CDNA2 / CDNA3   (gfx908, gfx90a, gfx942 MI325X, gfx950) - native Wave64
//
// Kernels:
//   1. statequant_damp_int8_gdn_step :
//      Fused DAMP INT8 dequantize -> Gated DeltaNet recurrence update ->
//      dynamic per-column FP16 scale recompute -> in-place symmetric INT8 repack.
//      Grid = { V, H, 1 }, WG = { 32, 1, 1 } (GFX11) / { 64, 1, 1 } (GFX9 w/ lanes 0..31).
//      Precondition (caller-enforced): K == 128 (4 elements per lane in registers, zero spills).
//      Any other K exits the kernel early without modifying state or dst.
//
//   2. statequant_leap_int4_gdn_step :
//      Fused LeapQuant INT4 signed-nibble (offset-8, group-32 FP16 scale)
//      dequantize -> Gated DeltaNet recurrence update -> optional window FP32
//      staging store (when s_f32_out_va != 0) OR in-place boundary INT4 repack.
//      Grid = { V, H, 1 }, WG = { 32, 1, 1 } (GFX11) / { 64, 1, 1 } (GFX9 w/ lanes 0..31).
//      Precondition (caller-enforced): K == 128 (4 groups of 32 elements, 1 element per lane).
//      Any other K exits the kernel early without modifying state or dst.
// =============================================================================

#include <cstdint>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_statequant_damp_int8_t {
    uint64_t q_va;       // 0x00: [H, 128] F32 (caller precondition: K == 128)
    uint64_t k_va;       // 0x08: [H, 128] F32
    uint64_t v_va;       // 0x10: [H, V] F32
    uint64_t g_va;       // 0x18: [H]    F32 (log-decay g_h)
    uint64_t beta_va;    // 0x20: [H]    F32 (write gate beta_h)
    uint64_t s_q8_va;    // 0x28: [H, V, 128] int8_t (column-contiguous transposed state)
    uint64_t s_scale_va; // 0x30: [H, V] uint16_t (FP16 per-column scale)
    uint64_t dst_va;     // 0x38: [H, V] F32 output y
    uint32_t H;          // 0x40
    uint32_t K;          // 0x44 (must be 128; kernel guards K == 128)
    uint32_t V;          // 0x48
    float    scale;      // 0x4c (1 / sqrt(K))
};
static_assert(sizeof(ka_statequant_damp_int8_t) == 80, "ka_statequant_damp_int8_t size");

struct alignas(8) ka_statequant_leap_int4_t {
    uint64_t q_va;         // 0x00: [H, 128] F32 (caller precondition: K == 128)
    uint64_t k_va;         // 0x08: [H, 128] F32
    uint64_t v_va;         // 0x10: [H, V] F32
    uint64_t g_va;         // 0x18: [H]    F32 (log-decay g_h)
    uint64_t beta_va;      // 0x20: [H]    F32 (write gate beta_h)
    uint64_t s_q4_va;      // 0x28: [H, V, 64] uint8_t (packed offset-8 signed nibbles)
    uint64_t s_scale_va;   // 0x30: [H, V, 4] uint16_t (FP16 group-32 scales)
    uint64_t dst_va;       // 0x38: [H, V] F32 output y
    uint32_t H;            // 0x40
    uint32_t K;            // 0x44 (must be 128; kernel guards K == 128)
    uint32_t V;            // 0x48
    float    scale;        // 0x4c (1 / sqrt(K))
    uint64_t s_f32_out_va; // 0x50: optional [H, V, 128] F32 window staging buffer (0 = repack INT4 in-place)
};
static_assert(sizeof(ka_statequant_leap_int4_t) == 88, "ka_statequant_leap_int4_t size");

struct alignas(8) ka_statequant_pack_t {
    uint64_t f32_va;   // 0x00: [H, V, 128] F32 (caller precondition: K == 128)
    uint64_t q_va;     // 0x08: [H, V, 128] int8_t (DAMP) or [H, V, 64] uint8_t (LEAP)
    uint64_t scale_va; // 0x10: [H, V] uint16_t (DAMP) or [H, V, 4] uint16_t (LEAP)
    uint32_t H;        // 0x18
    uint32_t K;        // 0x1c (must be 128; kernel guards K == 128)
    uint32_t V;        // 0x20
    uint32_t pad;      // 0x24
};
static_assert(sizeof(ka_statequant_pack_t) == 40, "ka_statequant_pack_t size");

namespace detail_sq {

static inline void emit_lds_reduce_32(std::string & out, const char * op_mnem,
                                      int v_val, int v_lds_self, int v_peer, int v_paddr, int v_other,
                                      bool is_gfx9) {
    const char * ds_st = is_gfx9 ? "ds_write_b32" : "ds_store_b32";
    const char * ds_ld = is_gfx9 ? "ds_read_b32"  : "ds_load_b32";
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "  %s v%d, v%d\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_barrier\n",
        ds_st, v_lds_self, v_val);
    out += buf;

    const int masks[5] = { 16, 8, 4, 2, 1 };
    for (int m = 0; m < 5; ++m) {
        std::snprintf(buf, sizeof(buf),
            "  v_xor_b32_e32 v%d, %d, v0\n"
            "  v_lshlrev_b32_e32 v%d, 2, v%d\n"
            "  %s v%d, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  %s v%d, v%d, v%d\n"
            "  %s v%d, v%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n",
            v_peer, masks[m],
            v_paddr, v_peer,
            ds_ld, v_other, v_paddr,
            op_mnem, v_val, v_val, v_other,
            ds_st, v_lds_self, v_val);
        out += buf;
    }
}

static inline void emit_damp_int8_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4  = is_gfx9 ? "s_load_dwordx4"     : "s_load_b128";
    const char * g_ld32 = is_gfx9 ? "global_load_dword"  : "global_load_b32";
    const char * g_ld16 = is_gfx9 ? "global_load_ushort" : "global_load_u16";
    const char * g_ld8  = is_gfx9 ? "global_load_ubyte"  : "global_load_u8";
    const char * g_st32 = is_gfx9 ? "global_store_dword" : "global_store_b32";
    const char * g_st16 = is_gfx9 ? "global_store_short" : "global_store_b16";
    const char * g_st8  = is_gfx9 ? "global_store_byte"  : "global_store_b8";
    const char * v_add  = is_gfx9 ? "v_add_u32_e32"      : "v_add_nc_u32_e32";

    char buf[4096];
    std::snprintf(buf, sizeof(buf),
        ".kernel statequant_damp_int8_gdn_step\n"
        "  %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs 44\n"
        "  .sgprs 48\n"
        "  .lds 256\n"
        "  .kernarg_size 80\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 80\n\n"
        "  ; s2 = col (0..V-1), s3 = h (0..H-1)\n"
        "  %s s[4:7],   s[0:1], 0x00   ; q_va[4:5], k_va[6:7]\n"
        "  %s s[8:11],  s[0:1], 0x10   ; v_va[8:9], g_va[10:11]\n"
        "  %s s[12:15], s[0:1], 0x20   ; beta_va[12:13], s_q8_va[14:15]\n"
        "  %s s[16:19], s[0:1], 0x30   ; s_scale_va[16:17], dst_va[18:19]\n"
        "  %s s[20:23], s[0:1], 0x40   ; H(20), K(21), V(22), scale(23)\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_cmp_eq_u32 s21, 128\n"
        "  s_cbranch_scc0 .Lsq_damp_exit\n\n",
        is_gfx9 ? ".wave64" : ".wave32",
        is_gfx9 ? 64 : 32,
        s_ld4, s_ld4, s_ld4, s_ld4, s_ld4);
    out += buf;

    if (is_gfx9) {
        out +=
            "  ; Wave32-on-Wave64 lane mask (lanes 0..31 active)\n"
            "  v_cmp_gt_u32_e32 vcc, 32, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[40:41], vcc\n"
            "  s_nop 1\n\n";
    }

    // Compute per-(h, col) scalar offsets:
    //   s24 = h * V + col              (linear hv index)
    //   s25 = s24 * 4                  (F32 byte offset for v, dst)
    //   s26 = s24 * 2                  (F16 byte offset for s_scale)
    //   s27 = s24 * 128                (INT8 byte offset for s_q8, K=128)
    //   s28 = h * 4                    (F32 byte offset for g, beta)
    //   s29 = h * 512                  (F32 byte offset for q, k: h * 128 * 4)
    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32 s24, s3, s22\n"
        "  s_add_u32 s24, s24, s2\n"
        "  s_lshl_b32 s25, s24, 2\n"
        "  s_lshl_b32 s26, s24, 1\n"
        "  s_lshl_b32 s27, s24, 7\n"
        "  s_lshl_b32 s28, s3, 2\n"
        "  s_lshl_b32 s29, s3, 9\n\n"
        "  ; v1 = tid * 4 (LDS byte offset)\n"
        "  v_lshlrev_b32_e32 v1, 2, v0\n\n"
        "  ; Load scalar g_log (v2), beta (v3), v_col (v4), s_scale_f16 -> f32 (v5)\n"
        "  v_mov_b32_e32 v30, s28\n"
        "  %s v2, v30, s[10:11]\n"
        "  %s v3, v30, s[12:13]\n"
        "  v_mov_b32_e32 v31, s25\n"
        "  %s v4, v31, s[8:9]\n"
        "  v_mov_b32_e32 v32, s26\n"
        "  %s v5, v32, s[16:17]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_cvt_f32_f16_e32 v5, v5\n"
        "  ; alpha = exp(g_log) = exp2(g_log * log2(e)), log2(e) = 0x3fb8aa3b\n"
        "  v_mul_f32_e32 v2, 0x3fb8aa3b, v2\n"
        "  v_exp_f32_e32 v2, v2\n"
        "%s"
        "  ; v6 = alpha * s_scale\n"
        "  v_mul_f32_e32 v6, v2, v5\n\n",
        g_ld32, g_ld32, g_ld32, g_ld16,
        is_gfx9 ? "  s_nop 0\n" : "");
    out += buf;

    // Load 4 elements per lane (r=0..3 -> i = tid + r*32):
    //   s_val in v[8:11], k in v[12:15], q in v[16:19]
    for (int r = 0; r < 4; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  ; Load chunk r=%d (elem = tid + %d)\n"
            "  %s v33, %d, v0\n"
            "  %s v34, s27, v33\n"
            "  %s v%d, v34, s[14:15]\n"
            "  v_lshlrev_b32_e32 v35, 2, v33\n"
            "  %s v35, s29, v35\n"
            "  %s v%d, v35, s[6:7]\n"
            "  %s v%d, v35, s[4:5]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshlrev_b32_e32 v%d, 24, v%d\n"
            "  v_ashrrev_i32_e32 v%d, 24, v%d\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_mul_f32_e32 v%d, v%d, v6\n",
            r, r * 32,
            v_add, r * 32,
            v_add,
            g_ld8, 8 + r,
            v_add,
            g_ld32, 12 + r,
            g_ld32, 16 + r,
            8 + r, 8 + r,
            8 + r, 8 + r,
            8 + r, 8 + r,
            8 + r, 8 + r);
        out += buf;
    }

    // Compute kv_part = sum_r s_r * k_r in v20
    out +=
        "\n  ; kv_part = sum_r (alpha * S[r, col]) * k[r]\n"
        "  v_mul_f32_e32 v20, v8,  v12\n"
        "  v_fma_f32     v20, v9,  v13, v20\n"
        "  v_fma_f32     v20, v10, v14, v20\n"
        "  v_fma_f32     v20, v11, v15, v20\n";

    emit_lds_reduce_32(out, "v_add_f32_e32", 20, 1, 36, 37, 38, is_gfx9);

    // delta = (v_col - kv_col) * beta -> v21
    // Update s_r += k_r * delta, accumulate y_part (v22) = sum s_r * q_r, amax_part (v23) = max |s_r|
    out +=
        "\n  ; delta = (v_col - kv_col) * beta\n"
        "  v_sub_f32_e32 v21, v4, v20\n"
        "  v_mul_f32_e32 v21, v21, v3\n"
        "  v_fma_f32 v8,  v12, v21, v8\n"
        "  v_fma_f32 v9,  v13, v21, v9\n"
        "  v_fma_f32 v10, v14, v21, v10\n"
        "  v_fma_f32 v11, v15, v21, v11\n\n"
        "  ; y_part = sum_r s_r * q_r\n"
        "  v_mul_f32_e32 v22, v8,  v16\n"
        "  v_fma_f32     v22, v9,  v17, v22\n"
        "  v_fma_f32     v22, v10, v18, v22\n"
        "  v_fma_f32     v22, v11, v19, v22\n";

    emit_lds_reduce_32(out, "v_add_f32_e32", 22, 1, 36, 37, 38, is_gfx9);

    // amax_part = max_r |s_r| -> v23
    out +=
        "\n  ; amax_part = max_r |s_r|\n"
        "  v_and_b32_e32 v23, 0x7fffffff, v8\n"
        "  v_and_b32_e32 v36, 0x7fffffff, v9\n"
        "  v_max_f32_e32 v23, v23, v36\n"
        "  v_and_b32_e32 v36, 0x7fffffff, v10\n"
        "  v_max_f32_e32 v23, v23, v36\n"
        "  v_and_b32_e32 v36, 0x7fffffff, v11\n"
        "  v_max_f32_e32 v23, v23, v36\n";

    emit_lds_reduce_32(out, "v_max_f32_e32", 23, 1, 36, 37, 38, is_gfx9);

    // Compute new_scale = amax / 127.0f (1/127 = 0x3c010204), convert to FP16, recompute exact F32 scale & inv_scale
    // Lane 0 writes dst[h, col] = y_col * scale and s_scale[h, col] = new_scale_f16
    if (is_gfx9) {
        std::snprintf(buf, sizeof(buf),
            "\n  ; new_scale_f16 = f16(amax / 127.0f)\n"
            "  v_mul_f32_e32     v24, 0x3c010204, v23\n"
            "  v_cvt_f16_f32_e32 v25, v24\n"
            "  v_cvt_f32_f16_e32 v24, v25\n"
            "  ; safe inv_scale = (new_scale > 0) ? rcp(new_scale) : 0\n"
            "  v_rcp_f32_e32     v26, v24\n"
            "  s_nop 0\n"
            "  v_cmp_lt_f32_e32  vcc, 0, v24\n"
            "  v_cndmask_b32_e32 v26, 0, v26, vcc\n\n"
            "  ; Lane 0 stores dst[h, col] and s_scale[h, col]\n"
            "  v_cmp_eq_u32_e32  vcc, 0, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[42:43], vcc\n"
            "  s_nop 1\n"
            "  v_mul_f32_e32 v22, s23, v22\n"
            "  v_mov_b32_e32 v31, s25\n"
            "  %s v31, v22, s[18:19]\n"
            "  v_mov_b32_e32 v32, s26\n"
            "  %s v32, v25, s[16:17]\n"
            "  s_mov_b64 exec, s[42:43]\n"
            "  s_nop 1\n\n",
            g_st32,
            g_st16);
        out += buf;
    } else {
        out +=
            "\n  ; new_scale_f16 = f16(amax / 127.0f)\n"
            "  v_mul_f32_e32     v24, 0x3c010204, v23\n"
            "  v_cvt_f16_f32_e32 v25, v24\n"
            "  v_cvt_f32_f16_e32 v24, v25\n"
            "  v_rcp_f32_e32     v26, v24\n"
            "  v_cmp_lt_f32_e32  vcc_lo, 0, v24\n"
            "  v_cndmask_b32_e32 v26, 0, v26, vcc_lo\n\n"
            "  v_cmp_eq_u32_e32  vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s42, vcc_lo\n"
            "  v_mul_f32_e32 v22, s23, v22\n"
            "  v_mov_b32_e32 v31, s25\n"
            "  global_store_b32 v31, v22, s[18:19]\n"
            "  v_mov_b32_e32 v32, s26\n"
            "  global_store_b16 v32, v25, s[16:17]\n"
            "  s_mov_b32 exec_lo, s42\n\n";
    }

    // Requantize & store 4 INT8 elements back to s_q8
    // 127.0f = 0x42fe0000, -127.0f = 0xc2fe0000
    for (int r = 0; r < 4; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32     v36, v%d, v26\n"
            "  v_rndne_f32_e32   v36, v36\n"
            "  v_min_f32_e32     v36, 0x42fe0000, v36\n"
            "  v_max_f32_e32     v36, 0xc2fe0000, v36\n"
            "  v_cvt_i32_f32_e32 v36, v36\n"
            "  %s v33, %d, v0\n"
            "  %s v34, s27, v33\n"
            "  %s v34, v36, s[14:15]\n",
            8 + r,
            v_add, r * 32,
            v_add,
            g_st8);
        out += buf;
    }

    out += is_gfx9
        ? "  s_waitcnt vmcnt(0)\n.Lsq_damp_exit:\n  s_endpgm\n.end_kernel\n\n"
        : "  s_waitcnt_vscnt null, 0\n.Lsq_damp_exit:\n  s_endpgm\n.end_kernel\n\n";
}

static inline void emit_leap_int4_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4  = is_gfx9 ? "s_load_dwordx4"     : "s_load_b128";
    const char * s_ld2  = is_gfx9 ? "s_load_dwordx2"     : "s_load_b64";
    const char * g_ld32 = is_gfx9 ? "global_load_dword"  : "global_load_b32";
    const char * g_ld16 = is_gfx9 ? "global_load_ushort" : "global_load_u16";
    const char * g_ld8  = is_gfx9 ? "global_load_ubyte"  : "global_load_u8";
    const char * g_st32 = is_gfx9 ? "global_store_dword" : "global_store_b32";
    const char * g_st16 = is_gfx9 ? "global_store_short" : "global_store_b16";
    const char * g_st8  = is_gfx9 ? "global_store_byte"  : "global_store_b8";
    const char * ds_st  = is_gfx9 ? "ds_write_b32"       : "ds_store_b32";
    const char * ds_ld  = is_gfx9 ? "ds_read_b32"        : "ds_load_b32";
    const char * v_add  = is_gfx9 ? "v_add_u32_e32"      : "v_add_nc_u32_e32";

    char buf[4096];
    std::snprintf(buf, sizeof(buf),
        ".kernel statequant_leap_int4_gdn_step\n"
        "  %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs 44\n"
        "  .sgprs 48\n"
        "  .lds 256\n"
        "  .kernarg_size 88\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 88\n\n"
        "  %s s[4:7],   s[0:1], 0x00   ; q_va[4:5], k_va[6:7]\n"
        "  %s s[8:11],  s[0:1], 0x10   ; v_va[8:9], g_va[10:11]\n"
        "  %s s[12:15], s[0:1], 0x20   ; beta_va[12:13], s_q4_va[14:15]\n"
        "  %s s[16:19], s[0:1], 0x30   ; s_scale_va[16:17], dst_va[18:19]\n"
        "  %s s[20:23], s[0:1], 0x40   ; H(20), K(21), V(22), scale(23)\n"
        "  %s s[24:25], s[0:1], 0x50   ; s_f32_out_va[24:25]\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_cmp_eq_u32 s21, 128\n"
        "  s_cbranch_scc0 .Lsq_leap_exit\n\n",
        is_gfx9 ? ".wave64" : ".wave32",
        is_gfx9 ? 64 : 32,
        s_ld4, s_ld4, s_ld4, s_ld4, s_ld4, s_ld2);
    out += buf;

    if (is_gfx9) {
        out +=
            "  v_cmp_gt_u32_e32 vcc, 32, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[40:41], vcc\n"
            "  s_nop 1\n\n";
    }

    // s26 = h * V + col
    // s27 = s26 * 4    (F32 byte offset for v, dst)
    // s28 = s26 * 8    (FP16 group_scale base: 4 groups * 2B = 8B per col)
    // s29 = s26 * 64   (packed INT4 base: K/2 = 64B per col)
    // s30 = h * 4      (F32 byte offset for g, beta)
    // s31 = h * 512    (F32 byte offset for q, k)
    // s32 = s26 * 512  (F32 window staging base: K*4 = 512B per col)
    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32  s26, s3, s22\n"
        "  s_add_u32  s26, s26, s2\n"
        "  s_lshl_b32 s27, s26, 2\n"
        "  s_lshl_b32 s28, s26, 3\n"
        "  s_lshl_b32 s29, s26, 6\n"
        "  s_lshl_b32 s30, s3, 2\n"
        "  s_lshl_b32 s31, s3, 9\n"
        "  s_lshl_b32 s32, s26, 9\n\n"
        "  v_lshlrev_b32_e32 v1, 2, v0\n"
        "  v_mov_b32_e32 v30, s30\n"
        "  %s v2, v30, s[10:11]\n"
        "  %s v3, v30, s[12:13]\n"
        "  v_mov_b32_e32 v31, s27\n"
        "  %s v4, v31, s[8:9]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_mul_f32_e32 v2, 0x3fb8aa3b, v2\n"
        "  v_exp_f32_e32 v2, v2\n"
        "%s\n",
        g_ld32, g_ld32, g_ld32,
        is_gfx9 ? "  s_nop 0\n" : "");
    out += buf;

    // Unpack 4 groups of 32 (g = 0..3):
    //   elem = g*32 + tid; byte = g*16 + (tid >> 1); nibble = (tid & 1) ? (b >> 4) : (b & 0xF)
    //   s_val = alpha * scale_g * float((int)nibble - 8)
    for (int g = 0; g < 4; ++g) {
        std::snprintf(buf, sizeof(buf),
            "  ; Group g=%d (elems %d..%d)\n"
            "  v_mov_b32_e32 v33, s28\n"
            "  %s v33, %d, v33\n"
            "  %s v5, v33, s[16:17]\n"
            "  v_lshrrev_b32_e32 v34, 1, v0\n"
            "  %s v34, %d, v34\n"
            "  %s v34, s29, v34\n"
            "  %s v%d, v34, s[14:15]\n"
            "  %s v35, %d, v0\n"
            "  v_lshlrev_b32_e32 v35, 2, v35\n"
            "  %s v35, s31, v35\n"
            "  %s v%d, v35, s[6:7]\n"
            "  %s v%d, v35, s[4:5]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v5, v5\n"
            "  v_mul_f32_e32     v5, v2, v5\n"
            "  v_and_b32_e32     v36, 1, v0\n"
            "  v_lshlrev_b32_e32 v36, 2, v36\n"
            "  v_lshrrev_b32_e32 v%d, v36, v%d\n"
            "  v_and_b32_e32     v%d, 15, v%d\n"
            "  %s v%d, -8, v%d\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v5\n",
            g, g * 32, g * 32 + 31,
            v_add, g * 2,
            g_ld16,
            v_add, g * 16,
            v_add,
            g_ld8, 8 + g,
            v_add, g * 32,
            v_add,
            g_ld32, 12 + g,
            g_ld32, 16 + g,
            8 + g, 8 + g,
            8 + g, 8 + g,
            v_add, 8 + g, 8 + g,
            8 + g, 8 + g,
            8 + g, 8 + g);
        out += buf;
    }

    // kv_part = sum_g s_g * k_g -> v20, reduce across 32 lanes
    out +=
        "\n  v_mul_f32_e32 v20, v8,  v12\n"
        "  v_fma_f32     v20, v9,  v13, v20\n"
        "  v_fma_f32     v20, v10, v14, v20\n"
        "  v_fma_f32     v20, v11, v15, v20\n";
    emit_lds_reduce_32(out, "v_add_f32_e32", 20, 1, 36, 37, 38, is_gfx9);

    // delta -> v21, update s_g, accumulate y_part -> v22, reduce across 32 lanes
    out +=
        "\n  v_sub_f32_e32 v21, v4, v20\n"
        "  v_mul_f32_e32 v21, v21, v3\n"
        "  v_fma_f32 v8,  v12, v21, v8\n"
        "  v_fma_f32 v9,  v13, v21, v9\n"
        "  v_fma_f32 v10, v14, v21, v10\n"
        "  v_fma_f32 v11, v15, v21, v11\n\n"
        "  v_mul_f32_e32 v22, v8,  v16\n"
        "  v_fma_f32     v22, v9,  v17, v22\n"
        "  v_fma_f32     v22, v10, v18, v22\n"
        "  v_fma_f32     v22, v11, v19, v22\n";
    emit_lds_reduce_32(out, "v_add_f32_e32", 22, 1, 36, 37, 38, is_gfx9);

    // Lane 0 stores output dst[h, col] = y_col * scale
    if (is_gfx9) {
        out +=
            "\n  v_cmp_eq_u32_e32 vcc, 0, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[42:43], vcc\n"
            "  s_nop 1\n"
            "  v_mul_f32_e32 v22, s23, v22\n"
            "  v_mov_b32_e32 v31, s27\n"
            "  global_store_dword v31, v22, s[18:19]\n"
            "  s_mov_b64 exec, s[42:43]\n"
            "  s_nop 1\n"
            "  s_waitcnt vmcnt(0)\n\n";
    } else {
        out +=
            "\n  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s42, vcc_lo\n"
            "  v_mul_f32_e32 v22, s23, v22\n"
            "  v_mov_b32_e32 v31, s27\n"
            "  global_store_b32 v31, v22, s[18:19]\n"
            "  s_mov_b32 exec_lo, s42\n"
            "  s_waitcnt_vscnt null, 0\n\n";
    }

    // Check if s_f32_out_va != 0 (in-window exact FP32 staging vs boundary INT4 repack)
    out +=
        "  s_or_b32 s33, s24, s25\n"
        "  s_cmp_eq_u32 s33, 0\n"
        "  s_cbranch_scc1 .Lsq_leap_repack\n\n"
        "  ; In-window path: store updated exact F32 state into s_f32_out_va\n";
    for (int g = 0; g < 4; ++g) {
        std::snprintf(buf, sizeof(buf),
            "  %s v35, %d, v0\n"
            "  v_lshlrev_b32_e32 v35, 2, v35\n"
            "  %s v35, s32, v35\n"
            "  %s v35, v%d, s[24:25]\n",
            v_add, g * 32,
            v_add,
            g_st32, 8 + g);
        out += buf;
    }
    out += is_gfx9
        ? "  s_waitcnt vmcnt(0)\n  s_endpgm\n\n.Lsq_leap_repack:\n"
        : "  s_waitcnt_vscnt null, 0\n  s_endpgm\n\n.Lsq_leap_repack:\n";
    out +=
        "  ; Boundary repack: per-group-32 amax -> FP16 scale -> packed 4-bit nibbles\n";

    // For each group g=0..3:
    //   1/7.0f = 0x3e124925, 7.0f = 0x40e00000, -7.0f = 0xc0e00000
    for (int g = 0; g < 4; ++g) {
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32 v23, 0x7fffffff, v%d\n", 8 + g);
        out += buf;
        emit_lds_reduce_32(out, "v_max_f32_e32", 23, 1, 36, 37, 38, is_gfx9);

        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32     v24, 0x3e124925, v23\n"
            "  v_cvt_f16_f32_e32 v25, v24\n"
            "  v_cvt_f32_f16_e32 v24, v25\n"
            "  v_rcp_f32_e32     v26, v24\n"
            "%s"
            "  v_cmp_lt_f32_e32  %s, 0, v24\n"
            "  v_cndmask_b32_e32 v26, 0, v26, %s\n"
            "  v_mul_f32_e32     v27, v%d, v26\n"
            "  v_rndne_f32_e32   v27, v27\n"
            "  v_min_f32_e32     v27, 0x40e00000, v27\n"
            "  v_max_f32_e32     v27, 0xc0e00000, v27\n"
            "  v_cvt_i32_f32_e32 v27, v27\n"
            "  %s v27, 8, v27\n"
            "  v_and_b32_e32     v27, 15, v27\n"
            "  ; Exchange odd-lane nibble via LDS and pack in even lanes\n"
            "  %s v1, v27\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  v_or_b32_e32      v36, 1, v0\n"
            "  v_lshlrev_b32_e32 v37, 2, v36\n"
            "  %s v38, v37\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshlrev_b32_e32 v38, 4, v38\n"
            "  v_or_b32_e32      v28, v27, v38\n",
            is_gfx9 ? "  s_nop 0\n" : "",
            is_gfx9 ? "vcc" : "vcc_lo",
            is_gfx9 ? "vcc" : "vcc_lo",
            8 + g,
            v_add,
            ds_st,
            ds_ld);
        out += buf;

        // Even lanes write packed byte; lane 0 writes group FP16 scale
        if (is_gfx9) {
            std::snprintf(buf, sizeof(buf),
                "  v_and_b32_e32 v36, 1, v0\n"
                "  v_cmp_eq_u32_e32 vcc, 0, v36\n"
                "  s_nop 1\n"
                "  s_and_saveexec_b64 s[42:43], vcc\n"
                "  s_nop 1\n"
                "  v_lshrrev_b32_e32 v34, 1, v0\n"
                "  v_add_u32_e32     v34, %d, v34\n"
                "  v_add_u32_e32     v34, s29, v34\n"
                "  %s v34, v28, s[14:15]\n"
                "  s_mov_b64 exec, s[42:43]\n"
                "  s_nop 1\n"
                "  v_cmp_eq_u32_e32 vcc, 0, v0\n"
                "  s_nop 1\n"
                "  s_and_saveexec_b64 s[42:43], vcc\n"
                "  s_nop 1\n"
                "  v_mov_b32_e32 v33, s28\n"
                "  v_add_u32_e32 v33, %d, v33\n"
                "  %s v33, v25, s[16:17]\n"
                "  s_mov_b64 exec, s[42:43]\n"
                "  s_nop 1\n"
                "  s_waitcnt vmcnt(0)\n",
                g * 16, g_st8, g * 2, g_st16);
            out += buf;
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_and_b32_e32 v36, 1, v0\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v36\n"
                "  s_and_saveexec_b32 s42, vcc_lo\n"
                "  v_lshrrev_b32_e32 v34, 1, v0\n"
                "  v_add_nc_u32_e32  v34, %d, v34\n"
                "  v_add_nc_u32_e32  v34, s29, v34\n"
                "  %s v34, v28, s[14:15]\n"
                "  s_mov_b32 exec_lo, s42\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s42, vcc_lo\n"
                "  v_mov_b32_e32 v33, s28\n"
                "  v_add_nc_u32_e32 v33, %d, v33\n"
                "  %s v33, v25, s[16:17]\n"
                "  s_mov_b32 exec_lo, s42\n"
                "  s_waitcnt_vscnt null, 0\n",
                g * 16, g_st8, g * 2, g_st16);
            out += buf;
        }
    }

    out += is_gfx9
        ? "  s_waitcnt vmcnt(0)\n.Lsq_leap_exit:\n  s_endpgm\n.end_kernel\n\n"
        : "  s_waitcnt_vscnt null, 0\n.Lsq_leap_exit:\n  s_endpgm\n.end_kernel\n\n";
}

static inline void emit_pack_f32_to_damp_int8_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4  = is_gfx9 ? "s_load_dwordx4"     : "s_load_b128";
    const char * s_ld2  = is_gfx9 ? "s_load_dwordx2"     : "s_load_b64";
    const char * g_ld32 = is_gfx9 ? "global_load_dword"  : "global_load_b32";
    const char * g_st16 = is_gfx9 ? "global_store_short" : "global_store_b16";
    const char * g_st8  = is_gfx9 ? "global_store_byte"  : "global_store_b8";
    const char * v_add  = is_gfx9 ? "v_add_u32_e32"      : "v_add_nc_u32_e32";

    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        ".kernel statequant_pack_f32_to_damp_int8\n"
        "  %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs 40\n"
        "  .sgprs 48\n"
        "  .lds 256\n"
        "  .kernarg_size 40\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 40\n\n"
        "  %s s[4:7],  s[0:1], 0x00   ; f32_va[4:5], q_va[6:7]\n"
        "  %s s[8:11], s[0:1], 0x10   ; scale_va[8:9], H(10), K(11)\n"
        "  %s s[12:13], s[0:1], 0x20  ; V(12), pad(13)\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_cmp_eq_u32 s11, 128\n"
        "  s_cbranch_scc0 .Lsq_pack_damp_exit\n\n",
        is_gfx9 ? ".wave64" : ".wave32",
        is_gfx9 ? 64 : 32,
        s_ld4, s_ld4, s_ld2);
    out += buf;

    if (is_gfx9) {
        out +=
            "  v_cmp_gt_u32_e32 vcc, 32, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[40:41], vcc\n"
            "  s_nop 1\n\n";
    }

    // s16 = h * V + col; s17 = s16 * 512 (F32); s18 = s16 * 128 (I8); s19 = s16 * 2 (F16 scale)
    out +=
        "  s_mul_i32  s16, s3, s12\n"
        "  s_add_u32  s16, s16, s2\n"
        "  s_lshl_b32 s17, s16, 9\n"
        "  s_lshl_b32 s18, s16, 7\n"
        "  s_lshl_b32 s19, s16, 1\n"
        "  v_lshlrev_b32_e32 v1, 2, v0\n\n";

    for (int r = 0; r < 4; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  %s v30, %d, v0\n"
            "  v_lshlrev_b32_e32 v31, 2, v30\n"
            "  %s v31, s17, v31\n"
            "  %s v%d, v31, s[4:5]\n",
            v_add, r * 32, v_add, g_ld32, 8 + r);
        out += buf;
    }
    out +=
        "  s_waitcnt vmcnt(0)\n"
        "  v_and_b32_e32 v23, 0x7fffffff, v8\n"
        "  v_and_b32_e32 v32, 0x7fffffff, v9\n"
        "  v_max_f32_e32 v23, v23, v32\n"
        "  v_and_b32_e32 v32, 0x7fffffff, v10\n"
        "  v_max_f32_e32 v23, v23, v32\n"
        "  v_and_b32_e32 v32, 0x7fffffff, v11\n"
        "  v_max_f32_e32 v23, v23, v32\n";
    emit_lds_reduce_32(out, "v_max_f32_e32", 23, 1, 33, 34, 35, is_gfx9);

    std::snprintf(buf, sizeof(buf),
        "  v_mul_f32_e32     v24, 0x3c010204, v23\n"
        "  v_cvt_f16_f32_e32 v25, v24\n"
        "  v_cvt_f32_f16_e32 v24, v25\n"
        "  v_rcp_f32_e32     v26, v24\n"
        "%s"
        "  v_cmp_lt_f32_e32  %s, 0, v24\n"
        "  v_cndmask_b32_e32 v26, 0, v26, %s\n",
        is_gfx9 ? "  s_nop 0\n" : "",
        is_gfx9 ? "vcc" : "vcc_lo",
        is_gfx9 ? "vcc" : "vcc_lo");
    out += buf;

    if (is_gfx9) {
        out +=
            "  v_cmp_eq_u32_e32 vcc, 0, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[42:43], vcc\n"
            "  s_nop 1\n"
            "  v_mov_b32_e32 v30, s19\n"
            "  global_store_short v30, v25, s[8:9]\n"
            "  s_mov_b64 exec, s[42:43]\n"
            "  s_nop 1\n";
    } else {
        out +=
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s42, vcc_lo\n"
            "  v_mov_b32_e32 v30, s19\n"
            "  global_store_b16 v30, v25, s[8:9]\n"
            "  s_mov_b32 exec_lo, s42\n";
    }

    for (int r = 0; r < 4; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32     v32, v%d, v26\n"
            "  v_rndne_f32_e32   v32, v32\n"
            "  v_min_f32_e32     v32, 0x42fe0000, v32\n"
            "  v_max_f32_e32     v32, 0xc2fe0000, v32\n"
            "  v_cvt_i32_f32_e32 v32, v32\n"
            "  %s v30, %d, v0\n"
            "  %s v30, s18, v30\n"
            "  %s v30, v32, s[6:7]\n",
            8 + r, v_add, r * 32, v_add, g_st8);
        out += buf;
    }
    (void) g_st16;
    out += is_gfx9
        ? "  s_waitcnt vmcnt(0)\n.Lsq_pack_damp_exit:\n  s_endpgm\n.end_kernel\n\n"
        : "  s_waitcnt_vscnt null, 0\n.Lsq_pack_damp_exit:\n  s_endpgm\n.end_kernel\n\n";
}

static inline void emit_unpack_damp_int8_to_f32_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4  = is_gfx9 ? "s_load_dwordx4"     : "s_load_b128";
    const char * s_ld2  = is_gfx9 ? "s_load_dwordx2"     : "s_load_b64";
    const char * g_ld16 = is_gfx9 ? "global_load_ushort" : "global_load_u16";
    const char * g_ld8  = is_gfx9 ? "global_load_ubyte"  : "global_load_u8";
    const char * g_st32 = is_gfx9 ? "global_store_dword" : "global_store_b32";
    const char * v_add  = is_gfx9 ? "v_add_u32_e32"      : "v_add_nc_u32_e32";

    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        ".kernel statequant_unpack_damp_int8_to_f32\n"
        "  %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs 24\n"
        "  .sgprs 48\n"
        "  .lds 0\n"
        "  .kernarg_size 40\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 40\n\n"
        "  %s s[4:7],  s[0:1], 0x00   ; f32_va[4:5], q_va[6:7]\n"
        "  %s s[8:11], s[0:1], 0x10   ; scale_va[8:9], H(10), K(11)\n"
        "  %s s[12:13], s[0:1], 0x20  ; V(12), pad(13)\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_cmp_eq_u32 s11, 128\n"
        "  s_cbranch_scc0 .Lsq_unpack_damp_exit\n\n",
        is_gfx9 ? ".wave64" : ".wave32",
        is_gfx9 ? 64 : 32,
        s_ld4, s_ld4, s_ld2);
    out += buf;

    if (is_gfx9) {
        out +=
            "  v_cmp_gt_u32_e32 vcc, 32, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[40:41], vcc\n"
            "  s_nop 1\n\n";
    }

    std::snprintf(buf, sizeof(buf),
        "  s_mul_i32  s16, s3, s12\n"
        "  s_add_u32  s16, s16, s2\n"
        "  s_lshl_b32 s17, s16, 9\n"
        "  s_lshl_b32 s18, s16, 7\n"
        "  s_lshl_b32 s19, s16, 1\n"
        "  v_mov_b32_e32 v2, s19\n"
        "  %s v3, v2, s[8:9]\n"
        "  s_waitcnt vmcnt(0)\n"
        "  v_cvt_f32_f16_e32 v3, v3\n\n",
        g_ld16);
    out += buf;

    for (int r = 0; r < 4; ++r) {
        std::snprintf(buf, sizeof(buf),
            "  %s v4, %d, v0\n"
            "  %s v5, s18, v4\n"
            "  %s v6, v5, s[6:7]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_lshlrev_b32_e32 v6, 24, v6\n"
            "  v_ashrrev_i32_e32 v6, 24, v6\n"
            "  v_cvt_f32_i32_e32 v6, v6\n"
            "  v_mul_f32_e32     v6, v6, v3\n"
            "  v_lshlrev_b32_e32 v7, 2, v4\n"
            "  %s v7, s17, v7\n"
            "  %s v7, v6, s[4:5]\n",
            v_add, r * 32, v_add, g_ld8, v_add, g_st32);
        out += buf;
    }

    out += is_gfx9
        ? "  s_waitcnt vmcnt(0)\n.Lsq_unpack_damp_exit:\n  s_endpgm\n.end_kernel\n\n"
        : "  s_waitcnt_vscnt null, 0\n.Lsq_unpack_damp_exit:\n  s_endpgm\n.end_kernel\n\n";
}

static inline void emit_pack_f32_to_leap_int4_kernel(std::string & out, bool is_gfx9) {
    const char * s_ld4  = is_gfx9 ? "s_load_dwordx4"     : "s_load_b128";
    const char * s_ld2  = is_gfx9 ? "s_load_dwordx2"     : "s_load_b64";
    const char * g_ld32 = is_gfx9 ? "global_load_dword"  : "global_load_b32";
    const char * g_st16 = is_gfx9 ? "global_store_short" : "global_store_b16";
    const char * g_st8  = is_gfx9 ? "global_store_byte"  : "global_store_b8";
    const char * ds_st  = is_gfx9 ? "ds_write_b32"       : "ds_store_b32";
    const char * ds_ld  = is_gfx9 ? "ds_read_b32"        : "ds_load_b32";
    const char * v_add  = is_gfx9 ? "v_add_u32_e32"      : "v_add_nc_u32_e32";

    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        ".kernel statequant_pack_f32_to_leap_int4\n"
        "  %s\n"
        "  .workgroup_id x y\n"
        "  .vgprs 40\n"
        "  .sgprs 48\n"
        "  .lds 256\n"
        "  .kernarg_size 40\n"
        "  .max_workgroup_size %d\n"
        "  .arg by_value 0 40\n\n"
        "  %s s[4:7],  s[0:1], 0x00   ; f32_va[4:5], q_va[6:7]\n"
        "  %s s[8:11], s[0:1], 0x10   ; scale_va[8:9], H(10), K(11)\n"
        "  %s s[12:13], s[0:1], 0x20  ; V(12), pad(13)\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_cmp_eq_u32 s11, 128\n"
        "  s_cbranch_scc0 .Lsq_pack_leap_exit\n\n",
        is_gfx9 ? ".wave64" : ".wave32",
        is_gfx9 ? 64 : 32,
        s_ld4, s_ld4, s_ld2);
    out += buf;

    if (is_gfx9) {
        out +=
            "  v_cmp_gt_u32_e32 vcc, 32, v0\n"
            "  s_nop 1\n"
            "  s_and_saveexec_b64 s[40:41], vcc\n"
            "  s_nop 1\n\n";
    }

    // s16 = h*V+col; s17 = s16*512 (F32); s18 = s16*64 (Q4); s19 = s16*8 (4*FP16 group scales)
    out +=
        "  s_mul_i32  s16, s3, s12\n"
        "  s_add_u32  s16, s16, s2\n"
        "  s_lshl_b32 s17, s16, 9\n"
        "  s_lshl_b32 s18, s16, 6\n"
        "  s_lshl_b32 s19, s16, 3\n"
        "  v_lshlrev_b32_e32 v1, 2, v0\n\n";

    for (int g = 0; g < 4; ++g) {
        std::snprintf(buf, sizeof(buf),
            "  %s v30, %d, v0\n"
            "  v_lshlrev_b32_e32 v31, 2, v30\n"
            "  %s v31, s17, v31\n"
            "  %s v8, v31, s[4:5]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_and_b32_e32 v23, 0x7fffffff, v8\n",
            v_add, g * 32, v_add, g_ld32);
        out += buf;
        emit_lds_reduce_32(out, "v_max_f32_e32", 23, 1, 33, 34, 35, is_gfx9);

        std::snprintf(buf, sizeof(buf),
            "  v_mul_f32_e32     v24, 0x3e124925, v23\n"
            "  v_cvt_f16_f32_e32 v25, v24\n"
            "  v_cvt_f32_f16_e32 v24, v25\n"
            "  v_rcp_f32_e32     v26, v24\n"
            "%s"
            "  v_cmp_lt_f32_e32  %s, 0, v24\n"
            "  v_cndmask_b32_e32 v26, 0, v26, %s\n"
            "  v_mul_f32_e32     v27, v8, v26\n"
            "  v_rndne_f32_e32   v27, v27\n"
            "  v_min_f32_e32     v27, 0x40e00000, v27\n"
            "  v_max_f32_e32     v27, 0xc0e00000, v27\n"
            "  v_cvt_i32_f32_e32 v27, v27\n"
            "  %s v27, 8, v27\n"
            "  v_and_b32_e32     v27, 15, v27\n"
            "  %s v1, v27\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_barrier\n"
            "  v_or_b32_e32      v36, 1, v0\n"
            "  v_lshlrev_b32_e32 v37, 2, v36\n"
            "  %s v38, v37\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshlrev_b32_e32 v38, 4, v38\n"
            "  v_or_b32_e32      v28, v27, v38\n",
            is_gfx9 ? "  s_nop 0\n" : "",
            is_gfx9 ? "vcc" : "vcc_lo",
            is_gfx9 ? "vcc" : "vcc_lo",
            v_add, ds_st, ds_ld);
        out += buf;

        if (is_gfx9) {
            std::snprintf(buf, sizeof(buf),
                "  v_and_b32_e32 v36, 1, v0\n"
                "  v_cmp_eq_u32_e32 vcc, 0, v36\n"
                "  s_nop 1\n"
                "  s_and_saveexec_b64 s[42:43], vcc\n"
                "  s_nop 1\n"
                "  v_lshrrev_b32_e32 v34, 1, v0\n"
                "  v_add_u32_e32     v34, %d, v34\n"
                "  v_add_u32_e32     v34, s18, v34\n"
                "  %s v34, v28, s[6:7]\n"
                "  s_mov_b64 exec, s[42:43]\n"
                "  s_nop 1\n"
                "  v_cmp_eq_u32_e32 vcc, 0, v0\n"
                "  s_nop 1\n"
                "  s_and_saveexec_b64 s[42:43], vcc\n"
                "  s_nop 1\n"
                "  v_mov_b32_e32 v33, s19\n"
                "  v_add_u32_e32 v33, %d, v33\n"
                "  %s v33, v25, s[8:9]\n"
                "  s_mov_b64 exec, s[42:43]\n"
                "  s_nop 1\n"
                "  s_waitcnt vmcnt(0)\n",
                g * 16, g_st8, g * 2, g_st16);
            out += buf;
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_and_b32_e32 v36, 1, v0\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v36\n"
                "  s_and_saveexec_b32 s42, vcc_lo\n"
                "  v_lshrrev_b32_e32 v34, 1, v0\n"
                "  v_add_nc_u32_e32  v34, %d, v34\n"
                "  v_add_nc_u32_e32  v34, s18, v34\n"
                "  %s v34, v28, s[6:7]\n"
                "  s_mov_b32 exec_lo, s42\n"
                "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
                "  s_and_saveexec_b32 s42, vcc_lo\n"
                "  v_mov_b32_e32 v33, s19\n"
                "  v_add_nc_u32_e32 v33, %d, v33\n"
                "  %s v33, v25, s[8:9]\n"
                "  s_mov_b32 exec_lo, s42\n"
                "  s_waitcnt_vscnt null, 0\n",
                g * 16, g_st8, g * 2, g_st16);
            out += buf;
        }
    }

    out += is_gfx9
        ? "  s_waitcnt vmcnt(0)\n.Lsq_pack_leap_exit:\n  s_endpgm\n.end_kernel\n\n"
        : "  s_waitcnt_vscnt null, 0\n.Lsq_pack_leap_exit:\n  s_endpgm\n.end_kernel\n\n";
}

} // namespace detail_sq

inline void append_statequant_kernels_gfx11(std::string & out) {
    detail_sq::emit_damp_int8_kernel(out, false);
    detail_sq::emit_leap_int4_kernel(out, false);
    detail_sq::emit_pack_f32_to_damp_int8_kernel(out, false);
    detail_sq::emit_unpack_damp_int8_to_f32_kernel(out, false);
    detail_sq::emit_pack_f32_to_leap_int4_kernel(out, false);
}

inline void append_statequant_kernels_gfx9(std::string & out) {
    detail_sq::emit_damp_int8_kernel(out, true);
    detail_sq::emit_leap_int4_kernel(out, true);
    detail_sq::emit_pack_f32_to_damp_int8_kernel(out, true);
    detail_sq::emit_unpack_damp_int8_to_f32_kernel(out, true);
    detail_sq::emit_pack_f32_to_leap_int4_kernel(out, true);
}

} // namespace ggml_kiln
