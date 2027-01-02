#pragma once

// In-process GFX11 AMDGCN kernel suite assembled at runtime by kiln::asm
// (kiln_co_assemble_source) — zero ROCm, zero HIP, zero clang/LLVM required.
//
// Calling convention (wave32, default in kiln):
//   s[0:1] = kernarg pointer
//   s2..   = workgroup_id x [, y [, z]] in declaration order
//   v0     = workitem_id x (0 .. workgroup_size.x - 1)
//
// Every pointer passed in kernarg is a 64-bit GPU virtual address (including
// any sub-tensor byte offset), passed as by_value 8-byte arguments so views
// and KV-cache slices work with zero extra allocations.

#include <cstdint>
#include <cstring>
#include <string>

#include "kiln-kernels-fast.hpp"
#include "kiln-kernels-gfx11-gdn.hpp"
#include "kiln-kernels-dp4a.hpp"
#include "kiln-kernels-ops.hpp"
#include "kiln-kernels-qwen.hpp"
#include "kiln-kernels-quant.hpp"
#include "kiln-kernels-bitcos.hpp"
#include "kiln-kernels-head-screen.hpp"
#include "kiln-kernels-zaya.hpp"
#include "kiln-kernels-inkling.hpp"
#include "kiln-kernels-kv-compress.hpp"
#include "kiln-kernels-kv-graph.hpp"
#include "kiln-kernels-kv-graph-ext.hpp"

namespace ggml_kiln {

// Packed kernarg structs — field offsets match the .arg directives below.

struct alignas(8) ka_mul_mat_t {
    uint64_t src0_va;   // 0:  weights [K, N]
    uint64_t src1_va;   // 8:  activations [K, M]
    uint64_t dst_va;    // 16: output [N, M]
    uint32_t K;         // 24: inner dimension (elements for f32/f16/bf16; blocks of 32 for q8_0/q4_0)
    uint32_t nb01;      // 28: src0 row stride in bytes
    uint32_t nb11;      // 32: src1 row stride in bytes
    uint32_t nb1;       // 36: dst row stride in bytes
};
static_assert(sizeof(ka_mul_mat_t) == 40, "ka_mul_mat_t size");

struct alignas(8) ka_bin_2d_t {
    uint64_t src0_va;   // 0
    uint64_t src1_va;   // 8
    uint64_t dst_va;    // 16
    uint32_t ne0;       // 24
    uint32_t nb00;      // 28
    uint32_t nb01;      // 32
    uint32_t nb10;      // 36 (0 when src1 broadcasts dim 0)
    uint32_t nb11;      // 40 (0 when src1 broadcasts dim 1)
    uint32_t nb0;       // 44
    uint32_t nb1;       // 48
    uint32_t op_code;   // 52: 0=ADD, 1=SUB, 2=MUL, 3=DIV (+4 for F16 src1)
    uint32_t nb02;      // 56
    uint32_t nb12;      // 60 (0 when src1 broadcasts dim 2)
    uint32_t nb2;       // 64
    uint32_t ne2;       // 68: if != 0, wg_z = i3 * ne2 + i2 (arbitrary-stride 4D)
    uint32_t nb03;      // 72
    uint32_t nb13;      // 76 (0 when src1 broadcasts dim 3)
    uint32_t nb3;       // 80
    uint32_t pad1;      // 84
};
static_assert(sizeof(ka_bin_2d_t) == 88, "ka_bin_2d_t size");

struct alignas(8) ka_scale_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t n;         // 16
    float    scale;     // 20
    float    bias;      // 24
    uint32_t pad;       // 28
};
static_assert(sizeof(ka_scale_t) == 32, "ka_scale_t size");

struct alignas(8) ka_scale_strided_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16
    uint32_t nb00;      // 20
    uint32_t nb01;      // 24
    uint32_t nb0;       // 28
    uint32_t nb1;       // 32
    uint32_t nb02;      // 36
    uint32_t nb2;       // 40
    float    scale;     // 44
    float    bias;      // 48
    uint32_t pad[3];    // 52..63
};
static_assert(sizeof(ka_scale_strided_t) == 64, "ka_scale_strided_t size");

struct alignas(8) ka_add_mul_sig_t {
    uint64_t a_va;      // 0:  shexp [ne0, ne1]
    uint64_t b_va;      // 8:  sgate_in [1 or ne0, ne1]
    uint64_t c_va;      // 16: moe_out [ne0, ne1]
    uint64_t dst_va;    // 24: dst [ne0, ne1]
    uint32_t ne0;       // 32: multiple of 4
    uint32_t nb_a1;     // 36
    uint32_t nb_b0;     // 40: 0 (broadcast) or 4
    uint32_t nb_b1;     // 44
    uint32_t nb_c1;     // 48
    uint32_t nb_d1;     // 52
    uint32_t pad0;      // 56
    uint32_t pad1;      // 60
};
static_assert(sizeof(ka_add_mul_sig_t) == 64, "ka_add_mul_sig_t size");

struct alignas(8) ka_unary_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16
    uint32_t op_code;   // 20: 0=ABS,1=NEG,2=RELU,3=SQR,4=SQRT,5=EXP,6=SILU,7=SIGMOID,8=TANH,9=GELU,10=GELU_QUICK,11=SOFTPLUS,12=GELU_ERF
    uint32_t nb00;      // 24
    uint32_t nb01;      // 28
    uint32_t nb0;       // 32
    uint32_t nb1;       // 36
    uint32_t nb02;      // 40
    uint32_t nb2;       // 44
};
static_assert(sizeof(ka_unary_t) == 48, "ka_unary_t size");

struct alignas(8) ka_glu_t {
    uint64_t gate_va;   // 0
    uint64_t up_va;     // 8
    uint64_t dst_va;    // 16
    uint32_t ne0;       // 24: output columns per row
    uint32_t nb_gate;   // 28: gate row stride in bytes
    uint32_t nb_up;     // 32: up row stride in bytes
    uint32_t nb_dst;    // 36: dst row stride in bytes
    uint32_t op_code;   // 40: 0=SWIGLU, 1=REGLU, 2=GEGLU, 3=GEGLU_QUICK
    uint32_t nb_gate2;  // 44: gate dim2 stride in bytes
    uint32_t nb_up2;    // 48: up dim2 stride in bytes
    uint32_t nb_dst2;   // 52: dst dim2 stride in bytes
};
static_assert(sizeof(ka_glu_t) == 56, "ka_glu_t size");

struct alignas(8) ka_rms_norm_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16
    uint32_t nb01;      // 20
    uint32_t nb1;       // 24
    float    eps;       // 28
    uint32_t nb02;      // 32
    uint32_t nb2;       // 36
    uint32_t nb03;      // 40
    uint32_t nb3;       // 44
};
static_assert(sizeof(ka_rms_norm_t) == 48, "ka_rms_norm_t size");

struct alignas(8) ka_rms_norm_fused_t {
    uint64_t src_va;     // 0:  input x
    uint64_t res_va;     // 8:  optional residual r (0 = no fused ADD)
    uint64_t add_dst_va; // 16: where to write x + r (used when res_va != 0)
    uint64_t w_va;       // 24: optional scale weight w (0 = no fused MUL)
    uint64_t dst_va;     // 32: final output rms_norm(x [+ r]) [* w]
    uint32_t ne0;        // 40
    uint32_t nb01;       // 44
    uint32_t nb1;        // 48
    float    eps;        // 52
    uint32_t nb02;       // 56
    uint32_t nb2;        // 60
    uint32_t nb_r1;      // 64
    uint32_t nb_r2;      // 68
    uint32_t nb_ad1;     // 72
    uint32_t nb_ad2;     // 76
    uint32_t nb_w1;      // 80
    uint32_t nb_w2;      // 84
};
static_assert(sizeof(ka_rms_norm_fused_t) == 88, "ka_rms_norm_fused_t size");

struct alignas(8) ka_soft_max_t {
    uint64_t src_va;    // 0
    uint64_t mask_va;   // 8  (0 when no mask)
    uint64_t dst_va;    // 16
    uint32_t ne0;       // 24
    uint32_t nb01;      // 28
    uint32_t nb_mask1;  // 32
    uint32_t nb1;       // 36
    float    scale;     // 40
    uint32_t mask_type; // 44: 0=none, 1=F32, 2=F16
    uint32_t nb02;      // 48
    uint32_t nb_mask2;  // 52 (0 when mask broadcasts dim 2)
    uint32_t nb2;       // 56
    uint32_t pad;       // 60
    uint64_t sinks_va;  // 64 (0 when no sinks; otherwise F32[ne2])
};
static_assert(sizeof(ka_soft_max_t) == 72, "ka_soft_max_t size");

struct alignas(8) ka_cpy_2d_t {
    uint64_t src_va;    // 0
    uint64_t dst_va;    // 8
    uint32_t ne0;       // 16
    uint32_t nb00;      // 20
    uint32_t nb01;      // 24
    uint32_t nb0;       // 28
    uint32_t nb1;       // 32
    uint32_t mode;      // 36: 0=F32->F32, 1=F32->F16, 2=F16->F32, 3=F32->BF16, 4=BF16->F32, 5=B16->B16, 6=I32->F32, 7=F32->I32
    uint32_t nb02;      // 40
    uint32_t nb2;       // 44
    uint32_t ne2;       // 48: if != 0, wg_z = i3 * ne2 + i2 (arbitrary-stride 4D)
    uint32_t nb03;      // 52
    uint32_t nb3;       // 56
    uint32_t pad;       // 60
};
static_assert(sizeof(ka_cpy_2d_t) == 64, "ka_cpy_2d_t size");

struct alignas(8) ka_get_rows_t {
    uint64_t src0_va;   // 0: table
    uint64_t src1_va;   // 8: int32 row indices
    uint64_t dst_va;    // 16: float32 output
    uint32_t ne0;       // 24: columns per row (elements)
    uint32_t nb01;      // 28: table row stride in bytes
    uint32_t nb10;      // 32: index stride in bytes (4)
    uint32_t nb1;       // 36: dst row stride in bytes
    uint32_t src_type;  // 40: 0=F32, 1=F16, 2=BF16, 3=Q8_0, 4=Q4_0
    uint32_t nb02;      // 44: table dim2 stride in bytes (0 if broadcast)
    uint32_t nb11;      // 48: index dim1 stride in bytes
    uint32_t nb2;       // 52: dst dim2 stride in bytes
};
static_assert(sizeof(ka_get_rows_t) == 56, "ka_get_rows_t size");

struct alignas(8) ka_set_rows_t {
    uint64_t src0_va;   // 0: float32 source rows
    uint64_t src1_va;   // 8: int32/int64 row indices (low 32 bits read via nb10)
    uint64_t dst_va;    // 16: target table (F32, F16, or BF16)
    uint32_t ne0;       // 24: columns per row
    uint32_t nb01;      // 28: src0 row stride in bytes
    uint32_t nb10;      // 32: index element stride in bytes (4 for I32, 8 for I64)
    uint32_t nb1;       // 36: dst row stride in bytes
    uint32_t dst_type;  // 40: 0=F32, 1=F16, 2=BF16
    uint32_t pad;       // 44
};
static_assert(sizeof(ka_set_rows_t) == 48, "ka_set_rows_t size");

inline std::string build_gfx11_kernel_source(const char * target_name) {
    std::string s;
    s.reserve(24576);
    s += ".target ";
    s += target_name;
    s += "\n\n";

    // =========================================================================
    // 1. mul_mat_f32: one wave32 (32 threads) per output element (wg_x=n, wg_y=m)
    //    dst[m, n] = sum_{k=0..K-1} src0[n, k] * src1[m, k]
    //    Uses 64-bit row base pointers + LDS 32-lane tree reduction.
    // =========================================================================
    s += R"ASM(
.kernel mul_mat_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 24
  .lds 128
  .kernarg_size 40
  .max_workgroup_size 32
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4

  s_load_b128 s[4:7], s[0:1], 0x0         ; s[4:5]=src0, s[6:7]=src1
  s_load_b64  s[8:9], s[0:1], 0x10        ; s[8:9]=dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; s10=K, s11=nb01, s12=nb11, s13=nb1
  s_load_b64  s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)

  ; src0_row = src0 + (uint64_t)wg_x * nb01
  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4, s4, s14
  s_addc_u32   s5, s5, s15

  ; src1_row = src1 + (uint64_t)wg_y * nb11
  s_mul_i32    s14, s3, s12
  s_mul_hi_u32 s15, s3, s12
  s_add_u32    s6, s6, s14
  s_addc_u32   s7, s7, s15

  ; dst_ptr = dst + (uint64_t)wg_y * nb1 + (uint64_t)wg_x * 4
  s_mul_i32    s14, s3, s13
  s_mul_hi_u32 s15, s3, s13
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15
  s_lshl_b32   s14, s2, 2
  s_lshr_b32   s15, s2, 30
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15

  v_mov_b32_e32 v1, 0                     ; acc = 0.0f
  v_mov_b32_e32 v2, v0                    ; k = tid (0..31)
  s_mov_b32     s16, 0                    ; base_k = 0
.Lmmf32_loop:
  s_cmp_lt_u32  s16, s10
  s_cbranch_scc0 .Lmmf32_reduce
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmmf32_next
  v_lshlrev_b32_e32 v3, 2, v2             ; byte offset = k * 4
  global_load_b32 v4, v3, s[4:5]
  global_load_b32 v5, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v5
.Lmmf32_next:
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32 v2, 32, v2
  s_add_u32 s16, s16, 32
  s_branch .Lmmf32_loop

.Lmmf32_reduce:
  v_lshlrev_b32_e32 v6, 2, v0             ; lds_off = tid * 4
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 32 -> 16 -> 8 -> 4 -> 2 -> 1 reduction in LDS (single wave32)
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 64, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 32, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 16, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 2, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 8, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_mov_b32_e32 v7, 4
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_mov_b32_e32 v9, 0
  global_store_b32 v9, v1, s[8:9]
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 2. mul_mat_f16: F16 weights [K, N] x F32 acts [K, M] -> F32 [N, M]
    // =========================================================================
    s += R"ASM(
.kernel mul_mat_f16
  .workgroup_id x y
  .vgprs 16
  .sgprs 24
  .lds 128
  .kernarg_size 40
  .max_workgroup_size 32
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4

  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64  s[8:9], s[0:1], 0x10
  s_load_b64  s[10:11], s[0:1], 0x18
  s_load_b64  s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4, s4, s14
  s_addc_u32   s5, s5, s15

  s_mul_i32    s14, s3, s12
  s_mul_hi_u32 s15, s3, s12
  s_add_u32    s6, s6, s14
  s_addc_u32   s7, s7, s15

  s_mul_i32    s14, s3, s13
  s_mul_hi_u32 s15, s3, s13
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15
  s_lshl_b32   s14, s2, 2
  s_lshr_b32   s15, s2, 30
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32     s16, 0
.Lmmf16_loop:
  s_cmp_lt_u32  s16, s10
  s_cbranch_scc0 .Lmmf16_reduce
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmmf16_next
  v_lshlrev_b32_e32 v3, 1, v2             ; k * 2 (f16)
  v_lshlrev_b32_e32 v9, 2, v2             ; k * 4 (f32)
  global_load_u16 v4, v3, s[4:5]
  global_load_b32 v5, v9, s[6:7]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  v_fmac_f32_e32 v1, v4, v5
.Lmmf16_next:
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32 v2, 32, v2
  s_add_u32 s16, s16, 32
  s_branch .Lmmf16_loop

.Lmmf16_reduce:
  v_lshlrev_b32_e32 v6, 2, v0
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 64, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 32, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 16, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 2, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 8, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_mov_b32_e32 v7, 4
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_mov_b32_e32 v9, 0
  global_store_b32 v9, v1, s[8:9]
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 3. mul_mat_bf16: BF16 weights [K, N] x F32 acts [K, M] -> F32 [N, M]
    // =========================================================================
    s += R"ASM(
.kernel mul_mat_bf16
  .workgroup_id x y
  .vgprs 16
  .sgprs 24
  .lds 128
  .kernarg_size 40
  .max_workgroup_size 32
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4

  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64  s[8:9], s[0:1], 0x10
  s_load_b64  s[10:11], s[0:1], 0x18
  s_load_b64  s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4, s4, s14
  s_addc_u32   s5, s5, s15

  s_mul_i32    s14, s3, s12
  s_mul_hi_u32 s15, s3, s12
  s_add_u32    s6, s6, s14
  s_addc_u32   s7, s7, s15

  s_mul_i32    s14, s3, s13
  s_mul_hi_u32 s15, s3, s13
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15
  s_lshl_b32   s14, s2, 2
  s_lshr_b32   s15, s2, 30
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32     s16, 0
.Lmmbf16_loop:
  s_cmp_lt_u32  s16, s10
  s_cbranch_scc0 .Lmmbf16_reduce
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s17, vcc_lo
  s_cbranch_execz .Lmmbf16_next
  v_lshlrev_b32_e32 v3, 1, v2
  v_lshlrev_b32_e32 v9, 2, v2
  global_load_u16 v4, v3, s[4:5]
  global_load_b32 v5, v9, s[6:7]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v4, 16, v4            ; bf16 -> f32
  v_fmac_f32_e32 v1, v4, v5
.Lmmbf16_next:
  s_mov_b32 exec_lo, s17
  v_add_nc_u32_e32 v2, 32, v2
  s_add_u32 s16, s16, 32
  s_branch .Lmmbf16_loop

.Lmmbf16_reduce:
  v_lshlrev_b32_e32 v6, 2, v0
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 64, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 32, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 16, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 2, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 8, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_mov_b32_e32 v7, 4
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_mov_b32_e32 v9, 0
  global_store_b32 v9, v1, s[8:9]
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 4. mul_mat_q8_0: Q8_0 weights [K, N] x F32 acts [K, M] -> F32 [N, M]
    //    K kernarg = n_blocks (= K_elems / 32).
    //    block_q8_0: { fp16 d (2B), int8_t qs[32] (32B) } = 34 bytes.
    //    All 32 lanes of wave32 process one full block per iteration!
    // =========================================================================
    s += R"ASM(
.kernel mul_mat_q8_0
  .workgroup_id x y
  .vgprs 16
  .sgprs 24
  .lds 128
  .kernarg_size 40
  .max_workgroup_size 32
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4

  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64  s[8:9], s[0:1], 0x10
  s_load_b64  s[10:11], s[0:1], 0x18      ; s10=n_blocks
  s_load_b64  s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4, s4, s14
  s_addc_u32   s5, s5, s15

  s_mul_i32    s14, s3, s12
  s_mul_hi_u32 s15, s3, s12
  s_add_u32    s6, s6, s14
  s_addc_u32   s7, s7, s15

  s_mul_i32    s14, s3, s13
  s_mul_hi_u32 s15, s3, s13
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15
  s_lshl_b32   s14, s2, 2
  s_lshr_b32   s15, s2, 30
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15

  v_mov_b32_e32 v1, 0                     ; acc = 0.0f
  v_mov_b32_e32 v2, 0                     ; block_byte_off = 0
  v_add_nc_u32_e32 v3, 2, v0              ; q_byte_off = 2 + tid
  v_lshlrev_b32_e32 v9, 2, v0             ; x_byte_off = tid * 4
  s_mov_b32     s16, 0                    ; b = 0
.Lmmq8_loop:
  s_cmp_lt_u32  s16, s10
  s_cbranch_scc0 .Lmmq8_reduce
  global_load_u16 v4, v2, s[4:5]          ; block.d (fp16)
  global_load_i8  v5, v3, s[4:5]          ; block.qs[tid] (signed i8 -> i32)
  global_load_b32 v10, v9, s[6:7]         ; x[b*32 + tid] (f32)
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_i32_e32 v5, v5
  v_mul_f32_e32 v4, v4, v5                ; w = d * qs[tid]
  v_fmac_f32_e32 v1, v4, v10              ; acc += w * x
  v_add_nc_u32_e32 v2, 34, v2
  v_add_nc_u32_e32 v3, 34, v3
  v_add_nc_u32_e32 v9, 128, v9
  s_add_u32 s16, s16, 1
  s_branch .Lmmq8_loop

.Lmmq8_reduce:
  v_lshlrev_b32_e32 v6, 2, v0
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 64, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 32, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 16, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 2, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 8, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_mov_b32_e32 v7, 4
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_mov_b32_e32 v9, 0
  global_store_b32 v9, v1, s[8:9]
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 5. mul_mat_q4_0: Q4_0 weights [K, N] x F32 acts [K, M] -> F32 [N, M]
    //    K kernarg = n_blocks (= K_elems / 32).
    //    block_q4_0: { fp16 d (2B), uint8_t qs[16] (16B) } = 18 bytes.
    //    Lanes 0..15 read low nibble of qs[tid]; lanes 16..31 read high nibble of qs[tid-16].
    // =========================================================================
    s += R"ASM(
.kernel mul_mat_q4_0
  .workgroup_id x y
  .vgprs 16
  .sgprs 24
  .lds 128
  .kernarg_size 40
  .max_workgroup_size 32
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4

  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64  s[8:9], s[0:1], 0x10
  s_load_b64  s[10:11], s[0:1], 0x18
  s_load_b64  s[12:13], s[0:1], 0x20
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s14, s2, s11
  s_mul_hi_u32 s15, s2, s11
  s_add_u32    s4, s4, s14
  s_addc_u32   s5, s5, s15

  s_mul_i32    s14, s3, s12
  s_mul_hi_u32 s15, s3, s12
  s_add_u32    s6, s6, s14
  s_addc_u32   s7, s7, s15

  s_mul_i32    s14, s3, s13
  s_mul_hi_u32 s15, s3, s13
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15
  s_lshl_b32   s14, s2, 2
  s_lshr_b32   s15, s2, 30
  s_add_u32    s8, s8, s14
  s_addc_u32   s9, s9, s15

  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v2, 0                 ; block_byte_off
  v_and_b32_e32     v3, 15, v0            ; j = tid & 15
  v_add_nc_u32_e32  v3, 2, v3             ; q_byte_off = 2 + (tid & 15)
  v_lshrrev_b32_e32 v11, 4, v0            ; hi = tid >> 4 (0 or 1)
  v_lshlrev_b32_e32 v11, 2, v11           ; shift = hi * 4 (0 or 4)
  v_lshlrev_b32_e32 v9, 2, v0             ; x_byte_off = tid * 4
  s_mov_b32         s16, 0
.Lmmq4_loop:
  s_cmp_lt_u32  s16, s10
  s_cbranch_scc0 .Lmmq4_reduce
  global_load_u16 v4, v2, s[4:5]
  global_load_u8  v5, v3, s[4:5]
  global_load_b32 v10, v9, s[6:7]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  v_lshrrev_b32_e32 v5, v11, v5           ; byte >> shift
  v_and_b32_e32     v5, 15, v5            ; nibble in [0..15]
  v_add_nc_u32_e32  v5, -8, v5             ; signed in [-8..7]
  v_cvt_f32_i32_e32 v5, v5
  v_mul_f32_e32     v4, v4, v5
  v_fmac_f32_e32    v1, v4, v10
  v_add_nc_u32_e32  v2, 18, v2
  v_add_nc_u32_e32  v3, 18, v3
  v_add_nc_u32_e32  v9, 128, v9
  s_add_u32 s16, s16, 1
  s_branch .Lmmq4_loop

.Lmmq4_reduce:
  v_lshlrev_b32_e32 v6, 2, v0
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_barrier

  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 64, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 32, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 16, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_gt_u32_e32 vcc_lo, 2, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_add_nc_u32_e32 v7, 8, v6
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_store_b32 v6, v1
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s17

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s17, vcc_lo
  v_mov_b32_e32 v7, 4
  ds_load_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_mov_b32_e32 v9, 0
  global_store_b32 v9, v1, s[8:9]
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 6. bin_2d_f32: general strided/broadcast F32 ADD/SUB/MUL/DIV/MUL_SIGMOID/ADD_SCALED
    //    grid = { ceil(ne0/64), ne1, ne2*ne3 }, wg = { 64, 1, 1 }
    //    Vectorized b128 + slc fast path (16 lanes x 4 floats) when contiguous & full-WG!
    // =========================================================================
    s += R"ASM(
.kernel bin_2d_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 36
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_mov_b32   s23, s4                     ; save wg_z (i2 or i3*ne2+i2)
  s_load_b128 s[4:7],   s[0:1], 0x00      ; src0[4:5], src1[6:7]
  s_load_b128 s[8:11],  s[0:1], 0x10      ; dst[8:9], ne0(10), nb00(11)
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb01(12), nb10(13), nb11(14), nb0(15)
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1(16), op_code(17), nb02(18), nb12(19)
  s_load_b128 s[24:27], s[0:1], 0x40      ; nb2(24), ne2(25), nb03(26), nb13(27)
  s_load_b64  s[28:29], s[0:1], 0x50      ; nb3(28), scale_bits(29)
  s_waitcnt lgkmcnt(0)

  ; Skip 4D slice math when wg_z == 0
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lbin_z_adv_done
  s_mov_b32    s32, 0                     ; i3 = 0
  s_cmp_eq_u32 s25, 0
  s_cbranch_scc1 .Lbin_z4d_done
  v_cvt_f32_u32_e32 v1, s23
  v_cvt_f32_u32_e32 v2, s25
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1             ; i3 approx
  s_mul_i32         s20, s32, s25
  s_cmp_gt_u32      s20, s23
  s_cbranch_scc0    .Lbin_z4d_lo
  s_sub_u32         s32, s32, 1
  s_sub_u32         s20, s20, s25
.Lbin_z4d_lo:
  s_sub_u32         s23, s23, s20         ; i2 = wg_z - i3*ne2
  s_cmp_ge_u32      s23, s25
  s_cbranch_scc0    .Lbin_z4d_done
  s_add_u32         s32, s32, 1
  s_sub_u32         s23, s23, s25
.Lbin_z4d_done:
  s_mul_i32    s20, s23, s18
  s_mul_hi_u32 s21, s23, s18
  s_add_u32    s4,  s4,  s20
  s_addc_u32   s5,  s5,  s21
  s_mul_i32    s20, s32, s26
  s_mul_hi_u32 s21, s32, s26
  s_add_u32    s4,  s4,  s20
  s_addc_u32   s5,  s5,  s21
  s_mul_i32    s20, s23, s19
  s_mul_hi_u32 s21, s23, s19
  s_add_u32    s6,  s6,  s20
  s_addc_u32   s7,  s7,  s21
  s_mul_i32    s20, s32, s27
  s_mul_hi_u32 s21, s32, s27
  s_add_u32    s6,  s6,  s20
  s_addc_u32   s7,  s7,  s21
  s_mul_i32    s20, s23, s24
  s_mul_hi_u32 s21, s23, s24
  s_add_u32    s8,  s8,  s20
  s_addc_u32   s9,  s9,  s21
  s_mul_i32    s20, s32, s28
  s_mul_hi_u32 s21, s32, s28
  s_add_u32    s8,  s8,  s20
  s_addc_u32   s9,  s9,  s21
.Lbin_z_adv_done:

  ; Skip row advance when wg_y == 0 (flat-1D fast path!)
  s_cmp_eq_u32 s3, 0
  s_cbranch_scc1 .Lbin_y_adv_done
  s_mul_i32    s20, s3, s12
  s_mul_hi_u32 s21, s3, s12
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21
  s_mul_i32    s20, s3, s14
  s_mul_hi_u32 s21, s3, s14
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21
  s_mul_i32    s20, s3, s16
  s_mul_hi_u32 s21, s3, s16
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21
.Lbin_y_adv_done:

  ; Fast vectorized b128 path: full 64-elem WG, contiguous F32 (nb00==nb10==nb0==4, src1 F32)
  s_lshl_b32   s20, s2,  6                ; col_base = wg_x * 64
  s_add_u32    s21, s20, 64
  s_cmp_le_u32 s21, s10
  s_cbranch_scc0 .Lbin_scalar
  s_cmp_eq_u32 s11, 4
  s_cbranch_scc0 .Lbin_scalar
  s_cmp_eq_u32 s13, 4
  s_cbranch_scc0 .Lbin_scalar
  s_cmp_eq_u32 s15, 4
  s_cbranch_scc0 .Lbin_scalar
  s_and_b32    s22, s17, 4                ; src1 is F16?
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Lbin_scalar

  ; Wave 0 lanes 0..15 load/compute/store 64 contiguous floats via b128+slc; wave 1 exits immediately!
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lbin_done
  s_lshl_b32        s21, s2, 8            ; col_base * 4 = wg_x * 256 (lo)
  s_lshr_b32        s22, s2, 24           ; col_base * 4 (hi)
  s_add_u32         s4,  s4, s21
  s_addc_u32        s5,  s5, s22
  s_add_u32         s6,  s6, s21
  s_addc_u32        s7,  s7, s22
  s_add_u32         s8,  s8, s21
  s_addc_u32        s9,  s9, s22
  v_lshlrev_b32_e32 v2,  4,  v0           ; lane * 16 B
  global_load_b128  v[4:7],  v2, s[4:5] slc
  global_load_b128  v[8:11], v2, s[6:7] slc
  s_waitcnt vmcnt(0)

  s_and_b32    s22, s17, 16
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Lbin4_not_add_sc
  v_fmac_f32_e32 v4, s29, v8
  v_fmac_f32_e32 v5, s29, v9
  v_fmac_f32_e32 v6, s29, v10
  v_fmac_f32_e32 v7, s29, v11
  s_branch .Lbin4_store
.Lbin4_not_add_sc:
  s_and_b32    s22, s17, 8
  s_and_b32    s17, s17, 3
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc1 .Lbin4_add
  s_cmp_eq_u32 s17, 2
  s_cbranch_scc1 .Lbin4_mul
  s_cmp_eq_u32 s17, 1
  s_cbranch_scc1 .Lbin4_sub
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Lbin4_mul_sig
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v4,  v4,  v8
  v_mul_f32_e32 v5,  v5,  v9
  v_mul_f32_e32 v6,  v6,  v10
  v_mul_f32_e32 v7,  v7,  v11
  s_branch .Lbin4_store
.Lbin4_mul_sig:
  v_mul_f32_e32 v8,  0xbfb8aa3b, v8
  v_mul_f32_e32 v9,  0xbfb8aa3b, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v8,  1.0, v8
  v_add_f32_e32 v9,  1.0, v9
  v_add_f32_e32 v10, 1.0, v10
  v_add_f32_e32 v11, 1.0, v11
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v4,  v4,  v8
  v_mul_f32_e32 v5,  v5,  v9
  v_mul_f32_e32 v6,  v6,  v10
  v_mul_f32_e32 v7,  v7,  v11
  s_branch .Lbin4_store
.Lbin4_add:
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  s_branch .Lbin4_store
.Lbin4_sub:
  v_sub_f32_e32 v4, v4, v8
  v_sub_f32_e32 v5, v5, v9
  v_sub_f32_e32 v6, v6, v10
  v_sub_f32_e32 v7, v7, v11
  s_branch .Lbin4_store
.Lbin4_mul:
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
.Lbin4_store:
  global_store_b128 v2, v[4:7], s[8:9] slc
  s_endpgm

.Lbin_scalar:
  v_lshl_add_u32 v1, s2, 6, v0            ; col = wg_x * 64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s10, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lbin_done

  v_mul_lo_u32 v2, v1, s11                ; col * nb00
  v_mul_lo_u32 v3, v1, s13                ; col * nb10
  v_mul_lo_u32 v4, v1, s15                ; col * nb0

  global_load_b32 v5, v2, s[4:5] slc
  s_and_b32    s22, s17, 4                ; src1 is F16?
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Lbin_s1_f32
  global_load_u16 v6, v3, s[6:7] slc
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v6, v6
  s_branch .Lbin_op
.Lbin_s1_f32:
  global_load_b32 v6, v3, s[6:7] slc
  s_waitcnt vmcnt(0)

.Lbin_op:
  s_and_b32    s22, s17, 16               ; bit 4: ADD_SCALED (src0 + scale * src1)
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc1 .Lbin_not_add_scaled
  v_fmac_f32_e32 v5, s29, v6
  s_branch .Lbin_store
.Lbin_not_add_scaled:
  s_and_b32    s22, s17, 8                ; bit 3: MUL_SIGMOID (op_code == 11)
  s_and_b32    s17, s17, 3
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc1 .Lbin_add
  s_cmp_eq_u32 s17, 1
  s_cbranch_scc1 .Lbin_sub
  s_cmp_eq_u32 s17, 2
  s_cbranch_scc1 .Lbin_mul
  ; op_code == 3: DIV (or bit3 set: MUL_SIGMOID = src0 * sigmoid(src1))
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Lbin_mul_sig
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v5, v6
  s_branch .Lbin_store
.Lbin_mul_sig:
  v_mul_f32_e32 v6, 0xbfb8aa3b, v6        ; -src1 * log2(e)
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v6, v6                    ; sigmoid(src1)
  v_mul_f32_e32 v5, v5, v6                ; src0 * sigmoid(src1)
  s_branch .Lbin_store
.Lbin_add:
  v_add_f32_e32 v5, v5, v6
  s_branch .Lbin_store
.Lbin_sub:
  v_sub_f32_e32 v5, v5, v6
  s_branch .Lbin_store
.Lbin_mul:
  v_mul_f32_e32 v5, v5, v6
.Lbin_store:
  global_store_b32 v4, v5, s[8:9] slc
.Lbin_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 6b. bin_2d_vec4_f32: vectorized b128 F32 ADD/SUB/MUL/DIV/MUL_SIGMOID
    //     Requires nb00 == 4, nb0 == 4, (nb10 == 4 || nb10 == 0), (ne0 % 4 == 0).
    //     grid = { ceil(ne0/256), ne1, ne2*ne3 }, wg = { 64, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel bin_2d_vec4_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 36
  .kernarg_size 88
  .max_workgroup_size 64
  .arg by_value 0 88

  s_mov_b32   s23, s4                     ; wg_z (i2 or i3*ne2+i2)
  s_load_b128 s[4:7], s[0:1], 0x0         ; src0, src1
  s_load_b64  s[8:9], s[0:1], 0x10        ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; ne0, nb00
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb01, nb10
  s_load_b64  s[14:15], s[0:1], 0x28      ; nb11, nb0
  s_load_b64  s[16:17], s[0:1], 0x30      ; nb1, op_code
  s_load_b128 s[24:27], s[0:1], 0x38      ; nb02, nb12, nb2, ne2
  s_load_b128 s[28:31], s[0:1], 0x48      ; nb03, nb13, nb3, pad1
  s_waitcnt lgkmcnt(0)

  s_mov_b32    s32, 0
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 .Lbv4_z4d_done
  s_cmp_eq_u32 s23, 0
  s_cbranch_scc1 .Lbv4_z4d_done
  v_cvt_f32_u32_e32 v1, s23
  v_cvt_f32_u32_e32 v2, s27
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s32, v1
  s_mul_i32         s20, s32, s27
  s_cmp_gt_u32      s20, s23
  s_cbranch_scc0    .Lbv4_z4d_lo
  s_sub_u32         s32, s32, 1
  s_sub_u32         s20, s20, s27
.Lbv4_z4d_lo:
  s_sub_u32         s23, s23, s20
  s_cmp_ge_u32      s23, s27
  s_cbranch_scc0    .Lbv4_z4d_done
  s_add_u32         s32, s32, 1
  s_sub_u32         s23, s23, s27
.Lbv4_z4d_done:

  v_lshl_add_u32 v1, s2, 6, v0
  v_lshlrev_b32_e32 v1, 2, v1             ; col = (wg_x*64 + tid) * 4
  v_cmp_gt_u32_e32 vcc_lo, s10, v1
  s_and_saveexec_b32 s18, vcc_lo
  s_cbranch_execz .Lbv4_done

  s_mul_i32    s20, s23, s24
  s_mul_hi_u32 s21, s23, s24
  s_add_u32    s4, s4, s20
  s_addc_u32   s5, s5, s21
  s_mul_i32    s20, s32, s28
  s_mul_hi_u32 s21, s32, s28
  s_add_u32    s4, s4, s20
  s_addc_u32   s5, s5, s21
  s_mul_i32    s20, s3, s12
  s_mul_hi_u32 s21, s3, s12
  s_add_u32    s4, s4, s20
  s_addc_u32   s5, s5, s21

  s_mul_i32    s20, s23, s25
  s_mul_hi_u32 s21, s23, s25
  s_add_u32    s6, s6, s20
  s_addc_u32   s7, s7, s21
  s_mul_i32    s20, s32, s29
  s_mul_hi_u32 s21, s32, s29
  s_add_u32    s6, s6, s20
  s_addc_u32   s7, s7, s21
  s_mul_i32    s20, s3, s14
  s_mul_hi_u32 s21, s3, s14
  s_add_u32    s6, s6, s20
  s_addc_u32   s7, s7, s21

  s_mul_i32    s20, s23, s26
  s_mul_hi_u32 s21, s23, s26
  s_add_u32    s8, s8, s20
  s_addc_u32   s9, s9, s21
  s_mul_i32    s20, s32, s30
  s_mul_hi_u32 s21, s32, s30
  s_add_u32    s8, s8, s20
  s_addc_u32   s9, s9, s21
  s_mul_i32    s20, s3, s16
  s_mul_hi_u32 s21, s3, s16
  s_add_u32    s8, s8, s20
  s_addc_u32   s9, s9, s21

  v_lshlrev_b32_e32 v2, 2, v1             ; col * 4
  global_load_b128  v[4:7], v2, s[4:5]
  s_cmp_eq_u32      s13, 0
  s_cbranch_scc1    .Lbv4_s1_bcast
  global_load_b128  v[8:11], v2, s[6:7]
  s_waitcnt vmcnt(0)
  s_branch          .Lbv4_op
.Lbv4_s1_bcast:
  s_load_b32        s22, s[6:7], 0x0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v8,  s22
  v_mov_b32_e32     v9,  s22
  v_mov_b32_e32     v10, s22
  v_mov_b32_e32     v11, s22

.Lbv4_op:
  s_and_b32    s22, s17, 8
  s_and_b32    s17, s17, 3
  s_cmp_eq_u32 s17, 0
  s_cbranch_scc1 .Lbv4_add
  s_cmp_eq_u32 s17, 1
  s_cbranch_scc1 .Lbv4_sub
  s_cmp_eq_u32 s17, 2
  s_cbranch_scc1 .Lbv4_mul
  s_cmp_eq_u32 s22, 0
  s_cbranch_scc0 .Lbv4_mul_sig
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v4,  v4, v8
  v_mul_f32_e32 v5,  v5, v9
  v_mul_f32_e32 v6,  v6, v10
  v_mul_f32_e32 v7,  v7, v11
  s_branch .Lbv4_store
.Lbv4_mul_sig:
  v_mul_f32_e32 v8,  0xbfb8aa3b, v8
  v_mul_f32_e32 v9,  0xbfb8aa3b, v9
  v_mul_f32_e32 v10, 0xbfb8aa3b, v10
  v_mul_f32_e32 v11, 0xbfb8aa3b, v11
  v_exp_f32_e32 v8,  v8
  v_exp_f32_e32 v9,  v9
  v_exp_f32_e32 v10, v10
  v_exp_f32_e32 v11, v11
  v_add_f32_e32 v8,  0x3f800000, v8
  v_add_f32_e32 v9,  0x3f800000, v9
  v_add_f32_e32 v10, 0x3f800000, v10
  v_add_f32_e32 v11, 0x3f800000, v11
  v_rcp_f32_e32 v8,  v8
  v_rcp_f32_e32 v9,  v9
  v_rcp_f32_e32 v10, v10
  v_rcp_f32_e32 v11, v11
  v_mul_f32_e32 v4,  v4, v8
  v_mul_f32_e32 v5,  v5, v9
  v_mul_f32_e32 v6,  v6, v10
  v_mul_f32_e32 v7,  v7, v11
  s_branch .Lbv4_store
.Lbv4_add:
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  s_branch .Lbv4_store
.Lbv4_sub:
  v_sub_f32_e32 v4, v4, v8
  v_sub_f32_e32 v5, v5, v9
  v_sub_f32_e32 v6, v6, v10
  v_sub_f32_e32 v7, v7, v11
  s_branch .Lbv4_store
.Lbv4_mul:
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
.Lbv4_store:
  global_store_b128 v2, v[4:7], s[8:9]
.Lbv4_done:
  s_endpgm
.end_kernel

.kernel add_mul_sig_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 28
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[4:7],   s[0:1], 0x0       ; a_va, b_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; c_va, dst_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; ne0, nb_a1, nb_b0, nb_b1
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb_c1, nb_d1, pad0, pad1
  v_lshl_add_u32 v1, s2, 6, v0
  v_lshlrev_b32_e32 v1, 2, v1             ; col = (wg_x*64 + tid) * 4
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s12, v1
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lams_done

  s_mul_i32    s20, s3, s13
  s_mul_hi_u32 s21, s3, s13
  s_add_u32    s4,  s4, s20
  s_addc_u32   s5,  s5, s21

  s_mul_i32    s20, s3, s15
  s_mul_hi_u32 s21, s3, s15
  s_add_u32    s6,  s6, s20
  s_addc_u32   s7,  s7, s21

  s_mul_i32    s20, s3, s16
  s_mul_hi_u32 s21, s3, s16
  s_add_u32    s8,  s8, s20
  s_addc_u32   s9,  s9, s21

  s_mul_i32    s20, s3, s17
  s_mul_hi_u32 s21, s3, s17
  s_add_u32    s10, s10, s20
  s_addc_u32   s11, s11, s21

  v_lshlrev_b32_e32 v2, 2, v1             ; byte_off = col * 4
  global_load_b128  v[4:7],  v2, s[4:5]   ; a
  global_load_b128  v[8:11], v2, s[8:9]   ; c
  s_cmp_eq_u32      s14, 0
  s_cbranch_scc0    .Lams_vec_b

  s_load_b32        s22, s[6:7], 0x0
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32     v12, s22
  v_mul_f32_e32     v12, 0xbfb8aa3b, v12
  v_exp_f32_e32     v12, v12
  v_add_f32_e32     v12, 0x3f800000, v12
  v_rcp_f32_e32     v12, v12
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32    v8,  v4, v12
  v_fmac_f32_e32    v9,  v5, v12
  v_fmac_f32_e32    v10, v6, v12
  v_fmac_f32_e32    v11, v7, v12
  s_branch          .Lams_store

.Lams_vec_b:
  global_load_b128  v[12:15], v2, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32     v12, 0xbfb8aa3b, v12
  v_mul_f32_e32     v13, 0xbfb8aa3b, v13
  v_mul_f32_e32     v14, 0xbfb8aa3b, v14
  v_mul_f32_e32     v15, 0xbfb8aa3b, v15
  v_exp_f32_e32     v12, v12
  v_exp_f32_e32     v13, v13
  v_exp_f32_e32     v14, v14
  v_exp_f32_e32     v15, v15
  v_add_f32_e32     v12, 0x3f800000, v12
  v_add_f32_e32     v13, 0x3f800000, v13
  v_add_f32_e32     v14, 0x3f800000, v14
  v_add_f32_e32     v15, 0x3f800000, v15
  v_rcp_f32_e32     v12, v12
  v_rcp_f32_e32     v13, v13
  v_rcp_f32_e32     v14, v14
  v_rcp_f32_e32     v15, v15
  v_fmac_f32_e32    v8,  v4, v12
  v_fmac_f32_e32    v9,  v5, v13
  v_fmac_f32_e32    v10, v6, v14
  v_fmac_f32_e32    v11, v7, v15

.Lams_store:
  global_store_b128 v2, v[8:11], s[10:11]
.Lams_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 7. scale_f32: dst[i] = src[i] * scale + bias
    //    grid = { ceil(n/64), 1, 1 }, wg = { 64, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel scale_f32
  .workgroup_id x
  .vgprs 8
  .sgprs 16
  .kernarg_size 32
  .max_workgroup_size 64
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 4
  .arg by_value 20 4
  .arg by_value 24 4
  .arg by_value 28 4

  s_load_b128 s[4:7], s[0:1], 0x0         ; src, dst
  s_load_b128 s[8:11], s[0:1], 0x10       ; n, scale, bias, pad
  v_lshl_add_u32 v1, s2, 6, v0
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s12, vcc_lo
  s_cbranch_execz .Lscale_done

  v_mov_b32_e32 v2, 0
  v_lshlrev_b64 v[1:2], 2, v[1:2]         ; byte offset 64-bit
  v_add_co_u32 v3, vcc_lo, s4, v1
  v_add_co_ci_u32_e32 v4, vcc_lo, s5, v2, vcc_lo
  global_load_b32 v5, v[3:4], off
  s_waitcnt vmcnt(0)

  s_cmp_eq_u32 s11, 2                     ; flags == 2: fused (bias * tanh(max(x,0) * scale))^2
  s_cbranch_scc1 .Lscale_relu_clamp_sqr
  v_mov_b32_e32 v6, s10                   ; bias
  v_fmac_f32_e32 v6, s9, v5               ; bias + scale * x
  s_and_b32    s13, s11, 1                ; flags bit 0: fuse SILU
  s_cmp_eq_u32 s13, 0
  s_cbranch_scc1 .Lscale_store
  v_mul_f32_e32 v7, 0xbfb8aa3b, v6        ; -y * log2(e)
  v_exp_f32_e32 v7, v7
  v_add_f32_e32 v7, 0x3f800000, v7
  v_rcp_f32_e32 v7, v7
  v_mul_f32_e32 v6, v6, v7                ; silu(y)
  s_branch .Lscale_store
.Lscale_relu_clamp_sqr:
  v_max_f32_e32 v6, 0, v5                 ; max(x, 0)
  v_mul_f32_e32 v7, s9, v6                ; max(x, 0) * (1/limit)
  v_mul_f32_e32 v7, 0xc038aa3b, v7        ; -2 * y * log2(e)
  v_exp_f32_e32 v7, v7                    ; exp(-2*y) in (0, 1]
  v_sub_f32_e32 v6, 0x3f800000, v7        ; 1 - exp(-2*y)
  v_add_f32_e32 v7, 0x3f800000, v7        ; 1 + exp(-2*y)
  v_rcp_f32_e32 v7, v7
  v_mul_f32_e32 v6, v6, v7                ; tanh(y)
  v_mul_f32_e32 v6, s10, v6               ; limit * tanh(y)
  v_mul_f32_e32 v6, v6, v6                ; squared
.Lscale_store:
  v_add_co_u32 v3, vcc_lo, s6, v1
  v_add_co_ci_u32_e32 v4, vcc_lo, s7, v2, vcc_lo
  global_store_b32 v[3:4], v6, off
.Lscale_done:
  s_endpgm
.end_kernel

.kernel scale_strided_f32
  .workgroup_id x y z
  .vgprs 14
  .sgprs 28
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_mov_b32   s20, s4                     ; save wg_z (i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b128 s[8:11],  s[0:1], 0x10      ; ne0, nb00, nb01, nb0
  s_load_b128 s[12:15], s[0:1], 0x20      ; nb1, nb02, nb2, scale
  s_load_b32  s22,      s[0:1], 0x30      ; bias
  v_lshl_add_u32 v1, s2, 6, v0            ; col
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lss_done

  ; Advance src by wg_z * nb02 + wg_y * nb01 and dst by wg_z * nb2 + wg_y * nb1
  s_mul_i32    s16, s20, s13
  s_mul_hi_u32 s17, s20, s13
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s3, s10
  s_mul_hi_u32 s17, s3, s10
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s20, s14
  s_mul_hi_u32 s17, s20, s14
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17
  s_mul_i32    s16, s3, s12
  s_mul_hi_u32 s17, s3, s12
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17

  v_mul_lo_u32 v2, v1, s9                 ; col * nb00
  v_mul_hi_u32 v12, v1, s9
  v_add_co_u32 v3, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v4, vcc_lo, s5, v12, vcc_lo
  global_load_b32 v5, v[3:4], off
  s_waitcnt vmcnt(0)

  v_mov_b32_e32  v6, s22                  ; bias
  v_fmac_f32_e32 v6, s15, v5              ; bias + scale * x

  v_mul_lo_u32 v2, v1, s11                ; col * nb0
  v_mul_hi_u32 v12, v1, s11
  v_add_co_u32 v3, vcc_lo, s6, v2
  v_add_co_ci_u32_e32 v4, vcc_lo, s7, v12, vcc_lo
  global_store_b32 v[3:4], v6, off
.Lss_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 8. unary_f32: elementwise F32 unary activations
    //    op_code: 0=ABS, 1=NEG, 2=RELU, 3=SQR, 4=SQRT, 5=EXP,
    //             6=SILU, 7=SIGMOID, 8=TANH, 9=GELU, 10=GELU_QUICK
    // =========================================================================
    s += R"ASM(
.kernel unary_f32
  .workgroup_id x y z
  .vgprs 14
  .sgprs 28
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_mov_b32   s20, s4                     ; save wg_z (i2)
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, dst
  s_load_b64  s[8:9],   s[0:1], 0x10      ; ne0, op_code
  s_load_b128 s[12:15], s[0:1], 0x18      ; nb00, nb01, nb0, nb1
  s_load_b64  s[18:19], s[0:1], 0x28      ; nb02, nb2
  v_lshl_add_u32 v1, s2, 6, v0            ; col
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s10, vcc_lo
  s_cbranch_execz .Lun_done

  ; Advance src by wg_z * nb02 + wg_y * nb01 and dst by wg_z * nb2 + wg_y * nb1
  s_mul_i32    s16, s20, s18
  s_mul_hi_u32 s17, s20, s18
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s3, s13
  s_mul_hi_u32 s17, s3, s13
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s20, s19
  s_mul_hi_u32 s17, s20, s19
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17
  s_mul_i32    s16, s3, s15
  s_mul_hi_u32 s17, s3, s15
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17

  v_mul_lo_u32 v2, v1, s12                ; col * nb00
  v_mul_hi_u32 v12, v1, s12
  v_add_co_u32 v3, vcc_lo, s4, v2
  v_add_co_ci_u32_e32 v4, vcc_lo, s5, v12, vcc_lo
  global_load_b32 v5, v[3:4], off         ; x
  s_waitcnt vmcnt(0)

  s_cmp_eq_u32 s9, 0
  s_cbranch_scc1 .Lun_abs
  s_cmp_eq_u32 s9, 1
  s_cbranch_scc1 .Lun_neg
  s_cmp_eq_u32 s9, 2
  s_cbranch_scc1 .Lun_relu
  s_cmp_eq_u32 s9, 3
  s_cbranch_scc1 .Lun_sqr
  s_cmp_eq_u32 s9, 4
  s_cbranch_scc1 .Lun_sqrt
  s_cmp_eq_u32 s9, 5
  s_cbranch_scc1 .Lun_exp
  s_cmp_eq_u32 s9, 6
  s_cbranch_scc1 .Lun_silu
  s_cmp_eq_u32 s9, 7
  s_cbranch_scc1 .Lun_sigmoid
  s_cmp_eq_u32 s9, 8
  s_cbranch_scc1 .Lun_tanh
  s_cmp_eq_u32 s9, 9
  s_cbranch_scc1 .Lun_gelu
  s_cmp_eq_u32 s9, 10
  s_cbranch_scc1 .Lun_gelu_quick
  s_cmp_eq_u32 s9, 11
  s_cbranch_scc1 .Lun_softplus
  s_cmp_eq_u32 s9, 13
  s_cbranch_scc1 .Lun_sgn
  s_cmp_eq_u32 s9, 14
  s_cbranch_scc1 .Lun_step
  s_cmp_eq_u32 s9, 15
  s_cbranch_scc1 .Lun_expm1
  s_cmp_eq_u32 s9, 16
  s_cbranch_scc1 .Lun_log
  s_cmp_eq_u32 s9, 17
  s_cbranch_scc1 .Lun_relu_sqr
  ; 12: GELU_ERF = 0.5 * x * (1 + erf(x / sqrt(2))) using Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7)
  ; a = |x| * 0.70710678f (0x3f3504f3); t = 1 / (1 + 0.3275911 * a)
  v_and_b32_e32 v6, 0x7fffffff, v5        ; |x|
  v_mul_f32_e32 v6, 0x3f3504f3, v6        ; a = |x| / sqrt(2)
  v_mul_f32_e32 v7, 0x3ea7ba05, v6        ; p * a (p = 0.3275911f)
  v_add_f32_e32 v7, 0x3f800000, v7        ; 1 + p * a
  v_rcp_f32_e32 v7, v7                    ; t
  ; poly = ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t
  ; a5=1.061405429 (0x3f87dc22), a4=-1.453152027 (0xbfba00e3), a3=1.421413741 (0x3fb5f0e3),
  ; a2=-0.284496736 (0xbe91a98e), a1=0.254829592 (0x3e827906)
  v_mov_b32_e32  v8, 0xbfba00e3
  v_fmac_f32_e32 v8, 0x3f87dc22, v7
  v_mul_f32_e32  v8, v8, v7
  v_add_f32_e32  v8, 0x3fb5f0e3, v8
  v_mul_f32_e32  v8, v8, v7
  v_add_f32_e32  v8, 0xbe91a98e, v8
  v_mul_f32_e32  v8, v8, v7
  v_add_f32_e32  v8, 0x3e827906, v8
  v_mul_f32_e32  v8, v8, v7
  ; exp(-a*a)
  v_mul_f32_e32  v6, v6, v6
  v_mul_f32_e32  v6, 0xbfb8aa3b, v6       ; -a^2 * log2(e)
  v_exp_f32_e32  v6, v6
  v_mul_f32_e32  v8, v8, v6
  v_sub_f32_e32  v8, 0x3f800000, v8       ; erf(|x|/sqrt(2))
  ; restore sign of x onto erf
  v_and_b32_e32  v9, 0x80000000, v5
  v_or_b32_e32   v8, v8, v9
  v_add_f32_e32  v8, 0x3f800000, v8       ; 1 + erf(...)
  v_mul_f32_e32  v8, 0x3f000000, v8       ; 0.5 * (1 + erf(...))
  v_mul_f32_e32  v5, v5, v8
  s_branch .Lun_store

.Lun_softplus:
  ; 11: SOFTPLUS = (x > 20) ? x : ln(1 + exp(x))
  v_cmp_lt_f32_e32 vcc_lo, 0x41a00000, v5 ; 20.0f < x
  v_mul_f32_e32 v6, 0x3fb8aa3b, v5        ; x * log2(e)
  v_exp_f32_e32 v6, v6                    ; exp(x)
  v_add_f32_e32 v6, 0x3f800000, v6        ; 1 + exp(x)
  v_log_f32_e32 v6, v6                    ; log2(1 + exp(x))
  v_mul_f32_e32 v6, 0x3f317218, v6        ; * ln(2) = 0.69314718f
  v_cndmask_b32_e32 v5, v6, v5, vcc_lo
  s_branch .Lun_store

.Lun_sgn:
  ; 13: SGN = (x > 0) ? 1.0f : ((x < 0) ? -1.0f : 0.0f)
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0x3f800000            ; +1.0f
  v_mov_b32_e32 v8, 0xbf800000            ; -1.0f
  v_cmp_lt_f32_e32 vcc_lo, 0, v5          ; 0.0f < x
  v_cndmask_b32_e32 v6, v6, v7, vcc_lo
  v_cmp_gt_f32_e32 vcc_lo, 0, v5          ; 0.0f > x (x < 0.0f)
  v_cndmask_b32_e32 v5, v6, v8, vcc_lo
  s_branch .Lun_store

.Lun_step:
  ; 14: STEP = (x > 0) ? 1.0f : 0.0f
  v_mov_b32_e32 v7, 0x3f800000
  v_cmp_lt_f32_e32 vcc_lo, 0, v5
  v_cndmask_b32_e32 v5, 0, v7, vcc_lo
  s_branch .Lun_store

.Lun_expm1:
  ; 15: EXPM1 = exp(x) - 1.0f
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v5, 0xbf800000, v5
  s_branch .Lun_store

.Lun_gelu_quick:
  ; 10: GELU_QUICK = x / (1 + exp(-1.702 * x))
  v_mul_f32_e32 v6, 0xc01d7a64, v5        ; -1.702 * log2(e) = -2.4554670f
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v5, v6
  s_branch .Lun_store

.Lun_abs:
  v_and_b32_e32 v5, 0x7fffffff, v5
  s_branch .Lun_store

.Lun_neg:
  v_xor_b32_e32 v5, 0x80000000, v5
  s_branch .Lun_store

.Lun_relu:
  v_max_f32_e32 v5, 0, v5
  s_branch .Lun_store

.Lun_relu_sqr:
  v_max_f32_e32 v5, 0, v5
  v_mul_f32_e32 v5, v5, v5
  s_branch .Lun_store

.Lun_sqr:
  v_mul_f32_e32 v5, v5, v5
  s_branch .Lun_store

.Lun_sqrt:
  v_sqrt_f32_e32 v5, v5
  s_branch .Lun_store

.Lun_exp:
  v_mul_f32_e32 v5, 0x3fb8aa3b, v5        ; x * log2(e)
  v_exp_f32_e32 v5, v5
  s_branch .Lun_store

.Lun_log:
  v_log_f32_e32 v5, v5                    ; log2(x)
  v_mul_f32_e32 v5, 0x3f317218, v5        ; * ln(2)
  s_branch .Lun_store

.Lun_silu:
  ; x / (1 + exp(-x))
  v_mul_f32_e32 v6, 0xbfb8aa3b, v5        ; -x * log2(e)
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v5, v6
  s_branch .Lun_store

.Lun_sigmoid:
  v_mul_f32_e32 v6, 0xbfb8aa3b, v5
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v5, v6
  s_branch .Lun_store

.Lun_tanh:
  ; stable tanh(x) = sgn(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
  v_and_b32_e32 v7, 0x80000000, v5        ; sign bit
  v_and_b32_e32 v6, 0x7fffffff, v5        ; |x|
  v_mul_f32_e32 v6, 0xc038aa3b, v6        ; -2 * log2(e) * |x| = -2.8853900f * |x|
  v_exp_f32_e32 v6, v6                    ; e = exp(-2|x|) in [0, 1]
  v_subrev_f32_e32 v8, 0x3f800000, v6     ; e - 1 -> flip: use 1.0 - e below
  v_xor_b32_e32 v8, 0x80000000, v8        ; 1.0 - e
  v_add_f32_e32 v6, 0x3f800000, v6        ; 1.0 + e
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v5, v8, v6
  v_or_b32_e32  v5, v5, v7                ; restore sign
  s_branch .Lun_store

.Lun_gelu:
  ; 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
  ; sqrt(2/pi) = 0.7978845608f = 0x3f4c422a
  ; 0.044715f = 0x3d372713
  v_mul_f32_e32 v6, v5, v5                ; x^2
  v_mul_f32_e32 v6, v6, v5                ; x^3
  v_mov_b32_e32 v7, v5
  v_fmac_f32_e32 v7, 0x3d372713, v6       ; x + 0.044715 * x^3
  v_mul_f32_e32 v7, 0x3f4c422a, v7        ; u = sqrt(2/pi) * (...)
  ; tanh(u)
  v_and_b32_e32 v9, 0x80000000, v7
  v_and_b32_e32 v8, 0x7fffffff, v7
  v_mul_f32_e32 v8, 0xc038aa3b, v8
  v_exp_f32_e32 v8, v8
  v_subrev_f32_e32 v10, 0x3f800000, v8
  v_xor_b32_e32 v10, 0x80000000, v10      ; 1 - e
  v_add_f32_e32 v8, 0x3f800000, v8        ; 1 + e
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v10, v8
  v_or_b32_e32  v8, v8, v9                ; tanh(u)
  v_add_f32_e32 v8, 0x3f800000, v8        ; 1 + tanh(u)
  v_mul_f32_e32 v5, 0x3f000000, v5        ; 0.5 * x
  v_mul_f32_e32 v5, v5, v8

.Lun_store:
  v_mul_lo_u32 v2, v1, s14                ; col * nb0
  v_mul_hi_u32 v12, v1, s14
  v_add_co_u32 v3, vcc_lo, s6, v2
  v_add_co_ci_u32_e32 v4, vcc_lo, s7, v12, vcc_lo
  global_store_b32 v[3:4], v5, off
.Lun_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 9. glu_2d_f32: dst[r, c] = act(gate[r, c]) * up[r, c]
    //    grid = { ceil(ne0/64), n_rows, 1 }, wg = { 64, 1, 1 }
    //    op_code: 0=SWIGLU, 1=REGLU, 2=GEGLU, 3=GEGLU_QUICK
    // =========================================================================
    s += R"ASM(
.kernel glu_2d_f32
  .workgroup_id x y z
  .vgprs 12
  .sgprs 28
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate, up
  s_load_b64  s[12:13], s[0:1], 0x10      ; dst
  s_load_b128 s[16:19], s[0:1], 0x18      ; ne0, nb_gate, nb_up, nb_dst
  s_load_b128 s[20:23], s[0:1], 0x28      ; op_code, nb_gate2, nb_up2, nb_dst2
  v_lshl_add_u32 v1, s2, 6, v0            ; col
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lglu_done

  ; gate_va += wg_y * nb_gate + wg_z * nb_gate2
  s_mul_i32    s24, s3, s17
  s_mul_hi_u32 s25, s3, s17
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25
  s_mul_i32    s24, s4, s21
  s_mul_hi_u32 s25, s4, s21
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  ; up_va += wg_y * nb_up + wg_z * nb_up2
  s_mul_i32    s24, s3, s18
  s_mul_hi_u32 s25, s3, s18
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25
  s_mul_i32    s24, s4, s22
  s_mul_hi_u32 s25, s4, s22
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  ; dst_va += wg_y * nb_dst + wg_z * nb_dst2
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25
  s_mul_i32    s24, s4, s23
  s_mul_hi_u32 s25, s4, s23
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32 v3, v2, s[8:9]          ; gate
  global_load_b32 v4, v2, s[10:11]        ; up
  s_waitcnt vmcnt(0)

  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lglu_swiglu
  s_cmp_eq_u32 s20, 1
  s_cbranch_scc1 .Lglu_reglu
  s_cmp_eq_u32 s20, 2
  s_cbranch_scc1 .Lglu_geglu
  ; 3: GEGLU_QUICK
  v_mul_f32_e32 v5, 0xc01d7a64, v3
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v3, v3, v5
  s_branch .Lglu_mul

.Lglu_swiglu:
  v_mul_f32_e32 v5, 0xbfb8aa3b, v3
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v3, v3, v5
  s_branch .Lglu_mul

.Lglu_reglu:
  v_max_f32_e32 v3, 0, v3
  s_branch .Lglu_mul

.Lglu_geglu:
  v_mul_f32_e32 v5, v3, v3
  v_mul_f32_e32 v5, v5, v3
  v_mov_b32_e32 v6, v3
  v_fmac_f32_e32 v6, 0x3d372713, v5
  v_mul_f32_e32 v6, 0x3f4c422a, v6
  v_and_b32_e32 v7, 0x80000000, v6
  v_and_b32_e32 v8, 0x7fffffff, v6
  v_mul_f32_e32 v8, 0xc038aa3b, v8
  v_exp_f32_e32 v8, v8
  v_subrev_f32_e32 v9, 0x3f800000, v8
  v_xor_b32_e32 v9, 0x80000000, v9
  v_add_f32_e32 v8, 0x3f800000, v8
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v8, v9, v8
  v_or_b32_e32  v8, v8, v7
  v_add_f32_e32 v8, 0x3f800000, v8
  v_mul_f32_e32 v3, 0x3f000000, v3
  v_mul_f32_e32 v3, v3, v8

.Lglu_mul:
  v_mul_f32_e32 v3, v3, v4
  global_store_b32 v2, v3, s[12:13]
.Lglu_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 10. rms_norm_f32: fast 64-thread b128-vectorized + ds_swizzle_b32 RMSNorm
    //     grid = { ne1, ne2, ne3 }, wg = { 64, 1, 1 }, lds = 16
    //     dst[r, c] = src[r, c] / sqrt(mean(src[r, :]^2) + eps)
    // =========================================================================
    s += R"ASM(
.kernel rms_norm_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 24
  .lds 16
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_mov_b32   s21, s4                     ; save wg_z (i3)
  s_load_b128 s[4:7], s[0:1], 0x0         ; src, dst
  s_load_b128 s[8:11], s[0:1], 0x10       ; ne0, nb01, nb1, eps
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb02, nb2, nb03, nb3
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s12, s21, s18
  s_mul_hi_u32 s13, s21, s18
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s3, s16
  s_mul_hi_u32 s13, s3, s16
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s2, s9
  s_mul_hi_u32 s13, s2, s9
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13

  s_mul_i32    s12, s21, s19
  s_mul_hi_u32 s13, s21, s19
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s3, s17
  s_mul_hi_u32 s13, s3, s17
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s2, s10
  s_mul_hi_u32 s13, s2, s10
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13

  ; Pass 1: vectorized b128 sum of squares (64 threads x 4 floats = 256 floats/iter)
  s_lshr_b32    s18, s8, 2                ; n_vec4 = ne0 >> 2
  s_and_b32     s19, s18, 0xffffff80      ; n_v2x = n_vec4 & ~127 (512 floats/iter)
  v_mov_b32_e32 v1, 0                     ; sum_sq = 0
  v_mov_b32_e32 v2, v0                    ; i = tid
  s_mov_b32     s14, 0
.Lrms_p1_2x:
  s_cmp_lt_u32  s14, s19
  s_cbranch_scc0 .Lrms_p1_1x
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[4:5] offset:1024
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v1, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v1, v11, v11
  v_add_nc_u32_e32 v2, 128, v2
  s_add_u32 s14, s14, 128
  s_branch .Lrms_p1_2x

.Lrms_p1_1x:
  s_cmp_lt_u32  s14, s18
  s_cbranch_scc0 .Lrms_p1_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrms_p1_1x_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
.Lrms_p1_1x_n:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Lrms_p1_1x

.Lrms_p1_tail:
  s_lshl_b32 s20, s18, 2                  ; vec_end = n_vec4 * 4
  s_cmp_lt_u32 s20, s8
  s_cbranch_scc0 .Lrms_red
  v_add_nc_u32_e32 v2, s20, v0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrms_p1_td
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
.Lrms_p1_td:
  s_mov_b32 exec_lo, s15

.Lrms_red:
  ; Intra-wave32 butterfly reduction via ds_swizzle_b32
  ds_swizzle_b32 v4, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4

  ; Cross-wave combine (2 waves -> 8 bytes LDS, 1 barrier)
  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrms_rskip
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lrms_rskip:
  s_mov_b32 exec_lo, s15
  s_barrier

  v_mov_b32_e32 v13, 0
  ds_load_b64   v[4:5], v13
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v4, v5                ; total sum_sq
  v_cvt_f32_u32_e32 v8, s8                ; (float)ne0
  v_rcp_f32_e32 v8, v8
  v_mul_f32_e32 v1, v1, v8                ; mean_sq
  v_add_f32_e32 v1, s11, v1               ; mean_sq + eps
  v_sqrt_f32_e32 v1, v1
  v_rcp_f32_e32 v9, v1                    ; inv_rms

  ; Pass 2: vectorized b128 normalize
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Lrms_p2:
  s_cmp_lt_u32  s14, s18
  s_cbranch_scc0 .Lrms_p2_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrms_p2_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v9
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v9
  v_mul_f32_e32 v7, v7, v9
  global_store_b128 v3, v[4:7], s[6:7]
.Lrms_p2_n:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Lrms_p2

.Lrms_p2_tail:
  s_cmp_lt_u32 s20, s8
  s_cbranch_scc0 .Lrms_done
  v_add_nc_u32_e32 v2, s20, v0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lrms_done
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v9
  global_store_b32 v3, v4, s[6:7]
.Lrms_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; 10a. layer_norm_f32: fast 64-thread b128-vectorized LayerNorm (GGML_OP_NORM)
    ;      grid = { ne1, ne2, ne3 }, wg = { 64, 1, 1 }, lds = 16
    ;      dst[r, c] = (src[r, c] - mean) / sqrt(var + eps)
    ; =========================================================================
.kernel layer_norm_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 24
  .lds 16
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 48

  s_mov_b32   s21, s4                     ; save wg_z (i3)
  s_load_b128 s[4:7], s[0:1], 0x0         ; src, dst
  s_load_b128 s[8:11], s[0:1], 0x10       ; ne0, nb01, nb1, eps
  s_load_b128 s[16:19], s[0:1], 0x20      ; nb02, nb2, nb03, nb3
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s12, s21, s18
  s_mul_hi_u32 s13, s21, s18
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s3, s16
  s_mul_hi_u32 s13, s3, s16
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13
  s_mul_i32    s12, s2, s9
  s_mul_hi_u32 s13, s2, s9
  s_add_u32    s4, s4, s12
  s_addc_u32   s5, s5, s13

  s_mul_i32    s12, s21, s19
  s_mul_hi_u32 s13, s21, s19
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s3, s17
  s_mul_hi_u32 s13, s3, s17
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13
  s_mul_i32    s12, s2, s10
  s_mul_hi_u32 s13, s2, s10
  s_add_u32    s6, s6, s12
  s_addc_u32   s7, s7, s13

  ; Pass 1: mean = sum(x) / ne0
  s_lshr_b32    s18, s8, 2                ; n_vec4 = ne0 >> 2
  s_and_b32     s19, s18, 0xffffff80      ; n_v2x
  s_lshl_b32    s20, s18, 2               ; vec_end
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Lln_p1_2x:
  s_cmp_lt_u32  s14, s19
  s_cbranch_scc0 .Lln_p1_1x
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[4:5] offset:1024
  s_waitcnt vmcnt(1)
  v_add_f32_e32 v1, v1, v4
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v1, v1, v6
  v_add_f32_e32 v1, v1, v7
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v8
  v_add_f32_e32 v1, v1, v9
  v_add_f32_e32 v1, v1, v10
  v_add_f32_e32 v1, v1, v11
  v_add_nc_u32_e32 v2, 128, v2
  s_add_u32 s14, s14, 128
  s_branch .Lln_p1_2x

.Lln_p1_1x:
  s_cmp_lt_u32  s14, s18
  s_cbranch_scc0 .Lln_p1_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_p1_1x_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v4
  v_add_f32_e32 v1, v1, v5
  v_add_f32_e32 v1, v1, v6
  v_add_f32_e32 v1, v1, v7
.Lln_p1_1x_n:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Lln_p1_1x

.Lln_p1_tail:
  s_cmp_lt_u32 s20, s8
  s_cbranch_scc0 .Lln_red1
  v_add_nc_u32_e32 v2, s20, v0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_p1_td
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v4
.Lln_p1_td:
  s_mov_b32 exec_lo, s15

.Lln_red1:
  ds_swizzle_b32 v4, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_r1sk
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lln_r1sk:
  s_mov_b32 exec_lo, s15
  s_barrier
  v_mov_b32_e32 v13, 0
  ds_load_b64   v[4:5], v13
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v14, v4, v5
  v_cvt_f32_u32_e32 v15, s8
  v_rcp_f32_e32 v15, v15                  ; inv_n = 1.0f / ne0
  v_mul_f32_e32 v14, v14, v15             ; v14 = mean
  s_barrier

  ; Pass 2: sum((x - mean)^2)
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Lln_p2_2x:
  s_cmp_lt_u32  s14, s19
  s_cbranch_scc0 .Lln_p2_1x
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[4:5] offset:1024
  s_waitcnt vmcnt(1)
  v_sub_f32_e32 v4, v4, v14
  v_sub_f32_e32 v5, v5, v14
  v_sub_f32_e32 v6, v6, v14
  v_sub_f32_e32 v7, v7, v14
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v8,  v8,  v14
  v_sub_f32_e32 v9,  v9,  v14
  v_sub_f32_e32 v10, v10, v14
  v_sub_f32_e32 v11, v11, v14
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v1, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v1, v11, v11
  v_add_nc_u32_e32 v2, 128, v2
  s_add_u32 s14, s14, 128
  s_branch .Lln_p2_2x

.Lln_p2_1x:
  s_cmp_lt_u32  s14, s18
  s_cbranch_scc0 .Lln_p2_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_p2_1x_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v4, v4, v14
  v_sub_f32_e32 v5, v5, v14
  v_sub_f32_e32 v6, v6, v14
  v_sub_f32_e32 v7, v7, v14
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
.Lln_p2_1x_n:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Lln_p2_1x

.Lln_p2_tail:
  s_cmp_lt_u32 s20, s8
  s_cbranch_scc0 .Lln_red2
  v_add_nc_u32_e32 v2, s20, v0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_p2_td
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v4, v4, v14
  v_fmac_f32_e32 v1, v4, v4
.Lln_p2_td:
  s_mov_b32 exec_lo, s15

.Lln_red2:
  ds_swizzle_b32 v4, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_r2sk
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lln_r2sk:
  s_mov_b32 exec_lo, s15
  s_barrier
  v_mov_b32_e32 v13, 0
  ds_load_b64   v[4:5], v13
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v4, v5
  v_mul_f32_e32 v1, v1, v15               ; var = sum_sq / ne0
  v_add_f32_e32 v1, s11, v1               ; var + eps
  v_sqrt_f32_e32 v1, v1
  v_rcp_f32_e32 v15, v1                   ; v15 = inv_std

  ; Pass 3: dst[i] = (src[i] - mean) * inv_std
  v_mov_b32_e32 v2, v0
  s_mov_b32     s14, 0
.Lln_p3:
  s_cmp_lt_u32  s14, s18
  s_cbranch_scc0 .Lln_p3_tail
  v_cmp_gt_u32_e32 vcc_lo, s18, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_p3_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v4, v4, v14
  v_sub_f32_e32 v5, v5, v14
  v_sub_f32_e32 v6, v6, v14
  v_sub_f32_e32 v7, v7, v14
  v_mul_f32_e32 v4, v4, v15
  v_mul_f32_e32 v5, v5, v15
  v_mul_f32_e32 v6, v6, v15
  v_mul_f32_e32 v7, v7, v15
  global_store_b128 v3, v[4:7], s[6:7]
.Lln_p3_n:
  s_mov_b32 exec_lo, s15
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s14, s14, 64
  s_branch .Lln_p3

.Lln_p3_tail:
  s_cmp_lt_u32 s20, s8
  s_cbranch_scc0 .Lln_done
  v_add_nc_u32_e32 v2, s20, v0
  v_cmp_gt_u32_e32 vcc_lo, s8, v2
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lln_done
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_sub_f32_e32 v4, v4, v14
  v_mul_f32_e32 v4, v4, v15
  global_store_b32 v3, v4, s[6:7]
.Lln_done:
  s_endpgm
.end_kernel

    ; =========================================================================
    ; 10b. rms_norm_fused_f32: fused [ADD +] RMS_NORM [+ MUL]
    ;      grid = { ne1, ne2, 1 }, wg = { 64, 1, 1 }, lds = 16
    ;      If res_va != 0: add_dst = src + res, then norm(add_dst)
    ;      If w_va != 0:   dst = norm * w
    ; =========================================================================
.kernel rms_norm_fused_f32
  .workgroup_id x y
  .vgprs 28
  .sgprs 40
  .lds 32
  .kernarg_size 88
  .max_workgroup_size 256
  .arg by_value 0 88

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src_va, res_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; add_dst_va, w_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; dst_va, ne0, nb01
  s_load_b128 s[16:19], s[0:1], 0x30      ; nb1, eps, nb02, nb2
  s_load_b128 s[20:23], s[0:1], 0x40      ; nb_r1, nb_r2, nb_ad1, nb_ad2
  s_load_b64  s[24:25], s[0:1], 0x50      ; nb_w1, nb_w2
  s_waitcnt lgkmcnt(0)

  ; s[4:5] = src + s3*nb02 + s2*nb01
  s_mul_i32    s26, s3, s18
  s_mul_hi_u32 s27, s3, s18
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27
  s_mul_i32    s26, s2, s15
  s_mul_hi_u32 s27, s2, s15
  s_add_u32    s4,  s4, s26
  s_addc_u32   s5,  s5, s27

  ; s[12:13] = dst + s3*nb2 + s2*nb1
  s_mul_i32    s26, s3, s19
  s_mul_hi_u32 s27, s3, s19
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27
  s_mul_i32    s26, s2, s16
  s_mul_hi_u32 s27, s2, s16
  s_add_u32    s12, s12, s26
  s_addc_u32   s13, s13, s27

  ; has_res = (res_va != 0) -> s28
  s_or_b32 s28, s6, s7
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrf_no_res_ptr
  s_mul_i32    s26, s3, s21
  s_mul_hi_u32 s27, s3, s21
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27
  s_mul_i32    s26, s2, s20
  s_mul_hi_u32 s27, s2, s20
  s_add_u32    s6,  s6, s26
  s_addc_u32   s7,  s7, s27

  s_mul_i32    s26, s3, s23
  s_mul_hi_u32 s27, s3, s23
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27
  s_mul_i32    s26, s2, s22
  s_mul_hi_u32 s27, s2, s22
  s_add_u32    s8,  s8, s26
  s_addc_u32   s9,  s9, s27
.Lrf_no_res_ptr:

  ; has_w = (w_va != 0) -> s29
  s_or_b32 s29, s10, s11
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lrf_no_w_ptr
  s_mul_i32    s26, s3, s25
  s_mul_hi_u32 s27, s3, s25
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
  s_mul_i32    s26, s2, s24
  s_mul_hi_u32 s27, s2, s24
  s_add_u32    s10, s10, s26
  s_addc_u32   s11, s11, s27
.Lrf_no_w_ptr:

  ; Fast 1-round-trip path for ne0 == 2048, has_res == 0, has_w != 0 (256 threads x 8 floats = 2048!)
  s_cmp_eq_u32 s14, 2048
  s_cbranch_scc0 .Lrf_general
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc0 .Lrf_general
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lrf_general
  v_lshlrev_b32_e32 v3,  4, v0            ; tid * 16 B (0..4080)
  v_add_nc_u32_e32  v14, 4096, v3
  global_load_b128 v[4:7],   v3,  s[4:5]
  global_load_b128 v[8:11],  v14, s[4:5]
  global_load_b128 v[16:19], v3,  s[10:11]
  global_load_b128 v[20:23], v14, s[10:11]
  s_waitcnt vmcnt(2)
  v_mul_f32_e32  v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  v_fmac_f32_e32 v1, v8, v8
  v_fmac_f32_e32 v1, v9, v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v1, v11, v11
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
  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_f2k_sk
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lrf_f2k_sk:
  s_mov_b32 exec_lo, s33
  s_barrier
  v_mov_b32_e32 v13, 0
  ds_load_b128 v[24:27], v13
  ds_load_b128 v[12:15], v13 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v24, v24, v25
  v_add_f32_e32 v26, v26, v27
  v_add_f32_e32 v12, v12, v13
  v_add_f32_e32 v14, v14, v15
  v_add_f32_e32 v24, v24, v26
  v_add_f32_e32 v12, v12, v14
  v_add_f32_e32 v1,  v24, v12
  v_mul_f32_e32 v1,  0x3a000000, v1       ; * (1 / 2048.0f)
  v_add_f32_e32 v1,  s17, v1              ; + eps
  v_rsq_f32_e32 v15, v1                   ; inv_rms
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4,  v4,  v15
  v_mul_f32_e32 v5,  v5,  v15
  v_mul_f32_e32 v6,  v6,  v15
  v_mul_f32_e32 v7,  v7,  v15
  v_mul_f32_e32 v8,  v8,  v15
  v_mul_f32_e32 v9,  v9,  v15
  v_mul_f32_e32 v10, v10, v15
  v_mul_f32_e32 v11, v11, v15
  v_mul_f32_e32 v4,  v4,  v16
  v_mul_f32_e32 v5,  v5,  v17
  v_mul_f32_e32 v6,  v6,  v18
  v_mul_f32_e32 v7,  v7,  v19
  v_mul_f32_e32 v8,  v8,  v20
  v_mul_f32_e32 v9,  v9,  v21
  v_mul_f32_e32 v10, v10, v22
  v_mul_f32_e32 v11, v11, v23
  global_store_b128 v3,  v[4:7],  s[12:13]
  v_add_nc_u32_e32  v14, 4096, v3
  global_store_b128 v14, v[8:11], s[12:13]
  s_endpgm

.Lrf_general:
  s_lshr_b32    s30, s14, 2               ; n_vec4 = ne0 >> 2
  s_lshl_b32    s31, s30, 2               ; vec_end = n_vec4 * 4
  v_mov_b32_e32 v1, 0                     ; sum_sq = 0
  v_mov_b32_e32 v2, v0                    ; i = tid
  s_mov_b32     s32, 0

  ; Pass 1: if has_res != 0, compute add_dst = src + res and sum_sq; else sum_sq(src)
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrf_p1_noadd

.Lrf_p1_add:
  s_cmp_lt_u32 s32, s30
  s_cbranch_scc0 .Lrf_p1_add_t
  v_cmp_gt_u32_e32 vcc_lo, s30, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_p1_add_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v8
  v_add_f32_e32 v5, v5, v9
  v_add_f32_e32 v6, v6, v10
  v_add_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[8:9]
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
.Lrf_p1_add_n:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s32, s32, 256
  s_branch .Lrf_p1_add

.Lrf_p1_add_t:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lrf_p1_add_done
  v_add_nc_u32_e32 v2, s31, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_p1_add_td
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  global_load_b32 v8, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v4, v4, v8
  global_store_b32 v3, v4, s[8:9]
  v_fmac_f32_e32 v1, v4, v4
.Lrf_p1_add_td:
  s_mov_b32 exec_lo, s33
.Lrf_p1_add_done:
  ; Pass 2 reads from add_dst (s[8:9]) -> copy into s[4:5]
  s_mov_b32 s4, s8
  s_mov_b32 s5, s9
  s_branch .Lrf_red

.Lrf_p1_noadd:
  s_and_b32 s34, s30, 0xfffffe00          ; n_v2x = n_vec4 & ~511
.Lrf_p1_2x:
  s_cmp_lt_u32 s32, s34
  s_cbranch_scc0 .Lrf_p1_1x
  v_lshlrev_b32_e32 v3,  4, v2
  v_add_nc_u32_e32  v14, 4096, v3
  global_load_b128 v[4:7],  v3,  s[4:5]
  global_load_b128 v[8:11], v14, s[4:5]
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v8,  v8
  v_fmac_f32_e32 v1, v9,  v9
  v_fmac_f32_e32 v1, v10, v10
  v_fmac_f32_e32 v1, v11, v11
  v_add_nc_u32_e32 v2, 512, v2
  s_add_u32 s32, s32, 512
  s_branch .Lrf_p1_2x

.Lrf_p1_1x:
  s_cmp_lt_u32 s32, s30
  s_cbranch_scc0 .Lrf_p1_tail
  v_cmp_gt_u32_e32 vcc_lo, s30, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_p1_1x_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
  v_fmac_f32_e32 v1, v5, v5
  v_fmac_f32_e32 v1, v6, v6
  v_fmac_f32_e32 v1, v7, v7
.Lrf_p1_1x_n:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s32, s32, 256
  s_branch .Lrf_p1_1x

.Lrf_p1_tail:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lrf_red
  v_add_nc_u32_e32 v2, s31, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_p1_td
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v4, v4
.Lrf_p1_td:
  s_mov_b32 exec_lo, s33

.Lrf_red:
  ds_swizzle_b32 v4, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4
  ds_swizzle_b32 v4, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v4

  v_and_b32_e32 v12, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v12
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_rskip
  v_lshrrev_b32_e32 v13, 5, v0
  v_lshlrev_b32_e32 v13, 2, v13
  ds_store_b32 v13, v1
  s_waitcnt lgkmcnt(0)
.Lrf_rskip:
  s_mov_b32 exec_lo, s33
  s_barrier

  v_mov_b32_e32 v13, 0
  ds_load_b128  v[4:7],  v13
  ds_load_b128  v[8:11], v13 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v4, v4, v5
  v_add_f32_e32 v6, v6, v7
  v_add_f32_e32 v8, v8, v9
  v_add_f32_e32 v10, v10, v11
  v_add_f32_e32 v4, v4, v6
  v_add_f32_e32 v8, v8, v10
  v_add_f32_e32 v1, v4, v8
  v_cvt_f32_u32_e32 v14, s14
  v_rcp_f32_e32 v14, v14
  v_mul_f32_e32 v1, v1, v14
  v_add_f32_e32 v1, s17, v1               ; mean_sq + eps
  v_sqrt_f32_e32 v1, v1
  v_rcp_f32_e32 v15, v1                   ; inv_rms

  ; Ensure any Pass-1 add_dst stores are visible and GL0 invalidated before Pass-2 reads
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lrf_no_gl0_inv
  s_waitcnt_vscnt null, 0
  buffer_gl0_inv
.Lrf_no_gl0_inv:

  ; Pass 2: normalize (and multiply by w if has_w != 0)
  v_mov_b32_e32 v2, v0
  s_mov_b32     s32, 0
  s_cmp_eq_u32  s29, 0
  s_cbranch_scc1 .Lrf_p2_now

.Lrf_p2_w:
  s_cmp_lt_u32 s32, s30
  s_cbranch_scc0 .Lrf_p2_w_tail
  v_cmp_gt_u32_e32 vcc_lo, s30, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_p2_w_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7],  v3, s[4:5]
  global_load_b128 v[8:11], v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v15
  v_mul_f32_e32 v5, v5, v15
  v_mul_f32_e32 v6, v6, v15
  v_mul_f32_e32 v7, v7, v15
  v_mul_f32_e32 v4, v4, v8
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v10
  v_mul_f32_e32 v7, v7, v11
  global_store_b128 v3, v[4:7], s[12:13]
.Lrf_p2_w_n:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s32, s32, 256
  s_branch .Lrf_p2_w

.Lrf_p2_w_tail:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lrf_done
  v_add_nc_u32_e32 v2, s31, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_done
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  global_load_b32 v8, v3, s[10:11]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v15
  v_mul_f32_e32 v4, v4, v8
  global_store_b32 v3, v4, s[12:13]
  s_branch .Lrf_done

.Lrf_p2_now:
  s_cmp_lt_u32 s32, s30
  s_cbranch_scc0 .Lrf_p2_now_t
  v_cmp_gt_u32_e32 vcc_lo, s30, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_p2_now_n
  v_lshlrev_b32_e32 v3, 4, v2
  global_load_b128 v[4:7], v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v15
  v_mul_f32_e32 v5, v5, v15
  v_mul_f32_e32 v6, v6, v15
  v_mul_f32_e32 v7, v7, v15
  global_store_b128 v3, v[4:7], s[12:13]
.Lrf_p2_now_n:
  s_mov_b32 exec_lo, s33
  v_add_nc_u32_e32 v2, 256, v2
  s_add_u32 s32, s32, 256
  s_branch .Lrf_p2_now

.Lrf_p2_now_t:
  s_cmp_lt_u32 s31, s14
  s_cbranch_scc0 .Lrf_done
  v_add_nc_u32_e32 v2, s31, v0
  v_cmp_gt_u32_e32 vcc_lo, s14, v2
  s_and_saveexec_b32 s33, vcc_lo
  s_cbranch_execz .Lrf_done
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v15
  global_store_b32 v3, v4, s[12:13]
.Lrf_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 11. soft_max_f32: 2D batched (grid = {ne1, ne2}), wg = {64, 1, 1}, ds_swizzle_b32
    //     Supports optional F32 (mask_type=1) or F16 (mask_type=2) mask + scale.
    // =========================================================================
    s += R"ASM(
.kernel soft_max_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 32
  .lds 16
  .kernarg_size 72
  .max_workgroup_size 64
  .arg by_value 0 72

  s_load_b128 s[4:7],   s[0:1], 0x0       ; src, mask
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; ne0, nb01
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb_mask1, nb1
  s_load_b64  s[14:15], s[0:1], 0x28      ; scale, mask_type
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb02, nb_mask2, nb2, pad
  s_load_b64  s[24:25], s[0:1], 0x40      ; sinks_va
  s_waitcnt lgkmcnt(0)

  ; Optional per-head attention sink: sink_val = *(float*)(sinks_va + wg_y * 4)
  s_mov_b32    s27, 0                     ; has_sinks = 0
  s_or_b32     s26, s24, s25
  s_cmp_eq_u32 s26, 0
  s_cbranch_scc1 .Lsm_no_sink_ld
  s_mov_b32    s27, 1
  s_lshl_b32   s16, s3, 2
  s_load_b32   s26, s[24:25], s16
  s_waitcnt lgkmcnt(0)
.Lsm_no_sink_ld:

  ; src += s3*nb02 + s2*nb01
  s_mul_i32    s16, s3, s20
  s_mul_hi_u32 s17, s3, s20
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17
  s_mul_i32    s16, s2, s11
  s_mul_hi_u32 s17, s2, s11
  s_add_u32    s4,  s4, s16
  s_addc_u32   s5,  s5, s17

  ; mask += s3*nb_mask2 + s2*nb_mask1
  s_mul_i32    s16, s3, s21
  s_mul_hi_u32 s17, s3, s21
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17
  s_mul_i32    s16, s2, s12
  s_mul_hi_u32 s17, s2, s12
  s_add_u32    s6,  s6, s16
  s_addc_u32   s7,  s7, s17

  ; dst += s3*nb2 + s2*nb1
  s_mul_i32    s16, s3, s22
  s_mul_hi_u32 s17, s3, s22
  s_add_u32    s8,  s8, s16
  s_addc_u32   s9,  s9, s17
  s_mul_i32    s16, s2, s13
  s_mul_hi_u32 s17, s2, s13
  s_add_u32    s8,  s8, s16
  s_addc_u32   s9,  s9, s17

  ; Pass 1: row max
  v_mov_b32_e32 v1, 0xff800000            ; local_max = -inf
  v_mov_b32_e32 v2, v0
  s_mov_b32     s18, 0
.Lsm_p1:
  s_cmp_lt_u32  s18, s10
  s_cbranch_scc0 .Lsm_max_red
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Lsm_p1_next
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .Lsm_p1_nomask_w
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc1 .Lsm_p1_mf32
  v_lshlrev_b32_e32 v10, 1, v2
  global_load_u16 v5, v10, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s14, v4
  v_cvt_f32_f16_e32 v5, v5
  v_add_f32_e32 v4, v4, v5
  s_branch .Lsm_p1_max
.Lsm_p1_mf32:
  global_load_b32 v5, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s14, v4
  v_add_f32_e32 v4, v4, v5
  s_branch .Lsm_p1_max
.Lsm_p1_nomask_w:
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s14, v4
.Lsm_p1_max:
  v_max_f32_e32 v1, v1, v4
.Lsm_p1_next:
  s_mov_b32 exec_lo, s19
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s18, s18, 64
  s_branch .Lsm_p1

.Lsm_max_red:
  ds_swizzle_b32 v8, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v1, v1, v8

  v_and_b32_e32 v11, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v11
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Lsm_m_skip
  v_lshrrev_b32_e32 v12, 5, v0
  v_lshlrev_b32_e32 v12, 2, v12
  ds_store_b32 v12, v1
  s_waitcnt lgkmcnt(0)
.Lsm_m_skip:
  s_mov_b32 exec_lo, s19
  s_barrier

  v_mov_b32_e32 v12, 0
  ds_load_b64   v[7:8], v12
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v9, v7, v8                ; row_max
  s_cmp_eq_u32  s27, 0
  s_cbranch_scc1 .Lsm_no_sink_max
  v_max_f32_e32 v9, s26, v9               ; row_max = max(row_max, sink_val)
.Lsm_no_sink_max:

  ; Pass 2: exp(val - row_max), write to dst, accumulate row_sum
  v_mov_b32_e32 v1, 0                     ; local_sum = 0.0f
  v_mov_b32_e32 v2, v0
  s_mov_b32     s18, 0
.Lsm_p2:
  s_cmp_lt_u32  s18, s10
  s_cbranch_scc0 .Lsm_sum_red
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Lsm_p2_next
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[4:5]
  s_cmp_eq_u32 s15, 0
  s_cbranch_scc1 .Lsm_p2_nomask_w
  s_cmp_eq_u32 s15, 1
  s_cbranch_scc1 .Lsm_p2_mf32
  v_lshlrev_b32_e32 v10, 1, v2
  global_load_u16 v5, v10, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s14, v4
  v_cvt_f32_f16_e32 v5, v5
  v_add_f32_e32 v4, v4, v5
  s_branch .Lsm_p2_exp
.Lsm_p2_mf32:
  global_load_b32 v5, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s14, v4
  v_add_f32_e32 v4, v4, v5
  s_branch .Lsm_p2_exp
.Lsm_p2_nomask_w:
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, s14, v4
.Lsm_p2_exp:
  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v4
  v_sub_f32_e32 v4, v4, v9
  v_mul_f32_e32 v4, 0x3fb8aa3b, v4
  v_exp_f32_e32 v4, v4
  v_cndmask_b32_e32 v4, 0, v4, vcc_lo
  v_add_f32_e32 v1, v1, v4
  global_store_b32 v3, v4, s[8:9]
.Lsm_p2_next:
  s_mov_b32 exec_lo, s19
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s18, s18, 64
  s_branch .Lsm_p2

.Lsm_sum_red:
  ds_swizzle_b32 v8, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8
  ds_swizzle_b32 v8, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v8

  v_cmp_eq_u32_e32 vcc_lo, 0, v11
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Lsm_s_skip
  v_lshrrev_b32_e32 v12, 5, v0
  v_lshlrev_b32_e32 v12, 2, v12
  ds_store_b32 v12, v1
  s_waitcnt lgkmcnt(0)
.Lsm_s_skip:
  s_mov_b32 exec_lo, s19
  s_barrier

  v_mov_b32_e32 v12, 0
  ds_load_b64   v[7:8], v12
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v7, v8                ; total row_sum
  s_cmp_eq_u32  s27, 0
  s_cbranch_scc1 .Lsm_no_sink_sum
  v_mov_b32_e32 v8, s26
  v_cmp_ne_u32_e32 vcc_lo, 0xff800000, v8
  v_sub_f32_e32 v8, v8, v9
  v_mul_f32_e32 v8, 0x3fb8aa3b, v8
  v_exp_f32_e32 v8, v8
  v_cndmask_b32_e32 v8, 0, v8, vcc_lo
  v_add_f32_e32 v1, v1, v8                ; total row_sum += exp(sink_val - row_max)
.Lsm_no_sink_sum:
  v_cmp_lt_f32_e32 vcc_lo, 0, v1
  v_rcp_f32_e32 v8, v1
  v_cndmask_b32_e32 v9, 0, v8, vcc_lo     ; inv_sum

  ; Pass 3: dst[i] *= inv_sum
  v_mov_b32_e32 v2, v0
  s_mov_b32     s18, 0
.Lsm_p3:
  s_cmp_lt_u32  s18, s10
  s_cbranch_scc0 .Lsm_done
  v_cmp_gt_u32_e32 vcc_lo, s10, v2
  s_and_saveexec_b32 s19, vcc_lo
  s_cbranch_execz .Lsm_p3_next
  v_lshlrev_b32_e32 v3, 2, v2
  global_load_b32 v4, v3, s[8:9]
  s_waitcnt vmcnt(0)
  v_mul_f32_e32 v4, v4, v9
  global_store_b32 v3, v4, s[8:9]
.Lsm_p3_next:
  s_mov_b32 exec_lo, s19
  v_add_nc_u32_e32 v2, 64, v2
  s_add_u32 s18, s18, 64
  s_branch .Lsm_p3

.Lsm_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 12. cpy_2d: general strided copy / type conversion
    //     mode: 0=F32->F32, 1=F32->F16, 2=F16->F32, 3=F32->BF16, 4=BF16->F32
    //     grid = { ceil(ne0/64), ne1, 1 }, wg = { 64, 1, 1 }
    // =========================================================================
    s += R"ASM(
.kernel cpy_2d
  .workgroup_id x y z
  .vgprs 20
  .sgprs 32
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_mov_b32   s20, s4                     ; save wg_z (i2 or i3*ne2+i2)
  s_load_b128 s[4:7], s[0:1], 0x0         ; src, dst
  s_load_b128 s[8:11], s[0:1], 0x10       ; ne0, nb00, nb01, nb0
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb1, mode
  s_load_b64  s[18:19], s[0:1], 0x28      ; nb02, nb2
  s_load_b128 s[24:27], s[0:1], 0x30      ; ne2, nb03, nb3, pad
  s_waitcnt lgkmcnt(0)

  ; Fast path mode=9: flat contiguous 4KB-multiple memcpy (4x b128/thread = 4KB/WG, 100% coalesced).
  ; Host (ggml-kiln.cpp) enforces (n_bytes & 4095) == 0 and launches grid_x = n_bytes >> 12.
  s_cmp_eq_u32 s13, 9
  s_cbranch_scc0 .Lcpy_not_fast4k
  v_lshl_add_u32    v1, s2, 8, v0
  v_lshlrev_b32_e32 v2, 4, v1
  global_load_b128  v[4:7],   v2, s[4:5]
  global_load_b128  v[8:11],  v2, s[4:5] offset:1024
  global_load_b128  v[12:15], v2, s[4:5] offset:2048
  global_load_b128  v[16:19], v2, s[4:5] offset:3072
  s_waitcnt vmcnt(0)
  global_store_b128 v2, v[4:7],   s[6:7]
  global_store_b128 v2, v[8:11],  s[6:7] offset:1024
  global_store_b128 v2, v[12:15], s[6:7] offset:2048
  global_store_b128 v2, v[16:19], s[6:7] offset:3072
  s_endpgm
.Lcpy_not_fast4k:

  s_mov_b32    s21, 0                     ; i3 = 0
  s_cmp_eq_u32 s24, 0
  s_cbranch_scc1 .Lcpy_z4d_done
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lcpy_z4d_done
  v_cvt_f32_u32_e32 v1, s20
  v_cvt_f32_u32_e32 v2, s24
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s21, v1
  s_mul_i32         s16, s21, s24
  s_cmp_gt_u32      s16, s20
  s_cbranch_scc0    .Lcpy_z4d_lo
  s_sub_u32         s21, s21, 1
  s_sub_u32         s16, s16, s24
.Lcpy_z4d_lo:
  s_sub_u32         s20, s20, s16
  s_cmp_ge_u32      s20, s24
  s_cbranch_scc0    .Lcpy_z4d_done
  s_add_u32         s21, s21, 1
  s_sub_u32         s20, s20, s24
.Lcpy_z4d_done:

  v_lshl_add_u32 v1, s2, 6, v0            ; col
  v_cmp_gt_u32_e32 vcc_lo, s8, v1
  s_and_saveexec_b32 s14, vcc_lo
  s_cbranch_execz .Lcpy_done

  s_mul_i32    s16, s20, s18
  s_mul_hi_u32 s17, s20, s18
  s_add_u32    s4, s4, s16
  s_addc_u32   s5, s5, s17
  s_mul_i32    s16, s21, s25
  s_mul_hi_u32 s17, s21, s25
  s_add_u32    s4, s4, s16
  s_addc_u32   s5, s5, s17
  s_mul_i32    s16, s3, s10
  s_mul_hi_u32 s17, s3, s10
  s_add_u32    s4, s4, s16
  s_addc_u32   s5, s5, s17

  s_mul_i32    s16, s20, s19
  s_mul_hi_u32 s17, s20, s19
  s_add_u32    s6, s6, s16
  s_addc_u32   s7, s7, s17
  s_mul_i32    s16, s21, s26
  s_mul_hi_u32 s17, s21, s26
  s_add_u32    s6, s6, s16
  s_addc_u32   s7, s7, s17
  s_mul_i32    s16, s3, s12
  s_mul_hi_u32 s17, s3, s12
  s_add_u32    s6, s6, s16
  s_addc_u32   s7, s7, s17

  v_mul_lo_u32 v2, v1, s9                 ; col * nb00
  v_mul_lo_u32 v3, v1, s11                ; col * nb0

  s_cmp_eq_u32 s13, 10
  s_cbranch_scc1 .Lcpy_swap_f32
  s_cmp_eq_u32 s13, 8
  s_cbranch_scc1 .Lcpy_b128
  s_cmp_eq_u32 s13, 0
  s_cbranch_scc1 .Lcpy_f32_f32
  s_cmp_eq_u32 s13, 1
  s_cbranch_scc1 .Lcpy_f32_f16
  s_cmp_eq_u32 s13, 2
  s_cbranch_scc1 .Lcpy_f16_f32
  s_cmp_eq_u32 s13, 3
  s_cbranch_scc1 .Lcpy_f32_bf16
  s_cmp_eq_u32 s13, 4
  s_cbranch_scc1 .Lcpy_bf16_f32
  s_cmp_eq_u32 s13, 5
  s_cbranch_scc1 .Lcpy_b16_b16
  s_cmp_eq_u32 s13, 6
  s_cbranch_scc1 .Lcpy_i32_f32
  ; 7: F32 -> I32
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_i32_f32_e32 v4, v4
  global_store_b32 v3, v4, s[6:7]
  s_branch .Lcpy_done

.Lcpy_i32_f32:
  ; 6: I32 -> F32
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f32_i32_e32 v4, v4
  global_store_b32 v3, v4, s[6:7]
  s_branch .Lcpy_done

.Lcpy_b16_b16:
  ; 5: B16 -> B16 (F16->F16 or BF16->BF16)
  global_load_u16 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b16 v3, v4, s[6:7]
  s_branch .Lcpy_done

.Lcpy_bf16_f32:
  ; 4: BF16 -> F32
  global_load_u16 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v4, 16, v4
  global_store_b32 v3, v4, s[6:7]
  s_branch .Lcpy_done

.Lcpy_b128:
  ; 8: B128 -> B128 (host enforces (n_bytes & 15) == 0, ne0 = n_bytes >> 4, nb00 = nb0 = 16)
  global_load_b128 v[4:7], v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b128 v3, v[4:7], s[6:7]
  s_branch .Lcpy_done

.Lcpy_swap_f32:
  ; 10: F32 -> F32 swapped-axis copy for small ne0 (2..15) and large ne1:
  ;     64 threads parallelize along ne1 (s8), each thread loops s27 (orig ne0) times
  ;     advancing s[4:5] by s10 (src_nb0) and s[6:7] by s12 (dst_nb0).
  s_mov_b32 s15, 0
.Lcpy_swap_loop:
  s_cmp_lt_u32 s15, s27
  s_cbranch_scc0 .Lcpy_done
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v3, v4, s[6:7]
  s_add_u32  s4, s4, s10
  s_addc_u32 s5, s5, 0
  s_add_u32  s6, s6, s12
  s_addc_u32 s7, s7, 0
  s_add_u32  s15, s15, 1
  s_branch .Lcpy_swap_loop

.Lcpy_f32_f32:
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v3, v4, s[6:7]
  s_branch .Lcpy_done

.Lcpy_f32_f16:
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f16_f32_e32 v4, v4
  global_store_b16 v3, v4, s[6:7]
  s_branch .Lcpy_done

.Lcpy_f16_f32:
  global_load_u16 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4
  global_store_b32 v3, v4, s[6:7]
  s_branch .Lcpy_done

.Lcpy_f32_bf16:
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  ; RNE F32 -> BF16 (with NaN quiet bit)
  v_and_b32_e32     v5, 0x7fffffff, v4
  v_cmp_lt_u32_e32  vcc_lo, 0x7f800000, v5
  v_lshrrev_b32_e32 v6, 16, v4
  v_or_b32_e32      v7, 64, v6            ; NaN path: (u >> 16) | 0x40
  v_and_b32_e32     v6, 1, v6             ; lsb
  v_add_nc_u32_e32  v6, 0x7fff, v6        ; rounding_bias
  v_add_nc_u32_e32  v4, v4, v6
  v_lshrrev_b32_e32 v4, 16, v4
  v_cndmask_b32_e32 v4, v4, v7, vcc_lo
  global_store_b16 v3, v4, s[6:7]

.Lcpy_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 13. get_rows: embedding table lookup (F32, F16, BF16, Q8_0, Q4_0 -> F32)
    //     grid = { ceil(ne0/64), n_rows, 1 }, wg = { 64, 1, 1 }
    //     wg_y = output row r -> row_idx = ((const int32_t*)src1)[r]
    // =========================================================================
    s += R"ASM(
.kernel get_rows
  .workgroup_id x y z
  .vgprs 18
  .sgprs 28
  .kernarg_size 56
  .max_workgroup_size 64
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0 (table), src1 (indices)
  s_load_b64  s[12:13], s[0:1], 0x10      ; dst
  s_load_b128 s[16:19], s[0:1], 0x18      ; ne0, nb01, nb10, nb1
  s_load_b128 s[20:23], s[0:1], 0x28      ; src_type, nb02, nb11, nb2
  v_lshl_add_u32 v1, s2, 6, v0            ; col
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s16, v1
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lgr_done

  ; Advance src0, src1, dst by wg_z (s4)
  s_mul_i32    s24, s4, s21
  s_mul_hi_u32 s25, s4, s21
  s_add_u32    s8,  s8, s24
  s_addc_u32   s9,  s9, s25

  s_mul_i32    s24, s4, s22
  s_mul_hi_u32 s25, s4, s22
  s_add_u32    s10, s10, s24
  s_addc_u32   s11, s11, s25

  s_mul_i32    s24, s4, s23
  s_mul_hi_u32 s25, s4, s23
  s_add_u32    s12, s12, s24
  s_addc_u32   s13, s13, s25

  ; Load scalar row index: idx = *(int32_t*)(src1 + wg_y * nb10)
  s_mul_i32    s24, s3, s18
  s_load_b32   s26, s[10:11], s24
  s_waitcnt lgkmcnt(0)

  ; src0_row = src0 + (uint64_t)idx * nb01 -> s[4:5] (compat with rest of kernel)
  s_mul_i32    s24, s26, s17
  s_mul_hi_u32 s25, s26, s17
  s_add_u32    s4,  s8, s24
  s_addc_u32   s5,  s9, s25

  ; dst_row = dst + (uint64_t)wg_y * nb1 -> s[8:9] (compat with rest of kernel)
  s_mul_i32    s24, s3, s19
  s_mul_hi_u32 s25, s3, s19
  s_add_u32    s8,  s12, s24
  s_addc_u32   s9,  s13, s25

  v_lshlrev_b32_e32 v2, 2, v1             ; dst byte off = col * 4

  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lgr_f32
  s_cmp_eq_u32 s20, 1
  s_cbranch_scc1 .Lgr_f16
  s_cmp_eq_u32 s20, 2
  s_cbranch_scc1 .Lgr_bf16
  s_cmp_eq_u32 s20, 3
  s_cbranch_scc1 .Lgr_q8_0
  s_cmp_eq_u32 s20, 5
  s_cbranch_scc1 .Lgr_iq4_nl
  s_cmp_eq_u32 s20, 6
  s_cbranch_scc1 .Lgr_q4_K

  ; 4: Q4_0 (18 bytes per 32 elements)
  v_lshrrev_b32_e32 v3, 5, v1             ; blk = col >> 5
  v_and_b32_e32     v4, 31, v1            ; elem = col & 31
  v_mul_lo_u32      v5, v3, 18            ; blk_off = blk * 18
  v_and_b32_e32     v6, 15, v4            ; j = elem & 15
  v_add_nc_u32_e32  v6, 2, v6
  v_add_nc_u32_e32  v6, v5, v6            ; q_off = blk_off + 2 + j
  v_lshrrev_b32_e32 v7, 4, v4             ; hi = elem >> 4
  v_lshlrev_b32_e32 v7, 2, v7             ; shift = hi * 4
  global_load_u16 v8, v5, s[4:5]
  global_load_u8  v9, v6, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v8, v8
  v_lshrrev_b32_e32 v9, v7, v9
  v_and_b32_e32     v9, 15, v9
  v_add_nc_u32_e32  v9, -8, v9
  v_cvt_f32_i32_e32 v9, v9
  v_mul_f32_e32     v8, v8, v9
  global_store_b32  v2, v8, s[8:9]
  s_branch .Lgr_done

.Lgr_f32:
  global_load_b32 v8, v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_b32 v2, v8, s[8:9]
  s_branch .Lgr_done

.Lgr_f16:
  v_lshlrev_b32_e32 v3, 1, v1
  global_load_u16 v8, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v8, v8
  global_store_b32 v2, v8, s[8:9]
  s_branch .Lgr_done

.Lgr_bf16:
  v_lshlrev_b32_e32 v3, 1, v1
  global_load_u16 v8, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v8, 16, v8
  global_store_b32 v2, v8, s[8:9]
  s_branch .Lgr_done

.Lgr_q8_0:
  v_lshrrev_b32_e32 v3, 5, v1             ; blk = col >> 5
  v_and_b32_e32     v4, 31, v1            ; elem = col & 31
  v_mul_lo_u32      v5, v3, 34            ; blk_off = blk * 34
  v_add_nc_u32_e32  v6, 2, v4
  v_add_nc_u32_e32  v6, v5, v6            ; q_off = blk_off + 2 + elem
  global_load_u16 v8, v5, s[4:5]
  global_load_i8  v9, v6, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v8, v8
  v_cvt_f32_i32_e32 v9, v9
  v_mul_f32_e32     v8, v8, v9
  global_store_b32  v2, v8, s[8:9]
  s_branch .Lgr_done

.Lgr_iq4_nl:
  ; 5: IQ4_NL (18 bytes per 32 elements: fp16 d + 16 B nibbles -> kvalues_iq4nl[16])
  v_lshrrev_b32_e32 v3, 5, v1             ; blk = col >> 5
  v_and_b32_e32     v4, 31, v1            ; elem = col & 31
  v_mul_lo_u32      v5, v3, 18            ; blk_off = blk * 18
  v_and_b32_e32     v6, 15, v4            ; j = elem & 15
  v_add_nc_u32_e32  v6, 2, v6
  v_add_nc_u32_e32  v6, v5, v6            ; q_off = blk_off + 2 + j
  v_lshrrev_b32_e32 v7, 4, v4             ; hi = elem >> 4
  v_lshlrev_b32_e32 v7, 2, v7             ; shift = hi * 4
  global_load_u16 v8, v5, s[4:5]
  global_load_u8  v9, v6, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v8, v8
  v_lshrrev_b32_e32 v9, v7, v9
  v_and_b32_e32     v9, 15, v9            ; idx (0..15)
  v_lshrrev_b32_e32 v10, 2, v9            ; w_sel = idx >> 2 (0..3)
  v_and_b32_e32     v11, 3, v9            ; b_sel = idx & 3
  v_lshlrev_b32_e32 v11, 3, v11           ; bit_sh = b_sel * 8
  v_mov_b32_e32     v12, 0xbfad9881       ; [-127, -104, -83, -65]
  v_mov_b32_e32     v13, 0xf6eaddcf       ; [-49,  -35,  -22, -10]
  v_mov_b32_e32     v14, 0x26190d01       ; [1,    13,   25,  38]
  v_mov_b32_e32     v15, 0x71594535       ; [53,   69,   89,  113]
  v_cmp_eq_u32_e32  vcc_lo, 1, v10
  v_cndmask_b32_e32 v12, v12, v13, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 2, v10
  v_cndmask_b32_e32 v12, v12, v14, vcc_lo
  v_cmp_eq_u32_e32  vcc_lo, 3, v10
  v_cndmask_b32_e32 v12, v12, v15, vcc_lo
  v_bfe_i32         v9, v12, v11, 8       ; signed kvalues_iq4nl[idx]
  v_cvt_f32_i32_e32 v9, v9
  v_mul_f32_e32     v8, v8, v9
  global_store_b32  v2, v8, s[8:9]
  s_branch .Lgr_done

.Lgr_q4_K:
  ; 6: Q4_K (144 bytes per 256 elements)
  v_lshrrev_b32_e32 v3, 8, v1             ; blk = col >> 8
  v_and_b32_e32     v4, 255, v1           ; rem = col & 255
  v_mul_lo_u32      v5, v3, 144           ; blk_off = blk * 144
  v_lshrrev_b32_e32 v6, 6, v4             ; chunk = rem >> 6 (0..3)
  v_and_b32_e32     v7, 63, v4            ; in_chunk = rem & 63
  v_lshrrev_b32_e32 v10, 5, v7            ; hi = in_chunk >> 5 (0..1)
  v_and_b32_e32     v11, 31, v7           ; l = in_chunk & 31
  v_lshl_or_b32     v12, v6, 1, v10       ; is = chunk*2 + hi (0..7)
  ; q_off = blk_off + 16 + chunk*32 + l
  v_lshlrev_b32_e32 v13, 5, v6
  v_add_nc_u32_e32  v13, v13, v11
  v_add_nc_u32_e32  v13, 16, v13
  v_add_nc_u32_e32  v13, v5, v13
  ; Load d, dmin, qs byte, and needed scale bytes
  global_load_u16   v8,  v5, s[4:5] offset:0
  global_load_u16   v9,  v5, s[4:5] offset:2
  global_load_u8    v14, v13, s[4:5]
  ; Load scales[is] (if is<4) or scales[is+4] & scales[is-4] & scales[is] (always safe in 0..11!)
  v_add_nc_u32_e32  v15, 4, v5            ; scales base
  v_and_b32_e32     v16, 3, v12           ; is & 3 (0..3)
  v_add_nc_u32_e32  v16, v15, v16         ; &scales[is & 3]
  v_add_nc_u32_e32  v17, 4, v16           ; &scales[(is & 3) + 4]
  v_add_nc_u32_e32  v13, 8, v16           ; &scales[(is & 3) + 8]
  global_load_u8    v16, v16, s[4:5]      ; sb0 = scales[is & 3]
  global_load_u8    v17, v17, s[4:5]      ; sb1 = scales[(is & 3) + 4]
  global_load_u8    v13, v13, s[4:5]      ; sb2 = scales[(is & 3) + 8]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v8, v8                ; d
  v_cvt_f32_f16_e32 v9, v9                ; dmin
  ; For is in 4..7: (is & 3) == is - 4, (is & 3) + 4 == is, (is & 3) + 8 == is + 4.
  ; Matches get_scale_min_k4: sc = (q[is+4]&15)|((q[is-4]>>6)<<4), m = (q[is+4]>>4)|((q[is]>>6)<<4).
  v_and_b32_e32     v3,  63, v16          ; sc_lo
  v_and_b32_e32     v4,  63, v17          ; m_lo
  v_lshrrev_b32_e32 v16, 6,  v16
  v_lshrrev_b32_e32 v17, 6,  v17
  v_and_b32_e32     v15, 15, v13
  v_lshl_or_b32     v15, v16, 4, v15      ; sc_hi
  v_lshrrev_b32_e32 v13, 4,  v13
  v_lshl_or_b32     v13, v17, 4, v13      ; m_hi
  v_cmp_gt_u32_e32  vcc_lo, 4, v12        ; is < 4
  v_cndmask_b32_e32 v3, v15, v3, vcc_lo   ; sc
  v_cndmask_b32_e32 v4, v13, v4, vcc_lo   ; m
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v3, v8, v3            ; d * sc
  v_mul_f32_e32     v4, v9, v4            ; dmin * m
  v_lshlrev_b32_e32 v10, 2, v10           ; hi * 4
  v_lshrrev_b32_e32 v14, v10, v14
  v_and_b32_e32     v14, 15, v14          ; q (0..15)
  v_cvt_f32_u32_e32 v14, v14
  v_mul_f32_e32     v3, v3, v14
  v_sub_f32_e32     v3, v3, v4
  global_store_b32  v2, v3, s[8:9]

.Lgr_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 14. set_rows: scatter F32 rows into F32/F16/BF16 table (KV cache update)
    //     grid = { ceil(ne0/64), n_rows, 1 }, wg = { 64, 1, 1 }
    //     wg_y = source row r -> dst_row_idx = *(uint32_t*)(src1 + r * nb10)
    // =========================================================================
    s += R"ASM(
.kernel set_rows
  .workgroup_id x y
  .vgprs 10
  .sgprs 24
  .kernarg_size 48
  .max_workgroup_size 64
  .arg by_value 0 8
  .arg by_value 8 8
  .arg by_value 16 8
  .arg by_value 24 4
  .arg by_value 28 4
  .arg by_value 32 4
  .arg by_value 36 4
  .arg by_value 40 4
  .arg by_value 44 4

  s_load_b128 s[4:7], s[0:1], 0x0         ; src0 (f32 rows), src1 (indices)
  s_load_b64  s[8:9], s[0:1], 0x10        ; dst (table)
  s_load_b64  s[10:11], s[0:1], 0x18      ; ne0, nb01
  s_load_b64  s[12:13], s[0:1], 0x20      ; nb10, nb1
  s_load_b32  s14, s[0:1], 0x28           ; dst_type (0=F32, 1=F16, 2=BF16)
  v_lshl_add_u32 v1, s2, 6, v0            ; col
  s_waitcnt lgkmcnt(0)

  v_cmp_gt_u32_e32 vcc_lo, s10, v1
  s_and_saveexec_b32 s15, vcc_lo
  s_cbranch_execz .Lsr_done

  ; Load scalar destination row index: idx = *(uint32_t*)(src1 + wg_y * nb10)
  s_mul_i32    s16, s3, s12
  s_load_b32   s18, s[6:7], s16
  s_waitcnt lgkmcnt(0)

  ; src0_row = src0 + (uint64_t)wg_y * nb01
  s_mul_i32    s16, s3, s11
  s_mul_hi_u32 s17, s3, s11
  s_add_u32    s4, s4, s16
  s_addc_u32   s5, s5, s17

  ; dst_row = dst + (uint64_t)idx * nb1
  s_mul_i32    s16, s18, s13
  s_mul_hi_u32 s17, s18, s13
  s_add_u32    s8, s8, s16
  s_addc_u32   s9, s9, s17

  v_lshlrev_b32_e32 v2, 2, v1             ; src byte off = col * 4
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)

  s_cmp_eq_u32 s14, 0
  s_cbranch_scc1 .Lsr_f32
  s_cmp_eq_u32 s14, 1
  s_cbranch_scc1 .Lsr_f16

  ; 2: BF16 (RNE with NaN quiet bit)
  v_lshlrev_b32_e32 v3, 1, v1
  v_and_b32_e32     v5, 0x7fffffff, v4
  v_cmp_lt_u32_e32  vcc_lo, 0x7f800000, v5
  v_lshrrev_b32_e32 v6, 16, v4
  v_or_b32_e32      v7, 64, v6
  v_and_b32_e32     v6, 1, v6
  v_add_nc_u32_e32  v6, 0x7fff, v6
  v_add_nc_u32_e32  v4, v4, v6
  v_lshrrev_b32_e32 v4, 16, v4
  v_cndmask_b32_e32 v4, v4, v7, vcc_lo
  global_store_b16  v3, v4, s[8:9]
  s_branch .Lsr_done

.Lsr_f32:
  global_store_b32 v2, v4, s[8:9]
  s_branch .Lsr_done

.Lsr_f16:
  v_lshlrev_b32_e32 v3, 1, v1
  v_cvt_f16_f32_e32 v4, v4
  global_store_b16  v3, v4, s[8:9]

.Lsr_done:
  s_endpgm
.end_kernel
)ASM";

    const bool is_gfx12 = (target_name != nullptr && std::strncmp(target_name, "gfx12", 5) == 0);
    append_fast_matmul_kernels(s, is_gfx12);
    append_gfx11_gdn_kernels(s, is_gfx12);
    append_dp4a_kernels(s, is_gfx12);
    append_extra_op_kernels(s, is_gfx12);
    append_qwen_kernels(s, is_gfx12);
    append_quant_kernels(s, is_gfx12);
    append_bitcos_kernels(s);
    append_head_screen_kernels_gfx11(s, is_gfx12);
    append_zaya_mega_kernels(s);
    append_inkling_kernels(s);
    append_kv_compress_kernels(s);
    s += get_kv_graph_kernels_asm();
    s += get_kv_graph_ext_kernels_asm();
    return s;
}

} // namespace ggml_kiln
