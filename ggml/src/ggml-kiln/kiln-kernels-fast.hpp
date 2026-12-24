#pragma once
#include "kiln-kernels-pq4.hpp"

// High-performance GFX11 AMDGCN matmul & MoE kernel generators for ggml-kiln.
// - mul_mat_vec4_{f32,f16,bf16,q8_0,q4_0}: 4 output rows/WG, 4 wave32s (128 threads) splitting K
//   with vectorized b128/b64 loads, pipelined ds_swizzle_b32 intra-wave reduction, and 64 B LDS combine.
// - mul_mat_id_vec4_{f32,f16,bf16,q8_0,q4_0}: single-dispatch MoE routed expert matmul
//   (.workgroup_id x y z = {n_tile, slot, tok}), 128 threads/WG Split-K, zero host id readback.
// - mul_mat_tile64_{f32,f16,bf16,q8_0}: 64x64x16 LDS-tiled 4x4 register-blocked prefill GEMM
//   (256 threads/WG, bank-conflict-free 68-float LDS stride, 64x weight & activation reuse).

#include <cstdint>
#include <cstdio>
#include <string>

namespace ggml_kiln {

struct alignas(8) ka_mul_mat_vec4_t {
    uint64_t src0_va;   // 0:  weights [K, N]
    uint64_t src1_va;   // 8:  activations [K, M]
    uint64_t dst_va;    // 16: output [N, M]
    uint32_t K;         // 24: elements (f32/f16/bf16) or n_blocks (q8_0/q4_0)
    uint32_t N;         // 28: output columns
    uint32_t nb01;      // 32: src0 row stride bytes
    uint32_t nb11;      // 36: src1 row stride bytes
    uint32_t nb1;       // 40: dst row stride bytes
    uint32_t pad;       // 44
    uint32_t nb02;      // 48: src0 batch (dim2) stride bytes
    uint32_t nb12;      // 52: src1 batch (dim2) stride bytes
    uint32_t nb2;       // 56: dst batch (dim2) stride bytes
    uint32_t r2;        // 60: op->ne[2] / src0->ne[2] (>= 1)
};
static_assert(sizeof(ka_mul_mat_vec4_t) == 64, "ka_mul_mat_vec4_t size");

struct alignas(8) ka_mul_mat_tile64_t {
    uint64_t src0_va;   // 0:  weights [K, N]
    uint64_t src1_va;   // 8:  activations [K, M]
    uint64_t dst_va;    // 16: output [N, M]
    uint32_t K;         // 24: inner elements (always element count, even for q8_0)
    uint32_t N;         // 28: output columns (rows of src0)
    uint32_t M;         // 32: output rows (rows of src1)
    uint32_t nb01;      // 36: src0 row stride bytes
    uint32_t nb11;      // 40: src1 row stride bytes
    uint32_t nb1;       // 44: dst row stride bytes
    uint32_t nb02;      // 48: src0 batch (dim2) stride bytes
    uint32_t nb12;      // 52: src1 batch (dim2) stride bytes
    uint32_t nb2;       // 56: dst batch (dim2) stride bytes
    uint32_t ne2;       // 60: if != 0, wg_z = i3 * ne2 + i2 (arbitrary-stride 4D)
    uint32_t nb03;      // 64: src0 dim3 stride bytes
    uint32_t nb13;      // 68: src1 dim3 stride bytes
    uint32_t nb3;       // 72: dst dim3 stride bytes
    uint32_t pad1;      // 76
};
static_assert(sizeof(ka_mul_mat_tile64_t) == 80, "ka_mul_mat_tile64_t size");

struct alignas(8) ka_mul_mat_id_t {
    uint64_t src0_va;   // 0:  experts [K, N, n_expert]
    uint64_t src1_va;   // 8:  activations [K, n_x, n_tok]
    uint64_t ids_va;    // 16: expert ids int32 [n_used, n_tok]
    uint64_t dst_va;    // 24: output [N, n_used, n_tok]
    uint32_t K;         // 32: elements (f32/f16/bf16) or n_blocks (q8_0/q4_0)
    uint32_t N;         // 36: output columns
    uint32_t n_expert;  // 40: number of experts
    uint32_t n_x;       // 44: src1->ne[1] (1 or n_used)
    uint32_t nb01;      // 48: src0 row stride
    uint32_t nb02;      // 52: src0 expert stride
    uint32_t nb11;      // 56: src1 slot stride
    uint32_t nb12;      // 60: src1 token stride
    uint32_t ids_nb0;   // 64: ids slot stride
    uint32_t ids_nb1;   // 68: ids token stride
    uint32_t dst_nb1;   // 72: dst slot stride
    uint32_t dst_nb2;   // 76: dst token stride
};
static_assert(sizeof(ka_mul_mat_id_t) == 80, "ka_mul_mat_id_t size");

struct alignas(8) ka_mul_mat_id_q4k_bias_se_t {
    uint64_t src0_va;    // 0:  experts [K, N, n_expert] (Q4_K)
    uint64_t src1_va;    // 8:  activations [K, n_x, n_tok] (F32)
    uint64_t ids_va;     // 16: expert ids [n_used, n_tok] (I32)
    uint64_t dst_va;     // 24: output [N, n_used, n_tok] (F32)
    uint32_t K;          // 32: K_blk (ne0 / 256)
    uint32_t N;          // 36: output columns
    uint32_t n_expert;   // 40: number of experts
    uint32_t n_x;        // 44: src1->ne[1]
    uint32_t nb01;       // 48: src0 row stride
    uint32_t nb02;       // 52: src0 expert stride
    uint32_t nb11;       // 56: src1 slot stride
    uint32_t nb12;       // 60: src1 token stride
    uint32_t ids_nb0;    // 64: ids slot stride
    uint32_t ids_nb1;    // 68: ids token stride
    uint32_t dst_nb1;    // 72: dst slot stride
    uint32_t dst_nb2;    // 76: dst token stride
    uint64_t bias_va;    // 80: lb.bias [N, n_expert] (F32 or F16)
    uint64_t seslot_va;  // 88: se_slot [n_used, n_tok] (I32)
    uint32_t bias_nb1;   // 96: lb.bias expert stride bytes
    uint32_t seslot_nb0; // 100: se_slot slot stride
    uint32_t seslot_nb1; // 104: se_slot token stride
    uint32_t n_se_flags; // 108: bits[15:0]=n_se, bit[16]=(bias is F16), bit[17]=(seslot_va is se_ids direct), bit[18]=(inline SE Q8_0)
    uint64_t se_w_va;    // 112: optional SE Q8_0 weights [K, N, n_se] (when bit 18 set)
    uint32_t se_nb1;     // 120: SE Q8_0 row stride bytes
    uint32_t se_nb2;     // 124: SE Q8_0 expert stride bytes
};
static_assert(sizeof(ka_mul_mat_id_q4k_bias_se_t) == 128, "ka_mul_mat_id_q4k_bias_se_t size");

struct alignas(8) ka_mul_mat_id_glu_q4k_bias_se_t {
    uint64_t gate_va;    // 0:   gate experts [K, N, n_expert] (Q4_K)
    uint64_t up_va;      // 8:   up experts   [K, N, n_expert] (Q4_K)
    uint64_t src1_va;    // 16:  activations [K, n_x, n_tok] (F32)
    uint64_t tasks_va;   // 24:  moe_plan_t8 tasks
    uint64_t dst_va;     // 32:  output [N, n_used, n_tok] (F32)
    uint64_t gbias_va;   // 40:  gate lb.bias [N, n_expert] (F32 or F16)
    uint64_t ubias_va;   // 48:  up   lb.bias [N, n_expert] (F32 or F16)
    uint64_t seids_va;   // 56:  se_ids [n_se] (I32)
    uint64_t se_gate_va; // 64:  SE gate weights [K, N, n_se] (Q8_0)
    uint64_t se_up_va;   // 72:  SE up   weights [K, N, n_se] (Q8_0)
    uint32_t K;          // 80:  K_blk (ne0 / 256)
    uint32_t N;          // 84:  output columns
    uint32_t n_expert;   // 88:  number of experts
    uint32_t n_x;        // 92:  src1->ne[1]
    uint32_t nb01;       // 96:  Q4_K row stride
    uint32_t nb02;       // 100: Q4_K expert stride
    uint32_t nb11;       // 104: src1 slot stride
    uint32_t nb12;       // 108: src1 token stride
    uint32_t dst_nb1;    // 112: dst slot stride
    uint32_t dst_nb2;    // 116: dst token stride
    uint32_t bias_nb1;   // 120: lb.bias expert stride
    uint32_t n_se_flags; // 124: bits[15:0]=n_se, bit[16]=(bias is F16)
    uint32_t se_nb1;     // 128: SE Q8_0 row stride
    uint32_t se_nb2;     // 132: SE Q8_0 expert stride
    uint32_t pad0;       // 136
    uint32_t pad1;       // 140
};
static_assert(sizeof(ka_mul_mat_id_glu_q4k_bias_se_t) == 144, "ka_mul_mat_id_glu_q4k_bias_se_t size");

struct alignas(8) ka_mul_mat_id_se_t {
    uint64_t src0_va;   // 0:  SE experts [K, N, n_se]
    uint64_t src1_va;   // 8:  activations [K, n_x, n_tok]
    uint64_t ids_va;    // 16: expert ids int32 [n_used, n_tok]
    uint64_t dst_va;    // 24: output [N, n_used, n_tok]
    uint32_t K;         // 32: elements or n_blocks
    uint32_t N;         // 36: output columns
    uint32_t n_expert;  // 40: number of SE experts
    uint32_t n_x;       // 44: src1->ne[1] (bit 31: skip zero_out)
    uint32_t nb01;      // 48: src0 row stride
    uint32_t nb02;      // 52: src0 expert stride
    uint32_t nb11;      // 56: src1 slot stride
    uint32_t nb12;      // 60: src1 token stride
    uint32_t ids_nb0;   // 64: ids slot stride
    uint32_t ids_nb1;   // 68: ids token stride
    uint32_t dst_nb1;   // 72: dst slot stride
    uint32_t dst_nb2;   // 76: dst token stride
    uint64_t se_va;     // 80: se_ids int32 [n_se]
    uint32_t n_se;      // 88: number of super-experts
    uint32_t pad;       // 92
};
static_assert(sizeof(ka_mul_mat_id_se_t) == 96, "ka_mul_mat_id_se_t size");

struct alignas(8) ka_mul_mat_glu_t {
    uint64_t gate_va;   // 0:  gate weights [K, N]
    uint64_t up_va;     // 8:  up weights [K, N]
    uint64_t src1_va;   // 16: activations [K, M]
    uint64_t dst_va;    // 24: output [N, M]
    uint32_t K;         // 32: elements (f32) or n_blocks (q8_0)
    uint32_t N;         // 36: output columns
    uint32_t nb_g1;     // 40: gate row stride bytes
    uint32_t nb_u1;     // 44: up row stride bytes
    uint32_t nb11;      // 48: src1 row stride bytes
    uint32_t nb1;       // 52: dst row stride bytes
    uint32_t pad0;      // 56
    uint32_t pad1;      // 60
};
static_assert(sizeof(ka_mul_mat_glu_t) == 64, "ka_mul_mat_glu_t size");

struct alignas(8) ka_mul_mat_id_glu_t {
    uint64_t gate_va;   // 0:  gate experts [K, N, n_expert]
    uint64_t up_va;     // 8:  up experts [K, N, n_expert]
    uint64_t src1_va;   // 16: activations [K, n_x, n_tok]
    uint64_t ids_va;    // 24: expert ids int32 [n_used, n_tok]
    uint64_t dst_va;    // 32: output [N, n_used, n_tok]
    uint32_t K;         // 40: n_blocks (q8_0)
    uint32_t N;         // 44: output columns
    uint32_t n_expert;  // 48
    uint32_t n_x;       // 52: src1->ne[1]
    uint32_t nb_g1;     // 56
    uint32_t nb_g2;     // 60
    uint32_t nb_u1;     // 64
    uint32_t nb_u2;     // 68
    uint32_t nb11;      // 72
    uint32_t nb12;      // 76
    uint32_t ids_nb0;   // 80
    uint32_t ids_nb1;   // 84
    uint32_t dst_nb1;   // 88
    uint32_t dst_nb2;   // 92
};
static_assert(sizeof(ka_mul_mat_id_glu_t) == 96, "ka_mul_mat_id_glu_t size");

struct alignas(8) ka_mul_mat_id_wsum_t {
    uint64_t src0_va;   // 0:  experts [K, N, n_expert] (Q8_0)
    uint64_t src1_va;   // 8:  activations [K, n_x, n_tok] (F32)
    uint64_t ids_va;    // 16: expert ids [n_used, n_tok] (I32)
    uint64_t w_va;      // 24: routing weights [n_used, n_tok] (F32)
    uint64_t dst_va;    // 32: output [N, n_tok] (F32)
    uint32_t K;         // 40: n_blocks (ne0 / 32)
    uint32_t N;         // 44: output columns
    uint32_t n_expert;  // 48
    uint32_t n_used;    // 52
    uint32_t n_x;       // 56: src1->ne[1] (1 or n_used)
    uint32_t nb01;      // 60
    uint32_t nb02;      // 64
    uint32_t nb11;      // 68
    uint32_t nb12;      // 72
    uint32_t ids_nb0;   // 76
    uint32_t ids_nb1;   // 80
    uint32_t w_nb1;     // 84
    uint32_t dst_nb1;   // 88
    uint32_t pad;       // 92
};
static_assert(sizeof(ka_mul_mat_id_wsum_t) == 96, "ka_mul_mat_id_wsum_t size");

struct alignas(8) ka_mul_mat_qkv3_t {
    uint64_t w0_va;     // 0
    uint64_t w1_va;     // 8
    uint64_t w2_va;     // 16
    uint64_t x_va;      // 24
    uint64_t d0_va;     // 32
    uint64_t d1_va;     // 40
    uint64_t d2_va;     // 48
    uint32_t K_blk;     // 56
    uint32_t n0;        // 60
    uint32_t n1;        // 64
    uint32_t n2;        // 68
    uint32_t nb01;      // 72
    uint32_t pad;       // 76
};
static_assert(sizeof(ka_mul_mat_qkv3_t) == 80, "ka_mul_mat_qkv3_t size");

enum mm_kind_t {
    MM_F32  = 0,
    MM_F16  = 1,
    MM_BF16 = 2,
    MM_Q8_0 = 3,
    MM_Q4_0 = 4,
    MM_Q4_K = 5,
    MM_Q6_K  = 6,
    MM_PQ4_1 = 7,
    MM_MXFP4 = 8,
};

// Pipelined 4-row wave32 butterfly reduction using ds_swizzle_b32.
inline void append_swizzle_reduce4(std::string & s) {
    static const char * kSwizzles[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwizzles[step]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwizzles[step]; s += "\n";
        s += "  ds_swizzle_b32 v34, v3 offset:"; s += kSwizzles[step]; s += "\n";
        s += "  ds_swizzle_b32 v35, v4 offset:"; s += kSwizzles[step]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
        s += "  v_add_f32_e32 v3, v3, v34\n";
        s += "  v_add_f32_e32 v4, v4, v35\n";
    }
}

// Emit 4-row-per-WG, 4-wave Split-K (128 threads/WG) vectorized matvec.
inline void append_mul_mat_vec4_kernel(std::string & s, const char * name, mm_kind_t kind, bool is_id, bool is_se = false) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    const int vec4_vgprs = (kind == MM_Q6_K) ? 48 : 40;
    if (is_id) {
        s += "  .workgroup_id x y z\n";
        s += "  .vgprs " + std::to_string(vec4_vgprs) + "\n";
        s += "  .sgprs 48\n";
        s += "  .lds 64\n";
        s += is_se ? "  .kernarg_size 96\n" : "  .kernarg_size 80\n";
        s += "  .max_workgroup_size 128\n";
        if (is_se) {
            s += "  .arg by_value 0 96\n";
        } else {
            s += "  .arg by_value 0 8\n";
            s += "  .arg by_value 8 8\n";
            s += "  .arg by_value 16 8\n";
            s += "  .arg by_value 24 8\n";
            for (int off = 32; off < 80; off += 4) {
                char line[48];
                std::snprintf(line, sizeof(line), "  .arg by_value %d 4\n", off);
                s += line;
            }
        }
    } else {
        s += "  .workgroup_id x y z\n";
        s += "  .vgprs " + std::to_string(vec4_vgprs) + "\n";
        s += "  .sgprs 48\n";
        s += "  .lds 64\n";
        s += "  .kernarg_size 64\n";
        s += "  .max_workgroup_size 128\n";
        s += "  .arg by_value 0 64\n";
    }

    if (is_id) {
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=ids, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
)ASM";
        if (is_se) {
            s += "  s_load_b128 s[40:43], s[0:1], 0x50      ; s[40:41]=se_va, s42=n_se\n";
        }
        s += R"ASM(  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; s28 = r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
)ASM";
        if (is_se) {
            s += R"ASM(
  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32         ; e = ids[slot, tok]
  s_cmp_eq_u32 s42, 4
  s_cbranch_scc0 )ASM" + pfx + R"ASM(se_gen
  s_load_b128  s[36:39], s[40:41], 0x0    ; se_ids[0..3] in parallel!
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s32, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 )ASM" + pfx + R"ASM(se_found
  s_mov_b32    s32, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 )ASM" + pfx + R"ASM(se_found
  s_mov_b32    s32, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 )ASM" + pfx + R"ASM(se_found
  s_mov_b32    s32, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 )ASM" + pfx + R"ASM(se_found
  s_branch )ASM" + pfx + R"ASM(exit
)ASM" + pfx + R"ASM(se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s32, 0
)ASM" + pfx + R"ASM(se_loop:
  s_cmp_lt_u32 s32, s42
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s33, s32, 2
  s_load_b32   s36, s[40:41], s33
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 )ASM" + pfx + R"ASM(se_found
  s_add_u32    s32, s32, 1
  s_branch )ASM" + pfx + R"ASM(se_loop
)ASM" + pfx + R"ASM(se_found:
  s_mov_b32    s29, s32

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
)ASM";
        } else {
            s += R"ASM(
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32
  s_waitcnt lgkmcnt(0)
)ASM";
        }
        s += R"ASM(
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(no_xslot
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
)ASM" + pfx + R"ASM(no_xslot:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36
  s_add_u32    s38, s28, 2
  s_min_u32    s38, s38, s36
  s_add_u32    s39, s28, 3
  s_min_u32    s39, s39, s36

  s_mul_i32    s32, s37, s20
  s_mul_hi_u32 s33, s37, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s38, s20
  s_mul_hi_u32 s33, s38, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s39, s20
  s_mul_hi_u32 s33, s39, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    } else {
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K, s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no_z
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z_div_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
)ASM" + pfx + R"ASM(z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 )ASM" + pfx + R"ASM(z_div_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch )ASM" + pfx + R"ASM(z_div
)ASM" + pfx + R"ASM(z_div_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM" + pfx + R"ASM(no_z:

  s_lshl_b32   s28, s2, 2                 ; s28 = r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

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
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33

  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33

  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33

  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    }

    s += R"ASM(
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
)ASM";

    if (kind == MM_F32) {
        // 128 lanes x 4 floats = 512 floats/step; 2x-unrolled = 1024 floats/iter (10 b128 loads in flight!).
        s += R"ASM(
  s_and_b32     s18, s16, 0xfffffc00      ; K_vec2 = K & ~1023
  s_mov_b32     s19, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; byte_off = tid * 16
)ASM" + pfx + R"ASM(vloop2:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(vloop1_init
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
  global_load_b128 v[24:27], v5, s[12:13]
  global_load_b128 v[28:31], v5, s[14:15]
  global_load_b128 v[32:35], v5, s[34:35] offset:2048
  global_load_b128 v[36:39], v5, s[8:9]   offset:2048
  s_waitcnt vmcnt(5)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v1, v17, v13
  v_fmac_f32_e32 v1, v18, v14
  v_fmac_f32_e32 v1, v19, v15
  global_load_b128 v[16:19], v5, s[10:11] offset:2048
  s_waitcnt vmcnt(5)
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v2, v23, v15
  global_load_b128 v[20:23], v5, s[12:13] offset:2048
  s_waitcnt vmcnt(5)
  v_fmac_f32_e32 v3, v24, v12
  v_fmac_f32_e32 v3, v25, v13
  v_fmac_f32_e32 v3, v26, v14
  v_fmac_f32_e32 v3, v27, v15
  global_load_b128 v[24:27], v5, s[14:15] offset:2048
  s_waitcnt vmcnt(5)
  v_fmac_f32_e32 v4, v28, v12
  v_fmac_f32_e32 v4, v29, v13
  v_fmac_f32_e32 v4, v30, v14
  v_fmac_f32_e32 v4, v31, v15
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v1, v36, v32
  v_fmac_f32_e32 v1, v37, v33
  v_fmac_f32_e32 v1, v38, v34
  v_fmac_f32_e32 v1, v39, v35
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v16, v32
  v_fmac_f32_e32 v2, v17, v33
  v_fmac_f32_e32 v2, v18, v34
  v_fmac_f32_e32 v2, v19, v35
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v20, v32
  v_fmac_f32_e32 v3, v21, v33
  v_fmac_f32_e32 v3, v22, v34
  v_fmac_f32_e32 v3, v23, v35
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v24, v32
  v_fmac_f32_e32 v4, v25, v33
  v_fmac_f32_e32 v4, v26, v34
  v_fmac_f32_e32 v4, v27, v35
  v_add_nc_u32_e32 v5, 4096, v5
  s_add_u32     s19, s19, 1024
  s_branch )ASM" + pfx + R"ASM(vloop2

)ASM" + pfx + R"ASM(vloop1_init:
  s_and_b32     s18, s16, 0xfffffe00      ; K_vec = K & ~511
)ASM" + pfx + R"ASM(vloop:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(tail
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
  global_load_b128 v[24:27], v5, s[12:13]
  global_load_b128 v[28:31], v5, s[14:15]
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v1, v17, v13
  v_fmac_f32_e32 v1, v18, v14
  v_fmac_f32_e32 v1, v19, v15
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v2, v23, v15
  s_waitcnt vmcnt(1)
  v_fmac_f32_e32 v3, v24, v12
  v_fmac_f32_e32 v3, v25, v13
  v_fmac_f32_e32 v3, v26, v14
  v_fmac_f32_e32 v3, v27, v15
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v4, v28, v12
  v_fmac_f32_e32 v4, v29, v13
  v_fmac_f32_e32 v4, v30, v14
  v_fmac_f32_e32 v4, v31, v15
  v_add_nc_u32_e32 v5, 2048, v5
  s_add_u32     s19, s19, 512
  s_branch )ASM" + pfx + R"ASM(vloop

)ASM" + pfx + R"ASM(tail:
  v_add_nc_u32_e32 v6, s19, v0            ; k = k_base + tid (0..127)
)ASM" + pfx + R"ASM(tloop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v6
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(tnext
  v_lshlrev_b32_e32 v5, 2, v6
  global_load_b32 v12, v5, s[34:35]
  global_load_b32 v16, v5, s[8:9]
  global_load_b32 v20, v5, s[10:11]
  global_load_b32 v24, v5, s[12:13]
  global_load_b32 v28, v5, s[14:15]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v3, v24, v12
  v_fmac_f32_e32 v4, v28, v12
)ASM" + pfx + R"ASM(tnext:
  s_mov_b32     exec_lo, s24
  v_add_nc_u32_e32 v6, 128, v6
  s_add_u32     s19, s19, 128
  s_branch )ASM" + pfx + R"ASM(tloop
)ASM";
    } else if (kind == MM_F16 || kind == MM_BF16) {
        s += R"ASM(
  ; Fast b128 path: 128 threads x 8 elems = 1024 elems/iter with vmcnt(3/2/1/0) pipelining!
  s_and_b32     s18, s16, 0xfffffc00      ; K_vec8 = K & ~1023
  s_mov_b32     s19, 0
  v_lshlrev_b32_e32 v5, 5, v0             ; x byte_off = tid * 32 (8 floats)
  v_lshlrev_b32_e32 v6, 4, v0             ; w byte_off = tid * 16 (8 halfs)
)ASM" + pfx + R"ASM(vloop8:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(vloop4_prep
  global_load_b128 v[8:11],  v5, s[34:35]
  global_load_b128 v[12:15], v5, s[34:35] offset:16
  global_load_b128 v[16:19], v6, s[8:9]
  global_load_b128 v[20:23], v6, s[10:11]
  global_load_b128 v[24:27], v6, s[12:13]
  global_load_b128 v[28:31], v6, s[14:15]
)ASM";
        const int wregs[4] = { 16, 20, 24, 28 };
        for (int r = 0; r < 4; ++r) {
            int vr = wregs[r];
            char wwait[32];
            std::snprintf(wwait, sizeof(wwait), "  s_waitcnt vmcnt(%d)\n", 3 - r);
            s += wwait;
            for (int q = 0; q < 4; ++q) {
                char buf[512];
                if (kind == MM_F16) {
                    std::snprintf(buf, sizeof(buf),
                        "  v_lshrrev_b32_e32 v32, 16, v%d\n"
                        "  v_cvt_f32_f16_e32 v33, v%d\n"
                        "  v_cvt_f32_f16_e32 v32, v32\n"
                        "  v_fmac_f32_e32 v%d, v33, v%d\n"
                        "  v_fmac_f32_e32 v%d, v32, v%d\n",
                        vr + q, vr + q, r + 1, 8 + q * 2, r + 1, 9 + q * 2);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_and_b32_e32     v32, 0xffff0000, v%d\n"
                        "  v_lshlrev_b32_e32 v33, 16, v%d\n"
                        "  v_fmac_f32_e32 v%d, v33, v%d\n"
                        "  v_fmac_f32_e32 v%d, v32, v%d\n",
                        vr + q, vr + q, r + 1, 8 + q * 2, r + 1, 9 + q * 2);
                }
                s += buf;
            }
        }
        s += R"ASM(
  v_add_nc_u32_e32 v5, 4096, v5
  v_add_nc_u32_e32 v6, 2048, v6
  s_add_u32     s19, s19, 1024
  s_branch )ASM" + pfx + R"ASM(vloop8

)ASM" + pfx + R"ASM(vloop4_prep:
  s_and_b32     s18, s16, 0xfffffe00      ; K_vec = K & ~511
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(tail
  v_lshlrev_b32_e32 v7, 2, v0
  v_add_nc_u32_e32  v7, s19, v7
  v_lshlrev_b32_e32 v5, 2, v7             ; x byte_off = (s19 + tid*4)*4
  v_lshlrev_b32_e32 v6, 1, v7             ; w byte_off = (s19 + tid*4)*2
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b64  v[16:17], v6, s[8:9]
  global_load_b64  v[20:21], v6, s[10:11]
  global_load_b64  v[24:25], v6, s[12:13]
  global_load_b64  v[28:29], v6, s[14:15]
  s_waitcnt vmcnt(0)
)ASM";
        for (int r = 0; r < 4; ++r) {
            int vr = wregs[r];
            char buf[2048];
            if (kind == MM_F16) {
                std::snprintf(buf, sizeof(buf),
                    "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
                    "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_fmac_f32_e32 v%d, v%d, v12\n"
                    "  v_fmac_f32_e32 v%d, v%d, v13\n"
                    "  v_fmac_f32_e32 v%d, v%d, v14\n"
                    "  v_fmac_f32_e32 v%d, v%d, v15\n",
                    vr+2, vr, vr+3, vr+1,
                    vr, vr, vr+2, vr+2, vr+1, vr+1, vr+3, vr+3,
                    r+1, vr, r+1, vr+2, r+1, vr+1, r+1, vr+3);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_and_b32_e32     v%d, 0xffff0000, v%d\n"
                    "  v_and_b32_e32     v%d, 0xffff0000, v%d\n"
                    "  v_lshlrev_b32_e32 v%d, 16, v%d\n"
                    "  v_lshlrev_b32_e32 v%d, 16, v%d\n"
                    "  v_fmac_f32_e32 v%d, v%d, v12\n"
                    "  v_fmac_f32_e32 v%d, v%d, v13\n"
                    "  v_fmac_f32_e32 v%d, v%d, v14\n"
                    "  v_fmac_f32_e32 v%d, v%d, v15\n",
                    vr+2, vr, vr+3, vr+1,
                    vr, vr, vr+1, vr+1,
                    r+1, vr, r+1, vr+2, r+1, vr+1, r+1, vr+3);
            }
            s += buf;
        }
        s += R"ASM(
  s_add_u32     s19, s19, 512

)ASM" + pfx + R"ASM(tail:
  ; Fast 256-elem step (128 lanes x 2 elems = 256; eliminates scalar tail for K=2304, 1792, 768!)
  s_and_b32     s18, s16, 0xffffff00
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(stail
  v_lshlrev_b32_e32 v7, 1, v0
  v_add_nc_u32_e32  v7, s19, v7
  v_lshlrev_b32_e32 v5, 2, v7
  v_lshlrev_b32_e32 v6, 1, v7
  global_load_b64 v[12:13], v5, s[34:35]
  global_load_b32 v16, v6, s[8:9]
  global_load_b32 v20, v6, s[10:11]
  global_load_b32 v24, v6, s[12:13]
  global_load_b32 v28, v6, s[14:15]
  s_waitcnt vmcnt(0)
)ASM";
        for (int r = 0; r < 4; ++r) {
            int vr = wregs[r];
            char hbuf[512];
            if (kind == MM_F16) {
                std::snprintf(hbuf, sizeof(hbuf),
                    "  v_lshrrev_b32_e32 v%d, 16, v%d\n"
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_fmac_f32_e32 v%d, v%d, v12\n"
                    "  v_fmac_f32_e32 v%d, v%d, v13\n",
                    vr+1, vr, vr, vr, vr+1, vr+1, r+1, vr, r+1, vr+1);
            } else {
                std::snprintf(hbuf, sizeof(hbuf),
                    "  v_and_b32_e32     v%d, 0xffff0000, v%d\n"
                    "  v_lshlrev_b32_e32 v%d, 16, v%d\n"
                    "  v_fmac_f32_e32 v%d, v%d, v12\n"
                    "  v_fmac_f32_e32 v%d, v%d, v13\n",
                    vr+1, vr, vr, vr, r+1, vr, r+1, vr+1);
            }
            s += hbuf;
        }
        s += R"ASM(  s_add_u32     s19, s19, 256
)ASM" + pfx + R"ASM(stail:
  v_add_nc_u32_e32 v7, s19, v0
)ASM" + pfx + R"ASM(tloop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v7
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(tnext
  v_lshlrev_b32_e32 v5, 2, v7
  v_lshlrev_b32_e32 v6, 1, v7
  global_load_b32 v12, v5, s[34:35]
  global_load_u16 v16, v6, s[8:9]
  global_load_u16 v20, v6, s[10:11]
  global_load_u16 v24, v6, s[12:13]
  global_load_u16 v28, v6, s[14:15]
  s_waitcnt vmcnt(0)
)ASM";
        if (kind == MM_F16) {
            s += R"ASM(
  v_cvt_f32_f16_e32 v16, v16
  v_cvt_f32_f16_e32 v20, v20
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v28, v28
)ASM";
        } else {
            s += R"ASM(
  v_lshlrev_b32_e32 v16, 16, v16
  v_lshlrev_b32_e32 v20, 16, v20
  v_lshlrev_b32_e32 v24, 16, v24
  v_lshlrev_b32_e32 v28, 16, v28
)ASM";
        }
        s += R"ASM(
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v3, v24, v12
  v_fmac_f32_e32 v4, v28, v12
)ASM" + pfx + R"ASM(tnext:
  s_mov_b32     exec_lo, s24
  v_add_nc_u32_e32 v7, 128, v7
  s_add_u32     s19, s19, 128
  s_branch )ASM" + pfx + R"ASM(tloop
)ASM";
    } else if (kind == MM_Q8_0) {
        // 128 threads = 16 Q8_0 blocks (512 elems) per iteration, 4 int8/lane via b32 + v_bfe_i32!
        s += R"ASM(
  v_and_b32_e32     v36, 7, v0            ; sub = tid & 7 (0..7: 4-int8 chunk in block)
  v_lshrrev_b32_e32 v37, 3, v0            ; blk = tid >> 3 (0..15: block idx)
  v_mul_lo_u32      v6,  v37, 34          ; d_byte_off = blk * 34
  v_lshlrev_b32_e32 v7,  2, v36           ; sub * 4
  v_add_nc_u32_e32  v7,  2, v7            ; 2 + sub * 4
  v_add_nc_u32_e32  v7,  v6, v7           ; q4_byte_off = blk*34 + 2 + sub*4
  v_lshlrev_b32_e32 v5,  4, v0            ; x_byte_off = tid * 16 (4 floats)
  s_mov_b32         s19, 0                ; base_blk = 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v37       ; blk < n_blocks
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(qnext
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  global_load_u16  v20, v6, s[10:11]
  global_load_b32  v21, v7, s[10:11]
  global_load_u16  v24, v6, s[12:13]
  global_load_b32  v25, v7, s[12:13]
  global_load_u16  v28, v6, s[14:15]
  global_load_b32  v29, v7, s[14:15]
)ASM";
        const int wregs[4] = { 16, 20, 24, 28 };
        const int wwait[4] = { 6, 4, 2, 0 };
        for (int r = 0; r < 4; ++r) {
            int vr = wregs[r];
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_bfe_i32         v%d, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v12\n"
                "  v_bfe_i32         v%d, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v13\n"
                "  v_bfe_i32         v%d, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v14\n"
                "  v_bfe_i32         v%d, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v15\n"
                "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                wwait[r], vr, vr,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                r+1, vr, vr+3);
            s += buf;
        }
        s += pfx + R"ASM(qnext:
  s_mov_b32         exec_lo, s24
  v_add_nc_u32_e32  v6,  544,  v6
  v_add_nc_u32_e32  v7,  544,  v7
  v_add_nc_u32_e32  v5,  2048, v5
  v_add_nc_u32_e32  v37, 16,   v37
  s_add_u32         s19, s19,  16
  s_branch )ASM" + pfx + R"ASM(qloop
)ASM";
    } else if (kind == MM_Q4_0) {
        s += R"ASM(
  v_and_b32_e32     v36, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v37, 5, v0            ; wave (0..3)
  v_mul_lo_u32      v6,  v37, 18          ; blk_byte_off = wave * 18
  v_and_b32_e32     v7,  15, v36
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; q_byte_off = wave*18 + 2 + (lane&15)
  v_lshrrev_b32_e32 v8,  4, v36
  v_lshlrev_b32_e32 v8,  2, v8            ; shift = (lane >> 4) * 4
  v_lshlrev_b32_e32 v5,  2, v0            ; x_byte_off = tid * 4
  s_mov_b32         s19, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v37
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(qnext
  global_load_b32 v12, v5, s[34:35]
  global_load_u16 v16, v6, s[8:9]
  global_load_u8  v17, v7, s[8:9]
  global_load_u16 v20, v6, s[10:11]
  global_load_u8  v21, v7, s[10:11]
  global_load_u16 v24, v6, s[12:13]
  global_load_u8  v25, v7, s[12:13]
  global_load_u16 v28, v6, s[14:15]
  global_load_u8  v29, v7, s[14:15]
  s_waitcnt vmcnt(0)
)ASM";
        const int wregs[4] = { 16, 20, 24, 28 };
        for (int r = 0; r < 4; ++r) {
            int vr = wregs[r];
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_lshrrev_b32_e32 v%d, v8, v%d\n"
                "  v_and_b32_e32     v%d, 15, v%d\n"
                "  v_add_nc_u32_e32  v%d, -8, v%d\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v12\n",
                vr, vr, vr+1, vr+1, vr+1, vr+1, vr+1, vr+1, vr+1, vr+1,
                vr, vr, vr+1, r+1, vr);
            s += buf;
        }
        s += R"ASM(
)ASM" + pfx + R"ASM(qnext:
  s_mov_b32         exec_lo, s24
  v_add_nc_u32_e32  v6,  72,  v6
  v_add_nc_u32_e32  v7,  72,  v7
  v_add_nc_u32_e32  v5,  512, v5
  v_add_nc_u32_e32  v37, 4,   v37
  s_add_u32         s19, s19, 4
  s_branch )ASM" + pfx + R"ASM(qloop
)ASM";
    } else if (kind == MM_MXFP4) {
        s += R"ASM(
  v_and_b32_e32     v36, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v37, 5, v0            ; wave (0..3)
  v_mul_lo_u32      v6,  v37, 17          ; blk_byte_off = wave * 17
  v_and_b32_e32     v7,  15, v36
  v_add_nc_u32_e32  v7,  1, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; q_byte_off = wave*17 + 1 + (lane&15)
  v_lshrrev_b32_e32 v8,  4, v36
  v_lshlrev_b32_e32 v8,  2, v8            ; shift = (lane >> 4) * 4
  v_lshlrev_b32_e32 v5,  2, v0            ; x_byte_off = tid * 4
  s_mov_b32         s19, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v37
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(qnext
  global_load_b32 v12, v5, s[34:35]
  global_load_u8  v16, v6, s[8:9]
  global_load_u8  v17, v7, s[8:9]
  global_load_u8  v20, v6, s[10:11]
  global_load_u8  v21, v7, s[10:11]
  global_load_u8  v24, v6, s[12:13]
  global_load_u8  v25, v7, s[12:13]
  global_load_u8  v28, v6, s[14:15]
  global_load_u8  v29, v7, s[14:15]
  s_waitcnt vmcnt(0)
)ASM";
        const int wregs[4] = { 16, 20, 24, 28 };
        for (int r = 0; r < 4; ++r) {
            int vr = wregs[r];
            char buf[1024];
            std::snprintf(buf, sizeof(buf),
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v%d\n"
                "  v_mov_b32_e32     v18, 0x00200000\n"
                "  v_lshlrev_b32_e32 v18, v%d, v18\n"
                "  v_add_nc_u32_e32  v19, -1, v%d\n"
                "  v_lshlrev_b32_e32 v19, 23, v19\n"
                "  v_cndmask_b32_e32 v%d, v19, v18, vcc_lo\n"
                "  v_lshrrev_b32_e32 v%d, v8, v%d\n"
                "  v_and_b32_e32     v%d, 15, v%d\n"
                "  v_and_b32_e32     v18, 7, v%d\n"
                "  v_lshrrev_b32_e32 v19, 1, v18\n"
                "  v_and_b32_e32     v22, 1, v18\n"
                "  v_add_nc_u32_e32  v22, 2, v22\n"
                "  v_add_nc_u32_e32  v23, -1, v19\n"
                "  v_lshlrev_b32_e32 v22, v23, v22\n"
                "  v_cmp_eq_u32_e32  vcc_lo, 0, v19\n"
                "  v_cndmask_b32_e32 v18, v22, v18, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v18, v18\n"
                "  v_and_b32_e32     v19, 8, v%d\n"
                "  v_lshlrev_b32_e32 v19, 28, v19\n"
                "  v_xor_b32_e32     v18, v19, v18\n"
                "  v_mul_f32_e32     v%d, v%d, v18\n"
                "  v_fmac_f32_e32    v%d, v%d, v12\n",
                vr, vr, vr, vr,
                vr+1, vr+1, vr+1, vr+1, vr+1,
                vr+1, vr, vr, r+1, vr);
            s += buf;
        }
        s += R"ASM(
)ASM" + pfx + R"ASM(qnext:
  s_mov_b32         exec_lo, s24
  v_add_nc_u32_e32  v6,  68,  v6
  v_add_nc_u32_e32  v7,  68,  v7
  v_add_nc_u32_e32  v5,  512, v5
  v_add_nc_u32_e32  v37, 4,   v37
  s_add_u32         s19, s19, 4
  s_branch )ASM" + pfx + R"ASM(qloop
)ASM";
    } else if (kind == MM_Q4_K) {
        // 4 waves = 4 full 256-elem block_q4_K (1,024 elems) per iteration!
        // Each wave32 processes 1 block: scalar s_load_b128 for 16B header (16B aligned!),
        // coalesced global_load_b32 for qs[128] (4B/lane), 2x global_load_b128 for x[256]!
        s += R"ASM(
  v_lshrrev_b32_e32 v6,  5,  v0           ; wave (0..3)
  v_readfirstlane_b32 s25, v6             ; b = wave (uniform per wave32!)
  s_mul_i32         s26, s25, 144         ; wave * 144 bytes
  s_add_u32         s8,  s8,  s26
  s_addc_u32        s9,  s9,  0
  s_add_u32         s10, s10, s26
  s_addc_u32        s11, s11, 0
  s_add_u32         s12, s12, s26
  s_addc_u32        s13, s13, 0
  s_add_u32         s14, s14, s26
  s_addc_u32        s15, s15, 0
  s_lshl_b32        s26, s25, 10          ; wave * 1024 bytes (256 floats)
  s_add_u32         s34, s34, s26
  s_addc_u32        s35, s35, 0

  v_and_b32_e32     v6,  31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v27, 3,  v6           ; g = lane >> 3 (0..3)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16 (0 or 16)
  v_and_b32_e32     v7,  7,  v6           ; sub = lane & 7 (0..7)
  v_lshlrev_b32_e32 v7,  2,  v7           ; l4 = sub * 4 (0..28)
  v_lshlrev_b32_e32 v5,  6,  v27          ; g * 64
  v_add_nc_u32_e32  v5,  v5, v7           ; g*64 + l4
  v_lshlrev_b32_e32 v5,  2,  v5           ; x_lo byte off = (g*64 + l4) * 4
  v_lshlrev_b32_e32 v8,  2,  v6           ; lane * 4
  v_add_nc_u32_e32  v8,  16, v8           ; qs_off = 16 + lane * 4
  s_mov_b32         s26, 0                ; blk_byte_off (steps by 576)
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  s_load_b128      s[36:39], s[8:9],   s26
  s_load_b128      s[40:43], s[10:11], s26
  s_load_b128      s[44:47], s[12:13], s26
  s_load_b128      s[20:23], s[14:15], s26
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v20, v8, s[8:9]
  global_load_b32  v21, v8, s[10:11]
  global_load_b32  v22, v8, s[12:13]
  global_load_b32  v23, v8, s[14:15]
  s_waitcnt vmcnt(4)
  ; Precompute sum_xlo (v24) and sum_xhi (v25) while qs loads finish!
  v_add_f32_e32    v24, v12, v13
  v_add_f32_e32    v28, v14, v15
  v_add_f32_e32    v24, v24, v28
  v_add_f32_e32    v25, v16, v17
  v_add_f32_e32    v28, v18, v19
  v_add_f32_e32    v25, v25, v28
  s_waitcnt lgkmcnt(0)
)ASM";
        const int hsgpr[4] = { 36, 40, 44, 20 };
        const int wwait[4] = { 3, 2, 1, 0 };
        for (int r = 0; r < 4; ++r) {
            int hs = hsgpr[r];
            int vq = 20 + r;
            char buf[4096];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  ; Decode d (v32), dmin (v33), and shifted a1/a2/a3 (v28/v29/v30)\n"
                "  v_mov_b32_e32     v32, s%d\n"
                "  v_lshrrev_b32_e32 v33, 16,     v32\n"
                "  v_and_b32_e32     v32, 0xffff, v32\n"
                "  v_cvt_f32_f16_e32 v32, v32\n"
                "  v_cvt_f32_f16_e32 v33, v33\n"
                "  v_mov_b32_e32     v28, s%d\n"
                "  v_mov_b32_e32     v29, s%d\n"
                "  v_mov_b32_e32     v30, s%d\n"
                "  v_lshrrev_b32_e32 v28, v26, v28\n"
                "  v_lshrrev_b32_e32 v29, v26, v29\n"
                "  v_lshrrev_b32_e32 v30, v26, v30\n"
                "  ; Branchless g<2 vs g>=2 scale/min extraction -> v34(sc_lo), v35(m_lo), v36(sc_hi), v37(m_hi)\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
                "  ; g < 2 values\n"
                "  v_and_b32_e32     v34, 63, v28\n"
                "  v_and_b32_e32     v35, 63, v29\n"
                "  v_bfe_u32         v36, v28, 8, 6\n"
                "  v_bfe_u32         v37, v29, 8, 6\n"
                "  ; g >= 2 values + cndmask\n"
                "  v_and_b32_e32     v38, 15, v30\n"
                "  v_lshrrev_b32_e32 v39, 2,  v28\n"
                "  v_and_b32_e32     v39, 48, v39\n"
                "  v_or_b32_e32      v38, v38, v39\n"
                "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
                "  v_bfe_u32         v38, v30, 4, 4\n"
                "  v_lshrrev_b32_e32 v39, 2,  v29\n"
                "  v_and_b32_e32     v39, 48, v39\n"
                "  v_or_b32_e32      v38, v38, v39\n"
                "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
                "  v_bfe_u32         v38, v30, 8, 4\n"
                "  v_lshrrev_b32_e32 v39, 10, v28\n"
                "  v_and_b32_e32     v39, 48, v39\n"
                "  v_or_b32_e32      v38, v38, v39\n"
                "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
                "  v_bfe_u32         v38, v30, 12, 4\n"
                "  v_lshrrev_b32_e32 v39, 10, v29\n"
                "  v_and_b32_e32     v39, 48, v39\n"
                "  v_or_b32_e32      v38, v38, v39\n"
                "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v34, v34\n"
                "  v_cvt_f32_u32_e32 v35, v35\n"
                "  v_cvt_f32_u32_e32 v36, v36\n"
                "  v_cvt_f32_u32_e32 v37, v37\n"
                "  v_mul_f32_e32     v34, v32, v34\n"
                "  v_mul_f32_e32     v35, v33, v35\n"
                "  v_mul_f32_e32     v36, v32, v36\n"
                "  v_mul_f32_e32     v37, v33, v37\n"
                "  ; 4 low-nibble dot (v28) and 4 high-nibble dot (v29)\n"
                "  v_and_b32_e32     v38, 15, v%d\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_mul_f32_e32     v28, v38, v12\n"
                "  v_bfe_u32         v38, v%d, 8,  4\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_fmac_f32_e32    v28, v38, v13\n"
                "  v_bfe_u32         v38, v%d, 16, 4\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_fmac_f32_e32    v28, v38, v14\n"
                "  v_bfe_u32         v38, v%d, 24, 4\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_fmac_f32_e32    v28, v38, v15\n"
                "  v_bfe_u32         v38, v%d, 4,  4\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_mul_f32_e32     v29, v38, v16\n"
                "  v_bfe_u32         v38, v%d, 12, 4\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_fmac_f32_e32    v29, v38, v17\n"
                "  v_bfe_u32         v38, v%d, 20, 4\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_fmac_f32_e32    v29, v38, v18\n"
                "  v_lshrrev_b32_e32 v38, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v38, v38\n"
                "  v_fmac_f32_e32    v29, v38, v19\n"
                "  v_fmac_f32_e32    v%d, v34, v28\n"
                "  v_fmac_f32_e32    v%d, v36, v29\n"
                "  v_mul_f32_e32     v38, v35, v24\n"
                "  v_fmac_f32_e32    v38, v37, v25\n"
                "  v_sub_f32_e32     v%d, v%d, v38\n",
                wwait[r], hs, hs + 1, hs + 2, hs + 3,
                vq, vq, vq, vq, vq, vq, vq, vq,
                r + 1, r + 1, r + 1, r + 1);
            s += buf;
        }
        s += R"ASM(
  v_add_nc_u32_e32  v8,  576,  v8
  v_add_nc_u32_e32  v5,  4096, v5
  s_add_u32         s26, s26,  576
  s_add_u32         s25, s25,  4
  s_branch )ASM" + pfx + R"ASM(qloop
)ASM";
    } else if (kind == MM_Q6_K) {
        // 4 waves = 4 full 256-elem block_q6_K (1,024 elems) per iteration!
        // 1-load u16 header (scales+d via ds_bpermute/v_readlane) + algebraic -32 factoring!
        s += R"ASM(
  v_lshrrev_b32_e32 v6,  5,  v0           ; wave (0..3)
  v_readfirstlane_b32 s25, v6             ; b = wave (uniform per wave32!)
  s_mul_i32         s26, s25, 210         ; wave * 210 bytes
  s_add_u32         s8,  s8,  s26
  s_addc_u32        s9,  s9,  0
  s_add_u32         s10, s10, s26
  s_addc_u32        s11, s11, 0
  s_add_u32         s12, s12, s26
  s_addc_u32        s13, s13, 0
  s_add_u32         s14, s14, s26
  s_addc_u32        s15, s15, 0
  s_lshl_b32        s26, s25, 10          ; wave * 1024 bytes (256 floats)
  s_add_u32         s34, s34, s26
  s_addc_u32        s35, s35, 0

  v_and_b32_e32     v20, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v21, 4,  v20          ; h = lane >> 4 (0..1)
  v_bfe_u32         v22, v20, 3, 1        ; sub = (lane >> 3) & 1 (0..1)
  v_and_b32_e32     v23, 7,  v20          ; lane & 7 (0..7)
  v_lshlrev_b32_e32 v23, 2,  v23          ; l4 = (lane & 7) * 4 (0..28)

  ; x_lo_off = (h*128 + sub*32 + l4) * 4 -> v5 (x_hi is offset:256!)
  v_lshlrev_b32_e32 v5,  7,  v21          ; h * 128
  v_lshlrev_b32_e32 v24, 5,  v22          ; sub * 32
  v_add_nc_u32_e32  v5,  v5, v24
  v_add_nc_u32_e32  v5,  v5, v23
  v_lshlrev_b32_e32 v5,  2,  v5

  ; ql_off = lane * 4 -> v7; qh_off = 128 + h*32 + l4 -> v8
  v_lshlrev_b32_e32 v7,  2,  v20
  v_lshlrev_b32_e32 v8,  5,  v21
  v_add_nc_u32_e32  v8,  v8, v23
  v_add_nc_u32_e32  v8,  128, v8

  ; 1-load u16 header: lanes 0..7 load scales[2k..2k+1] (@192..206), lanes 8..31 load d (@208) -> v6
  v_min_u32_e32     v6,  8,   v20
  v_lshlrev_b32_e32 v6,  1,   v6
  v_add_nc_u32_e32  v6,  192, v6

  ; Precompute ds_bpermute_b32 addresses for sc0 (v28), sc1 (v29), and bit shift (v30 = 0 or 8)
  v_lshlrev_b32_e32 v28, 2,  v21          ; h * 4
  v_add_nc_u32_e32  v28, v28, v22         ; h * 4 + sub
  v_add_nc_u32_e32  v29, 2,  v28          ; h * 4 + sub + 2
  v_lshlrev_b32_e32 v28, 2,  v28          ; bperm_sc0
  v_lshlrev_b32_e32 v29, 2,  v29          ; bperm_sc1
  v_lshrrev_b32_e32 v30, 4,  v23          ; l4 >> 4 (0 or 1)
  v_lshlrev_b32_e32 v30, 3,  v30          ; sc_bit_sh (0 or 8)

  ; qh_sh0 = sub * 2 -> v10, qh_sh1 = sub * 2 + 4 -> v11
  v_lshlrev_b32_e32 v10, 1,  v22
  v_add_nc_u32_e32  v11, 4,  v10
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:256
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_b32  v22, v8, s[8:9]
  global_load_u16  v23, v6, s[10:11]
  global_load_b32  v24, v7, s[10:11]
  global_load_b32  v25, v8, s[10:11]
  global_load_u16  v26, v6, s[12:13]
  global_load_b32  v27, v7, s[12:13]
  global_load_b32  v31, v8, s[12:13]
  global_load_u16  v32, v6, s[14:15]
  global_load_b32  v33, v7, s[14:15]
  global_load_b32  v34, v8, s[14:15]
  s_waitcnt vmcnt(12)
  v_add_f32_e32    v38, v12, v13
  v_add_f32_e32    v40, v14, v15
  v_add_f32_e32    v38, v38, v40
  v_mul_f32_e32    v38, 0xc2000000, v38
  v_add_f32_e32    v39, v16, v17
  v_add_f32_e32    v40, v18, v19
  v_add_f32_e32    v39, v39, v40
  v_mul_f32_e32    v39, 0xc2000000, v39
)ASM";
        const int r_hdr[4] = { 20, 23, 26, 32 };
        const int r_ql[4]  = { 21, 24, 27, 33 };
        const int r_qh[4]  = { 22, 25, 31, 34 };
        const int wwait[4] = { 9, 6, 3, 0 };
        for (int r = 0; r < 4; ++r) {
            char buf[2048];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_readlane_b32    s36, v%d, 8\n"
                "  ds_bpermute_b32   v41, v28, v%d\n"
                "  ds_bpermute_b32   v42, v29, v%d\n"
                "  v_cvt_f32_f16_e32 v40, s36\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_bfe_i32         v41, v41, v30, 8\n"
                "  v_bfe_i32         v42, v42, v30, 8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_cvt_f32_i32_e32 v42, v42\n"
                "  v_mul_f32_e32     v41, v40, v41\n"
                "  v_mul_f32_e32     v42, v40, v42\n"
                "  v_lshrrev_b32_e32 v43, v10, v%d\n"
                "  v_lshrrev_b32_e32 v44, v11, v%d\n"
                "  v_mov_b32_e32     v40, v38\n"
                "  v_mov_b32_e32     v47, v39\n",
                wwait[r], r_hdr[r], r_hdr[r], r_hdr[r], r_qh[r], r_qh[r]);
            s += buf;
            for (int b = 0; b < 4; ++b) {
                char bbuf[1024];
                std::snprintf(bbuf, sizeof(bbuf),
                    "  v_bfe_u32         v45, v%d, %d, 4\n"
                    "  v_bfe_u32         v46, v43, %d, 2\n"
                    "  v_lshl_or_b32     v45, v46, 4, v45\n"
                    "  v_cvt_f32_u32_e32 v45, v45\n"
                    "  v_fmac_f32_e32    v40, v45, v%d\n"
                    "  v_bfe_u32         v45, v%d, %d, 4\n"
                    "  v_bfe_u32         v46, v44, %d, 2\n"
                    "  v_lshl_or_b32     v45, v46, 4, v45\n"
                    "  v_cvt_f32_u32_e32 v45, v45\n"
                    "  v_fmac_f32_e32    v47, v45, v%d\n",
                    r_ql[r], b * 8, b * 8, 12 + b,
                    r_ql[r], b * 8 + 4, b * 8, 16 + b);
                s += bbuf;
            }
            char ebuf[128];
            std::snprintf(ebuf, sizeof(ebuf),
                "  v_fmac_f32_e32 v%d, v41, v40\n"
                "  v_fmac_f32_e32 v%d, v42, v47\n",
                r + 1, r + 1);
            s += ebuf;
        }
        s += R"ASM(
  v_add_nc_u32_e32  v6,  840,  v6
  v_add_nc_u32_e32  v7,  840,  v7
  v_add_nc_u32_e32  v8,  840,  v8
  v_add_nc_u32_e32  v5,  4096, v5
  s_add_u32         s25, s25,  4
  s_branch )ASM" + pfx + R"ASM(qloop
)ASM";
    }

    // Intra-wave butterfly reduction, then 4-wave cross-wave combine via 64 B LDS!
    s += pfx + "reduce:\n";
    append_swizzle_reduce4(s);

    s += R"ASM(
  v_and_b32_e32     v36, 31, v0           ; lane
  v_lshrrev_b32_e32 v37, 5,  v0           ; wave (0..3)
  v_cmp_eq_u32_e32  vcc_lo, 0, v36        ; lane == 0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(after_wstore
  v_lshlrev_b32_e32 v38, 4, v37           ; wave * 16
  ds_store_b128     v38, v[1:4]
  s_waitcnt lgkmcnt(0)
)ASM" + pfx + R"ASM(after_wstore:
  s_mov_b32 exec_lo, s24
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0          ; tid == 0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v38, 0
  ds_load_b128  v[16:19], v38 offset:16
  ds_load_b128  v[20:23], v38 offset:32
  ds_load_b128  v[24:27], v38 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v1, v1, v20
  v_add_f32_e32 v2, v2, v21
  v_add_f32_e32 v3, v3, v22
  v_add_f32_e32 v4, v4, v23
  v_add_f32_e32 v1, v1, v24
  v_add_f32_e32 v2, v2, v25
  v_add_f32_e32 v3, v3, v26
  v_add_f32_e32 v4, v4, v27
)ASM";
    if (!is_id && kind == MM_Q8_0) {
        s += R"ASM(  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no_silu
  v_mul_f32_e32 v1,  s23, v1
  v_mul_f32_e32 v2,  s23, v2
  v_mul_f32_e32 v3,  s23, v3
  v_mul_f32_e32 v4,  s23, v4
  v_mul_f32_e32 v16, 0xbfb8aa3b, v1
  v_mul_f32_e32 v17, 0xbfb8aa3b, v2
  v_mul_f32_e32 v18, 0xbfb8aa3b, v3
  v_mul_f32_e32 v19, 0xbfb8aa3b, v4
  v_exp_f32_e32 v16, v16
  v_exp_f32_e32 v17, v17
  v_exp_f32_e32 v18, v18
  v_exp_f32_e32 v19, v19
  v_add_f32_e32 v16, 0x3f800000, v16
  v_add_f32_e32 v17, 0x3f800000, v17
  v_add_f32_e32 v18, 0x3f800000, v18
  v_add_f32_e32 v19, 0x3f800000, v19
  v_rcp_f32_e32 v16, v16
  v_rcp_f32_e32 v17, v17
  v_rcp_f32_e32 v18, v18
  v_rcp_f32_e32 v19, v19
  v_mul_f32_e32 v1,  v1, v16
  v_mul_f32_e32 v2,  v2, v17
  v_mul_f32_e32 v3,  v3, v18
  v_mul_f32_e32 v4,  v4, v19
)ASM" + pfx + R"ASM(no_silu:
)ASM";
    }
    s += R"ASM(
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v4, s[30:31] offset:12
  s_branch )ASM" + pfx + R"ASM(exit
)ASM";

    if (is_id) {
        s += pfx + R"ASM(zero_out:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:12
)ASM";
    }

    s += pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// 64x64x16 LDS-Tiled 4x4 Register-Blocked Prefill GEMM
// Workgroup: {256, 1, 1} (16x16 thread tile, each computes 4x4 outputs).
// Grid:      {ceil(N/64), ceil(M/64), 1}.
// LDS:       As[16][68] (4352 B) + Bs[16][68] (4352 B) = 8704 B (conflict-free!).
// =============================================================================
inline void append_mul_mat_tile64_kernel(std::string & s, const char * name, mm_kind_t kind) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 48
  .sgprs 40
  .lds 8704
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  v_mov_b32_e32 v32, v0
  s_mov_b32   s28, s4                     ; save wg_z before loading s[4:7]!
  s_load_b128 s[4:7],   s[0:1], 0x0       ; s[4:5]=src0, s[6:7]=src1
  s_load_b64  s[8:9],   s[0:1], 0x10      ; s[8:9]=dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; s10=K, s11=N
  s_load_b128 s[12:15], s[0:1], 0x20      ; s12=M, s13=nb01, s14=nb11, s15=nb1
  s_load_b128 s[24:27], s[0:1], 0x30      ; s24=nb02, s25=nb12, s26=nb2, s27=ne2
  s_load_b128 s[32:35], s[0:1], 0x40      ; s32=nb03, s33=nb13, s34=nb3, s35=pad1
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s31, 0                     ; i3 = 0
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z4d_done
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z4d_done
  v_cvt_f32_u32_e32 v1, s28
  v_cvt_f32_u32_e32 v2, s27
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s31, v1             ; i3 approx
  s_mul_i32         s29, s31, s27
  s_cmp_gt_u32      s29, s28
  s_cbranch_scc0    )ASM" + pfx + R"ASM(z4d_lo
  s_sub_u32         s31, s31, 1
  s_sub_u32         s29, s29, s27
)ASM" + pfx + R"ASM(z4d_lo:
  s_sub_u32         s28, s28, s29         ; i2 = wg_z - i3*ne2
  s_cmp_ge_u32      s28, s27
  s_cbranch_scc0    )ASM" + pfx + R"ASM(z4d_done
  s_add_u32         s31, s31, 1
  s_sub_u32         s28, s28, s27
)ASM" + pfx + R"ASM(z4d_done:
  s_mul_i32    s29, s28, s24
  s_mul_hi_u32 s30, s28, s24
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s31, s32
  s_mul_hi_u32 s30, s31, s32
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s28, s25
  s_mul_hi_u32 s30, s28, s25
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s31, s33
  s_mul_hi_u32 s30, s31, s33
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s28, s26
  s_mul_hi_u32 s30, s28, s26
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30
  s_mul_i32    s29, s31, s34
  s_mul_hi_u32 s30, s31, s34
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30

  s_lshl_b32 s16, s2, 6
  s_lshl_b32 s17, s3, 6
)ASM";
    for (int i = 0; i < 16; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    s += R"ASM(
  v_lshrrev_b32_e32 v33, 2, v32           ; load_row = tid >> 2 (0..63)
  v_and_b32_e32     v34, 3, v32
  v_lshlrev_b32_e32 v34, 2, v34           ; load_k4 = (tid & 3) * 4

  v_mul_lo_u32      v35, v34, 68
  v_add_nc_u32_e32  v35, v35, v33
  v_lshlrev_b32_e32 v35, 2, v35           ; lds_a_wr
  v_add_nc_u32_e32  v36, 4352, v35        ; lds_b_wr

  v_and_b32_e32     v37, 15, v32          ; tx
  v_lshlrev_b32_e32 v37, 4, v37           ; lds_a_rd = tx * 16
  v_lshrrev_b32_e32 v38, 4, v32           ; ty
  v_lshlrev_b32_e32 v38, 4, v38
  v_add_nc_u32_e32  v38, 4352, v38        ; lds_b_rd = 4352 + ty * 16

  v_add_nc_u32_e32  v43, s16, v33         ; n_global
  v_add_nc_u32_e32  v44, s17, v33         ; m_global

  v_mul_lo_u32      v24, v43, s13
  v_mul_hi_u32      v25, v43, s13
  v_add_co_u32      v39, vcc_lo, s4, v24
  v_add_co_ci_u32_e32 v40, vcc_lo, s5, v25, vcc_lo

  v_mul_lo_u32      v24, v44, s14
  v_mul_hi_u32      v25, v44, s14
  v_add_co_u32      v41, vcc_lo, s6, v24
  v_add_co_ci_u32_e32 v42, vcc_lo, s7, v25, vcc_lo

  s_mov_b32 s18, 0
)ASM" + pfx + R"ASM(kloop:
  s_cmp_lt_u32 s18, s10
  s_cbranch_scc0 )ASM" + pfx + R"ASM(store

  v_add_nc_u32_e32 v45, s18, v34

  v_mov_b32_e32 v16, 0
  v_mov_b32_e32 v17, 0
  v_mov_b32_e32 v18, 0
  v_mov_b32_e32 v19, 0
  v_cmp_gt_u32_e32 vcc_lo, s11, v43
  v_cmp_gt_u32_e64 s20, s10, v45
  s_and_b32        s20, vcc_lo, s20
  s_and_saveexec_b32 s21, s20
  s_cbranch_execz )ASM" + pfx + R"ASM(a_done
)ASM";

    if (kind == MM_F32) {
        s += R"ASM(
  v_lshlrev_b32_e32 v24, 2, v45
  v_mov_b32_e32     v25, 0
  v_add_co_u32      v26, vcc_lo, v39, v24
  v_add_co_ci_u32_e32 v27, vcc_lo, v40, v25, vcc_lo
  global_load_b128  v[16:19], v[26:27], off
)ASM";
    } else if (kind == MM_F16) {
        s += R"ASM(
  v_lshlrev_b32_e32 v24, 1, v45
  v_mov_b32_e32     v25, 0
  v_add_co_u32      v26, vcc_lo, v39, v24
  v_add_co_ci_u32_e32 v27, vcc_lo, v40, v25, vcc_lo
  global_load_b64   v[16:17], v[26:27], off
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v18, 16, v16
  v_lshrrev_b32_e32 v19, 16, v17
  v_cvt_f32_f16_e32 v16, v16
  v_cvt_f32_f16_e32 v18, v18
  v_cvt_f32_f16_e32 v17, v17
  v_cvt_f32_f16_e32 v19, v19
  v_mov_b32_e32     v24, v17
  v_mov_b32_e32     v17, v18
  v_mov_b32_e32     v18, v24
)ASM";
    } else if (kind == MM_BF16) {
        s += R"ASM(
  v_lshlrev_b32_e32 v24, 1, v45
  v_mov_b32_e32     v25, 0
  v_add_co_u32      v26, vcc_lo, v39, v24
  v_add_co_ci_u32_e32 v27, vcc_lo, v40, v25, vcc_lo
  global_load_b64   v[16:17], v[26:27], off
  s_waitcnt vmcnt(0)
  v_and_b32_e32     v18, 0xffff0000, v16
  v_and_b32_e32     v19, 0xffff0000, v17
  v_lshlrev_b32_e32 v16, 16, v16
  v_lshlrev_b32_e32 v17, 16, v17
  v_mov_b32_e32     v24, v17
  v_mov_b32_e32     v17, v18
  v_mov_b32_e32     v18, v24
)ASM";
    } else if (kind == MM_Q8_0) {
        s += R"ASM(
  v_lshrrev_b32_e32 v24, 5, v45
  v_and_b32_e32     v25, 31, v45
  v_mul_lo_u32      v24, v24, 34
  v_add_nc_u32_e32  v25, 2, v25
  v_add_nc_u32_e32  v25, v24, v25
  v_mov_b32_e32     v28, 0
  v_add_co_u32      v26, vcc_lo, v39, v24
  v_add_co_ci_u32_e32 v27, vcc_lo, v40, v28, vcc_lo
  global_load_u16   v29, v[26:27], off
  v_add_co_u32      v26, vcc_lo, v39, v25
  v_add_co_ci_u32_e32 v27, vcc_lo, v40, v28, vcc_lo
  global_load_b32   v30, v[26:27], off
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v29, v29
  v_bfe_i32         v16, v30, 0,  8
  v_bfe_i32         v17, v30, 8,  8
  v_bfe_i32         v18, v30, 16, 8
  v_bfe_i32         v19, v30, 24, 8
  v_cvt_f32_i32_e32 v16, v16
  v_cvt_f32_i32_e32 v17, v17
  v_cvt_f32_i32_e32 v18, v18
  v_cvt_f32_i32_e32 v19, v19
  v_mul_f32_e32     v16, v16, v29
  v_mul_f32_e32     v17, v17, v29
  v_mul_f32_e32     v18, v18, v29
  v_mul_f32_e32     v19, v19, v29
)ASM";
    }

    s += pfx + R"ASM(a_done:
  s_mov_b32 exec_lo, s21

  v_mov_b32_e32 v20, 0
  v_mov_b32_e32 v21, 0
  v_mov_b32_e32 v22, 0
  v_mov_b32_e32 v23, 0
  v_cmp_gt_u32_e32 vcc_lo, s12, v44
  v_cmp_gt_u32_e64 s20, s10, v45
  s_and_b32        s20, vcc_lo, s20
  s_and_saveexec_b32 s21, s20
  s_cbranch_execz )ASM" + pfx + R"ASM(b_done
  v_lshlrev_b32_e32 v24, 2, v45
  v_mov_b32_e32     v25, 0
  v_add_co_u32      v26, vcc_lo, v41, v24
  v_add_co_ci_u32_e32 v27, vcc_lo, v42, v25, vcc_lo
  global_load_b128  v[20:23], v[26:27], off
)ASM" + pfx + R"ASM(b_done:
  s_mov_b32 exec_lo, s21
  s_waitcnt vmcnt(0)

  ds_store_b32 v35, v16 offset:0
  ds_store_b32 v35, v17 offset:272
  ds_store_b32 v35, v18 offset:544
  ds_store_b32 v35, v19 offset:816
  ds_store_b32 v36, v20 offset:0
  ds_store_b32 v36, v21 offset:272
  ds_store_b32 v36, v22 offset:544
  ds_store_b32 v36, v23 offset:816
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";

    for (int kk = 0; kk < 16; ++kk) {
        char buf[640];
        const int off = kk * 272;
        std::snprintf(buf, sizeof(buf),
            "  ds_load_b128 v[16:19], v37 offset:%d\n"
            "  ds_load_b128 v[20:23], v38 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_fmac_f32_e32 v0,  v16, v20\n"
            "  v_fmac_f32_e32 v1,  v17, v20\n"
            "  v_fmac_f32_e32 v2,  v18, v20\n"
            "  v_fmac_f32_e32 v3,  v19, v20\n"
            "  v_fmac_f32_e32 v4,  v16, v21\n"
            "  v_fmac_f32_e32 v5,  v17, v21\n"
            "  v_fmac_f32_e32 v6,  v18, v21\n"
            "  v_fmac_f32_e32 v7,  v19, v21\n"
            "  v_fmac_f32_e32 v8,  v16, v22\n"
            "  v_fmac_f32_e32 v9,  v17, v22\n"
            "  v_fmac_f32_e32 v10, v18, v22\n"
            "  v_fmac_f32_e32 v11, v19, v22\n"
            "  v_fmac_f32_e32 v12, v16, v23\n"
            "  v_fmac_f32_e32 v13, v17, v23\n"
            "  v_fmac_f32_e32 v14, v18, v23\n"
            "  v_fmac_f32_e32 v15, v19, v23\n",
            off, off);
        s += buf;
    }

    s += R"ASM(
  s_barrier
  s_add_u32 s18, s18, 16
  s_branch )ASM" + pfx + R"ASM(kloop

)ASM" + pfx + R"ASM(store:
  v_and_b32_e32     v33, 15, v32
  v_lshlrev_b32_e32 v33, 2, v33
  v_add_nc_u32_e32  v33, s16, v33
  v_lshrrev_b32_e32 v34, 4, v32
  v_lshlrev_b32_e32 v34, 2, v34
  v_add_nc_u32_e32  v34, s17, v34
)ASM";

    for (int i = 0; i < 4; ++i) {
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "%sst_r%d", pfx.c_str(), i);
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32 v35, %d, v34\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s12, v35\n"
            "  s_and_saveexec_b32 s21, vcc_lo\n"
            "  s_cbranch_execz %s_end\n"
            "  v_mul_lo_u32     v24, v35, s15\n"
            "  v_mul_hi_u32     v25, v35, s15\n"
            "  v_add_co_u32     v26, vcc_lo, s8, v24\n"
            "  v_add_co_ci_u32_e32 v27, vcc_lo, s9, v25, vcc_lo\n"
            "  v_lshlrev_b32_e32 v24, 2, v33\n"
            "  v_lshrrev_b32_e32 v25, 30, v33\n"
            "  v_add_co_u32     v26, vcc_lo, v26, v24\n"
            "  v_add_co_ci_u32_e32 v27, vcc_lo, v27, v25, vcc_lo\n",
            i, lbl);
        s += buf;
        for (int j = 0; j < 4; ++j) {
            char jbuf[256];
            std::snprintf(jbuf, sizeof(jbuf),
                "  v_add_nc_u32_e32 v36, %d, v33\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v36\n"
                "  s_and_saveexec_b32 s22, vcc_lo\n"
                "  global_store_b32 v[26:27], v%d, off offset:%d\n"
                "  s_mov_b32 exec_lo, s22\n",
                j, i * 4 + j, j * 4);
            s += jbuf;
        }
        s += std::string(lbl) + "_end:\n  s_mov_b32 exec_lo, s21\n";
    }

    s += R"ASM(
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// Zero-Barrier Pipelined Wave32 Decode MatVec (2 independent wave32s/WG = 4 rows/WG)
//   - wg = {64, 1, 1}: wave 0 owns rows {r0, r0+1}, wave 1 owns rows {r0+2, r0+3}.
//   - ZERO s_barrier, ZERO LDS, 2x software-pipelined loads (vmcnt overlap)!
//   - Supports F32 (dense) and Q8_0 (dense & MoE _id).
// =============================================================================
inline void append_mul_mat_w32_kernel(std::string & s, const char * name, mm_kind_t kind, bool is_id) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    if (is_id) {
        s += "  .workgroup_id x y z\n";
        s += "  .vgprs 44\n";
        s += "  .sgprs 48\n";
        s += "  .kernarg_size 80\n";
        s += "  .max_workgroup_size 64\n";
        s += "  .arg by_value 0 80\n";
    } else {
        s += "  .workgroup_id x y z\n";
        s += "  .vgprs 44\n";
        s += "  .sgprs 48\n";
        s += "  .kernarg_size 64\n";
        s += "  .max_workgroup_size 64\n";
        s += "  .arg by_value 0 64\n";
    }

    if (is_id) {
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  v_lshrrev_b32_e32 v3, 5, v0             ; wave (0 or 1)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s36, v3             ; scalar wave (0 or 1)
  s_waitcnt lgkmcnt(0)

  ; r0 = wg_x * 4 + wave * 2 -> s28
  s_lshl_b32   s28, s2, 2
  s_lshl_b32   s37, s36, 1
  s_add_u32    s28, s28, s37
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; dst_ptr = dst + slot*dst_nb1 + tok*dst_nb2 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; e = ids[slot, tok] -> s29
  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out

  ; src0 += e * nb02
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; x_ptr -> s[34:35]
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(no_xslot
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
)ASM" + pfx + R"ASM(no_xslot:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  ; row0 -> s[8:9], row1 = min(r0+1, N-1) -> s[10:11]
  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36
  s_mul_i32    s32, s37, s20
  s_mul_hi_u32 s33, s37, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    } else {
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  v_lshrrev_b32_e32 v3, 5, v0             ; wave (0 or 1)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s36, v3
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no_z
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z_div_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
)ASM" + pfx + R"ASM(z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 )ASM" + pfx + R"ASM(z_div_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch )ASM" + pfx + R"ASM(z_div
)ASM" + pfx + R"ASM(z_div_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM" + pfx + R"ASM(no_z:

  s_lshl_b32   s28, s2, 2
  s_lshl_b32   s37, s36, 1
  s_add_u32    s28, s28, s37
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; x_ptr = src1 + m*nb11 -> s[34:35]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  ; dst_ptr = dst + m*nb1 + r0*4 -> s[30:31]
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
    }

    s += "  v_mov_b32_e32 v1, 0\n  v_mov_b32_e32 v2, 0\n";

    if (kind == MM_F32) {
        // 32 lanes x 4 floats = 128 floats/step; unrolled 2x = 256 floats/iter with vmcnt(3) pipelining!
        s += R"ASM(
  s_and_b32         s18, s16, 0xffffff00  ; K_256 = K & ~255
  s_mov_b32         s19, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; byte_off = lane * 16
)ASM" + pfx + R"ASM(loop256:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(loop128
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
  global_load_b128 v[24:27], v5, s[34:35] offset:512
  global_load_b128 v[28:31], v5, s[8:9]   offset:512
  global_load_b128 v[32:35], v5, s[10:11] offset:512
  s_waitcnt vmcnt(3)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v1, v17, v13
  v_fmac_f32_e32 v1, v18, v14
  v_fmac_f32_e32 v1, v19, v15
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v2, v23, v15
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v28, v24
  v_fmac_f32_e32 v1, v29, v25
  v_fmac_f32_e32 v1, v30, v26
  v_fmac_f32_e32 v1, v31, v27
  v_fmac_f32_e32 v2, v32, v24
  v_fmac_f32_e32 v2, v33, v25
  v_fmac_f32_e32 v2, v34, v26
  v_fmac_f32_e32 v2, v35, v27
  v_add_nc_u32_e32 v5, 1024, v5
  s_add_u32     s19, s19, 256
  s_branch )ASM" + pfx + R"ASM(loop256
)ASM" + pfx + R"ASM(loop128:
  s_add_u32     s24, s19, 128
  s_cmp_le_u32  s24, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(tail
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v1, v17, v13
  v_fmac_f32_e32 v1, v18, v14
  v_fmac_f32_e32 v1, v19, v15
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v2, v23, v15
  v_add_nc_u32_e32 v5, 512, v5
  s_add_u32     s19, s19, 128
)ASM" + pfx + R"ASM(tail:
  v_add_nc_u32_e32 v6, s19, v0            ; k = s19 + lane
)ASM" + pfx + R"ASM(tloop:
  v_cmp_gt_u32_e32 vcc_lo, s16, v6
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(tdone
  v_lshlrev_b32_e32 v7, 2, v6
  global_load_b32 v12, v7, s[34:35]
  global_load_b32 v16, v7, s[8:9]
  global_load_b32 v20, v7, s[10:11]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v2, v20, v12
  s_mov_b32 exec_lo, s24
  v_add_nc_u32_e32 v6, 32, v6
  s_branch )ASM" + pfx + R"ASM(tloop
)ASM" + pfx + R"ASM(tdone:
  s_mov_b32 exec_lo, s24
)ASM";
    } else if (kind == MM_Q8_0) {
        // 32 lanes = 4 Q8_0 blocks/step (8 lanes/blk, 4 int8s/lane).
        // Main loop unrolled 2x = 8 Q8_0 blocks (256 elems) per iter, ZERO exec-mask branch, vmcnt(5) overlap!
        s += R"ASM(
  v_lshrrev_b32_e32 v37, 3, v0            ; grp (0..3) = block index within 4-blk step
  v_and_b32_e32     v8,  7, v0            ; q4 (0..7)
  v_mul_lo_u32      v6,  v37, 34          ; d_off = grp * 34
  v_lshlrev_b32_e32 v7,  2, v8            ; q4 * 4
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; q_off = grp * 34 + 2 + q4 * 4
  v_lshlrev_b32_e32 v5,  4, v0            ; x_off = lane * 16
  s_and_b32         s18, s16, 0xfffffff8  ; K_8 = n_blocks & ~7
  s_mov_b32         s19, 0
)ASM" + pfx + R"ASM(loop8:
  s_cmp_lt_u32 s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(tail4
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  global_load_u16  v20, v6, s[10:11]
  global_load_b32  v21, v7, s[10:11]
  global_load_b128 v[24:27], v5, s[34:35] offset:512
  global_load_u16  v28, v6, s[8:9]   offset:136
  global_load_b32  v29, v7, s[8:9]   offset:136
  global_load_u16  v32, v6, s[10:11] offset:136
  global_load_b32  v33, v7, s[10:11] offset:136
  s_waitcnt vmcnt(5)
)ASM";
        const int b0[2] = { 16, 20 };
        for (int r = 0; r < 2; ++r) {
            int vr = b0[r];
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_bfe_i32         v%d, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v12\n"
                "  v_bfe_i32         v%d, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v13\n"
                "  v_bfe_i32         v%d, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v14\n"
                "  v_bfe_i32         v%d, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v15\n"
                "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                vr, vr,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                r+1, vr, vr+3);
            s += buf;
        }
        s += "  s_waitcnt vmcnt(0)\n";
        const int b1[2] = { 28, 32 };
        for (int r = 0; r < 2; ++r) {
            int vr = b1[r];
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_bfe_i32         v%d, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v24\n"
                "  v_bfe_i32         v%d, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v25\n"
                "  v_bfe_i32         v%d, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v26\n"
                "  v_bfe_i32         v%d, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v27\n"
                "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                vr, vr,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                r+1, vr, vr+3);
            s += buf;
        }
        s += R"ASM(
  v_add_nc_u32_e32 v6,  272,  v6
  v_add_nc_u32_e32 v7,  272,  v7
  v_add_nc_u32_e32 v5,  1024, v5
  v_add_nc_u32_e32 v37, 8,    v37
  s_add_u32        s19, s19,  8
  s_branch )ASM" + pfx + R"ASM(loop8
)ASM" + pfx + R"ASM(tail4:
  s_cmp_lt_u32 s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v37
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(tnext
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  global_load_u16  v20, v6, s[10:11]
  global_load_b32  v21, v7, s[10:11]
  s_waitcnt vmcnt(0)
)ASM";
        for (int r = 0; r < 2; ++r) {
            int vr = b0[r];
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_bfe_i32         v%d, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v12\n"
                "  v_bfe_i32         v%d, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v13\n"
                "  v_bfe_i32         v%d, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v14\n"
                "  v_bfe_i32         v%d, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v15\n"
                "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                vr, vr,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                r+1, vr, vr+3);
            s += buf;
        }
        s += pfx + R"ASM(tnext:
  s_mov_b32 exec_lo, s24
  v_add_nc_u32_e32 v6,  136, v6
  v_add_nc_u32_e32 v7,  136, v7
  v_add_nc_u32_e32 v5,  512, v5
  v_add_nc_u32_e32 v37, 4,   v37
  s_add_u32        s19, s19, 4
  s_branch )ASM" + pfx + R"ASM(tail4
)ASM";
    }

    // Barrier-free wave32 butterfly reduction for 2 rows (v1, v2) -> lane 0 stores!
    s += pfx + "reduce:\n";
    static const char * kSwiz2[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSwiz2[st]; s += "\n";
        s += "  ds_swizzle_b32 v33, v2 offset:"; s += kSwiz2[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v32\n";
        s += "  v_add_f32_e32 v2, v2, v33\n";
    }
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_branch )ASM" + pfx + R"ASM(exit
)ASM";

    if (is_id) {
        s += pfx + R"ASM(zero_out:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v1, s[30:31] offset:4
)ASM";
    }

    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// GFX11 WMMA 64x64x64 Coalesced Matrix Core Prefill GEMM
//   - Workgroup: {128, 1, 1} (4 wave32s in 2x2 grid, each computes 32x32 via 16 WMMAs/K-step).
//   - Grid:      {ceil(N/64), ceil(M/64), batch}. Requires K % 16 == 0 (Q8_0: %32, Q4K/Q6K: %256).
//   - Coalescing: 128 threads = 16 rows x 8 lanes/row (8 elems/lane -> 128B/row F16/BF16,
//                 68B/row Q8_0, 256B/row F32: 100% coalesced cache-line loads!).
//   - LDS:       As[64][72 half] (9216 B) + Bs[64][72 half] (9216 B) = 18432 B (3 WGs/CU!).
//   - Supports F32, F16, BF16 (via v_wmma_f32_16x16x16_bf16), Q8_0, Q4_K, Q6_K.
// =============================================================================
inline void append_mul_mat_wmma_kernel(std::string & s, const char * name, mm_kind_t kind, bool is_gfx12 = false) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool use_bf16 = (kind == MM_BF16);
    const char * wmma_op = use_bf16 ? "v_wmma_f32_16x16x16_bf16" : "v_wmma_f32_16x16x16_f16";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 76
  .sgprs 44
  .lds 18432
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v56, v0                   ; save tid
  s_mov_b32   s28, s4                     ; save wg_z before loading s[4:7]!
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0, src1
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; K, N
  s_load_b128 s[12:15], s[0:1], 0x20      ; M, nb01, nb11, nb1
  s_load_b128 s[24:27], s[0:1], 0x30      ; nb02, nb12, nb2, ne2
  s_load_b128 s[36:39], s[0:1], 0x40      ; nb03, nb13, nb3, pad1
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s31, 0                     ; i3 = 0
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z4d_done
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z4d_done
  v_cvt_f32_u32_e32 v1, s28
  v_cvt_f32_u32_e32 v2, s27
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s31, v1
  s_mul_i32         s29, s31, s27
  s_cmp_gt_u32      s29, s28
  s_cbranch_scc0    )ASM" + pfx + R"ASM(z4d_lo
  s_sub_u32         s31, s31, 1
  s_sub_u32         s29, s29, s27
)ASM" + pfx + R"ASM(z4d_lo:
  s_sub_u32         s28, s28, s29
  s_cmp_ge_u32      s28, s27
  s_cbranch_scc0    )ASM" + pfx + R"ASM(z4d_done
  s_add_u32         s31, s31, 1
  s_sub_u32         s28, s28, s27
)ASM" + pfx + R"ASM(z4d_done:
  s_mul_i32    s29, s28, s24
  s_mul_hi_u32 s30, s28, s24
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s31, s36
  s_mul_hi_u32 s30, s31, s36
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s28, s25
  s_mul_hi_u32 s30, s28, s25
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s31, s37
  s_mul_hi_u32 s30, s31, s37
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s28, s26
  s_mul_hi_u32 s30, s28, s26
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30
  s_mul_i32    s29, s31, s38
  s_mul_hi_u32 s30, s31, s38
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30

  ; Note: grid is launched {ceil(M/64), ceil(N/64), batch} so all M-tiles for the same N-strip
  ; run together across CUs, keeping weight strips resident in GFX1151's 32 MiB MALL cache!
  s_lshl_b32 s16, s3, 6                   ; n_base = wg_y * 64
  s_lshl_b32 s17, s2, 6                   ; m_base = wg_x * 64
  ; 16-row strides: s[32:33] = 16*nb01, s[34:35] = 16*nb11
  s_lshl_b32 s32, s13, 4
  s_lshr_b32 s33, s13, 28
  s_lshl_b32 s34, s14, 4
  s_lshr_b32 s35, s14, 28
)ASM";
    for (int i = 0; i < 32; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    s += R"ASM(
  ; Coalesced load mapping: 128 threads = 16 rows x 8 lanes/row (8 elems/lane -> 64 elems/row)
  v_lshrrev_b32_e32 v40, 3, v56           ; lr0 = tid >> 3 (0..15)
  v_and_b32_e32     v68, 7, v56           ; lk  = tid & 7  (0..7)
  v_lshlrev_b32_e32 v61, 3, v68           ; load_k8 = lk * 8 (0..56)

  ; lds_a_wr = lr0 * 144 + lk * 16 -> v57; lds_b_wr = 9216 + v57 -> v58
  ; Pass p in 0..3 uses ds_store_b128 offset:(p * 2304)
  v_mul_lo_u32      v57, v40, 144
  v_lshlrev_b32_e32 v42, 4,   v68
  v_add_nc_u32_e32  v57, v57, v42
  v_add_nc_u32_e32  v58, 9216, v57

  ; Wave read offsets: wx = (tid>>5)&1, wy = tid>>6, col = tid&15
  v_and_b32_e32     v42, 15, v56          ; col (0..15)
  v_bfe_u32         v43, v56, 5, 1        ; wx
  v_lshrrev_b32_e32 v44, 6,  v56          ; wy
  v_lshlrev_b32_e32 v43, 5,  v43          ; wx * 32
  v_add_nc_u32_e32  v43, v43, v42         ; wx*32 + col
  v_mul_lo_u32      v59, v43, 144         ; a0_rd
  v_lshlrev_b32_e32 v44, 5,  v44          ; wy * 32
  v_add_nc_u32_e32  v44, v44, v42         ; wy*32 + col
  v_mul_lo_u32      v60, v44, 144
  v_add_nc_u32_e32  v60, 9216, v60        ; b0_rd
)ASM";
    if (is_gfx12) {
        // GFX12 RDNA4 WMMA: lanes 0..15 hold k=0..7 (+0 B), lanes 16..31 hold k=8..15 (+16 B).
        s += R"ASM(  v_bfe_u32         v41, v56, 4, 1        ; half = (tid >> 4) & 1
  v_lshlrev_b32_e32 v41, 4,   v41         ; half * 16 bytes
  v_add_nc_u32_e32  v59, v59, v41
  v_add_nc_u32_e32  v60, v60, v41
)ASM";
    }
    s += R"ASM(
  ; Global row pointers for pass 0 (lr0)
  v_add_nc_u32_e32  v66, s16, v40         ; n_global0 = n_base + lr0
  v_add_nc_u32_e32  v67, s17, v40         ; m_global0 = m_base + lr0
  v_mul_lo_u32      v42, v66, s13
  v_mul_hi_u32      v43, v66, s13
  v_add_co_u32      v62, vcc_lo, s4, v42
  v_add_co_ci_u32_e32 v63, vcc_lo, s5, v43, vcc_lo
  v_mul_lo_u32      v42, v67, s14
  v_mul_hi_u32      v43, v67, s14
  v_add_co_u32      v64, vcc_lo, s6, v42
  v_add_co_ci_u32_e32 v65, vcc_lo, s7, v43, vcc_lo

  s_mov_b32 s18, 0                        ; k0 = 0
)ASM" + pfx + R"ASM(kloop:
  s_cmp_lt_u32 s18, s10
  s_cbranch_scc0 )ASM" + pfx + R"ASM(store

  v_add_nc_u32_e32 v55, s18, v61          ; k_elem = k0 + load_k8
  v_cmp_gt_u32_e32 vcc_lo, s10, v55       ; k_elem < K
  s_mov_b32        s36, vcc_lo            ; k_valid mask
)ASM";

    if (kind == MM_F16 || kind == MM_BF16) {
        // Pipelined 4-pass coalesced F16/BF16 load: all 4 global_load_b128 in flight at once!
        s += R"ASM(
  v_lshlrev_b32_e32 v70, 1, v55           ; k_elem * 2 bytes
  v_add_co_u32      v70, vcc_lo, v62, v70
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v63, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            const int vr = 32 + p * 4;
            char abuf[512];
            std::snprintf(abuf, sizeof(abuf),
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_add_nc_u32_e32 v72, %d, v66\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v72\n"
                "  s_and_b32 s21, vcc_lo, s36\n"
                "  s_and_saveexec_b32 s20, s21\n"
                "  s_cbranch_execz %sa_sk%d\n"
                "  global_load_b128 v[%d:%d], v[70:71], off\n"
                "%sa_sk%d:\n"
                "  s_mov_b32 exec_lo, s20\n",
                vr, vr + 1, vr + 2, vr + 3, p * 16, pfx.c_str(), p, vr, vr + 3, pfx.c_str(), p);
            s += abuf;
            if (p < 3) {
                s += "  v_add_co_u32 v70, vcc_lo, s32, v70\n"
                     "  v_add_co_ci_u32_e32 v71, vcc_lo, s33, v71, vcc_lo\n";
            }
        }
        s += R"ASM(  s_waitcnt vmcnt(0)
  ds_store_b128 v57, v[32:35] offset:0
  ds_store_b128 v57, v[36:39] offset:2304
  ds_store_b128 v57, v[40:43] offset:4608
  ds_store_b128 v57, v[44:47] offset:6912
)ASM";
    } else if (kind == MM_F32) {
        // 2x2-pass pipelined coalesced F32 -> F16 load (4x global_load_b128 in flight per batch!)
        s += R"ASM(
  v_lshlrev_b32_e32 v70, 2, v55           ; k_elem * 4 bytes
  v_add_co_u32      v70, vcc_lo, v62, v70
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v63, vcc_lo
)ASM";
        for (int b = 0; b < 2; ++b) {
            for (int q = 0; q < 2; ++q) {
                const int p = b * 2 + q;
                const int vr = 32 + q * 8;
                char abuf[512];
                std::snprintf(abuf, sizeof(abuf),
                    "  v_add_nc_u32_e32 v72, %d, v66\n"
                    "  v_cmp_gt_u32_e32 vcc_lo, s11, v72\n"
                    "  s_and_b32 s%d, vcc_lo, s36\n"
                    "  s_and_saveexec_b32 s20, s%d\n"
                    "  s_cbranch_execz %sa_sk%d\n"
                    "  global_load_b128 v[%d:%d], v[70:71], off\n"
                    "  global_load_b128 v[%d:%d], v[70:71], off offset:16\n"
                    "%sa_sk%d:\n"
                    "  s_mov_b32 exec_lo, s20\n",
                    p * 16, 21 + q, 21 + q, pfx.c_str(), p, vr, vr + 3, vr + 4, vr + 7, pfx.c_str(), p);
                s += abuf;
                if (p < 3) {
                    s += "  v_add_co_u32 v70, vcc_lo, s32, v70\n"
                         "  v_add_co_ci_u32_e32 v71, vcc_lo, s33, v71, vcc_lo\n";
                }
            }
            s += "  s_waitcnt vmcnt(0)\n";
            for (int q = 0; q < 2; ++q) {
                const int p = b * 2 + q;
                const int vr = 32 + q * 8;
                char cbuf[512];
                std::snprintf(cbuf, sizeof(cbuf),
                    "  v_mov_b32_e32 v48, 0\n"
                    "  v_mov_b32_e32 v49, 0\n"
                    "  v_mov_b32_e32 v50, 0\n"
                    "  v_mov_b32_e32 v51, 0\n"
                    "  s_and_saveexec_b32 s20, s%d\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v48, v%d, v%d\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v49, v%d, v%d\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v50, v%d, v%d\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v51, v%d, v%d\n"
                    "  s_mov_b32 exec_lo, s20\n"
                    "  ds_store_b128 v57, v[48:51] offset:%d\n",
                    21 + q, vr, vr + 1, vr + 2, vr + 3, vr + 4, vr + 5, vr + 6, vr + 7, p * 2304);
                s += cbuf;
            }
        }
    } else if (kind == MM_Q8_0) {
        // Coalesced 4-pass Q8_0 load: 8 lanes/row span 2 blocks (68 B), ALL 8 global loads in flight!
        s += R"ASM(
  s_lshr_b32        s23, s18, 5           ; blk0 = k0 >> 5
  v_lshrrev_b32_e32 v72, 2,   v68         ; blk_add = lk >> 2 (0 or 1)
  v_add_nc_u32_e32  v72, s23, v72         ; blk = blk0 + blk_add
  v_mul_lo_u32      v72, v72, 34          ; d_off = blk * 34
  v_and_b32_e32     v73, 3,   v68         ; lk & 3
  v_lshlrev_b32_e32 v73, 3,   v73         ; (lk & 3) * 8
  v_add_nc_u32_e32  v73, 2,   v73
  v_add_nc_u32_e32  v73, v72, v73         ; q_off = d_off + 2 + (lk & 3)*8
  v_add_co_u32      v70, vcc_lo, v62, v72 ; d_ptr0
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v63, vcc_lo
  v_add_co_u32      v74, vcc_lo, v62, v73 ; q_ptr0
  v_add_co_ci_u32_e32 v75, vcc_lo, 0, v63, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            const int vd = 32 + p;
            const int vq = 36 + p * 2;
            char abuf[512];
            std::snprintf(abuf, sizeof(abuf),
                "  v_add_nc_u32_e32 v48, %d, v66\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v48\n"
                "  s_and_b32 s%d, vcc_lo, s36\n"
                "  s_and_saveexec_b32 s20, s%d\n"
                "  s_cbranch_execz %sa_sk%d\n"
                "  global_load_u16 v%d, v[70:71], off\n"
                "  global_load_b64 v[%d:%d], v[74:75], off\n"
                "%sa_sk%d:\n"
                "  s_mov_b32 exec_lo, s20\n",
                p * 16, 24 + p, 24 + p, pfx.c_str(), p, vd, vq, vq + 1, pfx.c_str(), p);
            s += abuf;
            if (p < 3) {
                s += "  v_add_co_u32 v70, vcc_lo, s32, v70\n"
                     "  v_add_co_ci_u32_e32 v71, vcc_lo, s33, v71, vcc_lo\n"
                     "  v_add_co_u32 v74, vcc_lo, s32, v74\n"
                     "  v_add_co_ci_u32_e32 v75, vcc_lo, s33, v75, vcc_lo\n";
            }
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int p = 0; p < 4; ++p) {
            const int vd = 32 + p;
            const int vq0 = 36 + p * 2;
            const int vq1 = vq0 + 1;
            char dbuf[2048];
            std::snprintf(dbuf, sizeof(dbuf),
                "  v_mov_b32_e32 v44, 0\n"
                "  v_mov_b32_e32 v45, 0\n"
                "  v_mov_b32_e32 v46, 0\n"
                "  v_mov_b32_e32 v47, 0\n"
                "  s_and_saveexec_b32 s20, s%d\n"
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_bfe_i32         v48, v%d, 0,  8\n"
                "  v_bfe_i32         v49, v%d, 8,  8\n"
                "  v_bfe_i32         v50, v%d, 16, 8\n"
                "  v_bfe_i32         v51, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v48, v48\n"
                "  v_cvt_f32_i32_e32 v49, v49\n"
                "  v_cvt_f32_i32_e32 v50, v50\n"
                "  v_cvt_f32_i32_e32 v51, v51\n"
                "  v_mul_f32_e32     v48, v48, v%d\n"
                "  v_mul_f32_e32     v49, v49, v%d\n"
                "  v_mul_f32_e32     v50, v50, v%d\n"
                "  v_mul_f32_e32     v51, v51, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v44, v48, v49\n"
                "  v_cvt_pkrtz_f16_f32_e32 v45, v50, v51\n"
                "  v_bfe_i32         v48, v%d, 0,  8\n"
                "  v_bfe_i32         v49, v%d, 8,  8\n"
                "  v_bfe_i32         v50, v%d, 16, 8\n"
                "  v_bfe_i32         v51, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v48, v48\n"
                "  v_cvt_f32_i32_e32 v49, v49\n"
                "  v_cvt_f32_i32_e32 v50, v50\n"
                "  v_cvt_f32_i32_e32 v51, v51\n"
                "  v_mul_f32_e32     v48, v48, v%d\n"
                "  v_mul_f32_e32     v49, v49, v%d\n"
                "  v_mul_f32_e32     v50, v50, v%d\n"
                "  v_mul_f32_e32     v51, v51, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v46, v48, v49\n"
                "  v_cvt_pkrtz_f16_f32_e32 v47, v50, v51\n"
                "  s_mov_b32 exec_lo, s20\n"
                "  ds_store_b128 v57, v[44:47] offset:%d\n",
                24 + p, vd, vd, vq0, vq0, vq0, vq0, vd, vd, vd, vd,
                vq1, vq1, vq1, vq1, vd, vd, vd, vd, p * 2304);
            s += dbuf;
        }
    } else if (kind == MM_Q4_K) {
        // K % 256 == 0: off = s18 & 255 in {0, 64, 128, 192}, g = off >> 6 (0..3) SCALAR!
        // is = 2*g + (lk >> 2): g<2 => is in 0..3 (low), g>=2 => is in 4..7 (high) — SCALAR branch!
        s += R"ASM(
  s_lshr_b32        s23, s18, 8           ; blk
  s_mul_i32         s23, s23, 144         ; blk_off
  s_and_b32         s24, s18, 255
  s_lshr_b32        s25, s24, 6           ; g (0..3)
  s_lshl_b32        s26, s25, 5           ; g * 32
  s_add_u32         s26, s26, 16          ; 16 + g*32 (relative to blk_off)
  v_and_b32_e32     v72, 3,   v68
  v_lshlrev_b32_e32 v72, 3,   v72         ; (lk & 3) * 8
  v_add_nc_u32_e32  v72, s26, v72         ; qs_rel = 16 + g*32 + (lk & 3)*8
  v_lshrrev_b32_e32 v73, 2,   v68         ; is_sub = lk >> 2 (0 or 1)
  s_and_b32         s27, s25, 1
  s_lshl_b32        s27, s27, 1           ; (g & 1) * 2 (0 or 2)
  v_add_nc_u32_e32  v74, s27, v73         ; is_mod4 (0..3)
  v_lshlrev_b32_e32 v74, 3,   v74         ; is_sh = is_mod4 * 8
  v_lshlrev_b32_e32 v75, 2,   v73         ; nsh = is_sub * 4 (0 or 4)
  v_add_co_u32      v70, vcc_lo, s23, v62 ; hdr_ptr0
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v63, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            std::string plbl = pfx + "q4p" + std::to_string(p);
            char qbuf[4096];
            std::snprintf(qbuf, sizeof(qbuf),
                "  v_mov_b32_e32 v32, 0\n"
                "  v_mov_b32_e32 v33, 0\n"
                "  v_mov_b32_e32 v34, 0\n"
                "  v_mov_b32_e32 v35, 0\n"
                "  v_add_nc_u32_e32 v48, %d, v66\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v48\n"
                "  s_and_saveexec_b32 s20, vcc_lo\n"
                "  s_cbranch_execz %s_dn\n"
                "  global_load_b128 v[40:43], v[70:71], off\n"
                "  v_add_co_u32     v48, vcc_lo, v70, v72\n"
                "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v71, vcc_lo\n"
                "  global_load_b64  v[44:45], v[48:49], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_and_b32_e32     v46, 0xffff, v40\n"
                "  v_lshrrev_b32_e32 v47, 16, v40\n"
                "  v_cvt_f32_f16_e32 v46, v46\n"
                "  v_cvt_f32_f16_e32 v47, v47\n"
                "  s_cmp_lt_u32 s25, 2\n"
                "  s_cbranch_scc0 %s_hi\n"
                "  v_bfe_u32 v48, v41, v74, 6\n"
                "  v_bfe_u32 v49, v42, v74, 6\n"
                "  s_branch %s_sc\n"
                "%s_hi:\n"
                "  v_bfe_u32 v48, v43, v74, 4\n"
                "  v_add_nc_u32_e32 v52, 6, v74\n"
                "  v_bfe_u32 v50, v41, v52, 2\n"
                "  v_lshlrev_b32_e32 v50, 4, v50\n"
                "  v_or_b32_e32 v48, v48, v50\n"
                "  v_add_nc_u32_e32 v53, 4, v74\n"
                "  v_bfe_u32 v49, v43, v53, 4\n"
                "  v_bfe_u32 v50, v42, v52, 2\n"
                "  v_lshlrev_b32_e32 v50, 4, v50\n"
                "  v_or_b32_e32 v49, v49, v50\n"
                "%s_sc:\n"
                "  v_cvt_f32_u32_e32 v48, v48\n"
                "  v_cvt_f32_u32_e32 v49, v49\n"
                "  v_mul_f32_e32     v46, v46, v48\n"
                "  v_mul_f32_e32     v47, v47, v49\n"
                "  v_xor_b32_e32     v47, 0x80000000, v47\n"
                "  v_lshrrev_b32_e32 v44, v75, v44\n"
                "  v_lshrrev_b32_e32 v45, v75, v45\n"
                "  v_and_b32_e32 v48, 15, v44\n"
                "  v_bfe_u32     v49, v44, 8,  4\n"
                "  v_bfe_u32     v50, v44, 16, 4\n"
                "  v_bfe_u32     v51, v44, 24, 4\n"
                "  v_cvt_f32_u32_e32 v48, v48\n"
                "  v_cvt_f32_u32_e32 v49, v49\n"
                "  v_cvt_f32_u32_e32 v50, v50\n"
                "  v_cvt_f32_u32_e32 v51, v51\n"
                "  v_fma_f32 v48, v48, v46, v47\n"
                "  v_fma_f32 v49, v49, v46, v47\n"
                "  v_fma_f32 v50, v50, v46, v47\n"
                "  v_fma_f32 v51, v51, v46, v47\n"
                "  v_cvt_pkrtz_f16_f32_e32 v32, v48, v49\n"
                "  v_cvt_pkrtz_f16_f32_e32 v33, v50, v51\n"
                "  v_and_b32_e32 v48, 15, v45\n"
                "  v_bfe_u32     v49, v45, 8,  4\n"
                "  v_bfe_u32     v50, v45, 16, 4\n"
                "  v_bfe_u32     v51, v45, 24, 4\n"
                "  v_cvt_f32_u32_e32 v48, v48\n"
                "  v_cvt_f32_u32_e32 v49, v49\n"
                "  v_cvt_f32_u32_e32 v50, v50\n"
                "  v_cvt_f32_u32_e32 v51, v51\n"
                "  v_fma_f32 v48, v48, v46, v47\n"
                "  v_fma_f32 v49, v49, v46, v47\n"
                "  v_fma_f32 v50, v50, v46, v47\n"
                "  v_fma_f32 v51, v51, v46, v47\n"
                "  v_cvt_pkrtz_f16_f32_e32 v34, v48, v49\n"
                "  v_cvt_pkrtz_f16_f32_e32 v35, v50, v51\n"
                "%s_dn:\n"
                "  s_mov_b32 exec_lo, s20\n"
                "  ds_store_b128 v57, v[32:35] offset:%d\n",
                p * 16, plbl.c_str(), plbl.c_str(), plbl.c_str(), plbl.c_str(), plbl.c_str(), plbl.c_str(), p * 2304);
            s += qbuf;
            if (p < 3) {
                s += "  v_add_co_u32 v70, vcc_lo, s32, v70\n"
                     "  v_add_co_ci_u32_e32 v71, vcc_lo, s33, v71, vcc_lo\n";
            }
        }
        } else if (kind == MM_PQ4_1) {
        // K % 128 == 0: blk = s18 >> 7, half = (s18 >> 6) & 1, nsh = half * 4 (0 or 4, SCALAR!)
        // qs_rel = 2 + lk * 8 (8 bytes = 8 nibbles -> 8 fp16s stored to LDS!)
        s += R"ASM(
  s_lshr_b32        s23, s18, 7           ; blk = k0 / 128
  s_mul_i32         s23, s23, 66          ; blk_off = blk * 66
  s_lshr_b32        s25, s18, 6
  s_and_b32         s25, s25, 1
  s_lshl_b32        s25, s25, 2           ; nsh = half * 4 (0 or 4)
  v_lshlrev_b32_e32 v72, 3,   v68
  v_add_nc_u32_e32  v72, 2,   v72         ; qs_rel = 2 + lk * 8
  v_add_co_u32      v70, vcc_lo, s23, v62 ; hdr_ptr0
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v63, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            std::string plbl = pfx + "pq4p" + std::to_string(p);
            char qbuf[2048];
            std::snprintf(qbuf, sizeof(qbuf),
                "  v_mov_b32_e32 v32, 0\n"
                "  v_mov_b32_e32 v33, 0\n"
                "  v_mov_b32_e32 v34, 0\n"
                "  v_mov_b32_e32 v35, 0\n"
                "  v_add_nc_u32_e32 v48, %d, v66\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v48\n"
                "  s_and_saveexec_b32 s20, vcc_lo\n"
                "  s_cbranch_execz %s_dn\n"
                "  global_load_u16  v40,      v[70:71], off\n"
                "  v_add_co_u32     v48, vcc_lo, v70, v72\n"
                "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v71, vcc_lo\n"
                "  global_load_b64  v[44:45], v[48:49], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cvt_f32_f16_e32 v46, v40\n"
                "  v_mul_f32_e32     v47, 0xc1000000, v46\n"
                "  v_lshrrev_b32_e32 v44, s25, v44\n"
                "  v_lshrrev_b32_e32 v45, s25, v45\n"
                "  v_and_b32_e32 v48, 15, v44\n"
                "  v_bfe_u32     v49, v44, 8,  4\n"
                "  v_bfe_u32     v50, v44, 16, 4\n"
                "  v_bfe_u32     v51, v44, 24, 4\n"
                "  v_cvt_f32_u32_e32 v48, v48\n"
                "  v_cvt_f32_u32_e32 v49, v49\n"
                "  v_cvt_f32_u32_e32 v50, v50\n"
                "  v_cvt_f32_u32_e32 v51, v51\n"
                "  v_fma_f32 v48, v48, v46, v47\n"
                "  v_fma_f32 v49, v49, v46, v47\n"
                "  v_fma_f32 v50, v50, v46, v47\n"
                "  v_fma_f32 v51, v51, v46, v47\n"
                "  v_cvt_pkrtz_f16_f32_e32 v32, v48, v49\n"
                "  v_cvt_pkrtz_f16_f32_e32 v33, v50, v51\n"
                "  v_and_b32_e32 v48, 15, v45\n"
                "  v_bfe_u32     v49, v45, 8,  4\n"
                "  v_bfe_u32     v50, v45, 16, 4\n"
                "  v_bfe_u32     v51, v45, 24, 4\n"
                "  v_cvt_f32_u32_e32 v48, v48\n"
                "  v_cvt_f32_u32_e32 v49, v49\n"
                "  v_cvt_f32_u32_e32 v50, v50\n"
                "  v_cvt_f32_u32_e32 v51, v51\n"
                "  v_fma_f32 v48, v48, v46, v47\n"
                "  v_fma_f32 v49, v49, v46, v47\n"
                "  v_fma_f32 v50, v50, v46, v47\n"
                "  v_fma_f32 v51, v51, v46, v47\n"
                "  v_cvt_pkrtz_f16_f32_e32 v34, v48, v49\n"
                "  v_cvt_pkrtz_f16_f32_e32 v35, v50, v51\n"
                "%s_dn:\n"
                "  s_mov_b32 exec_lo, s20\n"
                "  ds_store_b128 v57, v[32:35] offset:%d\n",
                p * 16, plbl.c_str(), plbl.c_str(), p * 2304);
            s += qbuf;
            if (p < 3) {
                s +=
                    "  v_add_co_u32      v70, vcc_lo, s32, v70\n"
                    "  v_add_co_ci_u32_e32 v71, vcc_lo, s33, v71, vcc_lo\n";
            }
        }
} else if (kind == MM_Q6_K) {
        // K % 256 == 0: off = s18 & 255 in {0, 64, 128, 192} -> h=(off>>7), hi_nib=(off>>6)&1 SCALAR!
        s += R"ASM(
  s_lshr_b32        s23, s18, 8           ; blk
  s_mul_i32         s23, s23, 210         ; blk_off
  s_and_b32         s24, s18, 255         ; off
  s_lshr_b32        s25, s24, 7           ; h (0..1)
  s_bfe_u32         s26, s24, 0x00010006  ; hi_nib (0..1)
  s_lshl_b32        s27, s26, 2           ; ql_shift (0 or 4)
  s_lshr_b32        s28, s24, 4           ; sc_base = off >> 4 (0, 4, 8, 12)
  v_lshrrev_b32_e32 v72, 1,   v68         ; lk >> 1 (0..3)
  v_add_nc_u32_e32  v72, s28, v72         ; sc_idx
  v_add_nc_u32_e32  v72, 192, v72         ; sc_rel = 192 + sc_idx
  v_lshrrev_b32_e32 v73, 2,   v68         ; sub = lk >> 2 (0 or 1)
  v_lshlrev_b32_e32 v74, 5,   v73         ; sub * 32
  s_lshl_b32        s29, s25, 6           ; h * 64
  v_add_nc_u32_e32  v74, s29, v74
  v_and_b32_e32     v48, 3,   v68
  v_lshlrev_b32_e32 v48, 3,   v48         ; (lk & 3) * 8
  v_add_nc_u32_e32  v74, v74, v48         ; ql_rel = h*64 + sub*32 + (lk&3)*8
  s_lshl_b32        s30, s25, 5           ; h * 32
  s_add_u32         s30, s30, 128
  v_add_nc_u32_e32  v75, s30, v48         ; qh_rel = 128 + h*32 + (lk&3)*8
  s_lshl_b32        s29, s26, 2           ; hi_nib * 4
  v_lshlrev_b32_e32 v73, 1,   v73         ; sub * 2
  v_add_nc_u32_e32  v73, s29, v73         ; qh_shift = (hi_nib*2 + sub) * 2 (0, 2, 4, 6)
  v_add_co_u32      v70, vcc_lo, s23, v62 ; blk_ptr0
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v63, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            std::string plbl = pfx + "q6p" + std::to_string(p);
            char qbuf[1024];
            std::snprintf(qbuf, sizeof(qbuf),
                "  v_mov_b32_e32 v32, 0\n"
                "  v_mov_b32_e32 v33, 0\n"
                "  v_mov_b32_e32 v34, 0\n"
                "  v_mov_b32_e32 v35, 0\n"
                "  v_add_nc_u32_e32 v48, %d, v66\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v48\n"
                "  s_and_saveexec_b32 s20, vcc_lo\n"
                "  s_cbranch_execz %s_dn\n"
                "  global_load_u16 v40, v[70:71], off offset:208\n"
                "  v_add_co_u32     v48, vcc_lo, v70, v72\n"
                "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v71, vcc_lo\n"
                "  global_load_i8   v41, v[48:49], off\n"
                "  v_add_co_u32     v48, vcc_lo, v70, v74\n"
                "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v71, vcc_lo\n"
                "  global_load_b64  v[42:43], v[48:49], off\n"
                "  v_add_co_u32     v48, vcc_lo, v70, v75\n"
                "  v_add_co_ci_u32_e32 v49, vcc_lo, 0, v71, vcc_lo\n"
                "  global_load_b64  v[44:45], v[48:49], off\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_cvt_f32_f16_e32 v40, v40\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_mul_f32_e32     v40, v40, v41\n"
                "  v_lshrrev_b32_e32 v42, s27, v42\n"
                "  v_lshrrev_b32_e32 v43, s27, v43\n"
                "  v_lshrrev_b32_e32 v44, v73, v44\n"
                "  v_lshrrev_b32_e32 v45, v73, v45\n",
                p * 16, plbl.c_str());
            s += qbuf;
            for (int half = 0; half < 2; ++half) {
                int vql = 42 + half;
                int vqh = 44 + half;
                int vd0 = 32 + half * 2;
                char hbuf[2048];
                std::snprintf(hbuf, sizeof(hbuf),
                    "  v_and_b32_e32     v48, 15, v%d\n"
                    "  v_and_b32_e32     v52, 3,  v%d\n"
                    "  v_lshlrev_b32_e32 v52, 4,  v52\n"
                    "  v_or_b32_e32      v48, v48, v52\n"
                    "  v_subrev_nc_u32_e32 v48, 32, v48\n"
                    "  v_cvt_f32_i32_e32 v48, v48\n"
                    "  v_mul_f32_e32     v48, v48, v40\n"
                    "  v_bfe_u32         v49, v%d, 8, 4\n"
                    "  v_bfe_u32         v52, v%d, 8, 2\n"
                    "  v_lshlrev_b32_e32 v52, 4,  v52\n"
                    "  v_or_b32_e32      v49, v49, v52\n"
                    "  v_subrev_nc_u32_e32 v49, 32, v49\n"
                    "  v_cvt_f32_i32_e32 v49, v49\n"
                    "  v_mul_f32_e32     v49, v49, v40\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v%d, v48, v49\n"
                    "  v_bfe_u32         v48, v%d, 16, 4\n"
                    "  v_bfe_u32         v52, v%d, 16, 2\n"
                    "  v_lshlrev_b32_e32 v52, 4,  v52\n"
                    "  v_or_b32_e32      v48, v48, v52\n"
                    "  v_subrev_nc_u32_e32 v48, 32, v48\n"
                    "  v_cvt_f32_i32_e32 v48, v48\n"
                    "  v_mul_f32_e32     v48, v48, v40\n"
                    "  v_bfe_u32         v49, v%d, 24, 4\n"
                    "  v_bfe_u32         v52, v%d, 24, 2\n"
                    "  v_lshlrev_b32_e32 v52, 4,  v52\n"
                    "  v_or_b32_e32      v49, v49, v52\n"
                    "  v_subrev_nc_u32_e32 v49, 32, v49\n"
                    "  v_cvt_f32_i32_e32 v49, v49\n"
                    "  v_mul_f32_e32     v49, v49, v40\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v%d, v48, v49\n",
                    vql, vqh, vql, vqh, vd0, vql, vqh, vql, vqh, vd0 + 1);
                s += hbuf;
            }
            char sbuf[192];
            std::snprintf(sbuf, sizeof(sbuf),
                "%s_dn:\n"
                "  s_mov_b32 exec_lo, s20\n"
                "  ds_store_b128 v57, v[32:35] offset:%d\n",
                plbl.c_str(), p * 2304);
            s += sbuf;
            if (p < 3) {
                s += "  v_add_co_u32 v70, vcc_lo, s32, v70\n"
                     "  v_add_co_ci_u32_e32 v71, vcc_lo, s33, v71, vcc_lo\n";
            }
        }
    }

    // --- Load src1 (B): 4 passes in 2 pipelined batches (4x global_load_b128 in flight per batch!) ---
    s += R"ASM(
  v_lshlrev_b32_e32 v70, 2, v55           ; k_elem * 4 bytes
  v_add_co_u32      v70, vcc_lo, v64, v70
  v_add_co_ci_u32_e32 v71, vcc_lo, 0, v65, vcc_lo
)ASM";
    for (int b = 0; b < 2; ++b) {
        for (int q = 0; q < 2; ++q) {
            const int p = b * 2 + q;
            const int vr = 32 + q * 8;
            char bbuf[512];
            std::snprintf(bbuf, sizeof(bbuf),
                "  v_add_nc_u32_e32 v72, %d, v67\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s12, v72\n"
                "  s_and_b32 s%d, vcc_lo, s36\n"
                "  s_and_saveexec_b32 s20, s%d\n"
                "  s_cbranch_execz %sb_sk%d\n"
                "  global_load_b128 v[%d:%d], v[70:71], off\n"
                "  global_load_b128 v[%d:%d], v[70:71], off offset:16\n"
                "%sb_sk%d:\n"
                "  s_mov_b32 exec_lo, s20\n",
                p * 16, 21 + q, 21 + q, pfx.c_str(), p, vr, vr + 3, vr + 4, vr + 7, pfx.c_str(), p);
            s += bbuf;
            if (p < 3) {
                s += "  v_add_co_u32 v70, vcc_lo, s34, v70\n"
                     "  v_add_co_ci_u32_e32 v71, vcc_lo, s35, v71, vcc_lo\n";
            }
        }
        s += "  s_waitcnt vmcnt(0)\n";
        for (int q = 0; q < 2; ++q) {
            const int p = b * 2 + q;
            const int vr = 32 + q * 8;
            char cbuf[256];
            std::snprintf(cbuf, sizeof(cbuf),
                "  v_mov_b32_e32 v48, 0\n"
                "  v_mov_b32_e32 v49, 0\n"
                "  v_mov_b32_e32 v50, 0\n"
                "  v_mov_b32_e32 v51, 0\n"
                "  s_and_saveexec_b32 s20, s%d\n",
                21 + q);
            s += cbuf;
            if (use_bf16) {
                for (int pair = 0; pair < 4; ++pair) {
                    int va = vr + pair * 2, vb = va + 1, vd = 48 + pair;
                    char bfbuf[512];
                    std::snprintf(bfbuf, sizeof(bfbuf),
                        "  v_bfe_u32         v52, v%d, 16, 1\n"
                        "  v_add_nc_u32_e32  v52, 0x7fff, v52\n"
                        "  v_add_nc_u32_e32  v52, v%d, v52\n"
                        "  v_lshrrev_b32_e32 v52, 16, v52\n"
                        "  v_bfe_u32         v53, v%d, 16, 1\n"
                        "  v_add_nc_u32_e32  v53, 0x7fff, v53\n"
                        "  v_add_nc_u32_e32  v53, v%d, v53\n"
                        "  v_and_b32_e32     v53, 0xffff0000, v53\n"
                        "  v_or_b32_e32      v%d, v52, v53\n",
                        va, va, vb, vb, vd);
                    s += bfbuf;
                }
            } else {
                char fbuf[256];
                std::snprintf(fbuf, sizeof(fbuf),
                    "  v_cvt_pkrtz_f16_f32_e32 v48, v%d, v%d\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v49, v%d, v%d\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v50, v%d, v%d\n"
                    "  v_cvt_pkrtz_f16_f32_e32 v51, v%d, v%d\n",
                    vr, vr + 1, vr + 2, vr + 3, vr + 4, vr + 5, vr + 6, vr + 7);
                s += fbuf;
            }
            char sbuf[128];
            std::snprintf(sbuf, sizeof(sbuf),
                "  s_mov_b32 exec_lo, s20\n"
                "  ds_store_b128 v58, v[48:51] offset:%d\n",
                p * 2304);
            s += sbuf;
        }
    }

    s += R"ASM(
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    // 4 K-substeps (kk = 0, 16, 32, 48 -> byte offsets 0, 32, 64, 96) = 16 WMMAs per barrier!
    for (int kk = 0; kk < 4; ++kk) {
        const int off0 = kk * 32;
        const int off1 = off0 + 16;
        const int off2 = 2304 + off0;
        const int off3 = 2304 + off1;
        char wbuf[1024];
        if (is_gfx12) {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[32:35], v59 offset:%d\n"
                "  ds_load_b128 v[40:43], v60 offset:%d\n"
                "  ds_load_b128 v[48:51], v59 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  %s v[0:7],   v[40:43], v[32:35], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[8:15],  v[40:43], v[48:51], v[8:15]\n"
                "  ds_load_b128 v[40:43], v60 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[16:23], v[40:43], v[32:35], v[16:23]\n"
                "  %s v[24:31], v[40:43], v[48:51], v[24:31]\n",
                off0, off0, off2,
                wmma_op, wmma_op, off2, wmma_op, wmma_op);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[32:35], v59 offset:%d\n"
                "  ds_load_b128 v[36:39], v59 offset:%d\n"
                "  ds_load_b128 v[40:43], v60 offset:%d\n"
                "  ds_load_b128 v[44:47], v60 offset:%d\n"
                "  ds_load_b128 v[48:51], v59 offset:%d\n"
                "  ds_load_b128 v[52:55], v59 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n"
                "  %s v[0:7],   v[40:47], v[32:39], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[8:15],  v[40:47], v[48:55], v[8:15]\n"
                "  ds_load_b128 v[40:43], v60 offset:%d\n"
                "  ds_load_b128 v[44:47], v60 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[16:23], v[40:47], v[32:39], v[16:23]\n"
                "  %s v[24:31], v[40:47], v[48:55], v[24:31]\n",
                off0, off1, off0, off1, off2, off3,
                wmma_op, wmma_op, off2, off3, wmma_op, wmma_op);
        }
        s += wbuf;
    }

    s += R"ASM(
  s_barrier
  s_add_u32 s18, s18, 64
  s_branch )ASM" + pfx + R"ASM(kloop

)ASM" + pfx + R"ASM(store:
  ; Lane mapping of WMMA D[r]:
  ;   i = n_local = lane & 15 (from A = src0)
  ;   GFX11: j = m_local = 2*r + ((lane >> 4) & 1) (from B = src1)
  ;   GFX12: j = m_local = r   + 8*((lane >> 4) & 1) (from B = src1)
  v_and_b32_e32     v40, 15, v56          ; col = lane & 15
  v_bfe_u32         v41, v56, 4, 1        ; half = (lane >> 4) & 1
  v_bfe_u32         v42, v56, 5, 1        ; wx
  v_lshrrev_b32_e32 v43, 6,  v56          ; wy
  v_lshlrev_b32_e32 v42, 5,  v42          ; wx * 32
  v_add_nc_u32_e32  v42, s16, v42
  v_add_nc_u32_e32  v44, v42, v40         ; n0 = n_base + wx*32 + col
  v_add_nc_u32_e32  v45, 16,  v44         ; n1 = n0 + 16
  v_lshlrev_b32_e32 v43, 5,  v43          ; wy * 32
  v_add_nc_u32_e32  v43, s17, v43
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3,  v41          ; half * 8\n";
    }
    s += R"ASM(  v_add_nc_u32_e32  v46, v43, v41         ; m0 = m_base + wy*32 + half_off
  v_add_nc_u32_e32  v47, 16,  v46         ; m1 = m0 + 16
)ASM";

    // Emit coalesced stores for C00/C01 (m0 + r*stride) and C10/C11 (m1 + r*stride)
    const int row_stride = is_gfx12 ? 1 : 2;
    for (int sub_m = 0; sub_m < 2; ++sub_m) {
        const int m_reg = (sub_m == 0) ? 46 : 47;
        const int c0_base = sub_m * 16;
        const int c1_base = sub_m * 16 + 8;
        for (int r = 0; r < 8; ++r) {
            std::string rlbl = pfx + "st_" + std::to_string(sub_m) + "_" + std::to_string(r);
            char sbuf[1024];
            std::snprintf(sbuf, sizeof(sbuf),
                "  v_add_nc_u32_e32 v48, %d, v%d\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s12, v48\n"
                "  s_and_saveexec_b32 s20, vcc_lo\n"
                "  s_cbranch_execz %s_sk\n"
                "  v_mul_lo_u32     v49, v48, s15\n"
                "  v_mul_hi_u32     v50, v48, s15\n"
                "  v_add_co_u32     v51, vcc_lo, s8, v49\n"
                "  v_add_co_ci_u32_e32 v52, vcc_lo, s9, v50, vcc_lo\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v44\n"
                "  s_and_saveexec_b32 s21, vcc_lo\n"
                "  v_lshlrev_b32_e32 v49, 2, v44\n"
                "  v_add_co_u32     v53, vcc_lo, v51, v49\n"
                "  v_add_co_ci_u32_e32 v54, vcc_lo, 0, v52, vcc_lo\n"
                "  global_store_b32 v[53:54], v%d, off\n"
                "  s_mov_b32 exec_lo, s21\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v45\n"
                "  s_and_saveexec_b32 s21, vcc_lo\n"
                "  v_lshlrev_b32_e32 v49, 2, v45\n"
                "  v_add_co_u32     v53, vcc_lo, v51, v49\n"
                "  v_add_co_ci_u32_e32 v54, vcc_lo, 0, v52, vcc_lo\n"
                "  global_store_b32 v[53:54], v%d, off\n"
                "  s_mov_b32 exec_lo, s21\n"
                "%s_sk:\n"
                "  s_mov_b32 exec_lo, s20\n",
                r * row_stride, m_reg, rlbl.c_str(), c0_base + r, c1_base + r, rlbl.c_str());
            s += sbuf;
        }
    }

    s += "  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// GFX12 small-M WMMA 32x16x64 GEMM (2 waves = 64 threads, 6.9 KiB LDS)
//   - Targeted at M <= 16 (speculative verification, small-batch prefill, DFlash2).
//   - 2x more workgroups along N and 3x higher CU occupancy than 64x64 WMMA.
//   - Overlaps B global loads with Q8_0 A dequantization; double-buffered WMMA.
// =============================================================================
inline void append_mul_mat_wmma_m16_kernel(std::string & s, const char * name, mm_kind_t kind) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool use_bf16 = (kind == MM_BF16);
    const char * wmma_op = use_bf16 ? "v_wmma_f32_16x16x16_bf16" : "v_wmma_f32_16x16x16_f16";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 64
  .sgprs 44
  .lds 6912
  .kernarg_size 80
  .max_workgroup_size 64
  .arg by_value 0 80

  v_mov_b32_e32 v44, v0                   ; save tid (0..63)
  s_mov_b32   s28, s4                     ; save wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; src0, src1
  s_load_b64  s[8:9],   s[0:1], 0x10      ; dst
  s_load_b64  s[10:11], s[0:1], 0x18      ; K, N
  s_load_b128 s[12:15], s[0:1], 0x20      ; M, nb01, nb11, nb1
  s_load_b128 s[24:27], s[0:1], 0x30      ; nb02, nb12, nb2, ne2
  s_load_b128 s[36:39], s[0:1], 0x40      ; nb03, nb13, nb3, pad1
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s31, 0
  s_cmp_eq_u32 s27, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z4d_done
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z4d_done
  v_cvt_f32_u32_e32 v1, s28
  v_cvt_f32_u32_e32 v2, s27
  v_rcp_f32_e32     v2, v2
  v_mul_f32_e32     v1, v1, v2
  v_cvt_u32_f32_e32 v1, v1
  v_readfirstlane_b32 s31, v1
  s_mul_i32         s29, s31, s27
  s_cmp_gt_u32      s29, s28
  s_cbranch_scc0    )ASM" + pfx + R"ASM(z4d_lo
  s_sub_u32         s31, s31, 1
  s_sub_u32         s29, s29, s27
)ASM" + pfx + R"ASM(z4d_lo:
  s_sub_u32         s28, s28, s29
  s_cmp_ge_u32      s28, s27
  s_cbranch_scc0    )ASM" + pfx + R"ASM(z4d_done
  s_add_u32         s31, s31, 1
  s_sub_u32         s28, s28, s27
)ASM" + pfx + R"ASM(z4d_done:
  s_mul_i32    s29, s28, s24
  s_mul_hi_u32 s30, s28, s24
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s31, s36
  s_mul_hi_u32 s30, s31, s36
  s_add_u32    s4,  s4,  s29
  s_addc_u32   s5,  s5,  s30
  s_mul_i32    s29, s28, s25
  s_mul_hi_u32 s30, s28, s25
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s31, s37
  s_mul_hi_u32 s30, s31, s37
  s_add_u32    s6,  s6,  s29
  s_addc_u32   s7,  s7,  s30
  s_mul_i32    s29, s28, s26
  s_mul_hi_u32 s30, s28, s26
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30
  s_mul_i32    s29, s31, s38
  s_mul_hi_u32 s30, s31, s38
  s_add_u32    s8,  s8,  s29
  s_addc_u32   s9,  s9,  s30

  ; Grid = { ceil(M/16), ceil(N/32), batch }
  s_lshl_b32 s16, s3, 5                   ; n_base = wg_y * 32
  s_lshl_b32 s17, s2, 4                   ; m_base = wg_x * 16
  ; 8-row strides: s[32:33] = 8*nb01, s[34:35] = 8*nb11
  s_lshl_b32 s32, s13, 3
  s_lshr_b32 s33, s13, 29
  s_lshl_b32 s34, s14, 3
  s_lshr_b32 s35, s14, 29
)ASM";
    for (int i = 0; i < 8; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += buf;
    }

    s += R"ASM(
  ; 64 threads = 8 rows x 8 lanes/row (8 elems/lane -> 64 elems/row)
  v_lshrrev_b32_e32 v45, 3, v44           ; lr0 = tid >> 3 (0..7)
  v_and_b32_e32     v46, 7, v44           ; lk  = tid & 7  (0..7)
  v_lshlrev_b32_e32 v47, 3, v46           ; load_k8 = lk * 8 (0..56)

  ; sh_A (32x144 = 4608B) @ 0, sh_B (16x144 = 2304B) @ 4608; 8 rows = 1152B/pass
  v_mul_lo_u32      v48, v45, 144
  v_lshlrev_b32_e32 v40, 4,   v46
  v_add_nc_u32_e32  v48, v48, v40         ; lds_a_wr
  v_add_nc_u32_e32  v49, 4608, v48        ; lds_b_wr

  ; Wave read offsets (GFX12): wave = tid >> 5 (0..1), col = tid & 15, half = (tid >> 4) & 1
  v_and_b32_e32     v40, 15, v44          ; col
  v_lshrrev_b32_e32 v41, 5,  v44          ; wave (0..1)
  v_lshlrev_b32_e32 v41, 4,  v41          ; wave * 16
  v_add_nc_u32_e32  v41, v41, v40         ; wave*16 + col
  v_mul_lo_u32      v50, v41, 144         ; a_rd
  v_mul_lo_u32      v51, v40, 144
  v_add_nc_u32_e32  v51, 4608, v51        ; b_rd
  v_bfe_u32         v42, v44, 4, 1        ; half
  v_lshlrev_b32_e32 v42, 4,   v42         ; half * 16
  v_add_nc_u32_e32  v50, v50, v42
  v_add_nc_u32_e32  v51, v51, v42

  ; Global row pointers for pass 0 (lr0)
  v_add_nc_u32_e32  v52, s16, v45         ; n_global0
  v_add_nc_u32_e32  v53, s17, v45         ; m_global0
  v_mul_lo_u32      v40, v52, s13
  v_mul_hi_u32      v41, v52, s13
  v_add_co_u32      v54, vcc_lo, s4, v40
  v_add_co_ci_u32_e32 v55, vcc_lo, s5, v41, vcc_lo
  v_mul_lo_u32      v40, v53, s14
  v_mul_hi_u32      v41, v53, s14
  v_add_co_u32      v56, vcc_lo, s6, v40
  v_add_co_ci_u32_e32 v57, vcc_lo, s7, v41, vcc_lo

  s_mov_b32 s18, 0                        ; k0 = 0
)ASM" + pfx + R"ASM(kloop:
  s_cmp_lt_u32 s18, s10
  s_cbranch_scc0 )ASM" + pfx + R"ASM(store

  v_add_nc_u32_e32 v62, s18, v47          ; k_elem = k0 + load_k8
  v_cmp_gt_u32_e32 vcc_lo, s10, v62       ; k_elem < K
  s_mov_b32        s36, vcc_lo            ; k_valid
)ASM";

    if (kind == MM_Q8_0) {
        // 4 passes of 8 rows = 32 rows of Q8_0 (8 global loads in flight)
        s += R"ASM(
  s_lshr_b32        s23, s18, 5           ; blk0 = k0 >> 5
  v_lshrrev_b32_e32 v40, 2,   v46         ; lk >> 2
  v_add_nc_u32_e32  v40, s23, v40         ; blk
  v_mul_lo_u32      v40, v40, 34          ; d_off = blk * 34
  v_and_b32_e32     v41, 3,   v46         ; lk & 3
  v_lshlrev_b32_e32 v41, 3,   v41         ; (lk & 3) * 8
  v_add_nc_u32_e32  v41, 2,   v41
  v_add_nc_u32_e32  v41, v40, v41         ; q_off
  v_add_co_u32      v58, vcc_lo, v54, v40
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v55, vcc_lo
  v_add_co_u32      v60, vcc_lo, v54, v41
  v_add_co_ci_u32_e32 v61, vcc_lo, 0, v55, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            const int vd = 24 + p;
            const int vq = 28 + p * 2;
            char abuf[512];
            std::snprintf(abuf, sizeof(abuf),
                "  v_add_nc_u32_e32 v63, %d, v52\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v63\n"
                "  s_and_b32 s%d, vcc_lo, s36\n"
                "  s_and_saveexec_b32 s20, s%d\n"
                "  s_cbranch_execz %sa_sk%d\n"
                "  global_load_u16 v%d, v[58:59], off\n"
                "  global_load_b64 v[%d:%d], v[60:61], off\n"
                "%sa_sk%d:\n"
                "  s_mov_b32 exec_lo, s20\n",
                p * 8, 24 + p, 24 + p, pfx.c_str(), p, vd, vq, vq + 1, pfx.c_str(), p);
            s += abuf;
            if (p < 3) {
                s += "  v_add_co_u32 v58, vcc_lo, s32, v58\n"
                     "  v_add_co_ci_u32_e32 v59, vcc_lo, s33, v59, vcc_lo\n"
                     "  v_add_co_u32 v60, vcc_lo, s32, v60\n"
                     "  v_add_co_ci_u32_e32 v61, vcc_lo, s33, v61, vcc_lo\n";
            }
        }
        s += "  s_waitcnt vmcnt(0)\n";
        // Issue B loads (2 passes of 8 rows = 16 rows) overlapped with A dequant!
        s += R"ASM(
  v_lshlrev_b32_e32 v58, 2, v62           ; k_elem * 4 bytes
  v_add_co_u32      v58, vcc_lo, v56, v58
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v57, vcc_lo
)ASM";
        for (int p = 0; p < 2; ++p) {
            const int vr = 8 + p * 8;
            char bbuf[512];
            std::snprintf(bbuf, sizeof(bbuf),
                "  v_add_nc_u32_e32 v63, %d, v53\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s12, v63\n"
                "  s_and_b32 s%d, vcc_lo, s36\n"
                "  s_and_saveexec_b32 s20, s%d\n"
                "  s_cbranch_execz %sb_sk%d\n"
                "  global_load_b128 v[%d:%d], v[58:59], off\n"
                "  global_load_b128 v[%d:%d], v[58:59], off offset:16\n"
                "%sb_sk%d:\n"
                "  s_mov_b32 exec_lo, s20\n",
                p * 8, 21 + p, 21 + p, pfx.c_str(), p, vr, vr + 3, vr + 4, vr + 7, pfx.c_str(), p);
            s += bbuf;
            if (p == 0) {
                s += "  v_add_co_u32 v58, vcc_lo, s34, v58\n"
                     "  v_add_co_ci_u32_e32 v59, vcc_lo, s35, v59, vcc_lo\n";
            }
        }
        // Dequant + store 4 passes of Q8_0 A while B global loads stream in!
        for (int p = 0; p < 4; ++p) {
            const int vd = 24 + p;
            const int vq0 = 28 + p * 2;
            const int vq1 = vq0 + 1;
            char dbuf[2048];
            std::snprintf(dbuf, sizeof(dbuf),
                "  v_mov_b32_e32 v36, 0\n"
                "  v_mov_b32_e32 v37, 0\n"
                "  v_mov_b32_e32 v38, 0\n"
                "  v_mov_b32_e32 v39, 0\n"
                "  s_and_saveexec_b32 s20, s%d\n"
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_bfe_i32         v40, v%d, 0,  8\n"
                "  v_bfe_i32         v41, v%d, 8,  8\n"
                "  v_bfe_i32         v42, v%d, 16, 8\n"
                "  v_bfe_i32         v43, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v40, v40\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_cvt_f32_i32_e32 v42, v42\n"
                "  v_cvt_f32_i32_e32 v43, v43\n"
                "  v_mul_f32_e32     v40, v40, v%d\n"
                "  v_mul_f32_e32     v41, v41, v%d\n"
                "  v_mul_f32_e32     v42, v42, v%d\n"
                "  v_mul_f32_e32     v43, v43, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v36, v40, v41\n"
                "  v_cvt_pkrtz_f16_f32_e32 v37, v42, v43\n"
                "  v_bfe_i32         v40, v%d, 0,  8\n"
                "  v_bfe_i32         v41, v%d, 8,  8\n"
                "  v_bfe_i32         v42, v%d, 16, 8\n"
                "  v_bfe_i32         v43, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v40, v40\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_cvt_f32_i32_e32 v42, v42\n"
                "  v_cvt_f32_i32_e32 v43, v43\n"
                "  v_mul_f32_e32     v40, v40, v%d\n"
                "  v_mul_f32_e32     v41, v41, v%d\n"
                "  v_mul_f32_e32     v42, v42, v%d\n"
                "  v_mul_f32_e32     v43, v43, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v38, v40, v41\n"
                "  v_cvt_pkrtz_f16_f32_e32 v39, v42, v43\n"
                "  s_mov_b32 exec_lo, s20\n"
                "  ds_store_b128 v48, v[36:39] offset:%d\n",
                24 + p, vd, vd, vq0, vq0, vq0, vq0, vd, vd, vd, vd,
                vq1, vq1, vq1, vq1, vd, vd, vd, vd, p * 1152);
            s += dbuf;
        }
        s += "  s_waitcnt vmcnt(0)\n";
    } else {
        // MM_F16 or MM_BF16: issue all 4 A loads + all 4 B loads in flight together!
        s += R"ASM(
  v_lshlrev_b32_e32 v58, 1, v62           ; k_elem * 2 bytes
  v_add_co_u32      v58, vcc_lo, v54, v58
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v55, vcc_lo
)ASM";
        for (int p = 0; p < 4; ++p) {
            const int vr = 24 + p * 4;
            char abuf[512];
            std::snprintf(abuf, sizeof(abuf),
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_mov_b32_e32 v%d, 0\n"
                "  v_add_nc_u32_e32 v63, %d, v52\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s11, v63\n"
                "  s_and_b32 s24, vcc_lo, s36\n"
                "  s_and_saveexec_b32 s20, s24\n"
                "  s_cbranch_execz %sa_sk%d\n"
                "  global_load_b128 v[%d:%d], v[58:59], off\n"
                "%sa_sk%d:\n"
                "  s_mov_b32 exec_lo, s20\n",
                vr, vr + 1, vr + 2, vr + 3, p * 8, pfx.c_str(), p, vr, vr + 3, pfx.c_str(), p);
            s += abuf;
            if (p < 3) {
                s += "  v_add_co_u32 v58, vcc_lo, s32, v58\n"
                     "  v_add_co_ci_u32_e32 v59, vcc_lo, s33, v59, vcc_lo\n";
            }
        }
        s += R"ASM(
  v_lshlrev_b32_e32 v58, 2, v62           ; k_elem * 4 bytes
  v_add_co_u32      v58, vcc_lo, v56, v58
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v57, vcc_lo
)ASM";
        for (int p = 0; p < 2; ++p) {
            const int vr = 8 + p * 8;
            char bbuf[512];
            std::snprintf(bbuf, sizeof(bbuf),
                "  v_add_nc_u32_e32 v63, %d, v53\n"
                "  v_cmp_gt_u32_e32 vcc_lo, s12, v63\n"
                "  s_and_b32 s%d, vcc_lo, s36\n"
                "  s_and_saveexec_b32 s20, s%d\n"
                "  s_cbranch_execz %sb_sk%d\n"
                "  global_load_b128 v[%d:%d], v[58:59], off\n"
                "  global_load_b128 v[%d:%d], v[58:59], off offset:16\n"
                "%sb_sk%d:\n"
                "  s_mov_b32 exec_lo, s20\n",
                p * 8, 21 + p, 21 + p, pfx.c_str(), p, vr, vr + 3, vr + 4, vr + 7, pfx.c_str(), p);
            s += bbuf;
            if (p == 0) {
                s += "  v_add_co_u32 v58, vcc_lo, s34, v58\n"
                     "  v_add_co_ci_u32_e32 v59, vcc_lo, s35, v59, vcc_lo\n";
            }
        }
        s += R"ASM(  s_waitcnt vmcnt(0)
  ds_store_b128 v48, v[24:27] offset:0
  ds_store_b128 v48, v[28:31] offset:1152
  ds_store_b128 v48, v[32:35] offset:2304
  ds_store_b128 v48, v[36:39] offset:3456
)ASM";
    }

    // Convert + store 2 passes of B (F32 -> F16/BF16)
    for (int p = 0; p < 2; ++p) {
        const int vr = 8 + p * 8;
        char cbuf[256];
        std::snprintf(cbuf, sizeof(cbuf),
            "  v_mov_b32_e32 v36, 0\n"
            "  v_mov_b32_e32 v37, 0\n"
            "  v_mov_b32_e32 v38, 0\n"
            "  v_mov_b32_e32 v39, 0\n"
            "  s_and_saveexec_b32 s20, s%d\n",
            21 + p);
        s += cbuf;
        if (use_bf16) {
            for (int pair = 0; pair < 4; ++pair) {
                int va = vr + pair * 2, vb = va + 1, vd = 36 + pair;
                char bfbuf[512];
                std::snprintf(bfbuf, sizeof(bfbuf),
                    "  v_bfe_u32         v40, v%d, 16, 1\n"
                    "  v_add_nc_u32_e32  v40, 0x7fff, v40\n"
                    "  v_add_nc_u32_e32  v40, v%d, v40\n"
                    "  v_lshrrev_b32_e32 v40, 16, v40\n"
                    "  v_bfe_u32         v41, v%d, 16, 1\n"
                    "  v_add_nc_u32_e32  v41, 0x7fff, v41\n"
                    "  v_add_nc_u32_e32  v41, v%d, v41\n"
                    "  v_and_b32_e32     v41, 0xffff0000, v41\n"
                    "  v_or_b32_e32      v%d, v40, v41\n",
                    va, va, vb, vb, vd);
                s += bfbuf;
            }
        } else {
            char fbuf[256];
            std::snprintf(fbuf, sizeof(fbuf),
                "  v_cvt_pkrtz_f16_f32_e32 v36, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v37, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v38, v%d, v%d\n"
                "  v_cvt_pkrtz_f16_f32_e32 v39, v%d, v%d\n",
                vr, vr + 1, vr + 2, vr + 3, vr + 4, vr + 5, vr + 6, vr + 7);
            s += fbuf;
        }
        char sbuf[128];
        std::snprintf(sbuf, sizeof(sbuf),
            "  s_mov_b32 exec_lo, s20\n"
            "  ds_store_b128 v49, v[36:39] offset:%d\n",
            p * 1152);
        s += sbuf;
    }

    // Double-buffered GFX12 WMMA (4 K-substeps of 16 -> 4 WMMAs/wave!)
    s += R"ASM(
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b128 v[8:11],  v50 offset:0
  ds_load_b128 v[12:15], v51 offset:0
  ds_load_b128 v[16:19], v50 offset:32
  ds_load_b128 v[20:23], v51 offset:32
  s_waitcnt lgkmcnt(2)
  )ASM";
    s += wmma_op; s += " v[0:7], v[12:15], v[8:11], v[0:7]\n";
    s += R"ASM(  ds_load_b128 v[8:11],  v50 offset:64
  ds_load_b128 v[12:15], v51 offset:64
  s_waitcnt lgkmcnt(2)
  )ASM";
    s += wmma_op; s += " v[0:7], v[20:23], v[16:19], v[0:7]\n";
    s += R"ASM(  ds_load_b128 v[16:19], v50 offset:96
  ds_load_b128 v[20:23], v51 offset:96
  s_waitcnt lgkmcnt(2)
  )ASM";
    s += wmma_op; s += " v[0:7], v[12:15], v[8:11], v[0:7]\n";
    s += R"ASM(  s_waitcnt lgkmcnt(0)
  )ASM";
    s += wmma_op; s += " v[0:7], v[20:23], v[16:19], v[0:7]\n";
    s += R"ASM(  s_barrier
  s_add_u32 s18, s18, 64
  s_branch )ASM" + pfx + R"ASM(kloop

)ASM" + pfx + R"ASM(store:
  v_and_b32_e32     v40, 15, v44          ; col = lane & 15
  v_bfe_u32         v41, v44, 4, 1        ; half = (lane >> 4) & 1
  v_lshrrev_b32_e32 v42, 5,  v44          ; wave (0..1)
  v_lshlrev_b32_e32 v42, 4,  v42          ; wave * 16
  v_add_nc_u32_e32  v42, s16, v42
  v_add_nc_u32_e32  v44, v42, v40         ; n_out = n_base + wave*16 + col
  v_lshlrev_b32_e32 v41, 3,  v41          ; half * 8
  v_add_nc_u32_e32  v46, s17, v41         ; m0 = m_base + half*8
  v_cmp_gt_u32_e32  vcc_lo, s11, v44      ; n_out < N
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_lshlrev_b32_e32 v47, 2, v44           ; n_out * 4
)ASM";
    for (int r = 0; r < 8; ++r) {
        std::string rlbl = pfx + "st_" + std::to_string(r);
        char sbuf[512];
        std::snprintf(sbuf, sizeof(sbuf),
            "  v_add_nc_u32_e32 v48, %d, v46\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s12, v48\n"
            "  s_and_saveexec_b32 s20, vcc_lo\n"
            "  s_cbranch_execz %s_sk\n"
            "  v_mul_lo_u32     v49, v48, s15\n"
            "  v_mul_hi_u32     v50, v48, s15\n"
            "  v_add_co_u32     v51, vcc_lo, s8, v49\n"
            "  v_add_co_ci_u32_e32 v52, vcc_lo, s9, v50, vcc_lo\n"
            "  v_add_co_u32     v53, vcc_lo, v51, v47\n"
            "  v_add_co_ci_u32_e32 v54, vcc_lo, 0, v52, vcc_lo\n"
            "  global_store_b32 v[53:54], v%d, off\n"
            "%s_sk:\n"
            "  s_mov_b32 exec_lo, s20\n",
            r, rlbl.c_str(), r, rlbl.c_str());
        s += sbuf;
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// Fused MUL_MAT[_ID](gate) + MUL_MAT[_ID](up) + GLU(SWIGLU)
//   - 2 output rows per WG (r0, r0+1), 4-wave Split-K (128 threads/WG)
//   - v1 = gate[r0], v2 = gate[r0+1], v3 = up[r0], v4 = up[r0+1]
//   - Reads activation x (and expert ids) ONCE; zero intermediate DRAM traffic!
// =============================================================================
inline void append_mul_mat_glu_kernel(std::string & s, const char * name, mm_kind_t kind, bool is_id) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    const int glu_vgprs = (kind == MM_Q6_K) ? 48 : 40;
    if (is_id) {
        s += "  .workgroup_id x y z\n";
        s += "  .vgprs " + std::to_string(glu_vgprs) + "\n";
        s += "  .sgprs 56\n";
        s += "  .lds 64\n";
        s += "  .kernarg_size 96\n";
        s += "  .max_workgroup_size 128\n";
        s += "  .arg by_value 0 96\n";
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate, s[10:11]=up
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1, s[14:15]=ids
  s_load_b64  s[30:31], s[0:1], 0x20      ; s[30:31]=dst
  s_load_b128 s[16:19], s[0:1], 0x28      ; s16=K, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x38      ; s20=nb_g1, s21=nb_g2, s22=nb_u1, s23=nb_u2
  s_load_b128 s[24:27], s[0:1], 0x48      ; s24=nb11, s25=nb12, s26=ids_nb0, s27=ids_nb1
  s_load_b64  s[40:41], s[0:1], 0x58      ; s40=dst_nb1, s41=dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; dst_ptr = dst + slot*dst_nb1 + tok*dst_nb2 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s40
  s_mul_hi_u32 s33, s3, s40
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; e = ids[slot, tok] -> s29
  s_mul_i32    s32, s3, s26
  s_mul_i32    s33, s4, s27
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out

  ; x_ptr -> s[34:35]
  s_mov_b32    s34, s12
  s_mov_b32    s35, s13
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(no_xslot
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
)ASM" + pfx + R"ASM(no_xslot:
  s_mul_i32    s32, s4, s25
  s_mul_hi_u32 s33, s4, s25
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  ; Advance gate (s[8:9]) by e*nb_g2 and up (s[10:11]) by e*nb_u2
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s29, s23
  s_mul_hi_u32 s33, s29, s23
  s_add_u32    s12, s10, s32              ; up_base -> s[12:13]
  s_addc_u32   s13, s11, s33

  ; r1 = min(r0+1, N-1) -> s37
  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36

  ; s[10:11] = gate[r1], s[8:9] = gate[r0]
  s_mul_i32    s32, s37, s20
  s_mul_hi_u32 s33, s37, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; s[14:15] = up[r1], s[12:13] = up[r0]
  s_mul_i32    s32, s37, s22
  s_mul_hi_u32 s33, s37, s22
  s_add_u32    s14, s12, s32
  s_addc_u32   s15, s13, s33
  s_mul_i32    s32, s28, s22
  s_mul_hi_u32 s33, s28, s22
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
)ASM";
    } else {
        s += "  .workgroup_id x y\n";
        s += "  .vgprs " + std::to_string(glu_vgprs) + "\n";
        s += "  .sgprs 48\n";
        s += "  .lds 64\n";
        s += "  .kernarg_size 64\n";
        s += "  .max_workgroup_size 128\n";
        s += "  .arg by_value 0 64\n";
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate, s[10:11]=up
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K, s17=N, s18=nb_g1, s19=nb_u1
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb11, s21=nb1, pad0, pad1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; x_ptr = src1 + m*nb11 -> s[34:35]
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s34, s12, s32
  s_addc_u32   s35, s13, s33

  ; dst_ptr = dst + m*nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; r1 = min(r0+1, N-1) -> s25; save up_base in s[12:13]
  s_mov_b32    s12, s10
  s_mov_b32    s13, s11
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24

  ; s[10:11] = gate[r1], s[8:9] = gate[r0]
  s_mul_i32    s32, s25, s18
  s_mul_hi_u32 s33, s25, s18
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s18
  s_mul_hi_u32 s33, s28, s18
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; s[14:15] = up[r1], s[12:13] = up[r0]
  s_mul_i32    s32, s25, s19
  s_mul_hi_u32 s33, s25, s19
  s_add_u32    s14, s12, s32
  s_addc_u32   s15, s13, s33
  s_mul_i32    s32, s28, s19
  s_mul_hi_u32 s33, s28, s19
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33
)ASM";
    }

    s += "  v_mov_b32_e32 v1, 0\n  v_mov_b32_e32 v2, 0\n  v_mov_b32_e32 v3, 0\n  v_mov_b32_e32 v4, 0\n";

    if (kind == MM_F32) {
        s += R"ASM(
  s_and_b32     s18, s16, 0xfffffe00      ; K_vec = K & ~511
  s_mov_b32     s19, 0
  v_lshlrev_b32_e32 v5, 4, v0
)ASM" + pfx + R"ASM(vloop:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(tail
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[10:11]
  global_load_b128 v[24:27], v5, s[12:13]
  global_load_b128 v[28:31], v5, s[14:15]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v1, v17, v13
  v_fmac_f32_e32 v1, v18, v14
  v_fmac_f32_e32 v1, v19, v15
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v2, v21, v13
  v_fmac_f32_e32 v2, v22, v14
  v_fmac_f32_e32 v2, v23, v15
  v_fmac_f32_e32 v3, v24, v12
  v_fmac_f32_e32 v3, v25, v13
  v_fmac_f32_e32 v3, v26, v14
  v_fmac_f32_e32 v3, v27, v15
  v_fmac_f32_e32 v4, v28, v12
  v_fmac_f32_e32 v4, v29, v13
  v_fmac_f32_e32 v4, v30, v14
  v_fmac_f32_e32 v4, v31, v15
  v_add_nc_u32_e32 v5, 2048, v5
  s_add_u32     s19, s19, 512
  s_branch )ASM" + pfx + R"ASM(vloop
)ASM" + pfx + R"ASM(tail:
  v_add_nc_u32_e32 v6, s18, v0
  v_lshlrev_b32_e32 v5, 2, v6
)ASM" + pfx + R"ASM(tloop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v6
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(tnext
  global_load_b32 v12, v5, s[34:35]
  global_load_b32 v16, v5, s[8:9]
  global_load_b32 v20, v5, s[10:11]
  global_load_b32 v24, v5, s[12:13]
  global_load_b32 v28, v5, s[14:15]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v16, v12
  v_fmac_f32_e32 v2, v20, v12
  v_fmac_f32_e32 v3, v24, v12
  v_fmac_f32_e32 v4, v28, v12
)ASM" + pfx + R"ASM(tnext:
  s_mov_b32     exec_lo, s24
  v_add_nc_u32_e32 v6, 128, v6
  v_add_nc_u32_e32 v5, 512, v5
  s_add_u32     s19, s19, 128
  s_branch )ASM" + pfx + R"ASM(tloop
)ASM";
    } else if (kind == MM_Q8_0) {
        s += R"ASM(
  v_and_b32_e32     v36, 7, v0
  v_lshrrev_b32_e32 v37, 3, v0
  v_mul_lo_u32      v6,  v37, 34
  v_lshlrev_b32_e32 v7,  2, v36
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7
  v_lshlrev_b32_e32 v5,  4, v0
  s_mov_b32         s19, 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v37
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(qnext
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  global_load_u16  v20, v6, s[10:11]
  global_load_b32  v21, v7, s[10:11]
  global_load_u16  v24, v6, s[12:13]
  global_load_b32  v25, v7, s[12:13]
  global_load_u16  v28, v6, s[14:15]
  global_load_b32  v29, v7, s[14:15]
)ASM";
        const int wregs[4] = { 16, 20, 24, 28 };
        const int wwait[4] = { 6, 4, 2, 0 };
        for (int r = 0; r < 4; ++r) {
            int vr = wregs[r];
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_bfe_i32         v%d, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v12\n"
                "  v_bfe_i32         v%d, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v13\n"
                "  v_bfe_i32         v%d, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v14\n"
                "  v_bfe_i32         v%d, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v15\n"
                "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                wwait[r], vr, vr,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
                r+1, vr, vr+3);
            s += buf;
        }
        s += pfx + R"ASM(qnext:
  s_mov_b32         exec_lo, s24
  v_add_nc_u32_e32  v6,  544,  v6
  v_add_nc_u32_e32  v7,  544,  v7
  v_add_nc_u32_e32  v5,  2048, v5
  v_add_nc_u32_e32  v37, 16,   v37
  s_add_u32         s19, s19,  16
  s_branch )ASM" + pfx + R"ASM(qloop
)ASM";
    } else if (kind == MM_Q6_K) {
        s += R"ASM(
  v_lshrrev_b32_e32 v6,  5,  v0           ; wave (0..3)
  v_readfirstlane_b32 s25, v6             ; b = wave (uniform per wave32!)
  s_mul_i32         s26, s25, 210
  s_add_u32         s8,  s8,  s26
  s_addc_u32        s9,  s9,  0
  s_add_u32         s10, s10, s26
  s_addc_u32        s11, s11, 0
  s_add_u32         s12, s12, s26
  s_addc_u32        s13, s13, 0
  s_add_u32         s14, s14, s26
  s_addc_u32        s15, s15, 0
  s_lshl_b32        s26, s25, 10
  s_add_u32         s34, s34, s26
  s_addc_u32        s35, s35, 0

  v_and_b32_e32     v20, 31, v0           ; lane (0..31)
  v_lshrrev_b32_e32 v21, 4,  v20          ; h
  v_bfe_u32         v22, v20, 3, 1        ; sub
  v_and_b32_e32     v23, 7,  v20
  v_lshlrev_b32_e32 v23, 2,  v23          ; l4

  v_lshlrev_b32_e32 v5,  7,  v21
  v_lshlrev_b32_e32 v24, 5,  v22
  v_add_nc_u32_e32  v5,  v5, v24
  v_add_nc_u32_e32  v5,  v5, v23
  v_lshlrev_b32_e32 v5,  2,  v5

  v_lshlrev_b32_e32 v7,  2,  v20
  v_lshlrev_b32_e32 v8,  5,  v21
  v_add_nc_u32_e32  v8,  v8, v23
  v_add_nc_u32_e32  v8,  128, v8

  v_min_u32_e32     v6,  8,   v20
  v_lshlrev_b32_e32 v6,  1,   v6
  v_add_nc_u32_e32  v6,  192, v6

  v_lshlrev_b32_e32 v28, 2,  v21
  v_add_nc_u32_e32  v28, v28, v22
  v_add_nc_u32_e32  v29, 2,  v28
  v_lshlrev_b32_e32 v28, 2,  v28
  v_lshlrev_b32_e32 v29, 2,  v29
  v_lshrrev_b32_e32 v30, 4,  v23
  v_lshlrev_b32_e32 v30, 3,  v30

  v_lshlrev_b32_e32 v10, 1,  v22
  v_add_nc_u32_e32  v11, 4,  v10
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:256
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_b32  v22, v8, s[8:9]
  global_load_u16  v23, v6, s[10:11]
  global_load_b32  v24, v7, s[10:11]
  global_load_b32  v25, v8, s[10:11]
  global_load_u16  v26, v6, s[12:13]
  global_load_b32  v27, v7, s[12:13]
  global_load_b32  v31, v8, s[12:13]
  global_load_u16  v32, v6, s[14:15]
  global_load_b32  v33, v7, s[14:15]
  global_load_b32  v34, v8, s[14:15]
  s_waitcnt vmcnt(12)
  v_add_f32_e32    v38, v12, v13
  v_add_f32_e32    v40, v14, v15
  v_add_f32_e32    v38, v38, v40
  v_mul_f32_e32    v38, 0xc2000000, v38
  v_add_f32_e32    v39, v16, v17
  v_add_f32_e32    v40, v18, v19
  v_add_f32_e32    v39, v39, v40
  v_mul_f32_e32    v39, 0xc2000000, v39
)ASM";
        const int r_hdr[4] = { 20, 23, 26, 32 };
        const int r_ql[4]  = { 21, 24, 27, 33 };
        const int r_qh[4]  = { 22, 25, 31, 34 };
        const int wwait[4] = { 9, 6, 3, 0 };
        for (int r = 0; r < 4; ++r) {
            char buf[2048];
            std::snprintf(buf, sizeof(buf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_readlane_b32    s36, v%d, 8\n"
                "  ds_bpermute_b32   v41, v28, v%d\n"
                "  ds_bpermute_b32   v42, v29, v%d\n"
                "  v_cvt_f32_f16_e32 v40, s36\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_bfe_i32         v41, v41, v30, 8\n"
                "  v_bfe_i32         v42, v42, v30, 8\n"
                "  v_cvt_f32_i32_e32 v41, v41\n"
                "  v_cvt_f32_i32_e32 v42, v42\n"
                "  v_mul_f32_e32     v41, v40, v41\n"
                "  v_mul_f32_e32     v42, v40, v42\n"
                "  v_lshrrev_b32_e32 v43, v10, v%d\n"
                "  v_lshrrev_b32_e32 v44, v11, v%d\n"
                "  v_mov_b32_e32     v40, v38\n"
                "  v_mov_b32_e32     v47, v39\n",
                wwait[r], r_hdr[r], r_hdr[r], r_hdr[r], r_qh[r], r_qh[r]);
            s += buf;
            for (int b = 0; b < 4; ++b) {
                char bbuf[1024];
                std::snprintf(bbuf, sizeof(bbuf),
                    "  v_bfe_u32         v45, v%d, %d, 4\n"
                    "  v_bfe_u32         v46, v43, %d, 2\n"
                    "  v_lshl_or_b32     v45, v46, 4, v45\n"
                    "  v_cvt_f32_u32_e32 v45, v45\n"
                    "  v_fmac_f32_e32    v40, v45, v%d\n"
                    "  v_bfe_u32         v45, v%d, %d, 4\n"
                    "  v_bfe_u32         v46, v44, %d, 2\n"
                    "  v_lshl_or_b32     v45, v46, 4, v45\n"
                    "  v_cvt_f32_u32_e32 v45, v45\n"
                    "  v_fmac_f32_e32    v47, v45, v%d\n",
                    r_ql[r], b * 8, b * 8, 12 + b,
                    r_ql[r], b * 8 + 4, b * 8, 16 + b);
                s += bbuf;
            }
            char ebuf[128];
            std::snprintf(ebuf, sizeof(ebuf),
                "  v_fmac_f32_e32 v%d, v41, v40\n"
                "  v_fmac_f32_e32 v%d, v42, v47\n",
                r + 1, r + 1);
            s += ebuf;
        }
        s += R"ASM(
  v_add_nc_u32_e32  v6,  840,  v6
  v_add_nc_u32_e32  v7,  840,  v7
  v_add_nc_u32_e32  v8,  840,  v8
  v_add_nc_u32_e32  v5,  4096, v5
  s_add_u32         s25, s25,  4
  s_branch )ASM" + pfx + R"ASM(qloop
)ASM";
    }

    s += pfx + "reduce:\n";
    append_swizzle_reduce4(s);

    s += R"ASM(
  v_and_b32_e32     v36, 31, v0
  v_lshrrev_b32_e32 v37, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v36
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(after_wstore
  v_lshlrev_b32_e32 v38, 4, v37
  ds_store_b128     v38, v[1:4]
  s_waitcnt lgkmcnt(0)
)ASM" + pfx + R"ASM(after_wstore:
  s_mov_b32 exec_lo, s24
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v38, 0
  ds_load_b128  v[16:19], v38 offset:16
  ds_load_b128  v[20:23], v38 offset:32
  ds_load_b128  v[24:27], v38 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v1, v1, v20
  v_add_f32_e32 v2, v2, v21
  v_add_f32_e32 v3, v3, v22
  v_add_f32_e32 v4, v4, v23
  v_add_f32_e32 v1, v1, v24
  v_add_f32_e32 v2, v2, v25
  v_add_f32_e32 v3, v3, v26
  v_add_f32_e32 v4, v4, v27

  ; SwiGLU: out0 = silu(v1) * v3, out1 = silu(v2) * v4
  v_mul_f32_e32 v5, 0xbfb8aa3b, v1
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v1, v1, v5
  v_mul_f32_e32 v1, v1, v3

  v_mul_f32_e32 v6, 0xbfb8aa3b, v2
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v2, v2, v6
  v_mul_f32_e32 v2, v2, v4

  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v39, 0
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 )ASM" + pfx + R"ASM(st_1
  global_store_b64 v39, v[1:2], s[30:31]
  s_branch )ASM" + pfx + R"ASM(exit
)ASM" + pfx + R"ASM(st_1:
  global_store_b32 v39, v1, s[30:31]
)ASM";
    if (is_id) {
        s += "  s_branch " + pfx + "exit\n" + pfx + R"ASM(zero_out:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v39, 0
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 )ASM" + pfx + R"ASM(z_1
  global_store_b64 v39, v[1:2], s[30:31]
  s_branch )ASM" + pfx + R"ASM(exit
)ASM" + pfx + R"ASM(z_1:
  global_store_b32 v39, v1, s[30:31]
)ASM";
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// Fused MUL_MAT_ID(down_exps, Q8_0) + DSV4_MOE_WSUM:
//   grid = { ceil(N/4), n_tok, 1 }, wg = { 128, 1, 1 }
//   Loops over all n_used slots inside one WG, scaling x by w[slot] before
//   accumulating into v[1..4], with ONE swizzle reduction + ONE barrier + ONE store!
// =============================================================================
inline void append_mul_mat_id_wsum_q8_0(std::string & s) {
    const std::string pfx = ".Lmmid_wsum_q8_";
    s += R"ASM(
.kernel mul_mat_id_wsum_q8_0
  .workgroup_id x y
  .vgprs 40
  .sgprs 64
  .lds 64
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b64  s[42:43], s[0:1], 0x0       ; s[42:43]=src0_base
  s_load_b64  s[44:45], s[0:1], 0x8       ; s[44:45]=src1_base
  s_load_b64  s[46:47], s[0:1], 0x10      ; s[46:47]=ids
  s_load_b64  s[48:49], s[0:1], 0x18      ; s[48:49]=w
  s_load_b64  s[30:31], s[0:1], 0x20      ; s[30:31]=dst
  s_load_b128 s[16:19], s[0:1], 0x28      ; s16=K, s17=N, s18=n_expert, s19=n_used
  s_load_b128 s[20:23], s[0:1], 0x38      ; s20=n_x, s21=nb01, s22=nb02, s23=nb11
  s_load_b128 s[24:27], s[0:1], 0x48      ; s24=nb12, s25=ids_nb0, s26=ids_nb1, s27=w_nb1
  s_load_b32  s29,      s[0:1], 0x58      ; s29=dst_nb1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; r0 = wg_x * 4
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmid_wsum_q8_exit

  ; dst_ptr = dst + tok*dst_nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s29
  s_mul_hi_u32 s33, s3, s29
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; Advance src1_base, ids, w by tok (s3)
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s44, s44, s32
  s_addc_u32   s45, s45, s33

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33

  s_mul_i32    s32, s3, s27
  s_mul_hi_u32 s33, s3, s27
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  ; Precompute clamped row byte offsets off0..off3 -> s50..s53 (relative to expert base)
  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36
  s_add_u32    s38, s28, 2
  s_min_u32    s38, s38, s36
  s_add_u32    s39, s28, 3
  s_min_u32    s39, s39, s36
  s_mul_i32    s50, s28, s21
  s_mul_hi_u32 s54, s28, s21
  s_mul_i32    s51, s37, s21
  s_mul_hi_u32 s55, s37, s21
  s_mul_i32    s52, s38, s21
  s_mul_hi_u32 s56, s38, s21
  s_mul_i32    s53, s39, s21
  s_mul_hi_u32 s57, s39, s21

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_and_b32_e32     v36, 7, v0            ; sub = tid & 7
  v_lshrrev_b32_e32 v38, 3, v0            ; blk0 = tid >> 3
  v_mul_lo_u32      v39, v38, 34          ; d_off0 = blk0 * 34
  v_lshlrev_b32_e32 v8,  2, v36
  v_add_nc_u32_e32  v8,  2, v8
  v_add_nc_u32_e32  v9,  v39, v8          ; q4_off0 = blk0*34 + 2 + sub*4
  v_lshlrev_b32_e32 v10, 4, v0            ; x_off0 = tid * 16

  s_mov_b32 s40, 0                        ; slot = 0
.Lmmid_wsum_q8_sloop:
  s_cmp_lt_u32 s40, s19
  s_cbranch_scc0 .Lmmid_wsum_q8_reduce

  ; e = ids[slot] -> s58; w = weights[slot] -> s59
  s_mul_i32  s32, s40, s25
  s_load_b32 s58, s[46:47], s32
  s_lshl_b32 s33, s40, 2
  s_load_b32 s59, s[48:49], s33
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s58, s18
  s_cbranch_scc1 .Lmmid_wsum_q8_snext

  ; expert base = src0_base + e * nb02 -> s[60:61]
  s_mul_i32    s32, s58, s22
  s_mul_hi_u32 s33, s58, s22
  s_add_u32    s60, s42, s32
  s_addc_u32   s61, s43, s33

  s_add_u32    s8,  s60, s50
  s_addc_u32   s9,  s61, s54
  s_add_u32    s10, s60, s51
  s_addc_u32   s11, s61, s55
  s_add_u32    s12, s60, s52
  s_addc_u32   s13, s61, s56
  s_add_u32    s14, s60, s53
  s_addc_u32   s15, s61, s57

  ; x_ptr = src1_base + (n_x > 1 ? slot*nb11 : 0) -> s[34:35]
  s_mov_b32    s34, s44
  s_mov_b32    s35, s45
  s_cmp_gt_u32 s20, 1
  s_cbranch_scc0 .Lmmid_wsum_q8_xok
  s_mul_i32    s32, s40, s23
  s_mul_hi_u32 s33, s40, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmid_wsum_q8_xok:

  v_mov_b32_e32 v37, v38                  ; blk = blk0
  v_mov_b32_e32 v6,  v39                  ; d_off = d_off0
  v_mov_b32_e32 v7,  v9                   ; q4_off = q4_off0
  v_mov_b32_e32 v5,  v10                  ; x_off = x_off0
  s_mov_b32     s41, 0                    ; base_blk = 0
.Lmmid_wsum_q8_qloop:
  s_cmp_lt_u32 s41, s16
  s_cbranch_scc0 .Lmmid_wsum_q8_snext
  v_cmp_gt_u32_e32 vcc_lo, s16, v37
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lmmid_wsum_q8_qnext
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  global_load_u16  v20, v6, s[10:11]
  global_load_b32  v21, v7, s[10:11]
  global_load_u16  v24, v6, s[12:13]
  global_load_b32  v25, v7, s[12:13]
  global_load_u16  v28, v6, s[14:15]
  global_load_b32  v29, v7, s[14:15]
  s_waitcnt vmcnt(8)
  v_mul_f32_e32 v12, s59, v12             ; scale x by routing weight w[slot]!
  v_mul_f32_e32 v13, s59, v13
  v_mul_f32_e32 v14, s59, v14
  v_mul_f32_e32 v15, s59, v15
)ASM";
    const int wregs[4] = { 16, 20, 24, 28 };
    const int wwait[4] = { 6, 4, 2, 0 };
    for (int r = 0; r < 4; ++r) {
        int vr = wregs[r];
        char buf[768];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_bfe_i32         v%d, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v12\n"
            "  v_bfe_i32         v%d, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v%d, v13\n"
            "  v_bfe_i32         v%d, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v%d, v14\n"
            "  v_bfe_i32         v%d, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_fmac_f32_e32    v%d, v%d, v15\n"
            "  v_fmac_f32_e32    v%d, v%d, v%d\n",
            wwait[r], vr, vr,
            vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
            vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
            vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
            vr+2, vr+1, vr+2, vr+2, vr+3, vr+2,
            r+1, vr, vr+3);
        s += buf;
    }
    s += R"ASM(
.Lmmid_wsum_q8_qnext:
  s_mov_b32         exec_lo, s62
  v_add_nc_u32_e32  v6,  544,  v6
  v_add_nc_u32_e32  v7,  544,  v7
  v_add_nc_u32_e32  v5,  2048, v5
  v_add_nc_u32_e32  v37, 16,   v37
  s_add_u32         s41, s41,  16
  s_branch .Lmmid_wsum_q8_qloop

.Lmmid_wsum_q8_snext:
  s_add_u32 s40, s40, 1
  s_branch .Lmmid_wsum_q8_sloop

.Lmmid_wsum_q8_reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(
  v_and_b32_e32     v36, 31, v0
  v_lshrrev_b32_e32 v37, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v36
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lmmid_wsum_q8_after_wstore
  v_lshlrev_b32_e32 v38, 4, v37
  ds_store_b128     v38, v[1:4]
  s_waitcnt lgkmcnt(0)
.Lmmid_wsum_q8_after_wstore:
  s_mov_b32 exec_lo, s62
  s_barrier

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s62, vcc_lo
  s_cbranch_execz .Lmmid_wsum_q8_exit
  v_mov_b32_e32 v38, 0
  ds_load_b128  v[16:19], v38 offset:16
  ds_load_b128  v[20:23], v38 offset:32
  ds_load_b128  v[24:27], v38 offset:48
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v16
  v_add_f32_e32 v2, v2, v17
  v_add_f32_e32 v3, v3, v18
  v_add_f32_e32 v4, v4, v19
  v_add_f32_e32 v1, v1, v20
  v_add_f32_e32 v2, v2, v21
  v_add_f32_e32 v3, v3, v22
  v_add_f32_e32 v4, v4, v23
  v_add_f32_e32 v1, v1, v24
  v_add_f32_e32 v2, v2, v25
  v_add_f32_e32 v3, v3, v26
  v_add_f32_e32 v4, v4, v27

  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v39, 0
  s_cmp_ge_u32  s25, 4
  s_cbranch_scc0 .Lmmid_wsum_q8_st_rem
  global_store_b128 v39, v[1:4], s[30:31]
  s_branch .Lmmid_wsum_q8_exit
.Lmmid_wsum_q8_st_rem:
  global_store_b32 v39, v1, s[30:31]
  s_cmp_ge_u32 s25, 2
  s_cbranch_scc0 .Lmmid_wsum_q8_exit
  global_store_b32 v39, v2, s[30:31] offset:4
  s_cmp_ge_u32 s25, 3
  s_cbranch_scc0 .Lmmid_wsum_q8_exit
  global_store_b32 v39, v3, s[30:31] offset:8
.Lmmid_wsum_q8_exit:
  s_endpgm
.end_kernel
)ASM";
    (void) pfx;
}

// =============================================================================
// High-occupancy 1-row/WG (128 threads/WG, 4-wave Split-K) Q8_0 decode matvec
//   Used for small-N projections (N <= 128: HC down/inject, GDN a/b, gate_inp)
//   so all 40 CUs stay saturated with zero duplicate clamped rows!
// =============================================================================
inline void append_mul_mat_vec1_q8_0(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_q8_0
  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K (n_blocks), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmv1_q8_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmv1_q8_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmv1_q8_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmv1_q8_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmv1_q8_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmv1_q8_zdiv
.Lmmv1_q8_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmv1_q8_noz:

  ; x_ptr = src1 + m*nb11 -> s[34:35]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  ; dst_ptr = dst + m*nb1 + r*4 -> s[30:31]
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; src0_row = src0 + r*nb01 -> s[8:9]
  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  v_mov_b32_e32     v1,  0
  v_and_b32_e32     v2,  7, v0            ; sub = tid & 7
  v_lshrrev_b32_e32 v3,  3, v0            ; blk = tid >> 3 (0..15)
  v_mul_lo_u32      v6,  v3, 34           ; d_off = blk * 34
  v_lshlrev_b32_e32 v7,  2, v2
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; q4_off = blk*34 + 2 + sub*4
  v_lshlrev_b32_e32 v5,  4, v0            ; x_off = tid * 16
  s_and_b32         s18, s16, 0xffffffe0  ; K_32 = n_blocks & ~31
  s_mov_b32         s19, 0
.Lmmv1_q8_loop32:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 .Lmmv1_q8_loop
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  global_load_b128 v[20:23], v5, s[34:35] offset:2048
  global_load_u16  v24, v6, s[8:9] offset:544
  global_load_b32  v25, v7, s[8:9] offset:544
  s_waitcnt vmcnt(3)
  v_cvt_f32_f16_e32 v16, v16
  v_bfe_i32         v18, v17, 0,  8
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v18, v12
  v_bfe_i32         v18, v17, 8,  8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v13
  v_bfe_i32         v18, v17, 16, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v14
  v_bfe_i32         v18, v17, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v15
  v_fmac_f32_e32    v1,  v16, v19
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v24, v24
  v_bfe_i32         v18, v25, 0,  8
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v18, v20
  v_bfe_i32         v18, v25, 8,  8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v21
  v_bfe_i32         v18, v25, 16, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v22
  v_bfe_i32         v18, v25, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v23
  v_fmac_f32_e32    v1,  v24, v19
  v_add_nc_u32_e32  v6, 1088, v6
  v_add_nc_u32_e32  v7, 1088, v7
  v_add_nc_u32_e32  v5, 4096, v5
  v_add_nc_u32_e32  v3, 32,   v3
  s_add_u32         s19, s19, 32
  s_branch .Lmmv1_q8_loop32

.Lmmv1_q8_loop:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 .Lmmv1_q8_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v3
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_q8_next
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v16, v6, s[8:9]
  global_load_b32  v17, v7, s[8:9]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  v_bfe_i32         v18, v17, 0,  8
  v_cvt_f32_i32_e32 v18, v18
  v_mul_f32_e32     v19, v18, v12
  v_bfe_i32         v18, v17, 8,  8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v13
  v_bfe_i32         v18, v17, 16, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v14
  v_bfe_i32         v18, v17, 24, 8
  v_cvt_f32_i32_e32 v18, v18
  v_fmac_f32_e32    v19, v18, v15
  v_fmac_f32_e32    v1,  v16, v19
.Lmmv1_q8_next:
  s_mov_b32         exec_lo, s24
  v_add_nc_u32_e32  v6, 544,  v6
  v_add_nc_u32_e32  v7, 544,  v7
  v_add_nc_u32_e32  v5, 2048, v5
  v_add_nc_u32_e32  v3, 16,   v3
  s_add_u32         s19, s19, 16
  s_branch .Lmmv1_q8_loop

.Lmmv1_q8_red:
  ds_swizzle_b32 v20, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20

  v_and_b32_e32     v20, 31, v0
  v_lshrrev_b32_e32 v21, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v20
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_q8_after_ws
  v_lshlrev_b32_e32 v22, 2, v21
  ds_store_b32      v22, v1
  s_waitcnt lgkmcnt(0)
.Lmmv1_q8_after_ws:
  s_mov_b32 exec_lo, s24
  s_barrier

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_q8_exit
  v_mov_b32_e32 v22, 0
  ds_load_b128  v[16:19], v22
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1,  v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v1,  v1,  v18
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lmmv1_q8_store
  v_mul_f32_e32 v1,  s23, v1
  v_mul_f32_e32 v2,  0xbfb8aa3b, v1
  v_exp_f32_e32 v2,  v2
  v_add_f32_e32 v2,  0x3f800000, v2
  v_rcp_f32_e32 v2,  v2
  v_mul_f32_e32 v1,  v1,  v2
.Lmmv1_q8_store:
  global_store_b32 v22, v1, s[30:31]
.Lmmv1_q8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =========================================================================
// mul_mat_vec1_f32: 1-row/WG ping-pong pipelined F32 matvec (WG=128)
//   4x higher CU occupancy on small N (e.g. N=256 router: 256 WGs vs 64 WGs).
//   Grid = { N, M, ne2 }, WG = { 128, 1, 1 }, LDS = 16.
// =========================================================================
inline void append_mul_mat_vec1_f32(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_f32
  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K (floats), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmv1_f32_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmv1_f32_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmv1_f32_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmv1_f32_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmv1_f32_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmv1_f32_zdiv
.Lmmv1_f32_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmv1_f32_noz:

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s2,  2
  s_lshr_b32   s33, s2,  30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s2,  s20
  s_mul_hi_u32 s33, s2,  s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32     v1, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; byte off (4 floats/thread = 512 floats/chunk)
  v_lshlrev_b32_e32 v3, 2, v0             ; elem idx
  s_and_b32         s18, s16, 0xfffffe00  ; K_512 = K & ~511
  s_mov_b32         s19, 0
  s_cmp_eq_u32      s18, 0
  s_cbranch_scc1    .Lmmv1_f32_tail

  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[8:9]
  v_add_nc_u32_e32  v5, 2048, v5
  v_add_nc_u32_e32  v3, 512,  v3
  s_mov_b32         s19, 512
.Lmmv1_f32_pipe:
  s_cmp_lt_u32      s19, s18
  s_cbranch_scc0    .Lmmv1_f32_last_a
  global_load_b128  v[20:23], v5, s[34:35]
  global_load_b128  v[24:27], v5, s[8:9]
  v_add_nc_u32_e32  v5, 2048, v5
  v_add_nc_u32_e32  v3, 512,  v3
  s_add_u32         s19, s19, 512
  s_waitcnt         vmcnt(2)
  v_fmac_f32_e32    v1, v12, v16
  v_fmac_f32_e32    v1, v13, v17
  v_fmac_f32_e32    v1, v14, v18
  v_fmac_f32_e32    v1, v15, v19
  s_cmp_lt_u32      s19, s18
  s_cbranch_scc0    .Lmmv1_f32_last_b
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[8:9]
  v_add_nc_u32_e32  v5, 2048, v5
  v_add_nc_u32_e32  v3, 512,  v3
  s_add_u32         s19, s19, 512
  s_waitcnt         vmcnt(2)
  v_fmac_f32_e32    v1, v20, v24
  v_fmac_f32_e32    v1, v21, v25
  v_fmac_f32_e32    v1, v22, v26
  v_fmac_f32_e32    v1, v23, v27
  s_branch          .Lmmv1_f32_pipe

.Lmmv1_f32_last_a:
  s_waitcnt         vmcnt(0)
  v_fmac_f32_e32    v1, v12, v16
  v_fmac_f32_e32    v1, v13, v17
  v_fmac_f32_e32    v1, v14, v18
  v_fmac_f32_e32    v1, v15, v19
  s_branch          .Lmmv1_f32_tail

.Lmmv1_f32_last_b:
  s_waitcnt         vmcnt(0)
  v_fmac_f32_e32    v1, v20, v24
  v_fmac_f32_e32    v1, v21, v25
  v_fmac_f32_e32    v1, v22, v26
  v_fmac_f32_e32    v1, v23, v27

.Lmmv1_f32_tail:
  s_cmp_lt_u32      s19, s16
  s_cbranch_scc0    .Lmmv1_f32_red
  v_cmp_gt_u32_e32  vcc_lo, s16, v3
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz   .Lmmv1_f32_tail_done
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[8:9]
  s_waitcnt         vmcnt(0)
  v_fmac_f32_e32    v1, v12, v16
  v_fmac_f32_e32    v1, v13, v17
  v_fmac_f32_e32    v1, v14, v18
  v_fmac_f32_e32    v1, v15, v19
.Lmmv1_f32_tail_done:
  s_mov_b32         exec_lo, s24

.Lmmv1_f32_red:
  ds_swizzle_b32 v20, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20

  v_and_b32_e32     v20, 31, v0
  v_lshrrev_b32_e32 v21, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v20
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_f32_after_ws
  v_lshlrev_b32_e32 v22, 2, v21
  ds_store_b32      v22, v1
  s_waitcnt lgkmcnt(0)
.Lmmv1_f32_after_ws:
  s_mov_b32 exec_lo, s24
  s_barrier

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_f32_exit
  v_mov_b32_e32 v22, 0
  ds_load_b128  v[16:19], v22
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1,  v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v1,  v1,  v18
  global_store_b32 v22, v1, s[30:31]
.Lmmv1_f32_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =========================================================================
// mul_mat_id_t8_q8_0: 8-token expert-batched Q8_0 MoE prefill kernel!
//   Uses ka_mul_mat_id_t with ids_va = moe_plan_t8 tasks buffer.
//   grid = { ceil(N/8), 1, max_tasks }, wg = { 128, 1, 1 } (4 wave32s x 2 rows).
// =========================================================================
inline void append_mul_mat_id_t8_q8_0(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_t8_q8_0
  .workgroup_id x y z
  .vgprs 48
  .sgprs 52
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va, src1_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; tasks_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (n_blk), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  ; Advance tasks_va (s[12:13]) by wg_z * 40 and read { expert (s28), count (s29) }
  s_mul_i32    s30, s4, 40
  s_mul_hi_u32 s31, s4, 40
  s_add_u32    s12, s12, s30
  s_addc_u32   s13, s13, s31
  s_load_b64   s[28:29], s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lmmid8_exit

  ; r0 = wg_x * 8 + ry -> v18; lx = tid & 31 -> v17
  s_lshl_b32        s30, s2, 3
  v_lshrrev_b32_e32 v19, 5,  v0
  v_and_b32_e32     v17, 31, v0
  v_add_nc_u32_e32  v18, s30, v19
  v_readfirstlane_b32 s32, v18            ; scalar r0 per wave32

  s_cmp_ge_u32 s28, s18
  s_cbranch_scc1 .Lmmid8_zero

  ; Advance src0_va (s[8:9]) by expert * nb02
  s_mul_i32    s30, s28, s21
  s_mul_hi_u32 s31, s28, s21
  s_add_u32    s8,  s8,  s30
  s_addc_u32   s9,  s9,  s31

  ; Compute clamped row0 & row1 pointers in s[34:35] & s[36:37]
  s_sub_u32    s33, s17, 1
  s_min_u32    s30, s32, s33
  s_mul_i32    s34, s30, s20
  s_mul_hi_u32 s35, s30, s20
  s_add_u32    s34, s8,  s34
  s_addc_u32   s35, s9,  s35
  s_add_u32    s30, s32, 4
  s_min_u32    s30, s30, s33
  s_mul_i32    s36, s30, s20
  s_mul_hi_u32 s37, s30, s20
  s_add_u32    s36, s8,  s36
  s_addc_u32   s37, s9,  s37

  ; Zero nb11 (s22) when n_x <= 1
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 .Lmmid8_xok
  s_mov_b32    s22, 0
.Lmmid8_xok:
)ASM";
    for (int i = 1; i <= 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(  v_and_b32_e32     v32, 7, v17           ; sub (0..7)
  v_lshrrev_b32_e32 v33, 3, v17           ; blk (0..3)
  v_mul_lo_u32      v34, v33, 34          ; d_off = blk * 34
  v_lshlrev_b32_e32 v35, 2, v32
  v_add_nc_u32_e32  v35, 2, v35
  v_add_nc_u32_e32  v35, v34, v35         ; q4_off = blk*34 + 2 + sub*4
  v_lshlrev_b32_e32 v36, 4, v17           ; x_off = lx * 16
  s_mov_b32         s38, 0                ; blk_base = 0
.Lmmid8_loop:
  s_cmp_lt_u32 s38, s16
  s_cbranch_scc0 .Lmmid8_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v33
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lmmid8_next

  global_load_u16 v37, v34, s[34:35]
  global_load_b32 v38, v35, s[34:35]
  global_load_u16 v39, v34, s[36:37]
  global_load_b32 v40, v35, s[36:37]
  s_waitcnt vmcnt(0)

  v_cvt_f32_f16_e32 v37, v37
  v_cvt_f32_f16_e32 v39, v39
  v_bfe_i32         v20, v38, 0,  8
  v_bfe_i32         v21, v38, 8,  8
  v_bfe_i32         v22, v38, 16, 8
  v_bfe_i32         v23, v38, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v20, v20, v37
  v_mul_f32_e32     v21, v21, v37
  v_mul_f32_e32     v22, v22, v37
  v_mul_f32_e32     v23, v23, v37

  v_bfe_i32         v24, v40, 0,  8
  v_bfe_i32         v25, v40, 8,  8
  v_bfe_i32         v26, v40, 16, 8
  v_bfe_i32         v27, v40, 24, 8
  v_cvt_f32_i32_e32 v24, v24
  v_cvt_f32_i32_e32 v25, v25
  v_cvt_f32_i32_e32 v26, v26
  v_cvt_f32_i32_e32 v27, v27
  v_mul_f32_e32     v24, v24, v39
  v_mul_f32_e32     v25, v25, v39
  v_mul_f32_e32     v26, v26, v39
  v_mul_f32_e32     v27, v27, v39
)ASM";
    for (int t = 0; t < 8; ++t) {
        char tb[1024];
        std::snprintf(tb, sizeof(tb),
            "%s"
            "  s_load_b32 s40, s[12:13], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s41, s40, 8\n"
            "  s_and_b32  s40, s40, 0xff\n"
            "  s_mul_i32    s42, s41, s23\n"
            "  s_mul_hi_u32 s43, s41, s23\n"
            "  s_add_u32    s42, s10, s42\n"
            "  s_addc_u32   s43, s11, s43\n"
            "  s_mul_i32    s44, s40, s22\n"
            "  s_mul_hi_u32 s45, s40, s22\n"
            "  s_add_u32    s42, s42, s44\n"
            "  s_addc_u32   s43, s43, s45\n"
            "  global_load_b128 v[28:31], v36, s[42:43]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32 v%d, v20, v28\n"
            "  v_fmac_f32_e32 v%d, v24, v28\n"
            "  v_fmac_f32_e32 v%d, v21, v29\n"
            "  v_fmac_f32_e32 v%d, v25, v29\n"
            "  v_fmac_f32_e32 v%d, v22, v30\n"
            "  v_fmac_f32_e32 v%d, v26, v30\n"
            "  v_fmac_f32_e32 v%d, v23, v31\n"
            "  v_fmac_f32_e32 v%d, v27, v31\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s29\n  s_cbranch_scc0 .Lmmid8_next\n").c_str() : "",
            8 + t * 4,
            1 + t, 9 + t, 1 + t, 9 + t, 1 + t, 9 + t, 1 + t, 9 + t);
        s += tb;
    }
    s += R"ASM(.Lmmid8_next:
  s_mov_b32 exec_lo, s39
  v_add_nc_u32_e32 v34, 136, v34
  v_add_nc_u32_e32 v35, 136, v35
  v_add_nc_u32_e32 v36, 512, v36
  v_add_nc_u32_e32 v33, 4,   v33
  s_add_u32        s38, s38, 4
  s_branch .Lmmid8_loop

.Lmmid8_red:
)ASM";
    static const char * kSwizId8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        for (int grp = 0; grp < 2; ++grp) {
            for (int k = 0; k < 8; ++k) {
                char swb[64];
                std::snprintf(swb, sizeof(swb), "  ds_swizzle_b32 v%d, v%d offset:%s\n",
                              40 + k, 1 + grp * 8 + k, kSwizId8[st]);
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
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lmmid8_exit
)ASM";
    for (int t = 0; t < 8; ++t) {
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s40, s[12:13], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s41, s40, 8\n"
            "  s_and_b32  s40, s40, 0xff\n"
            "  s_mul_i32    s42, s40, s26\n"
            "  s_mul_hi_u32 s43, s40, s26\n"
            "  s_add_u32    s42, s14, s42\n"
            "  s_addc_u32   s43, s15, s43\n"
            "  s_mul_i32    s44, s41, s27\n"
            "  s_mul_hi_u32 s45, s41, s27\n"
            "  s_add_u32    s42, s42, s44\n"
            "  s_addc_u32   s43, s43, s45\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v18\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v18\n"
            "  global_store_b32 v40, v%d, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n"
            "  v_add_nc_u32_e32 v41, 4, v18\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v41\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v41\n"
            "  global_store_b32 v40, v%d, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s29\n  s_cbranch_scc0 .Lmmid8_exit\n").c_str() : "",
            8 + t * 4, 1 + t, 9 + t);
        s += sb;
    }
    s += R"ASM(  s_branch .Lmmid8_exit
.Lmmid8_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v17
  s_and_saveexec_b32 s39, vcc_lo
  s_cbranch_execz .Lmmid8_exit
  v_mov_b32_e32 v1, 0
)ASM";
    for (int t = 0; t < 8; ++t) {
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s40, s[12:13], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s41, s40, 8\n"
            "  s_and_b32  s40, s40, 0xff\n"
            "  s_mul_i32    s42, s40, s26\n"
            "  s_mul_hi_u32 s43, s40, s26\n"
            "  s_add_u32    s42, s14, s42\n"
            "  s_addc_u32   s43, s15, s43\n"
            "  s_mul_i32    s44, s41, s27\n"
            "  s_mul_hi_u32 s45, s41, s27\n"
            "  s_add_u32    s42, s42, s44\n"
            "  s_addc_u32   s43, s43, s45\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v18\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v18\n"
            "  global_store_b32 v40, v1, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n"
            "  v_add_nc_u32_e32 v41, 4, v18\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v41\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v41\n"
            "  global_store_b32 v40, v1, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s29\n  s_cbranch_scc0 .Lmmid8_exit\n").c_str() : "",
            8 + t * 4);
        s += sb;
    }
    s += R"ASM(.Lmmid8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =========================================================================
// mul_mat_id_t8_bf16 / mul_mat_id_t8_f16: 8-token expert-batched BF16/F16 MoE prefill!
//   Uses ka_mul_mat_id_t with ids_va = moe_plan_t8 tasks buffer.
//   grid = { ceil(N/8), 1, max_tasks }, wg = { 128, 1, 1 } (4 wave32s x 2 rows, 128 elems/iter).
// =========================================================================
inline void append_mul_mat_id_t8_16b(std::string & s, const char * name, bool is_bf16) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 48
  .sgprs 52
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0_va, src1_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; tasks_va, dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (elems), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s30, s4, 40
  s_mul_hi_u32 s31, s4, 40
  s_add_u32    s12, s12, s30
  s_addc_u32   s13, s13, s31
  s_load_b64   s[28:29], s[12:13], 0x0
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_lshl_b32        s30, s2, 3
  v_lshrrev_b32_e32 v19, 5,  v0
  v_and_b32_e32     v17, 31, v0
  v_add_nc_u32_e32  v18, s30, v19
  v_readfirstlane_b32 s32, v18

  s_cmp_ge_u32 s28, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero

  s_mul_i32    s30, s28, s21
  s_mul_hi_u32 s31, s28, s21
  s_add_u32    s8,  s8,  s30
  s_addc_u32   s9,  s9,  s31

  s_sub_u32    s33, s17, 1
  s_min_u32    s30, s32, s33
  s_mul_i32    s34, s30, s20
  s_mul_hi_u32 s35, s30, s20
  s_add_u32    s34, s8,  s34
  s_addc_u32   s35, s9,  s35
  s_add_u32    s30, s32, 4
  s_min_u32    s30, s30, s33
  s_mul_i32    s36, s30, s20
  s_mul_hi_u32 s37, s30, s20
  s_add_u32    s36, s8,  s36
  s_addc_u32   s37, s9,  s37

  s_cmp_gt_u32 s19, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(xok
  s_mov_b32    s22, 0
)ASM" + pfx + "xok:\n";
    for (int i = 1; i <= 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += "  v_lshlrev_b32_e32 v33, 2, v17\n"
         "  v_lshlrev_b32_e32 v35, 3, v17\n"
         "  v_lshlrev_b32_e32 v36, 4, v17\n"
         "  s_mov_b32         s38, 0\n" +
         pfx + "loop:\n"
         "  s_cmp_lt_u32 s38, s16\n"
         "  s_cbranch_scc0 " + pfx + "red\n"
         "  v_cmp_gt_u32_e32 vcc_lo, s16, v33\n"
         "  s_and_saveexec_b32 s39, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "next\n"
         "  global_load_b64 v[37:38], v35, s[34:35]\n"
         "  global_load_b64 v[39:40], v35, s[36:37]\n"
         "  s_waitcnt vmcnt(0)\n";
    if (is_bf16) {
        s += R"ASM(  v_lshlrev_b32_e32 v20, 16, v37
  v_and_b32_e32     v21, 0xffff0000, v37
  v_lshlrev_b32_e32 v22, 16, v38
  v_and_b32_e32     v23, 0xffff0000, v38
  v_lshlrev_b32_e32 v24, 16, v39
  v_and_b32_e32     v25, 0xffff0000, v39
  v_lshlrev_b32_e32 v26, 16, v40
  v_and_b32_e32     v27, 0xffff0000, v40
)ASM";
    } else {
        s += R"ASM(  v_and_b32_e32     v20, 0xffff, v37
  v_lshrrev_b32_e32 v21, 16, v37
  v_and_b32_e32     v22, 0xffff, v38
  v_lshrrev_b32_e32 v23, 16, v38
  v_and_b32_e32     v24, 0xffff, v39
  v_lshrrev_b32_e32 v25, 16, v39
  v_and_b32_e32     v26, 0xffff, v40
  v_lshrrev_b32_e32 v27, 16, v40
  v_cvt_f32_f16_e32 v20, v20
  v_cvt_f32_f16_e32 v21, v21
  v_cvt_f32_f16_e32 v22, v22
  v_cvt_f32_f16_e32 v23, v23
  v_cvt_f32_f16_e32 v24, v24
  v_cvt_f32_f16_e32 v25, v25
  v_cvt_f32_f16_e32 v26, v26
  v_cvt_f32_f16_e32 v27, v27
)ASM";
    }
    for (int t = 0; t < 8; ++t) {
        char tb[1024];
        std::snprintf(tb, sizeof(tb),
            "%s"
            "  s_load_b32 s40, s[12:13], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s41, s40, 8\n"
            "  s_and_b32  s40, s40, 0xff\n"
            "  s_mul_i32    s42, s41, s23\n"
            "  s_mul_hi_u32 s43, s41, s23\n"
            "  s_add_u32    s42, s10, s42\n"
            "  s_addc_u32   s43, s11, s43\n"
            "  s_mul_i32    s44, s40, s22\n"
            "  s_mul_hi_u32 s45, s40, s22\n"
            "  s_add_u32    s42, s42, s44\n"
            "  s_addc_u32   s43, s43, s45\n"
            "  global_load_b128 v[28:31], v36, s[42:43]\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_fmac_f32_e32 v%d, v20, v28\n"
            "  v_fmac_f32_e32 v%d, v24, v28\n"
            "  v_fmac_f32_e32 v%d, v21, v29\n"
            "  v_fmac_f32_e32 v%d, v25, v29\n"
            "  v_fmac_f32_e32 v%d, v22, v30\n"
            "  v_fmac_f32_e32 v%d, v26, v30\n"
            "  v_fmac_f32_e32 v%d, v23, v31\n"
            "  v_fmac_f32_e32 v%d, v27, v31\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s29\n  s_cbranch_scc0 " + pfx + "next\n").c_str() : "",
            8 + t * 4,
            1 + t, 9 + t, 1 + t, 9 + t, 1 + t, 9 + t, 1 + t, 9 + t);
        s += tb;
    }
    s += pfx + "next:\n"
         "  s_mov_b32 exec_lo, s39\n"
         "  v_add_nc_u32_e32 v35, 256, v35\n"
         "  v_add_nc_u32_e32 v36, 512, v36\n"
         "  v_add_nc_u32_e32 v33, 128, v33\n"
         "  s_add_u32        s38, s38, 128\n"
         "  s_branch " + pfx + "loop\n" +
         pfx + "red:\n";
    static const char * kSwiz16[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        for (int grp = 0; grp < 2; ++grp) {
            for (int k = 0; k < 8; ++k) {
                char swb[64];
                std::snprintf(swb, sizeof(swb), "  ds_swizzle_b32 v%d, v%d offset:%s\n",
                              40 + k, 1 + grp * 8 + k, kSwiz16[st]);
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
         "  s_and_saveexec_b32 s39, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n";
    for (int t = 0; t < 8; ++t) {
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s40, s[12:13], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s41, s40, 8\n"
            "  s_and_b32  s40, s40, 0xff\n"
            "  s_mul_i32    s42, s40, s26\n"
            "  s_mul_hi_u32 s43, s40, s26\n"
            "  s_add_u32    s42, s14, s42\n"
            "  s_addc_u32   s43, s15, s43\n"
            "  s_mul_i32    s44, s41, s27\n"
            "  s_mul_hi_u32 s45, s41, s27\n"
            "  s_add_u32    s42, s42, s44\n"
            "  s_addc_u32   s43, s43, s45\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v18\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v18\n"
            "  global_store_b32 v40, v%d, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n"
            "  v_add_nc_u32_e32 v41, 4, v18\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v41\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v41\n"
            "  global_store_b32 v40, v%d, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s29\n  s_cbranch_scc0 " + pfx + "exit\n").c_str() : "",
            8 + t * 4, 1 + t, 9 + t);
        s += sb;
    }
    s += "  s_branch " + pfx + "exit\n" +
         pfx + "zero:\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v17\n"
         "  s_and_saveexec_b32 s39, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n"
         "  v_mov_b32_e32 v1, 0\n";
    for (int t = 0; t < 8; ++t) {
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "%s"
            "  s_load_b32 s40, s[12:13], %d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_lshr_b32 s41, s40, 8\n"
            "  s_and_b32  s40, s40, 0xff\n"
            "  s_mul_i32    s42, s40, s26\n"
            "  s_mul_hi_u32 s43, s40, s26\n"
            "  s_add_u32    s42, s14, s42\n"
            "  s_addc_u32   s43, s15, s43\n"
            "  s_mul_i32    s44, s41, s27\n"
            "  s_mul_hi_u32 s45, s41, s27\n"
            "  s_add_u32    s42, s42, s44\n"
            "  s_addc_u32   s43, s43, s45\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v18\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v18\n"
            "  global_store_b32 v40, v1, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n"
            "  v_add_nc_u32_e32 v41, 4, v18\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v41\n"
            "  s_and_saveexec_b32 s46, vcc_lo\n"
            "  v_lshlrev_b32_e32 v40, 2, v41\n"
            "  global_store_b32 v40, v1, s[42:43]\n"
            "  s_mov_b32 exec_lo, s46\n",
            (t > 0) ? ("  s_cmp_lt_u32 " + std::to_string(t) + ", s29\n  s_cbranch_scc0 " + pfx + "exit\n").c_str() : "",
            8 + t * 4);
        s += sb;
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// Wave32 (32 threads/WG, ZERO LDS, ZERO s_barrier!) 16-bit (BF16/F16) matvec
//   - 256-elem global_load_b128 loop (K & ~255): exact for K=2304, 2048, 4096, 4608!
//   - 64-elem global_load_b32 loop (K & ~63): exact for K=64, 128, 192, 1152!
//   - Scalar tail for K % 64 (e.g. K=16 in 1 load!)
//   - rows_per_wg=1 (fills all 40 CUs for small N<=256 like Inkling2 gate_rank=64)
//   - rows_per_wg=4 (4x x-reuse in registers for N>256)
//   - Supports both dense MUL_MAT (3D grid_z) and MUL_MAT_ID (is_id=true)
// =============================================================================
inline void append_mul_mat_w32_16b_kernel(std::string & s, const char * name,
                                          bool is_bf16, int rows_per_wg, bool is_id,
                                          bool wg128 = false) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += "\n";
    s += "  .workgroup_id x y z\n";
    s += "  .vgprs 40\n";
    s += "  .sgprs 48\n";
    s += "  .lds 0\n";
    s += is_id ? "  .kernarg_size 80\n" : "  .kernarg_size 64\n";
    s += wg128 ? "  .max_workgroup_size 128\n" : "  .max_workgroup_size 32\n";
    s += is_id ? "  .arg by_value 0 80\n" : "  .arg by_value 0 64\n";

    if (is_id) {
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2                 ; r0 = wg_x * 4
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(no_xslot
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
)ASM" + pfx + R"ASM(no_xslot:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36
  s_add_u32    s38, s28, 2
  s_min_u32    s38, s38, s36
  s_add_u32    s39, s28, 3
  s_min_u32    s39, s39, s36

  s_mul_i32    s32, s37, s20
  s_mul_hi_u32 s33, s37, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s38, s20
  s_mul_hi_u32 s33, s38, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s39, s20
  s_mul_hi_u32 s33, s39, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    } else {
        s += R"ASM(
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no_z
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z_div_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
)ASM" + pfx + R"ASM(z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 )ASM" + pfx + R"ASM(z_div_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch )ASM" + pfx + R"ASM(z_div
)ASM" + pfx + R"ASM(z_div_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM" + pfx + R"ASM(no_z:
)ASM";
        if (rows_per_wg == 1) {
            s += "  s_mov_b32    s28, s2\n";
        } else if (wg128) {
            s += "  v_lshrrev_b32_e32 v1, 5, v0\n"
                 "  v_and_b32_e32     v0, 31, v0\n"
                 "  v_readfirstlane_b32 s29, v1\n"
                 "  s_lshl_b32   s28, s2,  4\n"
                 "  s_lshl_b32   s29, s29, 2\n"
                 "  s_add_u32    s28, s28, s29\n";
        } else {
            s += "  s_lshl_b32   s28, s2, 2\n";
        }
        s += R"ASM(  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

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
)ASM";
        if (rows_per_wg == 1) {
            s += R"ASM(  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
        } else {
            s += R"ASM(  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
        }
    }

    // Initialize accumulators
    for (int r = 0; r < rows_per_wg; ++r) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "  v_mov_b32_e32 v%d, 0\n", r + 1);
        s += buf;
    }

    // Loop 1: 256 elements per iteration (32 lanes x 8 elems via global_load_b128)
    s += R"ASM(
  s_and_b32         s18, s16, 0xffffff00  ; K_256 = K & ~255
  s_mov_b32         s19, 0
  v_lshlrev_b32_e32 v5, 5, v0             ; x_off = lane * 32
  v_lshlrev_b32_e32 v6, 4, v0             ; w_off = lane * 16
)ASM" + pfx + R"ASM(v256:
  s_cmp_lt_u32 s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(v64_prep
  global_load_b128 v[8:11],  v5, s[34:35]
  global_load_b128 v[12:15], v5, s[34:35] offset:16
)ASM";
    for (int r = 0; r < rows_per_wg; ++r) {
        char lbuf[128];
        std::snprintf(lbuf, sizeof(lbuf),
            "  global_load_b128 v[%d:%d], v6, s[%d:%d]\n",
            16 + r * 4, 19 + r * 4, 8 + r * 2, 9 + r * 2);
        s += lbuf;
    }
    for (int r = 0; r < rows_per_wg; ++r) {
        char wbuf[64];
        std::snprintf(wbuf, sizeof(wbuf), "  s_waitcnt vmcnt(%d)\n", rows_per_wg - 1 - r);
        s += wbuf;
        for (int p = 0; p < 4; ++p) {
            int wv = 16 + r * 4 + p;
            int xv0 = 8 + p * 2;
            int xv1 = 9 + p * 2;
            char fbuf[512];
            if (is_bf16) {
                std::snprintf(fbuf, sizeof(fbuf),
                    "  v_and_b32_e32     v33, 0xffff0000, v%d\n"
                    "  v_lshlrev_b32_e32 v32, 16, v%d\n"
                    "  v_fmac_f32_e32    v%d, v32, v%d\n"
                    "  v_fmac_f32_e32    v%d, v33, v%d\n",
                    wv, wv, r + 1, xv0, r + 1, xv1);
            } else {
                std::snprintf(fbuf, sizeof(fbuf),
                    "  v_lshrrev_b32_e32 v33, 16, v%d\n"
                    "  v_cvt_f32_f16_e32 v32, v%d\n"
                    "  v_cvt_f32_f16_e32 v33, v33\n"
                    "  v_fmac_f32_e32    v%d, v32, v%d\n"
                    "  v_fmac_f32_e32    v%d, v33, v%d\n",
                    wv, wv, r + 1, xv0, r + 1, xv1);
            }
            s += fbuf;
        }
    }
    s += R"ASM(  v_add_nc_u32_e32 v5, 1024, v5
  v_add_nc_u32_e32 v6, 512,  v6
  s_add_u32        s19, s19, 256
  s_branch )ASM" + pfx + R"ASM(v256

)ASM" + pfx + R"ASM(v64_prep:
  s_and_b32         s18, s16, 0xffffffc0  ; K_64 = K & ~63
  v_lshlrev_b32_e32 v7, 1, v0             ; lane * 2
  v_add_nc_u32_e32  v7, s19, v7           ; k = s19 + lane * 2
  v_lshlrev_b32_e32 v5, 2, v7             ; x_off = k * 4
  v_lshlrev_b32_e32 v6, 1, v7             ; w_off = k * 2
)ASM" + pfx + R"ASM(v64:
  s_cmp_lt_u32 s19, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(tail_prep
  global_load_b64 v[8:9], v5, s[34:35]
)ASM";
    for (int r = 0; r < rows_per_wg; ++r) {
        char lbuf[128];
        std::snprintf(lbuf, sizeof(lbuf),
            "  global_load_b32 v%d, v6, s[%d:%d]\n",
            16 + r * 4, 8 + r * 2, 9 + r * 2);
        s += lbuf;
    }
    s += "  s_waitcnt vmcnt(0)\n";
    for (int r = 0; r < rows_per_wg; ++r) {
        int wv = 16 + r * 4;
        char fbuf[512];
        if (is_bf16) {
            std::snprintf(fbuf, sizeof(fbuf),
                "  v_and_b32_e32     v33, 0xffff0000, v%d\n"
                "  v_lshlrev_b32_e32 v32, 16, v%d\n"
                "  v_fmac_f32_e32    v%d, v32, v8\n"
                "  v_fmac_f32_e32    v%d, v33, v9\n",
                wv, wv, r + 1, r + 1);
        } else {
            std::snprintf(fbuf, sizeof(fbuf),
                "  v_lshrrev_b32_e32 v33, 16, v%d\n"
                "  v_cvt_f32_f16_e32 v32, v%d\n"
                "  v_cvt_f32_f16_e32 v33, v33\n"
                "  v_fmac_f32_e32    v%d, v32, v8\n"
                "  v_fmac_f32_e32    v%d, v33, v9\n",
                wv, wv, r + 1, r + 1);
        }
        s += fbuf;
    }
    s += R"ASM(  v_add_nc_u32_e32 v5, 256, v5
  v_add_nc_u32_e32 v6, 128, v6
  s_add_u32        s19, s19, 64
  s_branch )ASM" + pfx + R"ASM(v64

)ASM" + pfx + R"ASM(tail_prep:
  v_add_nc_u32_e32 v7, s19, v0            ; k = s19 + lane
)ASM" + pfx + R"ASM(tloop:
  s_cmp_lt_u32 s19, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  v_cmp_gt_u32_e32 vcc_lo, s16, v7
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(tnext
  v_lshlrev_b32_e32 v5, 2, v7
  v_lshlrev_b32_e32 v6, 1, v7
  global_load_b32 v8, v5, s[34:35]
)ASM";
    for (int r = 0; r < rows_per_wg; ++r) {
        char lbuf[128];
        std::snprintf(lbuf, sizeof(lbuf),
            "  global_load_u16 v%d, v6, s[%d:%d]\n",
            16 + r * 4, 8 + r * 2, 9 + r * 2);
        s += lbuf;
    }
    s += "  s_waitcnt vmcnt(0)\n";
    for (int r = 0; r < rows_per_wg; ++r) {
        int wv = 16 + r * 4;
        char fbuf[256];
        if (is_bf16) {
            std::snprintf(fbuf, sizeof(fbuf),
                "  v_lshlrev_b32_e32 v%d, 16, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v8\n",
                wv, wv, r + 1, wv);
        } else {
            std::snprintf(fbuf, sizeof(fbuf),
                "  v_cvt_f32_f16_e32 v%d, v%d\n"
                "  v_fmac_f32_e32    v%d, v%d, v8\n",
                wv, wv, r + 1, wv);
        }
        s += fbuf;
    }
    s += pfx + R"ASM(tnext:
  s_mov_b32        exec_lo, s24
  v_add_nc_u32_e32 v7, 32, v7
  s_add_u32        s19, s19, 32
  s_branch )ASM" + pfx + R"ASM(tloop

)ASM" + pfx + R"ASM(reduce:
)ASM";
    if (rows_per_wg == 1) {
        static const char * kSw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
        for (int step = 0; step < 5; ++step) {
            s += "  ds_swizzle_b32 v32, v1 offset:"; s += kSw[step]; s += "\n";
            s += "  s_waitcnt lgkmcnt(0)\n";
            s += "  v_add_f32_e32 v1, v1, v32\n";
        }
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v5, 0
  global_store_b32 v5, v1, s[30:31]
  s_endpgm
)ASM";
    } else {
        append_swizzle_reduce4(s);
        s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v5, 0
  global_store_b32 v5, v1, s[30:31]
  s_add_u32 s25, s28, 1
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  global_store_b32 v5, v2, s[30:31] offset:4
  s_add_u32 s25, s28, 2
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  global_store_b32 v5, v3, s[30:31] offset:8
  s_add_u32 s25, s28, 3
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  global_store_b32 v5, v4, s[30:31] offset:12
  s_endpgm
)ASM";
        if (is_id) {
            s += pfx + R"ASM(zero_out:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v1, 0
  global_store_b32 v5, v1, s[30:31]
  s_add_u32 s25, s28, 1
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  global_store_b32 v5, v1, s[30:31] offset:4
  s_add_u32 s25, s28, 2
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  global_store_b32 v5, v1, s[30:31] offset:8
  s_add_u32 s25, s28, 3
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  global_store_b32 v5, v1, s[30:31] offset:12
  s_endpgm
)ASM";
        }
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

// =============================================================================
// mul_mat_id_wmma_{bf16,f16}: GFX11 WMMA 64x16x16 MoE expert-batched GEMM
//   Uses moe_plan_t16 (up to 16 token/slot pairs per task, 72 B/task).
//   Grid: { ceil(N/64), 1, max_tasks }, WG: { 128, 1, 1 }, LDS: 4096 B
//   LDS layout (48 B/row for bank-conflict-free ds_load_b128):
//     0..3071:    sh_W[64][24]  (16-bit W tile, 64 rows x 16 K)
//     3072..3839: sh_X[16][24]  (16-bit X tile, 16 tokens x 16 K)
//     3840..3903: sh_pairs[16]  (uint32 packed (tok << 8) | slot)
//   4 waves (tid>>5 = 0..3): wave w owns rows [w*16..w*16+15] x 16 tokens -> v[0:7]
//   Requires (K % 16 == 0).
// =============================================================================
inline void append_mul_mat_id_wmma_kernel(std::string & s, const char * name, mm_kind_t kind) {
    const std::string pfx = std::string(".L") + name + "_";
    const bool is_bf16 = (kind == MM_BF16);
    const char * wmma_op = is_bf16 ? "v_wmma_f32_16x16x16_bf16" : "v_wmma_f32_16x16x16_f16";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 56
  .sgprs 48
  .lds 4096
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v55, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; plan_va (ids_va), dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; task_base = plan_va + task_id * 72 -> s[12:13]
  s_mul_i32    s31, s4, 72
  s_mul_hi_u32 s32, s4, 72
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b64   s[28:29], s[12:13], 0x0    ; s28 = expert, s29 = cnt (0..16)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; Cache sh_pairs[0..cnt-1] into LDS 3840..3903 (threads 0..15)
  v_cmp_gt_u32_e32 vcc_lo, s29, v55
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(pairs_done
  v_lshlrev_b32_e32 v40, 2, v55
  v_add_nc_u32_e32  v41, 8, v40
  global_load_b32   v42, v41, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v40, v42 offset:3840
)ASM" + pfx + R"ASM(pairs_done:
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Invalid expert -> zero dst and exit
  s_cmp_ge_u32 s28, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero_out

  ; src0_exp = src0 + expert * nb02 -> s[8:9]
  s_mul_i32    s31, s28, s21
  s_mul_hi_u32 s32, s28, s21
  s_add_u32    s8,  s8,  s31
  s_addc_u32   s9,  s9,  s32

  ; Zero accumulators v[0:7]
  v_mov_b32_e32 v0, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0

  ; W loader mapping: 128 threads = 64 rows x 2 halves (8 elems/thread)
  v_lshrrev_b32_e32 v40, 1, v55           ; load_row (0..63)
  v_and_b32_e32     v41, 1, v55           ; load_half (0..1)
  v_lshlrev_b32_e32 v54, 3, v41           ; load_k8 (0 or 8)
  v_add_nc_u32_e32  v46, s34, v40         ; n_global = n_base + load_row

  ; w_row_ptr = src0_exp + n_global * nb01 -> v[42:43]
  v_mul_lo_u32      v51, v46, s20
  v_mul_hi_u32      v52, v46, s20
  v_add_co_u32      v42, vcc_lo, s8, v51
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v52, vcc_lo

  ; lds_w_wr = load_row * 48 + load_half * 16 -> v47
  v_mul_lo_u32      v47, v40, 48
  v_lshlrev_b32_e32 v51, 4, v41
  v_add_nc_u32_e32  v47, v47, v51
  v_add_nc_u32_e32  v48, 3072, v47        ; lds_x_wr (valid for tid < 32, load_row = x_t 0..15)

  ; Precompute x_row_ptr -> v[44:45] for tid < 32 and load_row < cnt
  v_mov_b32_e32     v44, s10
  v_mov_b32_e32     v45, s11
  v_cmp_gt_u32_e32  vcc_lo, s29, v40      ; load_row < cnt (implies tid < 32 since cnt <= 16)
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(xptr_done
  v_lshlrev_b32_e32 v51, 2, v40
  ds_load_b32       v51, v51 offset:3840  ; pair = (tok << 8) | slot
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v52, 8, v51           ; tok
  v_and_b32_e32     v53, 255, v51         ; slot
  v_mul_lo_u32      v51, v52, s23         ; tok * nb12
  v_mul_hi_u32      v52, v52, s23
  v_add_co_u32      v44, vcc_lo, v44, v51
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v52, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(xptr_done
  v_mul_lo_u32      v51, v53, s22         ; slot * nb11
  v_mul_hi_u32      v52, v53, s22
  v_add_co_u32      v44, vcc_lo, v44, v51
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v52, vcc_lo
)ASM" + pfx + R"ASM(xptr_done:
  s_mov_b32 exec_lo, s35

  ; Wave WMMA read offsets: wave = tid >> 5 (0..3), col = tid & 15
  v_and_b32_e32     v51, 15, v55          ; col (0..15)
  v_lshrrev_b32_e32 v52, 5,  v55          ; wave (0..3)
  v_lshlrev_b32_e32 v52, 4,  v52          ; wave * 16
  v_add_nc_u32_e32  v52, v52, v51         ; wave*16 + col
  v_mul_lo_u32      v49, v52, 48          ; w_rd
  v_mul_lo_u32      v50, v51, 48
  v_add_nc_u32_e32  v50, 3072, v50        ; x_rd

  s_mov_b32 s32, 0                        ; k0 = 0
)ASM" + pfx + R"ASM(kloop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(store

  v_add_nc_u32_e32 v53, s32, v54          ; k_elem = k0 + load_k8

  ; Load W (8 elems = 16 bytes -> v[32:35])
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_cmp_gt_u32_e32 vcc_lo, s17, v46       ; n_global < N
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(w_done
)ASM";
    if (kind == MM_Q8_0) {
        s += R"ASM(  s_lshr_b32        s37, s32, 5           ; blk = k0 >> 5
  s_mul_i32         s37, s37, 34          ; blk_off = blk * 34
  s_and_b32         s38, s32, 16          ; 0 or 16
  s_add_u32         s38, s38, 2
  s_add_u32         s38, s37, s38         ; blk_off + 2 + (k0 & 16)
  v_add_co_u32      v51, vcc_lo, v42, s37
  v_add_co_ci_u32_e32 v52, vcc_lo, 0, v43, vcc_lo
  global_load_u16   v16, v[51:52], off    ; d (f16)
  v_add_nc_u32_e32  v24, s38, v54         ; q_off = blk_off + 2 + (k0&16) + load_k8
  v_add_co_u32      v51, vcc_lo, v42, v24
  v_add_co_ci_u32_e32 v52, vcc_lo, 0, v43, vcc_lo
  global_load_b64   v[17:18], v[51:52], off ; 8 int8s
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v16, v16
  v_bfe_i32         v19, v17, 0,  8
  v_bfe_i32         v20, v17, 8,  8
  v_bfe_i32         v21, v17, 16, 8
  v_bfe_i32         v22, v17, 24, 8
  v_cvt_f32_i32_e32 v19, v19
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v19, v19, v16
  v_mul_f32_e32     v20, v20, v16
  v_mul_f32_e32     v21, v21, v16
  v_mul_f32_e32     v22, v22, v16
  v_cvt_pkrtz_f16_f32_e32 v32, v19, v20
  v_cvt_pkrtz_f16_f32_e32 v33, v21, v22
  v_bfe_i32         v19, v18, 0,  8
  v_bfe_i32         v20, v18, 8,  8
  v_bfe_i32         v21, v18, 16, 8
  v_bfe_i32         v22, v18, 24, 8
  v_cvt_f32_i32_e32 v19, v19
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_mul_f32_e32     v19, v19, v16
  v_mul_f32_e32     v20, v20, v16
  v_mul_f32_e32     v21, v21, v16
  v_mul_f32_e32     v22, v22, v16
  v_cvt_pkrtz_f16_f32_e32 v34, v19, v20
  v_cvt_pkrtz_f16_f32_e32 v35, v21, v22
)ASM";
    } else {
        s += R"ASM(  v_lshlrev_b32_e32 v51, 1, v53
  v_add_co_u32      v51, vcc_lo, v42, v51
  v_add_co_ci_u32_e32 v52, vcc_lo, 0, v43, vcc_lo
  global_load_b128  v[32:35], v[51:52], off
)ASM";
    }
    s += pfx + R"ASM(w_done:
  s_mov_b32 exec_lo, s35

  ; Load X (8 floats -> 4 packed 16-bit in v[36:39], only for load_row < cnt)
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_cmp_gt_u32_e32 vcc_lo, s29, v40       ; load_row < cnt (only wave 0!)
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(x_done
  v_lshlrev_b32_e32 v51, 2, v53
  v_add_co_u32      v51, vcc_lo, v44, v51
  v_add_co_ci_u32_e32 v52, vcc_lo, 0, v45, vcc_lo
  global_load_b128  v[16:19], v[51:52], off
  global_load_b128  v[20:23], v[51:52], off offset:16
  s_waitcnt vmcnt(0)
)ASM";
    if (is_bf16) {
        for (int p = 0; p < 4; ++p) {
            int va = 16 + p * 2, vb = va + 1, vd = 36 + p;
            char bbuf[512];
            std::snprintf(bbuf, sizeof(bbuf),
                "  v_bfe_u32         v51, v%d, 16, 1\n"
                "  v_add_nc_u32_e32  v51, 0x7fff, v51\n"
                "  v_add_nc_u32_e32  v51, v%d, v51\n"
                "  v_lshrrev_b32_e32 v51, 16, v51\n"
                "  v_bfe_u32         v52, v%d, 16, 1\n"
                "  v_add_nc_u32_e32  v52, 0x7fff, v52\n"
                "  v_add_nc_u32_e32  v52, v%d, v52\n"
                "  v_and_b32_e32     v52, 0xffff0000, v52\n"
                "  v_or_b32_e32      v%d, v51, v52\n",
                va, va, vb, vb, vd);
            s += bbuf;
        }
    } else {
        s += R"ASM(  v_cvt_pkrtz_f16_f32_e32 v36, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v37, v18, v19
  v_cvt_pkrtz_f16_f32_e32 v38, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v39, v22, v23
)ASM";
    }
    s += pfx + R"ASM(x_done:
  s_mov_b32 exec_lo, s35
  s_waitcnt vmcnt(0)

  ds_store_b128 v47, v[32:35]
  v_cmp_gt_u32_e32 vcc_lo, 32, v55
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b128 v48, v[36:39]
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Load W (v[16:23]) and X (v[24:31]) for this wave's 16x16x16 WMMA!
  ds_load_b128 v[16:19], v49 offset:0
  ds_load_b128 v[20:23], v49 offset:16
  ds_load_b128 v[24:27], v50 offset:0
  ds_load_b128 v[28:31], v50 offset:16
  s_waitcnt lgkmcnt(0)
  )ASM" + std::string(wmma_op) + R"ASM( v[0:7], v[24:31], v[16:23], v[0:7]

  s_barrier
  s_add_u32 s32, s32, 16
  s_branch )ASM" + pfx + R"ASM(kloop

)ASM" + pfx + R"ASM(store:
  ; Lane mapping: n_out = n_base + wave*16 + (tid&15), t = 2*r + ((tid>>4)&1)
  v_and_b32_e32     v40, 15, v55
  v_lshrrev_b32_e32 v41, 5,  v55
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s34, v40         ; n_out
  v_bfe_u32         v41, v55, 4, 1        ; half (0 or 1)

  v_cmp_gt_u32_e32 vcc_lo, s17, v40       ; n_out < N
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_lshlrev_b32_e32 v42, 2, v40           ; n_out * 4
)ASM";
    for (int r = 0; r < 8; ++r) {
        char sbuf[1024];
        std::snprintf(sbuf, sizeof(sbuf),
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
            "  s_and_saveexec_b32 s36, vcc_lo\n"
            "  s_cbranch_execz %sst_sk_%d\n"
            "  v_lshlrev_b32_e32 v44, 2, v43\n"
            "  ds_load_b32      v44, v44 offset:3840\n"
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
            "%sst_sk_%d:\n"
            "  s_mov_b32 exec_lo, s36\n",
            r * 2, pfx.c_str(), r, r, pfx.c_str(), r);
        s += sbuf;
    }
    s += R"ASM(  s_endpgm

)ASM" + pfx + R"ASM(zero_out:
  ; Invalid expert: threads 0..63 zero dst[n_base+tid, slot, tok] for t=0..cnt-1
  v_cmp_gt_u32_e32 vcc_lo, 64, v55
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_add_nc_u32_e32 v40, s34, v55          ; n_out
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s32, 0
)ASM" + pfx + R"ASM(zloop:
  s_cmp_lt_u32 s32, s29
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s33, s32, 2
  v_mov_b32_e32 v44, s33
  ds_load_b32  v44, v44 offset:3840
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s32, s32, 1
  s_branch )ASM" + pfx + R"ASM(zloop

)ASM" + pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// =============================================================================
// mul_mat_id_wmma_q8_0_t32: Coalesced BK=64 GFX11 WMMA 64x32x64 Q8_0 MoE GEMM!
//   Uses moe_plan_t32 (up to 32 pairs/task, 136 B/task), 128 threads (4 waves),
//   14,080 B LDS (4 WGs/CU):
//     0..9215:     sh_W[64][72]   (64 FP16s/row, stride 144 B = 16B aligned)
//     9216..13823: sh_X[32][72]   (64 FP16s/tok, stride 144 B = 16B aligned)
//     13824..13951: sh_pairs[32]  (packed (tok<<8)|slot)
//   BK = 64 (2 full Q8_0 blocks per K-step!):
//     - 16 rows x 8 lanes/row (4 pipelined passes = 64 rows): 8 contiguous lanes read
//       68 contiguous bytes per row (100% coalesced cache line!) via u16 + b64!
//     - 16 tokens x 8 lanes/tok (2 passes = 32 tokens): 2x b128 = 256 contiguous B/tok!
//     - 8x v_wmma_f32_16x16x16_f16 per barrier pair!
//   Works for ANY (K % 32 == 0).
// =============================================================================
inline void append_mul_mat_id_wmma_q8_0_t32(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wmma_q8_0_t32
  .workgroup_id x y z
  .vgprs 64
  .sgprs 48
  .lds 14080
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v63, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; plan32_va, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (elems), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 .Lq8t32_exit

  ; task_base = plan32_va + wg_z * 136 -> s[12:13]
  s_mul_i32    s31, s4, 136
  s_mul_hi_u32 s32, s4, 136
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b64   s[28:29], s[12:13], 0x0    ; s28 = expert, s29 = cnt (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lq8t32_exit

  ; Cache sh_pairs[0..cnt-1] into LDS 13824..13951 (threads 0..31)
  v_cmp_gt_u32_e32 vcc_lo, s29, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq8t32_pairs_done
  v_lshlrev_b32_e32 v40, 2, v63
  v_add_nc_u32_e32  v41, 8, v40
  global_load_b32   v42, v41, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v40, v42 offset:13824
.Lq8t32_pairs_done:
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_lshr_b32   s37, s19, 31               ; skip_zero flag
  s_and_b32    s19, s19, 0x7fffffff       ; real n_x
  s_cmp_ge_u32 s28, s18
  s_cbranch_scc0 .Lq8t32_eok
  s_cmp_eq_u32 s37, 0
  s_cbranch_scc1 .Lq8t32_zero
  s_branch .Lq8t32_exit
.Lq8t32_eok:

  ; src0_exp = src0 + expert * nb02 -> s[8:9]
  s_mul_i32    s31, s28, s21
  s_mul_hi_u32 s32, s28, s21
  s_add_u32    s8,  s8,  s31
  s_addc_u32   s9,  s9,  s32

  ; Zero 16 accumulators v[0:15]
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced 16 rows x 8 lanes/row loader setup (BK=64 = 2 Q8_0 blocks!)
  v_lshrrev_b32_e32 v40, 3, v63           ; load_row (0..15)
  v_and_b32_e32     v41, 7, v63           ; load_k8  (0..7)
  v_lshrrev_b32_e32 v48, 2, v41           ; blk_sel (0 or 1)
  v_mul_lo_u32      v55, v48, 34          ; blk_sel * 34
  v_and_b32_e32     v48, 3, v41           ; sub (0..3 -> 8 int8s/lane!)
  v_lshlrev_b32_e32 v48, 3, v48
  v_add_nc_u32_e32  v48, 2, v48           ; w_q_rel = 2 + sub*8 (2, 10, 18, 26)
  v_add_nc_u32_e32  v53, s34, v40         ; n_global0 = n_base + load_row

  ; w_base_ptr = src0_exp + n_global0 * nb01 + blk_sel * 34 -> v[42:43]
  v_mul_lo_u32      v56, v53, s20
  v_mul_hi_u32      v57, v53, s20
  v_add_co_u32      v42, vcc_lo, s8, v56
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v57, vcc_lo
  v_add_co_u32      v42, vcc_lo, v42, v55
  v_add_co_ci_u32_e32 v43, vcc_lo, 0, v43, vcc_lo

  ; s[30:31] = 16 * nb01 (64-bit stride between row passes!)
  s_mul_i32    s30, s20, 16
  s_mul_hi_u32 s31, s20, 16

  ; lds_w_wr = load_row * 144 + load_k8 * 16 -> v49 (passes use offset 0, 2304, 4608, 6912)
  v_mul_lo_u32      v49, v40, 144
  v_lshlrev_b32_e32 v55, 4,   v41
  v_add_nc_u32_e32  v49, v49, v55
  ; lds_x_wr = 9216 + lds_w_wr -> v50 (pass 0 = offset:0, pass 1 = offset:2304)
  v_add_nc_u32_e32  v50, 9216, v49
  ; x_k8_bytes = (load_k8 * 8) * 4 = load_k8 << 5 -> v54
  v_lshlrev_b32_e32 v54, 5, v41

  ; Precompute x0_ptr (t = load_row, 0..15) in v[44:45] and x1_ptr (t = load_row+16, 16..31) in v[46:47]
  v_mov_b32_e32 v44, s10
  v_mov_b32_e32 v45, s11
  v_cmp_gt_u32_e32 vcc_lo, s29, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq8t32_x0p_dn
  v_lshlrev_b32_e32 v55, 2, v40
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v57, 255, v55
  v_mul_lo_u32      v58, v56, s23
  v_mul_hi_u32      v59, v56, s23
  v_add_co_u32      v44, vcc_lo, v44, v58
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v59, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lq8t32_x0p_dn
  v_mul_lo_u32      v58, v57, s22
  v_mul_hi_u32      v59, v57, s22
  v_add_co_u32      v44, vcc_lo, v44, v58
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v59, vcc_lo
.Lq8t32_x0p_dn:
  s_mov_b32 exec_lo, s35

  v_mov_b32_e32 v46, s10
  v_mov_b32_e32 v47, s11
  v_add_nc_u32_e32 v55, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s29, v55
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq8t32_x1p_dn
  v_lshlrev_b32_e32 v55, 2, v55
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v57, 255, v55
  v_mul_lo_u32      v58, v56, s23
  v_mul_hi_u32      v59, v56, s23
  v_add_co_u32      v46, vcc_lo, v46, v58
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v59, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lq8t32_x1p_dn
  v_mul_lo_u32      v58, v57, s22
  v_mul_hi_u32      v59, v57, s22
  v_add_co_u32      v46, vcc_lo, v46, v58
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v59, vcc_lo
.Lq8t32_x1p_dn:
  s_mov_b32 exec_lo, s35

  ; Wave WMMA read offsets: wave = tid >> 5 (0..3), col = tid & 15
  v_and_b32_e32     v55, 15, v63
  v_lshrrev_b32_e32 v56, 5,  v63
  v_lshlrev_b32_e32 v56, 4,  v56
  v_add_nc_u32_e32  v56, v56, v55
  v_mul_lo_u32      v51, v56, 144         ; w_rd
  v_mul_lo_u32      v52, v55, 144
  v_add_nc_u32_e32  v52, 9216, v52        ; x0_rd (x1_rd is +2304!)
)ASM";
    if (is_gfx12) {
        s += R"ASM(  v_bfe_u32         v55, v63, 4, 1
  v_lshlrev_b32_e32 v55, 4,   v55
  v_add_nc_u32_e32  v51, v51, v55
  v_add_nc_u32_e32  v52, v52, v55
)ASM";
    }
    s += R"ASM(
  s_mov_b32 s32, 0                        ; k0 = 0, 64, 128, ...
  s_mov_b32 s33, 0                        ; blk_off = 0, 68, 136, ...
.Lq8t32_kloop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lq8t32_store

  ; k_ok mask: (k0 + load_k8*8) < K -> s36 (handles K % 64 == 32 cleanly!)
  v_lshlrev_b32_e32 v55, 3, v41
  v_add_nc_u32_e32  v55, s32, v55
  v_cmp_gt_u32_e32  vcc_lo, s16, v55
  s_mov_b32         s36, vcc_lo

  ; Issue ALL 4 W row-passes (16 rows each, 100% coalesced!) + X pass 0 concurrently!
  v_add_co_u32      v59, vcc_lo, v42, s33
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v43, vcc_lo ; cur w_ptr for pass 0
)ASM";
    for (int p = 0; p < 4; ++p) {
        char wp[1024];
        std::snprintf(wp, sizeof(wp),
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v61, %d, v53\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v61\n"
            "  s_and_b32        s37, s36, vcc_lo\n"
            "  s_and_saveexec_b32 s35, s37\n"
            "  s_cbranch_execz .Lq8t32_wp%d\n"
            "  global_load_u16  v%d, v[59:60], off\n"
            "  v_add_co_u32      v61, vcc_lo, v59, v48\n"
            "  v_add_co_ci_u32_e32 v62, vcc_lo, 0, v60, vcc_lo\n"
            "  global_load_b64  v[%d:%d], v[61:62], off\n"
            ".Lq8t32_wp%d:\n"
            "  s_mov_b32 exec_lo, s35\n"
            "%s",
            55 + p, 16 + p * 2, 17 + p * 2, p * 16, p,
            55 + p, 16 + p * 2, 17 + p * 2, p,
            (p < 3) ? "  v_add_co_u32 v59, vcc_lo, s30, v59\n  v_add_co_ci_u32_e32 v60, vcc_lo, s31, v60, vcc_lo\n" : "");
        s += wp;
    }
    s += R"ASM(
  ; Issue X pass 0 (tokens 0..15) while W loads are in flight!
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  s_lshl_b32        s38, s32, 2           ; k0 * 4 bytes
  v_add_nc_u32_e32  v61, s38, v54         ; (k0 + load_k8*8) * 4 bytes
  v_cmp_gt_u32_e32  vcc_lo, s29, v40      ; load_row < cnt
  s_and_b32         s37, s36, vcc_lo
  s_and_saveexec_b32 s35, s37
  s_cbranch_execz .Lq8t32_x0_dn
  v_add_co_u32      v59, vcc_lo, v44, v61
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v45, vcc_lo
  global_load_b128  v[24:27], v[59:60], off
  global_load_b128  v[28:31], v[59:60], off offset:16
.Lq8t32_x0_dn:
  s_mov_b32 exec_lo, s35

  s_waitcnt vmcnt(0)

  ; Dequant & store all 4 W row-passes -> sh_W (4 packed F16s/lane/pass via ds_store_b128!)
)ASM";
    for (int p = 0; p < 4; ++p) {
        char dq[2048];
        int vd = 55 + p, vq0 = 16 + p * 2, vq1 = 17 + p * 2;
        std::snprintf(dq, sizeof(dq),
            "  v_cvt_f32_f16_e32 v59, v%d\n"
            "  v_bfe_i32 v60, v%d, 0,  8\n  v_cvt_f32_i32_e32 v60, v60\n  v_mul_f32_e32 v60, v60, v59\n"
            "  v_bfe_i32 v62, v%d, 8,  8\n  v_cvt_f32_i32_e32 v62, v62\n  v_mul_f32_e32 v62, v62, v59\n"
            "  v_cvt_pkrtz_f16_f32_e32 v32, v60, v62\n"
            "  v_bfe_i32 v60, v%d, 16, 8\n  v_cvt_f32_i32_e32 v60, v60\n  v_mul_f32_e32 v60, v60, v59\n"
            "  v_bfe_i32 v62, v%d, 24, 8\n  v_cvt_f32_i32_e32 v62, v62\n  v_mul_f32_e32 v62, v62, v59\n"
            "  v_cvt_pkrtz_f16_f32_e32 v33, v60, v62\n"
            "  v_bfe_i32 v60, v%d, 0,  8\n  v_cvt_f32_i32_e32 v60, v60\n  v_mul_f32_e32 v60, v60, v59\n"
            "  v_bfe_i32 v62, v%d, 8,  8\n  v_cvt_f32_i32_e32 v62, v62\n  v_mul_f32_e32 v62, v62, v59\n"
            "  v_cvt_pkrtz_f16_f32_e32 v34, v60, v62\n"
            "  v_bfe_i32 v60, v%d, 16, 8\n  v_cvt_f32_i32_e32 v60, v60\n  v_mul_f32_e32 v60, v60, v59\n"
            "  v_bfe_i32 v62, v%d, 24, 8\n  v_cvt_f32_i32_e32 v62, v62\n  v_mul_f32_e32 v62, v62, v59\n"
            "  v_cvt_pkrtz_f16_f32_e32 v35, v60, v62\n"
            "  ds_store_b128 v49, v[32:35] offset:%d\n",
            vd, vq0, vq0, vq0, vq0, vq1, vq1, vq1, vq1, p * 2304);
        s += dq;
    }
    s += R"ASM(
  ; Pack & store X pass 0 while issuing X pass 1 (if cnt > 16)!
  v_cvt_pkrtz_f16_f32_e32 v32, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v33, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v34, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v35, v30, v31
  ds_store_b128 v50, v[32:35] offset:0

  s_cmp_gt_u32 s29, 16
  s_cbranch_scc0 .Lq8t32_x1_skip
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_add_nc_u32_e32 v59, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s29, v59
  s_and_b32        s37, s36, vcc_lo
  s_and_saveexec_b32 s35, s37
  s_cbranch_execz .Lq8t32_x1_ld_dn
  v_add_co_u32      v59, vcc_lo, v46, v61
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v47, vcc_lo
  global_load_b128  v[24:27], v[59:60], off
  global_load_b128  v[28:31], v[59:60], off offset:16
  s_waitcnt vmcnt(0)
.Lq8t32_x1_ld_dn:
  s_mov_b32 exec_lo, s35
  v_cvt_pkrtz_f16_f32_e32 v32, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v33, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v34, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v35, v30, v31
  ds_store_b128 v50, v[32:35] offset:2304
.Lq8t32_x1_skip:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; --- 8x v_wmma_f32_16x16x16_f16 across kk = 0, 16, 32, 48! ---
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        int off = kk * 32;
        char wbuf[768];
        if (is_gfx12) {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lq8t32_kk%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:27], v[16:19], v[8:15]\n"
                ".Lq8t32_kk%d:\n",
                off, off, kk, 2304 + off, kk);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[20:23], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lq8t32_kk%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:31], v[16:23], v[8:15]\n"
                ".Lq8t32_kk%d:\n",
                off, off + 16, off, off + 16, kk, 2304 + off, 2304 + off + 16, kk);
        }
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s32, s32, 64
  s_add_u32 s33, s33, 68
  s_branch .Lq8t32_kloop

.Lq8t32_store:
  v_and_b32_e32     v40, 15, v63
  v_lshrrev_b32_e32 v41, 5,  v63
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s34, v40         ; n_out
  v_bfe_u32         v41, v63, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq8t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int r = 0; r < 16; ++r) {
        char sbuf[1024];
        const int t_off = is_gfx12 ? ((r < 8) ? r : (r + 8)) : (r * 2);
        std::snprintf(sbuf, sizeof(sbuf),
            "%s"
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
            "  s_and_saveexec_b32 s36, vcc_lo\n"
            "  s_cbranch_execz .Lq8t32_sk_%d\n"
            "  v_lshlrev_b32_e32 v44, 2, v43\n"
            "  ds_load_b32      v44, v44 offset:13824\n"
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
            ".Lq8t32_sk_%d:\n"
            "  s_mov_b32 exec_lo, s36\n",
            (r == 8) ? "  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 .Lq8t32_exit\n" : "",
            t_off, r, r, r);
        s += sbuf;
    }
    s += R"ASM(  s_endpgm

.Lq8t32_zero:
  v_cmp_gt_u32_e32 vcc_lo, 64, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq8t32_exit
  v_add_nc_u32_e32 v40, s34, v63
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lq8t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s32, 0
.Lq8t32_zloop:
  s_cmp_lt_u32 s32, s29
  s_cbranch_scc0 .Lq8t32_exit
  s_lshl_b32    s33, s32, 2
  v_mov_b32_e32 v44, s33
  ds_load_b32   v44, v44 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s32, s32, 1
  s_branch .Lq8t32_zloop

.Lq8t32_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_w32_mxfp4: Fast Wave32 16-row/WG MXFP4 MoE decode kernel!
//   grid = { ceil(N/16), n_used, n_tok }, wg = { 128, 1, 1 } (4 waves x 4 rows/wave)
//   64 B LDS holds 16-entry FP32 E2M1 LUT (1-inst ds_load_b32 per weight!).
//   Supports skip_zero (n_x bit 31) and scalar per-wave row pointers (0 VALU addr).
// =============================================================================
inline void append_mul_mat_id_w32_mxfp4(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_mxfp4
  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 64
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blks, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshr_b32   s28, s19, 31               ; skip_zero flag
  s_and_b32    s19, s19, 0x7fffffff       ; real n_x

  ; Load expert = *(int32_t*)(ids + tok*ids_nb1 + slot*ids_nb0) -> s29
  s_mul_i32    s30, s4, s25
  s_mul_hi_u32 s31, s4, s25
  s_add_u32    s12, s12, s30
  s_addc_u32   s13, s13, s31
  s_mul_i32    s30, s3, s24
  s_mul_hi_u32 s31, s3, s24
  s_add_u32    s12, s12, s30
  s_addc_u32   s13, s13, s31
  s_load_b32   s29, s[12:13], 0x0
  s_waitcnt lgkmcnt(0)

  ; Advance dst by tok*dst_nb2 + slot*dst_nb1 -> s[14:15]
  s_mul_i32    s30, s4, s27
  s_mul_hi_u32 s31, s4, s27
  s_add_u32    s14, s14, s30
  s_addc_u32   s15, s15, s31
  s_mul_i32    s30, s3, s26
  s_mul_hi_u32 s31, s3, s26
  s_add_u32    s14, s14, s30
  s_addc_u32   s15, s15, s31

  ; Wave row base: r_base = wg_x*16 + wave*4 -> s40 (uniform per wave32!)
  v_lshrrev_b32_e32 v20, 5, v0            ; wave (0..3)
  v_readfirstlane_b32 s40, v20
  s_lshl_b32   s40, s40, 2
  s_lshl_b32   s30, s2,  4
  s_add_u32    s40, s30, s40              ; r_base = wg_x*16 + wave*4

  ; Invalid expert handling
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc0 .Lmxw32_eok
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc0 .Lmxw32_exit
  ; Zero 4 outputs for this wave (lane 0)
  v_and_b32_e32 v21, 31, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v21
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lmxw32_exit
  v_mov_b32_e32 v1, 0
)ASM";
    for (int r = 0; r < 4; ++r) {
        char zb[256];
        std::snprintf(zb, sizeof(zb),
            "  s_add_u32 s42, s40, %d\n"
            "  s_cmp_lt_u32 s42, s17\n"
            "  s_cbranch_scc0 .Lmxw32_exit\n"
            "  s_lshl_b32 s42, s42, 2\n"
            "  v_mov_b32_e32 v2, s42\n"
            "  global_store_b32 v2, v1, s[14:15]\n",
            r);
        s += zb;
    }
    s += R"ASM(  s_branch .Lmxw32_exit

.Lmxw32_eok:
  ; Threads 0..15 init 16-entry FP32 E2M1 LUT at LDS 0..63
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lmxw32_lut_dn
  v_and_b32_e32     v20, 7, v0
  v_lshrrev_b32_e32 v21, 1, v20
  v_and_b32_e32     v22, 1, v20
  v_add_nc_u32_e32  v22, 2, v22
  v_add_nc_u32_e32  v23, -1, v21
  v_lshlrev_b32_e32 v22, v23, v22
  v_cmp_eq_u32_e32  vcc_lo, 0, v21
  v_cndmask_b32_e32 v20, v22, v20, vcc_lo
  v_cvt_f32_u32_e32 v20, v20
  v_and_b32_e32     v21, 8, v0
  v_lshlrev_b32_e32 v21, 28, v21
  v_xor_b32_e32     v20, v21, v20
  v_lshlrev_b32_e32 v21, 2, v0
  ds_store_b32      v21, v20 offset:0
.Lmxw32_lut_dn:
  s_mov_b32 exec_lo, s41
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_ge_u32 s40, s17
  s_cbranch_scc1 .Lmxw32_exit

  ; Advance src0 by expert*nb02 -> s[8:9]
  s_mul_i32    s30, s29, s21
  s_mul_hi_u32 s31, s29, s21
  s_add_u32    s8,  s8,  s30
  s_addc_u32   s9,  s9,  s31

  ; Advance src1 by tok*nb12 + (n_x > 1 ? slot*nb11 : 0) -> s[10:11]
  s_mul_i32    s30, s4, s23
  s_mul_hi_u32 s31, s4, s23
  s_add_u32    s10, s10, s30
  s_addc_u32   s11, s11, s31
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lmxw32_xok
  s_mul_i32    s30, s3, s22
  s_mul_hi_u32 s31, s3, s22
  s_add_u32    s10, s10, s30
  s_addc_u32   s11, s11, s31
.Lmxw32_xok:

  ; Compute 4 per-wave row pointers in s[32:39] (clamped to N-1!)
  s_sub_u32 s43, s17, 1
)ASM";
    for (int r = 0; r < 4; ++r) {
        char rp[256];
        std::snprintf(rp, sizeof(rp),
            "  s_add_u32    s41, s40, %d\n"
            "  s_min_u32    s41, s41, s43\n"
            "  s_mul_i32    s30, s41, s20\n"
            "  s_mul_hi_u32 s31, s41, s20\n"
            "  s_add_u32    s%d, s8,  s30\n"
            "  s_addc_u32   s%d, s9,  s31\n",
            r, 32 + r * 2, 33 + r * 2);
        s += rp;
    }
    s += R"ASM(
  v_and_b32_e32     v26, 31, v0           ; lane (0..31)
  v_and_b32_e32     v28, 15, v26
  v_add_nc_u32_e32  v28, 1,  v28          ; q_off = 1 + (lane & 15)
  v_lshrrev_b32_e32 v29, 4,  v26
  v_lshlrev_b32_e32 v29, 2,  v29          ; nib_shift = (lane >> 4) * 4 (0 or 4)
  v_lshlrev_b32_e32 v30, 2,  v26          ; x_off = lane * 4
  v_mov_b32_e32     v31, 0                ; zero offset for e byte
  v_mov_b32_e32     v1,  0
  v_mov_b32_e32     v2,  0
  v_mov_b32_e32     v3,  0
  v_mov_b32_e32     v4,  0

  s_mov_b32 s41, 0                        ; blk = 0..K_blks-1
.Lmxw32_kloop:
  s_cmp_lt_u32 s41, s16
  s_cbranch_scc0 .Lmxw32_red

  global_load_b32 v13, v30, s[10:11]
  global_load_u8  v5,  v31, s[32:33]
  global_load_u8  v6,  v28, s[32:33]
  global_load_u8  v7,  v31, s[34:35]
  global_load_u8  v8,  v28, s[34:35]
  global_load_u8  v9,  v31, s[36:37]
  global_load_u8  v10, v28, s[36:37]
  global_load_u8  v11, v31, s[38:39]
  global_load_u8  v12, v28, s[38:39]
  s_waitcnt vmcnt(0)

  ; Extract 4 nibbles -> 4 parallel LDS LUT loads!
  v_lshrrev_b32_e32 v6,  v29, v6
  v_and_b32_e32     v6,  15,  v6
  v_lshlrev_b32_e32 v6,  2,   v6
  v_lshrrev_b32_e32 v8,  v29, v8
  v_and_b32_e32     v8,  15,  v8
  v_lshlrev_b32_e32 v8,  2,   v8
  v_lshrrev_b32_e32 v10, v29, v10
  v_and_b32_e32     v10, 15,  v10
  v_lshlrev_b32_e32 v10, 2,   v10
  v_lshrrev_b32_e32 v12, v29, v12
  v_and_b32_e32     v12, 15,  v12
  v_lshlrev_b32_e32 v12, 2,   v12
  ds_load_b32 v6,  v6  offset:0
  ds_load_b32 v8,  v8  offset:0
  ds_load_b32 v10, v10 offset:0
  ds_load_b32 v12, v12 offset:0
)ASM";
    // Overlap e8m0->fp32 scale conversion for all 4 rows while LDS LUT loads are in flight!
    for (int r = 0; r < 4; ++r) {
        const int ve = 5 + r * 2;
        char sc[384];
        std::snprintf(sc, sizeof(sc),
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v%d\n"
            "  v_mov_b32_e32     v14, 0x00200000\n"
            "  v_lshlrev_b32_e32 v14, v%d, v14\n"
            "  v_add_nc_u32_e32  v15, -1, v%d\n"
            "  v_lshlrev_b32_e32 v15, 23, v15\n"
            "  v_cndmask_b32_e32 v%d, v15, v14, vcc_lo\n",
            ve, ve, ve, ve);
        s += sc;
    }
    s += R"ASM(  s_waitcnt lgkmcnt(0)
  v_mul_f32_e32  v6,  v6,  v5
  v_mul_f32_e32  v8,  v8,  v7
  v_mul_f32_e32  v10, v10, v9
  v_mul_f32_e32  v12, v12, v11
  v_fmac_f32_e32 v1,  v6,  v13
  v_fmac_f32_e32 v2,  v8,  v13
  v_fmac_f32_e32 v3,  v10, v13
  v_fmac_f32_e32 v4,  v12, v13

  s_add_u32  s10, s10, 128
  s_addc_u32 s11, s11, 0
  s_add_u32  s32, s32, 17
  s_addc_u32 s33, s33, 0
  s_add_u32  s34, s34, 17
  s_addc_u32 s35, s35, 0
  s_add_u32  s36, s36, 17
  s_addc_u32 s37, s37, 0
  s_add_u32  s38, s38, 17
  s_addc_u32 s39, s39, 0
  s_add_u32  s41, s41, 1
  s_branch .Lmxw32_kloop

.Lmxw32_red:
)ASM";
    static const char * kSwz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        char rb[384];
        std::snprintf(rb, sizeof(rb),
            "  ds_swizzle_b32 v5, v1 offset:%s\n"
            "  ds_swizzle_b32 v6, v2 offset:%s\n"
            "  ds_swizzle_b32 v7, v3 offset:%s\n"
            "  ds_swizzle_b32 v8, v4 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v5\n"
            "  v_add_f32_e32 v2, v2, v6\n"
            "  v_add_f32_e32 v3, v3, v7\n"
            "  v_add_f32_e32 v4, v4, v8\n",
            kSwz[step], kSwz[step], kSwz[step], kSwz[step]);
        s += rb;
    }
    s += R"ASM(
  v_cmp_eq_u32_e32 vcc_lo, 0, v26
  s_and_saveexec_b32 s41, vcc_lo
  s_cbranch_execz .Lmxw32_exit
)ASM";
    for (int r = 0; r < 4; ++r) {
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  s_add_u32 s42, s40, %d\n"
            "  s_cmp_lt_u32 s42, s17\n"
            "  s_cbranch_scc0 .Lmxw32_exit\n"
            "  s_lshl_b32 s42, s42, 2\n"
            "  v_mov_b32_e32 v14, s42\n"
            "  global_store_b32 v14, v%d, s[14:15]\n",
            r, 1 + r);
        s += sb;
    }
    s += R"ASM(.Lmxw32_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_wmma_mxfp4_t32: Coalesced BK=64 GFX11/GFX12 WMMA 64x32x64 MXFP4 GEMM!
//   Supports both MoE (n_expert > 0, uses moe_plan_t32) and Dense (n_expert == 0, n_tok in ids_nb0)!
//   16 rows x 8 lanes/row (2 MXFP4 blocks = 34 B/row), 64 B LDS E2M1 LUT @ 13952!
//   LDS = 14,080 B (4 WGs/CU). Requires K % 32 == 0.
// =============================================================================
inline void append_mul_mat_id_wmma_mxfp4_t32(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wmma_mxfp4_t32
  .workgroup_id x y z
  .vgprs 68
  .sgprs 48
  .lds 14080
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v63, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; plan32_va, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (elems), N, n_expert (0=dense), n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0 (or dense n_tok), ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 .Lmxt32_exit

  ; Dense mode when n_expert == 0 (t_base = wg_z*32, cnt = min(32, ids_nb0 - t_base))
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lmxt32_dense_hdr

  ; MoE: task_base = plan32_va + wg_z * 136 -> s[12:13]
  s_mul_i32    s31, s4, 136
  s_mul_hi_u32 s32, s4, 136
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b64   s[28:29], s[12:13], 0x0    ; s28 = expert, s29 = cnt (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lmxt32_exit

  s_lshr_b32   s37, s19, 31               ; skip_zero flag
  s_and_b32    s19, s19, 0x7fffffff       ; real n_x
  s_cmp_ge_u32 s28, s18
  s_cbranch_scc0 .Lmxt32_load_pairs
  s_cmp_eq_u32 s37, 0
  s_cbranch_scc0 .Lmxt32_exit

.Lmxt32_load_pairs:
  v_cmp_gt_u32_e32 vcc_lo, s29, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lmxt32_pairs_done
  v_lshlrev_b32_e32 v40, 2, v63
  v_add_nc_u32_e32  v41, 8, v40
  global_load_b32   v42, v41, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v40, v42 offset:13824
  s_branch .Lmxt32_pairs_done

.Lmxt32_dense_hdr:
  s_lshl_b32   s31, s4, 5                 ; t_base = wg_z * 32
  s_cmp_ge_u32 s31, s24
  s_cbranch_scc1 .Lmxt32_exit
  s_sub_u32    s29, s24, s31
  s_min_u32    s29, s29, 32               ; cnt = min(32, n_tok - t_base)
  s_mov_b32    s28, 0                     ; expert = 0
  s_mov_b32    s18, 1                     ; valid expert check passes
  s_mov_b32    s19, 1                     ; n_x = 1
  s_mov_b32    s37, 0
  v_cmp_gt_u32_e32 vcc_lo, s29, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lmxt32_pairs_done
  v_lshlrev_b32_e32 v40, 2, v63
  v_add_nc_u32_e32  v41, s31, v63
  v_lshlrev_b32_e32 v42, 8, v41
  ds_store_b32      v40, v42 offset:13824

.Lmxt32_pairs_done:
  s_mov_b32 exec_lo, s35
  ; Threads 0..15 init 16-entry FP32 E2M1 LUT at LDS 13952..14015
  v_cmp_gt_u32_e32 vcc_lo, 16, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lmxt32_lut_dn
  v_and_b32_e32     v40, 7, v63
  v_lshrrev_b32_e32 v41, 1, v40
  v_and_b32_e32     v42, 1, v40
  v_add_nc_u32_e32  v42, 2, v42
  v_add_nc_u32_e32  v43, -1, v41
  v_lshlrev_b32_e32 v42, v43, v42
  v_cmp_eq_u32_e32  vcc_lo, 0, v41
  v_cndmask_b32_e32 v40, v42, v40, vcc_lo
  v_cvt_f32_u32_e32 v40, v40
  v_and_b32_e32     v41, 8, v63
  v_lshlrev_b32_e32 v41, 28, v41
  v_xor_b32_e32     v40, v41, v40
  v_lshlrev_b32_e32 v41, 2, v63
  ds_store_b32      v41, v40 offset:13952
.Lmxt32_lut_dn:
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_ge_u32 s28, s18
  s_cbranch_scc1 .Lmxt32_zero

  ; src0_exp = src0 + expert * nb02 -> s[8:9]
  s_mul_i32    s31, s28, s21
  s_mul_hi_u32 s32, s28, s21
  s_add_u32    s8,  s8,  s31
  s_addc_u32   s9,  s9,  s32
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced 16 rows x 8 lanes/row (BK=64 = 2 MXFP4 blocks = 34 B/row!)
  v_lshrrev_b32_e32 v40, 3, v63           ; load_row (0..15)
  v_and_b32_e32     v41, 7, v63           ; load_k8  (0..7)
  v_lshrrev_b32_e32 v48, 2, v41           ; blk_sel (0 or 1)
  v_mul_lo_u32      v55, v48, 17          ; blk_sel * 17
  v_and_b32_e32     v48, 1, v41           ; sub & 1 (0 -> qs[0..7], 1 -> qs[8..15])
  v_lshlrev_b32_e32 v48, 3, v48
  v_add_nc_u32_e32  v48, 1, v48           ; w_q_rel = 1 or 9
  v_and_b32_e32     v64, 2, v41           ; sub & 2 (0 or 2)
  v_lshlrev_b32_e32 v64, 1, v64           ; nib_shift = 0 or 4
  v_add_nc_u32_e32  v53, s34, v40         ; n_global0 = n_base + load_row

  ; w_base_ptr = src0_exp + n_global0 * nb01 + blk_sel * 17 -> v[42:43]
  v_mul_lo_u32      v56, v53, s20
  v_mul_hi_u32      v57, v53, s20
  v_add_co_u32      v42, vcc_lo, s8, v56
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v57, vcc_lo
  v_add_co_u32      v42, vcc_lo, v42, v55
  v_add_co_ci_u32_e32 v43, vcc_lo, 0, v43, vcc_lo

  s_mul_i32    s30, s20, 16
  s_mul_hi_u32 s31, s20, 16

  v_mul_lo_u32      v49, v40, 144
  v_lshlrev_b32_e32 v55, 4,   v41
  v_add_nc_u32_e32  v49, v49, v55         ; lds_w_wr
  v_add_nc_u32_e32  v50, 9216, v49        ; lds_x_wr
  v_lshlrev_b32_e32 v54, 5, v41           ; x_k8_bytes = load_k8 * 32

  ; Precompute x0_ptr (t=0..15) in v[44:45] and x1_ptr (t=16..31) in v[46:47]
  v_mov_b32_e32 v44, s10
  v_mov_b32_e32 v45, s11
  v_cmp_gt_u32_e32 vcc_lo, s29, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lmxt32_x0p_dn
  v_lshlrev_b32_e32 v55, 2, v40
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v57, 255, v55
  v_mul_lo_u32      v58, v56, s23
  v_mul_hi_u32      v59, v56, s23
  v_add_co_u32      v44, vcc_lo, v44, v58
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v59, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lmxt32_x0p_dn
  v_mul_lo_u32      v58, v57, s22
  v_mul_hi_u32      v59, v57, s22
  v_add_co_u32      v44, vcc_lo, v44, v58
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v59, vcc_lo
.Lmxt32_x0p_dn:
  s_mov_b32 exec_lo, s35

  v_mov_b32_e32 v46, s10
  v_mov_b32_e32 v47, s11
  v_add_nc_u32_e32 v55, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s29, v55
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lmxt32_x1p_dn
  v_lshlrev_b32_e32 v55, 2, v55
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v57, 255, v55
  v_mul_lo_u32      v58, v56, s23
  v_mul_hi_u32      v59, v56, s23
  v_add_co_u32      v46, vcc_lo, v46, v58
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v59, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lmxt32_x1p_dn
  v_mul_lo_u32      v58, v57, s22
  v_mul_hi_u32      v59, v57, s22
  v_add_co_u32      v46, vcc_lo, v46, v58
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v59, vcc_lo
.Lmxt32_x1p_dn:
  s_mov_b32 exec_lo, s35

  v_and_b32_e32     v55, 15, v63
  v_lshrrev_b32_e32 v56, 5,  v63
  v_lshlrev_b32_e32 v56, 4,  v56
  v_add_nc_u32_e32  v56, v56, v55
  v_mul_lo_u32      v51, v56, 144         ; w_rd
  v_mul_lo_u32      v52, v55, 144
  v_add_nc_u32_e32  v52, 9216, v52        ; x0_rd
)ASM";
    if (is_gfx12) {
        s += R"ASM(  v_bfe_u32         v55, v63, 4, 1
  v_lshlrev_b32_e32 v55, 4,   v55
  v_add_nc_u32_e32  v51, v51, v55
  v_add_nc_u32_e32  v52, v52, v55
)ASM";
    }
    s += R"ASM(
  s_mov_b32 s32, 0                        ; k0 = 0, 64, 128, ...
  s_mov_b32 s33, 0                        ; blk_off = 0, 34, 68, ...
.Lmxt32_kloop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lmxt32_store

  v_lshlrev_b32_e32 v55, 3, v41
  v_add_nc_u32_e32  v55, s32, v55
  v_cmp_gt_u32_e32  vcc_lo, s16, v55
  s_mov_b32         s36, vcc_lo

  ; Issue ALL 4 W row-passes + X pass 0 concurrently!
  v_add_co_u32      v59, vcc_lo, v42, s33
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v43, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        char wp[1024];
        std::snprintf(wp, sizeof(wp),
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v61, %d, v53\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v61\n"
            "  s_and_b32        s37, s36, vcc_lo\n"
            "  s_and_saveexec_b32 s35, s37\n"
            "  s_cbranch_execz .Lmxt32_wp%d\n"
            "  global_load_u8   v%d, v[59:60], off\n"
            "  v_add_co_u32      v61, vcc_lo, v59, v48\n"
            "  v_add_co_ci_u32_e32 v62, vcc_lo, 0, v60, vcc_lo\n"
            "  global_load_b64  v[%d:%d], v[61:62], off\n"
            ".Lmxt32_wp%d:\n"
            "  s_mov_b32 exec_lo, s35\n"
            "%s",
            55 + p, 16 + p * 2, 17 + p * 2, p * 16, p,
            55 + p, 16 + p * 2, 17 + p * 2, p,
            (p < 3) ? "  v_add_co_u32 v59, vcc_lo, s30, v59\n  v_add_co_ci_u32_e32 v60, vcc_lo, s31, v60, vcc_lo\n" : "");
        s += wp;
    }
    s += R"ASM(
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  s_lshl_b32        s38, s32, 2
  v_add_nc_u32_e32  v61, s38, v54
  v_cmp_gt_u32_e32  vcc_lo, s29, v40
  s_and_b32         s37, s36, vcc_lo
  s_and_saveexec_b32 s35, s37
  s_cbranch_execz .Lmxt32_x0_dn
  v_add_co_u32      v59, vcc_lo, v44, v61
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v45, vcc_lo
  global_load_b128  v[24:27], v[59:60], off
  global_load_b128  v[28:31], v[59:60], off offset:16
.Lmxt32_x0_dn:
  s_mov_b32 exec_lo, s35
  s_waitcnt vmcnt(0)

  ; Dequant & store all 4 W row-passes using 64B LDS E2M1 LUT @ 13952!
)ASM";
    for (int p = 0; p < 4; ++p) {
        char dq[2048];
        int ve = 55 + p, vq0 = 16 + p * 2, vq1 = 17 + p * 2;
        std::snprintf(dq, sizeof(dq),
            "  v_lshrrev_b32_e32 v%d, v64, v%d\n"
            "  v_lshrrev_b32_e32 v%d, v64, v%d\n"
            "  v_bfe_u32 v32, v%d, 0,  4\n  v_lshlrev_b32_e32 v32, 2, v32\n"
            "  v_bfe_u32 v33, v%d, 8,  4\n  v_lshlrev_b32_e32 v33, 2, v33\n"
            "  v_bfe_u32 v34, v%d, 16, 4\n  v_lshlrev_b32_e32 v34, 2, v34\n"
            "  v_bfe_u32 v35, v%d, 24, 4\n  v_lshlrev_b32_e32 v35, 2, v35\n"
            "  v_bfe_u32 v36, v%d, 0,  4\n  v_lshlrev_b32_e32 v36, 2, v36\n"
            "  v_bfe_u32 v37, v%d, 8,  4\n  v_lshlrev_b32_e32 v37, 2, v37\n"
            "  v_bfe_u32 v38, v%d, 16, 4\n  v_lshlrev_b32_e32 v38, 2, v38\n"
            "  v_bfe_u32 v39, v%d, 24, 4\n  v_lshlrev_b32_e32 v39, 2, v39\n"
            "  ds_load_b32 v32, v32 offset:13952\n"
            "  ds_load_b32 v33, v33 offset:13952\n"
            "  ds_load_b32 v34, v34 offset:13952\n"
            "  ds_load_b32 v35, v35 offset:13952\n"
            "  ds_load_b32 v36, v36 offset:13952\n"
            "  ds_load_b32 v37, v37 offset:13952\n"
            "  ds_load_b32 v38, v38 offset:13952\n"
            "  ds_load_b32 v39, v39 offset:13952\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v%d\n"
            "  v_mov_b32_e32     v60, 0x00200000\n"
            "  v_lshlrev_b32_e32 v60, v%d, v60\n"
            "  v_add_nc_u32_e32  v62, -1, v%d\n"
            "  v_lshlrev_b32_e32 v62, 23, v62\n"
            "  v_cndmask_b32_e32 v59, v62, v60, vcc_lo\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_mul_f32_e32 v32, v32, v59\n  v_mul_f32_e32 v33, v33, v59\n"
            "  v_mul_f32_e32 v34, v34, v59\n  v_mul_f32_e32 v35, v35, v59\n"
            "  v_mul_f32_e32 v36, v36, v59\n  v_mul_f32_e32 v37, v37, v59\n"
            "  v_mul_f32_e32 v38, v38, v59\n  v_mul_f32_e32 v39, v39, v59\n"
            "  v_cvt_pkrtz_f16_f32_e32 v32, v32, v33\n"
            "  v_cvt_pkrtz_f16_f32_e32 v33, v34, v35\n"
            "  v_cvt_pkrtz_f16_f32_e32 v34, v36, v37\n"
            "  v_cvt_pkrtz_f16_f32_e32 v35, v38, v39\n"
            "  ds_store_b128 v49, v[32:35] offset:%d\n",
            vq0, vq0, vq1, vq1,
            vq0, vq0, vq0, vq0, vq1, vq1, vq1, vq1,
            ve, ve, ve, p * 2304);
        s += dq;
    }
    s += R"ASM(
  v_cvt_pkrtz_f16_f32_e32 v32, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v33, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v34, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v35, v30, v31
  ds_store_b128 v50, v[32:35] offset:0

  s_cmp_gt_u32 s29, 16
  s_cbranch_scc0 .Lmxt32_x1_skip
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_add_nc_u32_e32 v59, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s29, v59
  s_and_b32        s37, s36, vcc_lo
  s_and_saveexec_b32 s35, s37
  s_cbranch_execz .Lmxt32_x1_ld_dn
  v_add_co_u32      v59, vcc_lo, v46, v61
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v47, vcc_lo
  global_load_b128  v[24:27], v[59:60], off
  global_load_b128  v[28:31], v[59:60], off offset:16
  s_waitcnt vmcnt(0)
.Lmxt32_x1_ld_dn:
  s_mov_b32 exec_lo, s35
  v_cvt_pkrtz_f16_f32_e32 v32, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v33, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v34, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v35, v30, v31
  ds_store_b128 v50, v[32:35] offset:2304
.Lmxt32_x1_skip:
  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        int off = kk * 32;
        char wbuf[768];
        if (is_gfx12) {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lmxt32_kk16_%d\n"
                "  ds_load_b128 v[32:35], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[16:19], v[8:15]\n"
                "  s_branch .Lmxt32_kk%d\n"
                ".Lmxt32_kk16_%d:\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                ".Lmxt32_kk%d:\n",
                off, off, kk, 2304 + off, kk, kk, kk);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[20:23], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lmxt32_kk%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:31], v[16:23], v[8:15]\n"
                ".Lmxt32_kk%d:\n",
                off, off + 16, off, off + 16, kk, 2304 + off, 2304 + off + 16, kk);
        }
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s32, s32, 64
  s_add_u32 s33, s33, 34
  s_branch .Lmxt32_kloop

.Lmxt32_store:
  v_and_b32_e32     v40, 15, v63
  v_lshrrev_b32_e32 v41, 5,  v63
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s34, v40
  v_bfe_u32         v41, v63, 4, 1
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lmxt32_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int r = 0; r < 16; ++r) {
        char sbuf[1024];
        const int t_off = is_gfx12 ? ((r < 8) ? r : (r + 8)) : (r * 2);
        std::snprintf(sbuf, sizeof(sbuf),
            "%s"
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
            "  s_and_saveexec_b32 s36, vcc_lo\n"
            "  s_cbranch_execz .Lmxt32_sk_%d\n"
            "  v_lshlrev_b32_e32 v44, 2, v43\n"
            "  ds_load_b32      v44, v44 offset:13824\n"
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
            ".Lmxt32_sk_%d:\n"
            "  s_mov_b32 exec_lo, s36\n",
            (r == 8) ? "  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 .Lmxt32_exit\n" : "",
            t_off, r, r, r);
        s += sbuf;
    }
    s += R"ASM(  s_endpgm

.Lmxt32_zero:
  v_cmp_gt_u32_e32 vcc_lo, 64, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lmxt32_exit
  v_add_nc_u32_e32 v40, s34, v63
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lmxt32_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s32, 0
.Lmxt32_zloop:
  s_cmp_lt_u32 s32, s29
  s_cbranch_scc0 .Lmxt32_exit
  s_lshl_b32    s33, s32, 2
  v_mov_b32_e32 v44, s33
  ds_load_b32   v44, v44 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s32, s32, 1
  s_branch .Lmxt32_zloop

.Lmxt32_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_wmma_q4_K_t32: Coalesced BK=64 GFX11 WMMA 64x32x64 Q4_K MoE GEMM!
//   Uses moe_plan_t32 (up to 32 pairs/task, 136 B/task), 128 threads (4 waves),
//   14,080 B LDS (4 WGs/CU). Requires K % 256 == 0 (ka.K in elements!).
//   Supports skip_zero (bit 31 of n_x).
// =============================================================================
inline void append_mul_mat_id_wmma_q4_K_t32(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wmma_q4_K_t32
  .workgroup_id x y z
  .vgprs 64
  .sgprs 48
  .lds 14080
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v63, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; plan32_va, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (elems, mult of 256), N, n_expert, n_x(|skip_zero)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 .Lq4t32_exit

  ; task_base = plan32_va + wg_z * 136 -> s[12:13]
  s_mul_i32    s31, s4, 136
  s_mul_hi_u32 s32, s4, 136
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b64   s[28:29], s[12:13], 0x0    ; s28 = expert, s29 = cnt (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lq4t32_exit

  ; Cache sh_pairs[0..cnt-1] into LDS 13824..13951 (threads 0..31)
  v_cmp_gt_u32_e32 vcc_lo, s29, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq4t32_pairs_done
  v_lshlrev_b32_e32 v40, 2, v63
  v_add_nc_u32_e32  v41, 8, v40
  global_load_b32   v42, v41, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v40, v42 offset:13824
.Lq4t32_pairs_done:
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_lshr_b32   s37, s19, 31               ; skip_zero flag
  s_and_b32    s19, s19, 0x7fffffff       ; real n_x
  s_cmp_ge_u32 s28, s18
  s_cbranch_scc0 .Lq4t32_eok
  s_cmp_eq_u32 s37, 0
  s_cbranch_scc1 .Lq4t32_zero
  s_branch .Lq4t32_exit
.Lq4t32_eok:

  ; src0_exp = src0 + expert * nb02 -> s[8:9]
  s_mul_i32    s31, s28, s21
  s_mul_hi_u32 s32, s28, s21
  s_add_u32    s8,  s8,  s31
  s_addc_u32   s9,  s9,  s32

  ; Zero 16 accumulators v[0:15]
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced 16 rows x 8 lanes/row loader setup (BK=64 = 1/4 of a Q4_K superblock)
  v_lshrrev_b32_e32 v40, 3, v63           ; load_row (0..15)
  v_and_b32_e32     v41, 7, v63           ; load_k8  (0..7)
  v_add_nc_u32_e32  v53, s34, v40         ; n_global0 = n_base + load_row

  ; w_row0_ptr = src0_exp + n_global0 * nb01 -> v[42:43]
  v_mul_lo_u32      v56, v53, s20
  v_mul_hi_u32      v57, v53, s20
  v_add_co_u32      v42, vcc_lo, s8, v56
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v57, vcc_lo

  ; s[30:31] = 16 * nb01 (64-bit stride between row passes!)
  s_mul_i32    s30, s20, 16
  s_mul_hi_u32 s31, s20, 16

  ; lds_w_wr = load_row * 144 + load_k8 * 16 -> v49; lds_x_wr = 9216 + v49 -> v50
  v_mul_lo_u32      v49, v40, 144
  v_lshlrev_b32_e32 v55, 4,   v41
  v_add_nc_u32_e32  v49, v49, v55
  v_add_nc_u32_e32  v50, 9216, v49
  v_lshlrev_b32_e32 v54, 5, v41           ; x_k8_bytes = (load_k8 * 8) * 4

  ; Constant per-lane Q4_K bit positions: v48 = (load_k8 & 3) * 8, v57 = (load_k8 >> 2) * 4
  v_and_b32_e32     v48, 3, v41
  v_lshlrev_b32_e32 v48, 3, v48           ; (lk & 3) * 8
  v_lshrrev_b32_e32 v57, 2, v41           ; is_sub = lk >> 2 (0 or 1)
  v_lshlrev_b32_e32 v57, 2, v57           ; nsh = is_sub * 4 (0 or 4)

  ; Precompute x0_ptr (t = load_row, 0..15) in v[44:45] and x1_ptr (t = load_row+16) in v[46:47]
  v_mov_b32_e32 v44, s10
  v_mov_b32_e32 v45, s11
  v_cmp_gt_u32_e32 vcc_lo, s29, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq4t32_x0p_dn
  v_lshlrev_b32_e32 v55, 2, v40
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v58, 255, v55
  v_mul_lo_u32      v59, v56, s23
  v_mul_hi_u32      v60, v56, s23
  v_add_co_u32      v44, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v60, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lq4t32_x0p_dn
  v_mul_lo_u32      v59, v58, s22
  v_mul_hi_u32      v60, v58, s22
  v_add_co_u32      v44, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v60, vcc_lo
.Lq4t32_x0p_dn:
  s_mov_b32 exec_lo, s35

  v_mov_b32_e32 v46, s10
  v_mov_b32_e32 v47, s11
  v_add_nc_u32_e32 v55, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s29, v55
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq4t32_x1p_dn
  v_lshlrev_b32_e32 v55, 2, v55
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v58, 255, v55
  v_mul_lo_u32      v59, v56, s23
  v_mul_hi_u32      v60, v56, s23
  v_add_co_u32      v46, vcc_lo, v46, v59
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v60, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lq4t32_x1p_dn
  v_mul_lo_u32      v59, v58, s22
  v_mul_hi_u32      v60, v58, s22
  v_add_co_u32      v46, vcc_lo, v46, v59
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v60, vcc_lo
.Lq4t32_x1p_dn:
  s_mov_b32 exec_lo, s35

  ; Wave WMMA read offsets
  v_and_b32_e32     v55, 15, v63
  v_lshrrev_b32_e32 v56, 5,  v63
  v_lshlrev_b32_e32 v56, 4,  v56
  v_add_nc_u32_e32  v56, v56, v55
  v_mul_lo_u32      v51, v56, 144         ; w_rd
  v_mul_lo_u32      v52, v55, 144
  v_add_nc_u32_e32  v52, 9216, v52        ; x0_rd (+2304 for x1_rd)
)ASM";
    if (is_gfx12) {
        s += R"ASM(  v_bfe_u32         v55, v63, 4, 1
  v_lshlrev_b32_e32 v55, 4,   v55
  v_add_nc_u32_e32  v51, v51, v55
  v_add_nc_u32_e32  v52, v52, v55
)ASM";
    }
    s += R"ASM(
  s_mov_b32 s32, 0                        ; k0 = 0, 64, 128, ...
.Lq4t32_kloop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lq4t32_store

  ; Q4_K block & subgroup indices (K % 256 == 0 -> all 64 elems valid!)
  s_lshr_b32        s38, s32, 8           ; blk
  s_mul_i32         s38, s38, 144         ; blk_off
  s_and_b32         s39, s32, 255
  s_lshr_b32        s39, s39, 6           ; g (0..3)
  s_lshl_b32        s40, s39, 5           ; g * 32
  s_add_u32         s40, s40, 16          ; 16 + g * 32
  v_add_nc_u32_e32  v55, s40, v48         ; qs_rel = 16 + g*32 + (lk&3)*8
  s_and_b32         s41, s39, 1
  s_lshl_b32        s41, s41, 1           ; (g & 1) * 2
  v_lshrrev_b32_e32 v56, 2,   v41         ; is_sub = lk >> 2
  v_add_nc_u32_e32  v56, s41, v56         ; is_mod4 (0..3)
  v_lshlrev_b32_e32 v56, 3,   v56         ; is_sh = is_mod4 * 8
  v_add_co_u32      v58, vcc_lo, s38, v42 ; hdr_ptr0
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v43, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        char qbuf[4096];
        std::snprintf(qbuf, sizeof(qbuf),
            "  v_mov_b32_e32 v28, 0\n"
            "  v_mov_b32_e32 v29, 0\n"
            "  v_mov_b32_e32 v30, 0\n"
            "  v_mov_b32_e32 v31, 0\n"
            "  v_add_nc_u32_e32 v60, %d, v53\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v60\n"
            "  s_and_saveexec_b32 s35, vcc_lo\n"
            "  s_cbranch_execz .Lq4t32_p%d_dn\n"
            "  global_load_b128 v[16:19], v[58:59], off\n"
            "  v_add_co_u32     v60, vcc_lo, v58, v55\n"
            "  v_add_co_ci_u32_e32 v61, vcc_lo, 0, v59, vcc_lo\n"
            "  global_load_b64  v[20:21], v[60:61], off\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_and_b32_e32     v22, 0xffff, v16\n"
            "  v_lshrrev_b32_e32 v23, 16, v16\n"
            "  v_cvt_f32_f16_e32 v22, v22\n"
            "  v_cvt_f32_f16_e32 v23, v23\n"
            "  s_cmp_lt_u32 s39, 2\n"
            "  s_cbranch_scc0 .Lq4t32_p%d_hi\n"
            "  v_bfe_u32 v24, v17, v56, 6\n"
            "  v_bfe_u32 v25, v18, v56, 6\n"
            "  s_branch .Lq4t32_p%d_sc\n"
            ".Lq4t32_p%d_hi:\n"
            "  v_bfe_u32 v24, v19, v56, 4\n"
            "  v_add_nc_u32_e32 v60, 6, v56\n"
            "  v_bfe_u32 v26, v17, v60, 2\n"
            "  v_lshlrev_b32_e32 v26, 4, v26\n"
            "  v_or_b32_e32 v24, v24, v26\n"
            "  v_add_nc_u32_e32 v61, 4, v56\n"
            "  v_bfe_u32 v25, v19, v61, 4\n"
            "  v_bfe_u32 v26, v18, v60, 2\n"
            "  v_lshlrev_b32_e32 v26, 4, v26\n"
            "  v_or_b32_e32 v25, v25, v26\n"
            ".Lq4t32_p%d_sc:\n"
            "  v_cvt_f32_u32_e32 v24, v24\n"
            "  v_cvt_f32_u32_e32 v25, v25\n"
            "  v_mul_f32_e32     v22, v22, v24\n"
            "  v_mul_f32_e32     v23, v23, v25\n"
            "  v_xor_b32_e32     v23, 0x80000000, v23\n"
            "  v_lshrrev_b32_e32 v20, v57, v20\n"
            "  v_lshrrev_b32_e32 v21, v57, v21\n"
            "  v_and_b32_e32 v24, 15, v20\n"
            "  v_bfe_u32     v25, v20, 8,  4\n"
            "  v_bfe_u32     v26, v20, 16, 4\n"
            "  v_bfe_u32     v27, v20, 24, 4\n"
            "  v_cvt_f32_u32_e32 v24, v24\n"
            "  v_cvt_f32_u32_e32 v25, v25\n"
            "  v_cvt_f32_u32_e32 v26, v26\n"
            "  v_cvt_f32_u32_e32 v27, v27\n"
            "  v_fma_f32 v24, v24, v22, v23\n"
            "  v_fma_f32 v25, v25, v22, v23\n"
            "  v_fma_f32 v26, v26, v22, v23\n"
            "  v_fma_f32 v27, v27, v22, v23\n"
            "  v_cvt_pkrtz_f16_f32_e32 v28, v24, v25\n"
            "  v_cvt_pkrtz_f16_f32_e32 v29, v26, v27\n"
            "  v_and_b32_e32 v24, 15, v21\n"
            "  v_bfe_u32     v25, v21, 8,  4\n"
            "  v_bfe_u32     v26, v21, 16, 4\n"
            "  v_bfe_u32     v27, v21, 24, 4\n"
            "  v_cvt_f32_u32_e32 v24, v24\n"
            "  v_cvt_f32_u32_e32 v25, v25\n"
            "  v_cvt_f32_u32_e32 v26, v26\n"
            "  v_cvt_f32_u32_e32 v27, v27\n"
            "  v_fma_f32 v24, v24, v22, v23\n"
            "  v_fma_f32 v25, v25, v22, v23\n"
            "  v_fma_f32 v26, v26, v22, v23\n"
            "  v_fma_f32 v27, v27, v22, v23\n"
            "  v_cvt_pkrtz_f16_f32_e32 v30, v24, v25\n"
            "  v_cvt_pkrtz_f16_f32_e32 v31, v26, v27\n"
            ".Lq4t32_p%d_dn:\n"
            "  s_mov_b32 exec_lo, s35\n"
            "  ds_store_b128 v49, v[28:31] offset:%d\n",
            p * 16, p, p, p, p, p, p, p * 2304);
        s += qbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v58, vcc_lo, s30, v58\n"
                 "  v_add_co_ci_u32_e32 v59, vcc_lo, s31, v59, vcc_lo\n";
        }
    }
    s += R"ASM(
  ; Load X (32 tokens x 64 F32 -> FP16 into sh_X)
  s_lshl_b32        s38, s32, 2           ; k0 * 4 bytes
  v_add_nc_u32_e32  v55, s38, v54         ; k0*4 + lk*32
  v_cmp_gt_u32_e32  vcc_lo, s29, v40
  s_mov_b32         s39, vcc_lo
  s_and_saveexec_b32 s35, s39
  s_cbranch_execz .Lq4t32_x0_sk
  v_add_co_u32      v58, vcc_lo, v44, v55
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v45, vcc_lo
  global_load_b128  v[16:19], v[58:59], off
  global_load_b128  v[20:23], v[58:59], off offset:16
.Lq4t32_x0_sk:
  s_mov_b32 exec_lo, s35

  v_add_nc_u32_e32  v60, 16, v40
  v_cmp_gt_u32_e32  vcc_lo, s29, v60
  s_mov_b32         s40, vcc_lo
  s_and_saveexec_b32 s35, s40
  s_cbranch_execz .Lq4t32_x1_sk
  v_add_co_u32      v58, vcc_lo, v46, v55
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v47, vcc_lo
  global_load_b128  v[24:27], v[58:59], off
  global_load_b128  v[28:31], v[58:59], off offset:16
.Lq4t32_x1_sk:
  s_mov_b32 exec_lo, s35
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  s_and_saveexec_b32 s35, s39
  v_cvt_pkrtz_f16_f32_e32 v32, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v33, v18, v19
  v_cvt_pkrtz_f16_f32_e32 v34, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v35, v22, v23
  s_mov_b32 exec_lo, s35
  ds_store_b128 v50, v[32:35] offset:0

  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s35, s40
  v_cvt_pkrtz_f16_f32_e32 v36, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v37, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v38, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v39, v30, v31
  s_mov_b32 exec_lo, s35
  ds_store_b128 v50, v[36:39] offset:2304

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        const int off = kk * 32;
        char wbuf[512];
        if (is_gfx12) {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lq4t32_kk%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:27], v[16:19], v[8:15]\n"
                ".Lq4t32_kk%d:\n",
                off, off, kk, 2304 + off, kk);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[20:23], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lq4t32_kk%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:31], v[16:23], v[8:15]\n"
                ".Lq4t32_kk%d:\n",
                off, off + 16, off, off + 16, kk, 2304 + off, 2304 + off + 16, kk);
        }
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s32, s32, 64
  s_branch .Lq4t32_kloop

.Lq4t32_store:
  v_and_b32_e32     v40, 15, v63
  v_lshrrev_b32_e32 v41, 5,  v63
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s34, v40         ; n_out
  v_bfe_u32         v41, v63, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq4t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int r = 0; r < 16; ++r) {
        char sbuf[1024];
        const int t_off = is_gfx12 ? ((r < 8) ? r : (r + 8)) : (r * 2);
        std::snprintf(sbuf, sizeof(sbuf),
            "%s"
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
            "  s_and_saveexec_b32 s36, vcc_lo\n"
            "  s_cbranch_execz .Lq4t32_sk_%d\n"
            "  v_lshlrev_b32_e32 v44, 2, v43\n"
            "  ds_load_b32      v44, v44 offset:13824\n"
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
            ".Lq4t32_sk_%d:\n"
            "  s_mov_b32 exec_lo, s36\n",
            (r == 8) ? "  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 .Lq4t32_exit\n" : "",
            t_off, r, r, r);
        s += sbuf;
    }
    s += R"ASM(  s_endpgm

.Lq4t32_zero:
  v_cmp_gt_u32_e32 vcc_lo, 64, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq4t32_exit
  v_add_nc_u32_e32 v40, s34, v63
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lq4t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s32, 0
.Lq4t32_zloop:
  s_cmp_lt_u32 s32, s29
  s_cbranch_scc0 .Lq4t32_exit
  s_lshl_b32    s33, s32, 2
  v_mov_b32_e32 v44, s33
  ds_load_b32   v44, v44 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s32, s32, 1
  s_branch .Lq4t32_zloop

.Lq4t32_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_mul_mat_id_wmma_pq4_1_t32(std::string & s, bool is_gfx12 = false) {
    s += R"ASM(
.kernel mul_mat_id_wmma_pq4_1_t32
  .workgroup_id x y z
  .vgprs 64
  .sgprs 48
  .lds 14080
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v63, v0                   ; save tid (0..127)
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; plan32_va, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (elems, mult of 256), N, n_expert, n_x(|skip_zero)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 .Lpq4t32_exit

  ; task_base = plan32_va + wg_z * 136 -> s[12:13]
  s_mul_i32    s31, s4, 136
  s_mul_hi_u32 s32, s4, 136
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b64   s[28:29], s[12:13], 0x0    ; s28 = expert, s29 = cnt (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lpq4t32_exit

  ; Cache sh_pairs[0..cnt-1] into LDS 13824..13951 (threads 0..31)
  v_cmp_gt_u32_e32 vcc_lo, s29, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lpq4t32_pairs_done
  v_lshlrev_b32_e32 v40, 2, v63
  v_add_nc_u32_e32  v41, 8, v40
  global_load_b32   v42, v41, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v40, v42 offset:13824
.Lpq4t32_pairs_done:
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_lshr_b32   s37, s19, 31               ; skip_zero flag
  s_and_b32    s19, s19, 0x7fffffff       ; real n_x
  s_cmp_ge_u32 s28, s18
  s_cbranch_scc0 .Lpq4t32_eok
  s_cmp_eq_u32 s37, 0
  s_cbranch_scc1 .Lpq4t32_zero
  s_branch .Lpq4t32_exit
.Lpq4t32_eok:

  ; src0_exp = src0 + expert * nb02 -> s[8:9]
  s_mul_i32    s31, s28, s21
  s_mul_hi_u32 s32, s28, s21
  s_add_u32    s8,  s8,  s31
  s_addc_u32   s9,  s9,  s32

  ; Zero 16 accumulators v[0:15]
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced 16 rows x 8 lanes/row loader setup (BK=64 = 1/4 of a Q4_K superblock)
  v_lshrrev_b32_e32 v40, 3, v63           ; load_row (0..15)
  v_and_b32_e32     v41, 7, v63           ; load_k8  (0..7)
  v_add_nc_u32_e32  v53, s34, v40         ; n_global0 = n_base + load_row

  ; w_row0_ptr = src0_exp + n_global0 * nb01 -> v[42:43]
  v_mul_lo_u32      v56, v53, s20
  v_mul_hi_u32      v57, v53, s20
  v_add_co_u32      v42, vcc_lo, s8, v56
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v57, vcc_lo

  ; s[30:31] = 16 * nb01 (64-bit stride between row passes!)
  s_mul_i32    s30, s20, 16
  s_mul_hi_u32 s31, s20, 16

  ; lds_w_wr = load_row * 144 + load_k8 * 16 -> v49; lds_x_wr = 9216 + v49 -> v50
  v_mul_lo_u32      v49, v40, 144
  v_lshlrev_b32_e32 v55, 4,   v41
  v_add_nc_u32_e32  v49, v49, v55
  v_add_nc_u32_e32  v50, 9216, v49
  v_lshlrev_b32_e32 v54, 5, v41           ; x_k8_bytes = (load_k8 * 8) * 4

  ; Constant per-lane Q4_K bit positions: v48 = (load_k8 & 3) * 8, v57 = (load_k8 >> 2) * 4
  v_and_b32_e32     v48, 3, v41
  v_lshlrev_b32_e32 v48, 3, v48           ; (lk & 3) * 8
  v_lshrrev_b32_e32 v57, 2, v41           ; is_sub = lk >> 2 (0 or 1)
  v_lshlrev_b32_e32 v57, 2, v57           ; nsh = is_sub * 4 (0 or 4)

  ; Precompute x0_ptr (t = load_row, 0..15) in v[44:45] and x1_ptr (t = load_row+16) in v[46:47]
  v_mov_b32_e32 v44, s10
  v_mov_b32_e32 v45, s11
  v_cmp_gt_u32_e32 vcc_lo, s29, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lpq4t32_x0p_dn
  v_lshlrev_b32_e32 v55, 2, v40
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v58, 255, v55
  v_mul_lo_u32      v59, v56, s23
  v_mul_hi_u32      v60, v56, s23
  v_add_co_u32      v44, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v60, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lpq4t32_x0p_dn
  v_mul_lo_u32      v59, v58, s22
  v_mul_hi_u32      v60, v58, s22
  v_add_co_u32      v44, vcc_lo, v44, v59
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v60, vcc_lo
.Lpq4t32_x0p_dn:
  s_mov_b32 exec_lo, s35

  v_mov_b32_e32 v46, s10
  v_mov_b32_e32 v47, s11
  v_add_nc_u32_e32 v55, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s29, v55
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lpq4t32_x1p_dn
  v_lshlrev_b32_e32 v55, 2, v55
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v58, 255, v55
  v_mul_lo_u32      v59, v56, s23
  v_mul_hi_u32      v60, v56, s23
  v_add_co_u32      v46, vcc_lo, v46, v59
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v60, vcc_lo
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lpq4t32_x1p_dn
  v_mul_lo_u32      v59, v58, s22
  v_mul_hi_u32      v60, v58, s22
  v_add_co_u32      v46, vcc_lo, v46, v59
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v60, vcc_lo
.Lpq4t32_x1p_dn:
  s_mov_b32 exec_lo, s35

  ; Wave WMMA read offsets
  v_and_b32_e32     v55, 15, v63
  v_lshrrev_b32_e32 v56, 5,  v63
  v_lshlrev_b32_e32 v56, 4,  v56
  v_add_nc_u32_e32  v56, v56, v55
  v_mul_lo_u32      v51, v56, 144         ; w_rd
  v_mul_lo_u32      v52, v55, 144
  v_add_nc_u32_e32  v52, 9216, v52        ; x0_rd (+2304 for x1_rd)
)ASM";
    if (is_gfx12) {
        s += R"ASM(  v_bfe_u32         v55, v63, 4, 1
  v_lshlrev_b32_e32 v55, 4,   v55
  v_add_nc_u32_e32  v51, v51, v55
  v_add_nc_u32_e32  v52, v52, v55
)ASM";
    }
    s += R"ASM(
  s_mov_b32 s32, 0                        ; k0 = 0, 64, 128, ...
.Lpq4t32_kloop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 .Lpq4t32_store

  ; PQ4_1 block & half indices (K % 128 == 0 -> all 64 elems valid!)
  s_lshr_b32        s38, s32, 7           ; blk = k0 / 128
  s_mul_i32         s38, s38, 66          ; blk_off = blk * 66
  s_lshr_b32        s39, s32, 6
  s_and_b32         s39, s39, 1
  s_lshl_b32        s39, s39, 2           ; nsh = half * 4 (0 or 4)
  v_lshlrev_b32_e32 v55, 3,   v41
  v_add_nc_u32_e32  v55, 2,   v55         ; qs_rel = 2 + lk * 8
  v_add_co_u32      v58, vcc_lo, s38, v42 ; hdr_ptr0
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v43, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        char qbuf[4096];
        std::snprintf(qbuf, sizeof(qbuf),
            "  v_mov_b32_e32 v28, 0\n"
            "  v_mov_b32_e32 v29, 0\n"
            "  v_mov_b32_e32 v30, 0\n"
            "  v_mov_b32_e32 v31, 0\n"
            "  v_add_nc_u32_e32 v60, %d, v53\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v60\n"
            "  s_and_saveexec_b32 s35, vcc_lo\n"
            "  s_cbranch_execz .Lpq4t32_p%d_dn\n"
            "  global_load_u16  v16,      v[58:59], off\n"
            "  v_add_co_u32     v60, vcc_lo, v58, v55\n"
            "  v_add_co_ci_u32_e32 v61, vcc_lo, 0, v59, vcc_lo\n"
            "  global_load_b64  v[20:21], v[60:61], off\n"
            "  s_waitcnt vmcnt(0)\n"
            "  v_cvt_f32_f16_e32 v22, v16\n"
            "  v_mul_f32_e32     v23, 0xc1000000, v22\n"
            "  v_lshrrev_b32_e32 v20, s39, v20\n"
            "  v_lshrrev_b32_e32 v21, s39, v21\n"
            "  v_and_b32_e32 v24, 15, v20\n"
            "  v_bfe_u32     v25, v20, 8,  4\n"
            "  v_bfe_u32     v26, v20, 16, 4\n"
            "  v_bfe_u32     v27, v20, 24, 4\n"
            "  v_cvt_f32_u32_e32 v24, v24\n"
            "  v_cvt_f32_u32_e32 v25, v25\n"
            "  v_cvt_f32_u32_e32 v26, v26\n"
            "  v_cvt_f32_u32_e32 v27, v27\n"
            "  v_fma_f32 v24, v24, v22, v23\n"
            "  v_fma_f32 v25, v25, v22, v23\n"
            "  v_fma_f32 v26, v26, v22, v23\n"
            "  v_fma_f32 v27, v27, v22, v23\n"
            "  v_cvt_pkrtz_f16_f32_e32 v28, v24, v25\n"
            "  v_cvt_pkrtz_f16_f32_e32 v29, v26, v27\n"
            "  v_and_b32_e32 v24, 15, v21\n"
            "  v_bfe_u32     v25, v21, 8,  4\n"
            "  v_bfe_u32     v26, v21, 16, 4\n"
            "  v_bfe_u32     v27, v21, 24, 4\n"
            "  v_cvt_f32_u32_e32 v24, v24\n"
            "  v_cvt_f32_u32_e32 v25, v25\n"
            "  v_cvt_f32_u32_e32 v26, v26\n"
            "  v_cvt_f32_u32_e32 v27, v27\n"
            "  v_fma_f32 v24, v24, v22, v23\n"
            "  v_fma_f32 v25, v25, v22, v23\n"
            "  v_fma_f32 v26, v26, v22, v23\n"
            "  v_fma_f32 v27, v27, v22, v23\n"
            "  v_cvt_pkrtz_f16_f32_e32 v30, v24, v25\n"
            "  v_cvt_pkrtz_f16_f32_e32 v31, v26, v27\n"
            ".Lpq4t32_p%d_dn:\n"
            "  s_mov_b32 exec_lo, s35\n"
            "  ds_store_b128 v49, v[28:31] offset:%d\n",
            p * 16, p, p, p * 2304);
        s += qbuf;
        if (p < 3) {
            s += "  v_add_co_u32 v58, vcc_lo, s30, v58\n"
                 "  v_add_co_ci_u32_e32 v59, vcc_lo, s31, v59, vcc_lo\n";
        }
    }
    s += R"ASM(
  ; Load X (32 tokens x 64 F32 -> FP16 into sh_X)
  s_lshl_b32        s38, s32, 2           ; k0 * 4 bytes
  v_add_nc_u32_e32  v55, s38, v54         ; k0*4 + lk*32
  v_cmp_gt_u32_e32  vcc_lo, s29, v40
  s_mov_b32         s39, vcc_lo
  s_and_saveexec_b32 s35, s39
  s_cbranch_execz .Lpq4t32_x0_sk
  v_add_co_u32      v58, vcc_lo, v44, v55
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v45, vcc_lo
  global_load_b128  v[16:19], v[58:59], off
  global_load_b128  v[20:23], v[58:59], off offset:16
.Lpq4t32_x0_sk:
  s_mov_b32 exec_lo, s35

  v_add_nc_u32_e32  v60, 16, v40
  v_cmp_gt_u32_e32  vcc_lo, s29, v60
  s_mov_b32         s40, vcc_lo
  s_and_saveexec_b32 s35, s40
  s_cbranch_execz .Lpq4t32_x1_sk
  v_add_co_u32      v58, vcc_lo, v46, v55
  v_add_co_ci_u32_e32 v59, vcc_lo, 0, v47, vcc_lo
  global_load_b128  v[24:27], v[58:59], off
  global_load_b128  v[28:31], v[58:59], off offset:16
.Lpq4t32_x1_sk:
  s_mov_b32 exec_lo, s35
  s_waitcnt vmcnt(0)

  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  s_and_saveexec_b32 s35, s39
  v_cvt_pkrtz_f16_f32_e32 v32, v16, v17
  v_cvt_pkrtz_f16_f32_e32 v33, v18, v19
  v_cvt_pkrtz_f16_f32_e32 v34, v20, v21
  v_cvt_pkrtz_f16_f32_e32 v35, v22, v23
  s_mov_b32 exec_lo, s35
  ds_store_b128 v50, v[32:35] offset:0

  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_and_saveexec_b32 s35, s40
  v_cvt_pkrtz_f16_f32_e32 v36, v24, v25
  v_cvt_pkrtz_f16_f32_e32 v37, v26, v27
  v_cvt_pkrtz_f16_f32_e32 v38, v28, v29
  v_cvt_pkrtz_f16_f32_e32 v39, v30, v31
  s_mov_b32 exec_lo, s35
  ds_store_b128 v50, v[36:39] offset:2304

  s_waitcnt lgkmcnt(0)
  s_barrier
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        const int off = kk * 32;
        char wbuf[512];
        if (is_gfx12) {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:27], v[16:19], v[0:7]\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lpq4t32_kk%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:27], v[16:19], v[8:15]\n"
                ".Lpq4t32_kk%d:\n",
                off, off, kk, 2304 + off, kk);
        } else {
            std::snprintf(wbuf, sizeof(wbuf),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[20:23], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[0:7], v[24:31], v[16:23], v[0:7]\n"
                "  s_cmp_gt_u32 s29, 16\n"
                "  s_cbranch_scc0 .Lpq4t32_kk%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_wmma_f32_16x16x16_f16 v[8:15], v[24:31], v[16:23], v[8:15]\n"
                ".Lpq4t32_kk%d:\n",
                off, off + 16, off, off + 16, kk, 2304 + off, 2304 + off + 16, kk);
        }
        s += wbuf;
    }
    s += R"ASM(
  s_barrier
  s_add_u32 s32, s32, 64
  s_branch .Lpq4t32_kloop

.Lpq4t32_store:
  v_and_b32_e32     v40, 15, v63
  v_lshrrev_b32_e32 v41, 5,  v63
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v40, v40, v41
  v_add_nc_u32_e32  v40, s34, v40         ; n_out
  v_bfe_u32         v41, v63, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v41, 3, v41\n";
    }
    s += R"ASM(
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lpq4t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int r = 0; r < 16; ++r) {
        char sbuf[1024];
        const int t_off = is_gfx12 ? ((r < 8) ? r : (r + 8)) : (r * 2);
        std::snprintf(sbuf, sizeof(sbuf),
            "%s"
            "  v_add_nc_u32_e32 v43, %d, v41\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s29, v43\n"
            "  s_and_saveexec_b32 s36, vcc_lo\n"
            "  s_cbranch_execz .Lpq4t32_sk_%d\n"
            "  v_lshlrev_b32_e32 v44, 2, v43\n"
            "  ds_load_b32      v44, v44 offset:13824\n"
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
            ".Lpq4t32_sk_%d:\n"
            "  s_mov_b32 exec_lo, s36\n",
            (r == 8) ? "  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 .Lpq4t32_exit\n" : "",
            t_off, r, r, r);
        s += sbuf;
    }
    s += R"ASM(  s_endpgm

.Lpq4t32_zero:
  v_cmp_gt_u32_e32 vcc_lo, 64, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lpq4t32_exit
  v_add_nc_u32_e32 v40, s34, v63
  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lpq4t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
  v_mov_b32_e32     v0,  0
  s_mov_b32         s32, 0
.Lpq4t32_zloop:
  s_cmp_lt_u32 s32, s29
  s_cbranch_scc0 .Lpq4t32_exit
  s_lshl_b32    s33, s32, 2
  v_mov_b32_e32 v44, s33
  ds_load_b32   v44, v44 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v45, 8, v44
  v_and_b32_e32     v46, 255, v44
  v_mul_lo_u32      v47, v45, s27
  v_mul_hi_u32      v48, v45, s27
  v_add_co_u32      v49, vcc_lo, s14, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, s15, v48, vcc_lo
  v_mul_lo_u32      v47, v46, s26
  v_mul_hi_u32      v48, v46, s26
  v_add_co_u32      v49, vcc_lo, v49, v47
  v_add_co_ci_u32_e32 v50, vcc_lo, v50, v48, vcc_lo
  v_add_co_u32      v49, vcc_lo, v49, v42
  v_add_co_ci_u32_e32 v50, vcc_lo, 0, v50, vcc_lo
  global_store_b32  v[49:50], v0, off
  s_add_u32    s32, s32, 1
  s_branch .Lpq4t32_zloop

.Lpq4t32_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// Coalesced BK=64 64x32x64 GFX11 WMMA MoE GEMM for BF16/F16 (moe_plan_t32)!
//   16 rows x 8 lanes/row (b128 = 8 halfs/lane = 64 halfs = 128 B/row, 100% coalesced!),
//   4 W passes + 2 X passes -> 8x v_wmma_f32_16x16x16_{bf16,f16} per barrier pair!
//   Works for ANY (K % 16 == 0). LDS = 14,080 B (4 WGs/CU).
// =============================================================================
inline void append_mul_mat_id_wmma_16b_t32(std::string & s, const char * name, bool is_bf16, bool is_gfx12 = false) {
    const std::string pfx = std::string(".L") + name + "_";
    const char * wmma_op = is_bf16 ? "v_wmma_f32_16x16x16_bf16" : "v_wmma_f32_16x16x16_f16";
    s += "\n.kernel "; s += name; s += "\n";
    s += R"ASM(  .workgroup_id x y z
  .vgprs 64
  .sgprs 48
  .lds 14080
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  v_mov_b32_e32 v63, v0
  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; plan32_va, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K (elems), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s34, s2, 6                 ; n_base = wg_x * 64
  s_cmp_ge_u32 s34, s17
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; task_base = plan32_va + wg_z * 136 -> s[12:13]
  s_mul_i32    s31, s4, 136
  s_mul_hi_u32 s32, s4, 136
  s_add_u32    s12, s12, s31
  s_addc_u32   s13, s13, s32
  s_load_b64   s[28:29], s[12:13], 0x0    ; s28 = expert, s29 = cnt (0..32)
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit

  ; Fast skip_zero (n_x bit 31): exit immediately for invalid expert buckets without touching LDS!
  s_cmp_ge_u32 s28, s18
  s_cbranch_scc0 )ASM" + pfx + R"ASM(not_inv
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
)ASM" + pfx + R"ASM(not_inv:

  ; Cache sh_pairs[0..cnt-1] into LDS 13824..13951 (threads 0..31)
  v_cmp_gt_u32_e32 vcc_lo, s29, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(pairs_dn
  v_lshlrev_b32_e32 v40, 2, v63
  v_add_nc_u32_e32  v41, 8, v40
  global_load_b32   v42, v41, s[12:13]
  s_waitcnt vmcnt(0)
  ds_store_b32      v40, v42 offset:13824
)ASM" + pfx + R"ASM(pairs_dn:
  s_mov_b32 exec_lo, s35
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_ge_u32 s28, s18
  s_cbranch_scc1 )ASM" + pfx + R"ASM(zero

  ; src0_exp = src0 + expert * nb02 -> s[8:9]
  s_mul_i32    s31, s28, s21
  s_mul_hi_u32 s32, s28, s21
  s_add_u32    s8,  s8,  s31
  s_addc_u32   s9,  s9,  s32
)ASM";
    for (int i = 0; i < 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += R"ASM(
  ; Coalesced 16 rows x 8 lanes/row loader setup (8 halfs = 16 B/lane -> 64 halfs/row!)
  v_lshrrev_b32_e32 v40, 3, v63           ; load_row (0..15)
  v_and_b32_e32     v41, 7, v63           ; load_k8  (0..7)
  v_add_nc_u32_e32  v53, s34, v40         ; n_global0 = n_base + load_row
  v_lshlrev_b32_e32 v48, 4, v41           ; load_k8 * 16 B (W lane offset)

  ; w_base_ptr = src0_exp + n_global0 * nb01 + load_k8 * 16 -> v[42:43]
  v_mul_lo_u32      v56, v53, s20
  v_mul_hi_u32      v57, v53, s20
  v_add_co_u32      v42, vcc_lo, s8, v56
  v_add_co_ci_u32_e32 v43, vcc_lo, s9, v57, vcc_lo
  v_add_co_u32      v42, vcc_lo, v42, v48
  v_add_co_ci_u32_e32 v43, vcc_lo, 0, v43, vcc_lo

  ; s[30:31] = 16 * nb01
  s_mul_i32    s30, s20, 16
  s_mul_hi_u32 s31, s20, 16

  ; lds_w_wr = load_row * 144 + load_k8 * 16 -> v49; lds_x_wr = 9216 + v49 -> v50
  v_mul_lo_u32      v49, v40, 144
  v_add_nc_u32_e32  v49, v49, v48
  v_add_nc_u32_e32  v50, 9216, v49
  v_lshlrev_b32_e32 v54, 5, v41           ; x_k8_bytes = load_k8 * 32

  ; Precompute x0_ptr (0..15) -> v[44:45] and x1_ptr (16..31) -> v[46:47]
  v_mov_b32_e32 v44, s10
  v_mov_b32_e32 v45, s11
  v_cmp_gt_u32_e32 vcc_lo, s29, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(x0p_dn
  v_lshlrev_b32_e32 v55, 2, v40
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v57, 255, v55
  v_mul_lo_u32      v58, v56, s23
  v_mul_hi_u32      v59, v56, s23
  v_add_co_u32      v44, vcc_lo, v44, v58
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v59, vcc_lo
  s_and_b32    s38, s19, 0x7fffffff
  s_cmp_gt_u32 s38, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(x0p_dn
  v_mul_lo_u32      v58, v57, s22
  v_mul_hi_u32      v59, v57, s22
  v_add_co_u32      v44, vcc_lo, v44, v58
  v_add_co_ci_u32_e32 v45, vcc_lo, v45, v59, vcc_lo
)ASM" + pfx + R"ASM(x0p_dn:
  s_mov_b32 exec_lo, s35

  v_mov_b32_e32 v46, s10
  v_mov_b32_e32 v47, s11
  v_add_nc_u32_e32 v55, 16, v40
  v_cmp_gt_u32_e32 vcc_lo, s29, v55
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(x1p_dn
  v_lshlrev_b32_e32 v55, 2, v55
  ds_load_b32       v55, v55 offset:13824
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32_e32 v56, 8, v55
  v_and_b32_e32     v57, 255, v55
  v_mul_lo_u32      v58, v56, s23
  v_mul_hi_u32      v59, v56, s23
  v_add_co_u32      v46, vcc_lo, v46, v58
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v59, vcc_lo
  s_and_b32    s38, s19, 0x7fffffff
  s_cmp_gt_u32 s38, 1
  s_cbranch_scc0 )ASM" + pfx + R"ASM(x1p_dn
  v_mul_lo_u32      v58, v57, s22
  v_mul_hi_u32      v59, v57, s22
  v_add_co_u32      v46, vcc_lo, v46, v58
  v_add_co_ci_u32_e32 v47, vcc_lo, v47, v59, vcc_lo
)ASM" + pfx + R"ASM(x1p_dn:
  s_mov_b32 exec_lo, s35

  v_and_b32_e32     v55, 15, v63
  v_lshrrev_b32_e32 v56, 5,  v63
  v_lshlrev_b32_e32 v56, 4,  v56
  v_add_nc_u32_e32  v56, v56, v55
  v_mul_lo_u32      v51, v56, 144         ; w_rd
  v_mul_lo_u32      v52, v55, 144
  v_add_nc_u32_e32  v52, 9216, v52        ; x0_rd (x1_rd is +2304!)
)ASM";
    if (is_gfx12) {
        s += R"ASM(  v_bfe_u32         v55, v63, 4, 1
  v_lshlrev_b32_e32 v55, 4,   v55
  v_add_nc_u32_e32  v51, v51, v55
  v_add_nc_u32_e32  v52, v52, v55
)ASM";
    }
    s += R"ASM(  s_mov_b32         s39, 0x07060302       ; BF16 pack permute mask

  s_mov_b32 s32, 0                        ; k0 = 0, 64, ...
  s_mov_b32 s33, 0                        ; w_k_bytes = 0, 128, ...
)ASM" + pfx + R"ASM(kloop:
  s_cmp_lt_u32 s32, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(store

  v_lshlrev_b32_e32 v55, 3, v41
  v_add_nc_u32_e32  v55, s32, v55
  v_cmp_gt_u32_e32  vcc_lo, s16, v55
  s_mov_b32         s36, vcc_lo           ; k_ok mask (handles K % 64 != 0!)

  ; Issue ALL 4 coalesced W row-passes (b128 each = 64 halfs/row!)
  v_add_co_u32      v59, vcc_lo, v42, s33
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v43, vcc_lo
)ASM";
    for (int p = 0; p < 4; ++p) {
        char wp[512];
        std::snprintf(wp, sizeof(wp),
            "  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n  v_mov_b32_e32 v%d, 0\n"
            "  v_add_nc_u32_e32 v61, %d, v53\n"
            "  v_cmp_gt_u32_e32 vcc_lo, s17, v61\n"
            "  s_and_b32        s37, s36, vcc_lo\n"
            "  s_and_saveexec_b32 s35, s37\n"
            "  s_cbranch_execz %swp%d\n"
            "  global_load_b128 v[%d:%d], v[59:60], off\n"
            "%swp%d:\n"
            "  s_mov_b32 exec_lo, s35\n%s",
            16 + p * 4, 17 + p * 4, 18 + p * 4, 19 + p * 4,
            p * 16, pfx.c_str(), p, 16 + p * 4, 19 + p * 4, pfx.c_str(), p,
            (p < 3) ? "  v_add_co_u32 v59, vcc_lo, s30, v59\n  v_add_co_ci_u32_e32 v60, vcc_lo, s31, v60, vcc_lo\n" : "");
        s += wp;
    }
    s += R"ASM(
  ; Issue X pass 0 (tokens 0..15) concurrently with W loads!
  s_lshl_b32        s38, s32, 2
  v_add_nc_u32_e32  v58, s38, v54
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_cmp_gt_u32_e32  vcc_lo, s29, v40
  s_and_b32         s37, s36, vcc_lo
  s_and_saveexec_b32 s35, s37
  s_cbranch_execz )ASM" + pfx + R"ASM(x0_ld_sk
  v_add_co_u32      v59, vcc_lo, v44, v58
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v45, vcc_lo
  global_load_b128  v[32:35], v[59:60], off
  global_load_b128  v[36:39], v[59:60], off offset:16
)ASM" + pfx + R"ASM(x0_ld_sk:
  s_mov_b32 exec_lo, s35

  ; Wait for W loads (vmcnt(2) when X0 issued, or safe vmcnt(0) -> store W + pack X0)
  s_waitcnt vmcnt(0)
  ds_store_b128 v49, v[16:19] offset:0
  ds_store_b128 v49, v[20:23] offset:2304
  ds_store_b128 v49, v[24:27] offset:4608
  ds_store_b128 v49, v[28:31] offset:6912
)ASM";
    if (is_bf16) {
        s += R"ASM(  v_perm_b32 v16, v33, v32, s39
  v_perm_b32 v17, v35, v34, s39
  v_perm_b32 v18, v37, v36, s39
  v_perm_b32 v19, v39, v38, s39
)ASM";
    } else {
        s += R"ASM(  v_cvt_pkrtz_f16_f32_e32 v16, v32, v33
  v_cvt_pkrtz_f16_f32_e32 v17, v34, v35
  v_cvt_pkrtz_f16_f32_e32 v18, v36, v37
  v_cvt_pkrtz_f16_f32_e32 v19, v38, v39
)ASM";
    }
    s += R"ASM(  ds_store_b128 v50, v[16:19] offset:0

  ; X pass 1 (tokens 16..31, skipped when cnt <= 16!)
  s_cmp_gt_u32 s29, 16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(x1_skip
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  v_add_nc_u32_e32  v61, 16, v40
  v_cmp_gt_u32_e32  vcc_lo, s29, v61
  s_and_b32         s37, s36, vcc_lo
  s_and_saveexec_b32 s35, s37
  s_cbranch_execz )ASM" + pfx + R"ASM(x1_ld_sk
  v_add_co_u32      v59, vcc_lo, v46, v58
  v_add_co_ci_u32_e32 v60, vcc_lo, 0, v47, vcc_lo
  global_load_b128  v[32:35], v[59:60], off
  global_load_b128  v[36:39], v[59:60], off offset:16
)ASM" + pfx + R"ASM(x1_ld_sk:
  s_mov_b32 exec_lo, s35
  s_waitcnt vmcnt(0)
)ASM";
    if (is_bf16) {
        s += R"ASM(  v_perm_b32 v16, v33, v32, s39
  v_perm_b32 v17, v35, v34, s39
  v_perm_b32 v18, v37, v36, s39
  v_perm_b32 v19, v39, v38, s39
)ASM";
    } else {
        s += R"ASM(  v_cvt_pkrtz_f16_f32_e32 v16, v32, v33
  v_cvt_pkrtz_f16_f32_e32 v17, v34, v35
  v_cvt_pkrtz_f16_f32_e32 v18, v36, v37
  v_cvt_pkrtz_f16_f32_e32 v19, v38, v39
)ASM";
    }
    s += R"ASM(  ds_store_b128 v50, v[16:19] offset:2304
)ASM" + pfx + R"ASM(x1_skip:
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; 4x or 8x WMMA across kk = 0, 16, 32, 48!
  s_cmp_gt_u32 s29, 16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(wmma4
)ASM";
    for (int kk = 0; kk < 4; ++kk) {
        int off = kk * 32;
        char wb[768];
        if (is_gfx12) {
            std::snprintf(wb, sizeof(wb),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[32:35], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(1)\n"
                "  %s v[0:7],  v[24:27], v[16:19], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[8:15], v[32:35], v[16:19], v[8:15]\n",
                off, off, 2304 + off, wmma_op, wmma_op);
        } else {
            std::snprintf(wb, sizeof(wb),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[20:23], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  ds_load_b128 v[32:35], v52 offset:%d\n"
                "  ds_load_b128 v[36:39], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(2)\n"
                "  %s v[0:7],  v[24:31], v[16:23], v[0:7]\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[8:15], v[32:39], v[16:23], v[8:15]\n",
                off, off + 16, off, off + 16, 2304 + off, 2304 + off + 16, wmma_op, wmma_op);
        }
        s += wb;
    }
    s += "  s_branch " + pfx + "knext\n" + pfx + "wmma4:\n";
    for (int kk = 0; kk < 4; ++kk) {
        int off = kk * 32;
        char wb[512];
        if (is_gfx12) {
            std::snprintf(wb, sizeof(wb),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[0:7], v[24:27], v[16:19], v[0:7]\n",
                off, off, wmma_op);
        } else {
            std::snprintf(wb, sizeof(wb),
                "  ds_load_b128 v[16:19], v51 offset:%d\n"
                "  ds_load_b128 v[20:23], v51 offset:%d\n"
                "  ds_load_b128 v[24:27], v52 offset:%d\n"
                "  ds_load_b128 v[28:31], v52 offset:%d\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  %s v[0:7], v[24:31], v[16:23], v[0:7]\n",
                off, off + 16, off, off + 16, wmma_op);
        }
        s += wb;
    }
    s += pfx + R"ASM(knext:
  s_barrier
  s_add_u32 s32, s32, 64
  s_add_u32 s33, s33, 128
  s_branch )ASM" + pfx + R"ASM(kloop

)ASM" + pfx + R"ASM(store:
  v_and_b32_e32     v40, 15, v63
  v_lshrrev_b32_e32 v41, 5,  v63
  v_lshlrev_b32_e32 v41, 4,  v41
  v_add_nc_u32_e32  v41, v41, v40
  v_add_nc_u32_e32  v48, s34, v41         ; r_out
  v_bfe_u32         v49, v63, 4, 1        ; half (0 or 1)
)ASM";
    if (is_gfx12) {
        s += "  v_lshlrev_b32_e32 v49, 3, v49\n";
    }
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s17, v48
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_lshlrev_b32_e32 v50, 2, v48
)ASM";
    for (int k = 0; k < 16; ++k) {
        if (k == 8) {
            s += "  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 " + pfx + "exit\n";
        }
        char sb[1024];
        const int t_off = is_gfx12 ? ((k < 8) ? k : (k + 8)) : (k * 2);
        std::snprintf(sb, sizeof(sb),
            "  v_add_nc_u32_e32  v51, %d, v49\n"
            "  v_cmp_gt_u32_e32  vcc_lo, s29, v51\n"
            "  s_and_saveexec_b32 s36, vcc_lo\n"
            "  s_cbranch_execz   %ssk%d\n"
            "  v_lshlrev_b32_e32 v52, 2, v51\n"
            "  ds_load_b32       v53, v52 offset:13824\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_lshrrev_b32_e32 v54, 8, v53\n"
            "  v_and_b32_e32     v53, 0xff, v53\n"
            "  v_mul_lo_u32      v55, v53, s26\n"
            "  v_mul_hi_u32      v56, v53, s26\n"
            "  v_add_co_u32      v55, vcc_lo, s14, v55\n"
            "  v_add_co_ci_u32_e32 v56, vcc_lo, s15, v56, vcc_lo\n"
            "  v_mul_lo_u32      v57, v54, s27\n"
            "  v_mul_hi_u32      v58, v54, s27\n"
            "  v_add_co_u32      v55, vcc_lo, v55, v57\n"
            "  v_add_co_ci_u32_e32 v56, vcc_lo, v56, v58, vcc_lo\n"
            "  v_add_co_u32      v55, vcc_lo, v55, v50\n"
            "  v_add_co_ci_u32_e32 v56, vcc_lo, 0, v56, vcc_lo\n"
            "  global_store_b32  v[55:56], v%d, off\n"
            "%ssk%d:\n"
            "  s_mov_b32 exec_lo, s36\n",
            t_off, pfx.c_str(), k, k, pfx.c_str(), k);
        s += sb;
    }
    s += "  s_branch " + pfx + "exit\n\n" + pfx + R"ASM(zero:
  v_cmp_gt_u32_e32  vcc_lo, 64, v63
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_add_nc_u32_e32  v48, s34, v63
  v_cmp_gt_u32_e32  vcc_lo, s17, v48
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_lshlrev_b32_e32 v50, 2, v48
  v_mov_b32_e32     v16, 0
  s_mov_b32         s37, 0
)ASM" + pfx + R"ASM(zlp:
  s_cmp_lt_u32 s37, s29
  s_cbranch_scc0 )ASM" + pfx + R"ASM(exit
  s_lshl_b32   s38, s37, 2
  s_add_u32    s38, s38, 8
  s_load_b32   s38, s[12:13], s38
  s_waitcnt lgkmcnt(0)
  s_lshr_b32   s39, s38, 8
  s_and_b32    s38, s38, 0xff
  s_mul_i32    s40, s38, s26
  s_mul_hi_u32 s41, s38, s26
  s_add_u32    s40, s14, s40
  s_addc_u32   s41, s15, s41
  s_mul_i32    s42, s39, s27
  s_mul_hi_u32 s43, s39, s27
  s_add_u32    s40, s40, s42
  s_addc_u32   s41, s41, s43
  global_store_b32 v50, v16, s[40:41]
  s_add_u32    s37, s37, 1
  s_branch )ASM" + pfx + R"ASM(zlp
)ASM" + pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// Zero-LDS Wave32 (32 threads/WG, 4 rows/WG, ZERO s_barrier!) Q4_K matvec.
// Ideal for high-N / moderate-K decode (e.g. Zaya lm_head K=2048, N=262272):
// eliminates 65k s_barrier + 4-wave LDS combines for 220+ GB/s LPDDR5X peak!
// =============================================================================
inline void append_mul_mat_w32_q4_K(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q4_K
  .workgroup_id x y z
  .vgprs 40
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk (ne0/256), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmw32q4k_no_z
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmw32q4k_z_div_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmw32q4k_z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmw32q4k_z_div_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmw32q4k_z_div
.Lmmw32q4k_z_div_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmw32q4k_no_z:

  ; 4 independent wave32s per WG = 16 rows/WG (ZERO LDS, ZERO s_barrier!)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id = tid >> 5 (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane = tid & 31 (0..31)
  v_readfirstlane_b32 s29, v1             ; wave_id uniform per wave
  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s29, s29, 2                ; wave_id * 4
  s_add_u32    s28, s28, s29              ; s28 = r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmw32q4k_exit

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
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v27, 3,  v0           ; g = lane >> 3 (0..3)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16 (0 or 16)
  v_and_b32_e32     v7,  7,  v0           ; sub = lane & 7 (0..7)
  v_lshlrev_b32_e32 v7,  2,  v7           ; l4 = sub * 4 (0..28)
  v_lshlrev_b32_e32 v5,  6,  v27          ; g * 64
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5           ; x_lo byte off = (g*64 + l4) * 4
  v_lshlrev_b32_e32 v8,  2,  v0           ; lane * 4
  v_add_nc_u32_e32  v8,  16, v8           ; qs_off = 16 + lane * 4
  v_and_b32_e32     v6,  3,  v0           ; lane & 3
  v_lshlrev_b32_e32 v6,  2,  v6           ; hdr_off = (lane & 3) * 4 (16 B header via L0$!)
  s_mov_b32         s25, 0                ; b = 0
  s_mov_b32         s26, 0                ; blk_byte_off (steps by 144)
.Lmmw32q4k_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmw32q4k_reduce
  s_load_b128      s[36:39], s[8:9],   s26
  s_load_b128      s[40:43], s[10:11], s26
  s_load_b128      s[44:47], s[12:13], s26
  s_load_b128      s[48:51], s[14:15], s26
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v20, v8, s[8:9]
  global_load_b32  v21, v8, s[10:11]
  global_load_b32  v22, v8, s[12:13]
  global_load_b32  v23, v8, s[14:15]
  s_waitcnt vmcnt(4)
  v_add_f32_e32    v24, v12, v13
  v_add_f32_e32    v28, v14, v15
  v_add_f32_e32    v24, v24, v28
  v_add_f32_e32    v25, v16, v17
  v_add_f32_e32    v28, v18, v19
  v_add_f32_e32    v25, v25, v28
  s_waitcnt lgkmcnt(0)
)ASM";
    const int hsgpr[4] = { 36, 40, 44, 48 };
    const int wwait[4] = { 3, 2, 1, 0 };
    for (int r = 0; r < 4; ++r) {
        int hs = hsgpr[r];
        int vq = 20 + r;
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_mov_b32_e32     v32, s%d\n"
            "  v_lshrrev_b32_e32 v33, 16,     v32\n"
            "  v_and_b32_e32     v32, 0xffff, v32\n"
            "  v_cvt_f32_f16_e32 v32, v32\n"
            "  v_cvt_f32_f16_e32 v33, v33\n"
            "  v_mov_b32_e32     v28, s%d\n"
            "  v_mov_b32_e32     v29, s%d\n"
            "  v_mov_b32_e32     v30, s%d\n"
            "  v_lshrrev_b32_e32 v28, v26, v28\n"
            "  v_lshrrev_b32_e32 v29, v26, v29\n"
            "  v_lshrrev_b32_e32 v30, v26, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
            "  v_and_b32_e32     v34, 63, v28\n"
            "  v_and_b32_e32     v35, 63, v29\n"
            "  v_bfe_u32         v36, v28, 8, 6\n"
            "  v_bfe_u32         v37, v29, 8, 6\n"
            "  v_and_b32_e32     v38, 15, v30\n"
            "  v_lshrrev_b32_e32 v39, 2,  v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 4, 4\n"
            "  v_lshrrev_b32_e32 v39, 2,  v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 8, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 12, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_cvt_f32_u32_e32 v36, v36\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_mul_f32_e32     v34, v32, v34\n"
            "  v_mul_f32_e32     v35, v33, v35\n"
            "  v_mul_f32_e32     v36, v32, v36\n"
            "  v_mul_f32_e32     v37, v33, v37\n"
            "  v_and_b32_e32     v38, 15, v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v28, v38, v12\n"
            "  v_bfe_u32         v38, v%d, 8,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v13\n"
            "  v_bfe_u32         v38, v%d, 16, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v14\n"
            "  v_bfe_u32         v38, v%d, 24, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v15\n"
            "  v_bfe_u32         v38, v%d, 4,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v29, v38, v16\n"
            "  v_bfe_u32         v38, v%d, 12, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v17\n"
            "  v_bfe_u32         v38, v%d, 20, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v18\n"
            "  v_lshrrev_b32_e32 v38, 28,  v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v19\n"
            "  v_fmac_f32_e32    v%d, v34, v28\n"
            "  v_fmac_f32_e32    v%d, v36, v29\n"
            "  v_mul_f32_e32     v38, v35, v24\n"
            "  v_fmac_f32_e32    v38, v37, v25\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            wwait[r], hs, hs + 1, hs + 2, hs + 3,
            vq, vq, vq, vq, vq, vq, vq, vq,
            r + 1, r + 1, r + 1, r + 1);
        s += buf;
    }
    s += R"ASM(  s_add_u32         s26, s26,  144
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
  s_branch .Lmmw32q4k_qloop
.Lmmw32q4k_reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmw32q4k_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmw32q4k_exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmmw32q4k_exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmw32q4k_exit
  global_store_b32 v32, v4, s[30:31] offset:12
.Lmmw32q4k_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_mul_mat_w32_q5_K(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q5_K
  .workgroup_id x y z
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk (ne0/256), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmw32q5k_no_z
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmw32q5k_z_div_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmw32q5k_z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmw32q5k_z_div_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmw32q5k_z_div
.Lmmw32q5k_z_div_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmw32q5k_no_z:

  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_lshl_b32   s28, s2,  4
  s_lshl_b32   s29, s29, 2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmw32q5k_exit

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
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v27, 3,  v0           ; g = lane >> 3 (0..3)
  v_lshlrev_b32_e32 v45, 1,  v27          ; g * 2 (0, 2, 4, 6)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16
  v_and_b32_e32     v7,  7,  v0           ; sub = lane & 7 (0..7)
  v_lshlrev_b32_e32 v7,  2,  v7           ; l4 = sub * 4 (0..28)
  v_add_nc_u32_e32  v44, 16, v7           ; qh_off = 16 + l4
  v_lshlrev_b32_e32 v5,  6,  v27          ; g * 64
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5           ; x_lo byte off = (g*64 + l4) * 4
  v_lshlrev_b32_e32 v8,  2,  v0           ; lane * 4
  v_add_nc_u32_e32  v8,  48, v8           ; qs_off = 48 + lane * 4
  v_and_b32_e32     v6,  3,  v0           ; lane & 3
  v_lshlrev_b32_e32 v6,  2,  v6           ; hdr_off = (lane & 3) * 4
  s_mov_b32         s25, 0                ; b = 0
.Lmmw32q5k_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmw32q5k_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v9,  v6,  s[8:9]
  global_load_b32  v10, v6,  s[10:11]
  global_load_b32  v11, v6,  s[12:13]
  global_load_b32  v31, v6,  s[14:15]
  global_load_b32  v40, v44, s[8:9]
  global_load_b32  v41, v44, s[10:11]
  global_load_b32  v42, v44, s[12:13]
  global_load_b32  v43, v44, s[14:15]
  global_load_b32  v20, v8,  s[8:9]
  global_load_b32  v21, v8,  s[10:11]
  global_load_b32  v22, v8,  s[12:13]
  global_load_b32  v23, v8,  s[14:15]
  s_waitcnt vmcnt(12)
  v_add_f32_e32    v24, v12, v13
  v_add_f32_e32    v28, v14, v15
  v_add_f32_e32    v24, v24, v28
  v_add_f32_e32    v25, v16, v17
  v_add_f32_e32    v28, v18, v19
  v_add_f32_e32    v25, v25, v28
)ASM";
    const int hvgpr[4] = { 9, 10, 11, 31 };
    const int wwait[4] = { 3, 2, 1, 0 };
    for (int r = 0; r < 4; ++r) {
        int hv  = hvgpr[r];
        int vq  = 20 + r;
        int vqh = 40 + r;
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_readlane_b32    s36, v%d, 0\n"
            "  v_readlane_b32    s37, v%d, 1\n"
            "  v_readlane_b32    s38, v%d, 2\n"
            "  v_readlane_b32    s39, v%d, 3\n"
            "  v_mov_b32_e32     v32, s36\n"
            "  v_lshrrev_b32_e32 v33, 16,     v32\n"
            "  v_and_b32_e32     v32, 0xffff, v32\n"
            "  v_cvt_f32_f16_e32 v32, v32\n"
            "  v_cvt_f32_f16_e32 v33, v33\n"
            "  v_mov_b32_e32     v28, s37\n"
            "  v_mov_b32_e32     v29, s38\n"
            "  v_mov_b32_e32     v30, s39\n"
            "  v_lshrrev_b32_e32 v28, v26, v28\n"
            "  v_lshrrev_b32_e32 v29, v26, v29\n"
            "  v_lshrrev_b32_e32 v30, v26, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
            "  v_and_b32_e32     v34, 63, v28\n"
            "  v_and_b32_e32     v35, 63, v29\n"
            "  v_bfe_u32         v36, v28, 8, 6\n"
            "  v_bfe_u32         v37, v29, 8, 6\n"
            "  v_and_b32_e32     v38, 15, v30\n"
            "  v_lshrrev_b32_e32 v39, 2,  v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 4, 4\n"
            "  v_lshrrev_b32_e32 v39, 2,  v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 8, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 12, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_cvt_f32_u32_e32 v36, v36\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_mul_f32_e32     v34, v32, v34\n"
            "  v_mul_f32_e32     v35, v33, v35\n"
            "  v_mul_f32_e32     v36, v32, v36\n"
            "  v_mul_f32_e32     v37, v33, v37\n"
            "  v_lshrrev_b32_e32 v46, v45, v%d\n"
            "  v_and_b32_e32     v38, 15,  v%d\n"
            "  v_and_b32_e32     v47, 1,   v46\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v28, v38, v12\n"
            "  v_bfe_u32         v38, v%d, 8,  4\n"
            "  v_bfe_u32         v47, v46, 8,  1\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v13\n"
            "  v_bfe_u32         v38, v%d, 16, 4\n"
            "  v_bfe_u32         v47, v46, 16, 1\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v14\n"
            "  v_bfe_u32         v38, v%d, 24, 4\n"
            "  v_bfe_u32         v47, v46, 24, 1\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v15\n"
            "  v_bfe_u32         v38, v%d, 4,  4\n"
            "  v_bfe_u32         v47, v46, 1,  1\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v29, v38, v16\n"
            "  v_bfe_u32         v38, v%d, 12, 4\n"
            "  v_bfe_u32         v47, v46, 9,  1\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v17\n"
            "  v_bfe_u32         v38, v%d, 20, 4\n"
            "  v_bfe_u32         v47, v46, 17, 1\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v18\n"
            "  v_lshrrev_b32_e32 v38, 28,  v%d\n"
            "  v_bfe_u32         v47, v46, 25, 1\n"
            "  v_lshl_or_b32     v38, v47, 4, v38\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v19\n"
            "  v_fmac_f32_e32    v%d, v34, v28\n"
            "  v_fmac_f32_e32    v%d, v36, v29\n"
            "  v_mul_f32_e32     v38, v35, v24\n"
            "  v_fmac_f32_e32    v38, v37, v25\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            wwait[r], hv, hv, hv, hv, vqh,
            vq, vq, vq, vq, vq, vq, vq, vq,
            r + 1, r + 1, r + 1, r + 1);
        s += buf;
    }
    s += R"ASM(  v_add_nc_u32_e32  v6,  176,  v6
  v_add_nc_u32_e32  v44, 176,  v44
  v_add_nc_u32_e32  v8,  176,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
  s_branch .Lmmw32q5k_qloop

.Lmmw32q5k_reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmw32q5k_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmw32q5k_exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmmw32q5k_exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmw32q5k_exit
  global_store_b32 v32, v4, s[30:31] offset:12
.Lmmw32q5k_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_mul_mat_id_w32_q4_K(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_q4_K
  .workgroup_id x y z
  .vgprs 40
  .sgprs 48
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=ids, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K_blk (ne0/256), s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id = tid >> 5 (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane = tid & 31 (0..31)
  v_readfirstlane_b32 s29, v1             ; wave_id uniform per wave
  s_waitcnt lgkmcnt(0)

  ; 4 independent wave32s per WG = 16 rows/WG (ZERO LDS, ZERO s_barrier!)
  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s29, s29, 2                ; wave_id * 4
  s_add_u32    s28, s28, s29              ; s28 = r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidw32q4k_exit

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidw32q4k_zero

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidw32q4k_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidw32q4k_nox:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v27, 3,  v0           ; g = lane >> 3 (0..3)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16 (0 or 16)
  v_and_b32_e32     v7,  7,  v0           ; sub = lane & 7 (0..7)
  v_lshlrev_b32_e32 v7,  2,  v7           ; l4 = sub * 4 (0..28)
  v_lshlrev_b32_e32 v5,  6,  v27          ; g * 64
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5           ; x_lo byte off = (g*64 + l4) * 4
  v_lshlrev_b32_e32 v8,  2,  v0           ; lane * 4
  v_add_nc_u32_e32  v8,  16, v8           ; qs_off = 16 + lane * 4
  v_and_b32_e32     v6,  3,  v0           ; lane & 3
  v_lshlrev_b32_e32 v6,  2,  v6           ; hdr_off = (lane & 3) * 4 (16 B header via L0$!)
  s_mov_b32         s25, 0                ; b = 0
.Lmmidw32q4k_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidw32q4k_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v9,  v6, s[8:9]
  global_load_b32  v10, v6, s[10:11]
  global_load_b32  v11, v6, s[12:13]
  global_load_b32  v31, v6, s[14:15]
  global_load_b32  v20, v8, s[8:9]
  global_load_b32  v21, v8, s[10:11]
  global_load_b32  v22, v8, s[12:13]
  global_load_b32  v23, v8, s[14:15]
  s_waitcnt vmcnt(8)
  v_add_f32_e32    v24, v12, v13
  v_add_f32_e32    v28, v14, v15
  v_add_f32_e32    v24, v24, v28
  v_add_f32_e32    v25, v16, v17
  v_add_f32_e32    v28, v18, v19
  v_add_f32_e32    v25, v25, v28
)ASM";
    const int hvgpr[4] = { 9, 10, 11, 31 };
    const int wwait[4] = { 3, 2, 1, 0 };
    for (int r = 0; r < 4; ++r) {
        int hv = hvgpr[r];
        int vq = 20 + r;
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_readlane_b32    s36, v%d, 0\n"
            "  v_readlane_b32    s37, v%d, 1\n"
            "  v_readlane_b32    s38, v%d, 2\n"
            "  v_readlane_b32    s39, v%d, 3\n"
            "  v_mov_b32_e32     v32, s36\n"
            "  v_lshrrev_b32_e32 v33, 16,     v32\n"
            "  v_and_b32_e32     v32, 0xffff, v32\n"
            "  v_cvt_f32_f16_e32 v32, v32\n"
            "  v_cvt_f32_f16_e32 v33, v33\n"
            "  v_mov_b32_e32     v28, s37\n"
            "  v_mov_b32_e32     v29, s38\n"
            "  v_mov_b32_e32     v30, s39\n"
            "  v_lshrrev_b32_e32 v28, v26, v28\n"
            "  v_lshrrev_b32_e32 v29, v26, v29\n"
            "  v_lshrrev_b32_e32 v30, v26, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
            "  v_and_b32_e32     v34, 63, v28\n"
            "  v_and_b32_e32     v35, 63, v29\n"
            "  v_bfe_u32         v36, v28, 8, 6\n"
            "  v_bfe_u32         v37, v29, 8, 6\n"
            "  v_and_b32_e32     v38, 15, v30\n"
            "  v_lshrrev_b32_e32 v39, 2,  v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 4, 4\n"
            "  v_lshrrev_b32_e32 v39, 2,  v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 8, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 12, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_cvt_f32_u32_e32 v36, v36\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_mul_f32_e32     v34, v32, v34\n"
            "  v_mul_f32_e32     v35, v33, v35\n"
            "  v_mul_f32_e32     v36, v32, v36\n"
            "  v_mul_f32_e32     v37, v33, v37\n"
            "  v_and_b32_e32     v38, 15, v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v28, v38, v12\n"
            "  v_bfe_u32         v38, v%d, 8,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v13\n"
            "  v_bfe_u32         v38, v%d, 16, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v14\n"
            "  v_bfe_u32         v38, v%d, 24, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v15\n"
            "  v_bfe_u32         v38, v%d, 4,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v29, v38, v16\n"
            "  v_bfe_u32         v38, v%d, 12, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v17\n"
            "  v_bfe_u32         v38, v%d, 20, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v18\n"
            "  v_lshrrev_b32_e32 v38, 28,  v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v19\n"
            "  v_fmac_f32_e32    v%d, v34, v28\n"
            "  v_fmac_f32_e32    v%d, v36, v29\n"
            "  v_mul_f32_e32     v38, v35, v24\n"
            "  v_fmac_f32_e32    v38, v37, v25\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            wwait[r], hv, hv, hv, hv,
            vq, vq, vq, vq, vq, vq, vq, vq,
            r + 1, r + 1, r + 1, r + 1);
        s += buf;
    }
    s += R"ASM(  v_add_nc_u32_e32  v6,  144,  v6
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
  s_branch .Lmmidw32q4k_qloop

.Lmmidw32q4k_reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidw32q4k_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidw32q4k_exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmmidw32q4k_exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmidw32q4k_exit
  global_store_b32 v32, v4, s[30:31] offset:12
  s_branch .Lmmidw32q4k_exit

.Lmmidw32q4k_zero:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 .Lmmidw32q4k_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidw32q4k_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidw32q4k_exit
  global_store_b32 v32, v1, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmmidw32q4k_exit
  global_store_b32 v32, v1, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmidw32q4k_exit
  global_store_b32 v32, v1, s[30:31] offset:12
.Lmmidw32q4k_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_w32_q6_K: Zero-LDS, zero-s_barrier WG=128 (4 waves x 4 rows = 16 rows/WG)
//   Q6_K matvec! Uses 1-load u16 header (scales[0..15] + d in 18 B) + v_readlane /
//   ds_bpermute_b32 (3 VMEM loads/row instead of 5!).
//   Grid = { ceil(N/16), M, ne2 }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_w32_q6_K(std::string & s, const char * name, bool wg128) {
    const std::string pfx = std::string(".L") + name + "_";
    s += "\n.kernel "; s += name; s += R"ASM(
  .workgroup_id x y z
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 64
)ASM";
    s += wg128 ? "  .max_workgroup_size 128\n" : "  .max_workgroup_size 32\n";
    s += R"ASM(  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk (ne0/256), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM" + pfx + R"ASM(no_z
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 )ASM" + pfx + R"ASM(z_div_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
)ASM" + pfx + R"ASM(z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 )ASM" + pfx + R"ASM(z_div_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch )ASM" + pfx + R"ASM(z_div
)ASM" + pfx + R"ASM(z_div_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM" + pfx + R"ASM(no_z:
)ASM";
    if (wg128) {
        s += R"ASM(  ; 4 independent wave32s per WG = 16 rows/WG (ZERO LDS, ZERO s_barrier!)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id = tid >> 5 (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane = tid & 31 (0..31)
  v_readfirstlane_b32 s29, v1
  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s29, s29, 2                ; wave_id * 4
  s_add_u32    s28, s28, s29              ; s28 = r0
)ASM";
    } else {
        s += "  s_lshl_b32   s28, s2,  2                ; wg_x * 4 (1 wave32 = 4 rows/WG!)\n";
    }
    s += "  s_cmp_ge_u32 s28, s17\n  s_cbranch_scc1 " + pfx + "exit\n";
    s += R"ASM(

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
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  ; Lane geometry: h = lane >> 4 (0..1), sub = (lane >> 3) & 1 (0..1), l4 = (lane & 7) * 4 (0..28)
  v_lshrrev_b32_e32 v20, 4,  v0           ; h
  v_bfe_u32         v21, v0, 3, 1         ; sub
  v_and_b32_e32     v22, 7,  v0
  v_lshlrev_b32_e32 v22, 2,  v22          ; l4 (0..28)

  ; x_lo_off = (h*128 + sub*32 + l4) * 4 -> v5 (x_hi is offset:256!)
  v_lshlrev_b32_e32 v5,  7,  v20
  v_lshlrev_b32_e32 v23, 5,  v21
  v_add_nc_u32_e32  v5,  v5, v23
  v_add_nc_u32_e32  v5,  v5, v22
  v_lshlrev_b32_e32 v5,  2,  v5

  ; ql_off = lane * 4 -> v7; qh_off = 128 + h*32 + l4 -> v8
  v_lshlrev_b32_e32 v7,  2,  v0
  v_lshlrev_b32_e32 v8,  5,  v20
  v_add_nc_u32_e32  v8,  v8, v22
  v_add_nc_u32_e32  v8,  128, v8

  ; 1-load u16 header: lanes 0..7 load scales[2k..2k+1] (@192..206), lanes 8..31 load d (@208) -> v6
  v_min_u32_e32     v6,  8,   v0
  v_lshlrev_b32_e32 v6,  1,   v6
  v_add_nc_u32_e32  v6,  192, v6

  ; Precompute ds_bpermute_b32 addresses for sc0 (v28), sc1 (v29), and bit shift (v30 = 0 or 8)
  v_lshlrev_b32_e32 v28, 2,  v20          ; h * 4
  v_add_nc_u32_e32  v28, v28, v21         ; h * 4 + sub
  v_add_nc_u32_e32  v29, 2,  v28          ; h * 4 + sub + 2
  v_lshlrev_b32_e32 v28, 2,  v28          ; bperm_sc0
  v_lshlrev_b32_e32 v29, 2,  v29          ; bperm_sc1
  v_lshrrev_b32_e32 v30, 4,  v22          ; l4 >> 4 (0 or 1)
  v_lshlrev_b32_e32 v30, 3,  v30          ; sc_bit_sh (0 or 8)

  ; qh_sh0 = sub * 2 -> v10, qh_sh1 = sub * 2 + 4 -> v11
  v_lshlrev_b32_e32 v10, 1,  v21
  v_add_nc_u32_e32  v11, 4,  v10
  s_mov_b32         s25, 0                ; b = 0
)ASM" + pfx + R"ASM(qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 )ASM" + pfx + R"ASM(reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:256
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_b32  v22, v8, s[8:9]
  global_load_u16  v23, v6, s[10:11]
  global_load_b32  v24, v7, s[10:11]
  global_load_b32  v25, v8, s[10:11]
  global_load_u16  v26, v6, s[12:13]
  global_load_b32  v27, v7, s[12:13]
  global_load_b32  v31, v8, s[12:13]
  global_load_u16  v32, v6, s[14:15]
  global_load_b32  v33, v7, s[14:15]
  global_load_b32  v34, v8, s[14:15]
  s_waitcnt vmcnt(12)
  v_add_f32_e32    v38, v12, v13
  v_add_f32_e32    v40, v14, v15
  v_add_f32_e32    v38, v38, v40
  v_mul_f32_e32    v38, 0xc2000000, v38   ; -32.0f * sum(x_lo)
  v_add_f32_e32    v39, v16, v17
  v_add_f32_e32    v40, v18, v19
  v_add_f32_e32    v39, v39, v40
  v_mul_f32_e32    v39, 0xc2000000, v39   ; -32.0f * sum(x_hi)
)ASM";
    const int r_hdr[4] = { 20, 23, 26, 32 };
    const int r_ql[4]  = { 21, 24, 27, 33 };
    const int r_qh[4]  = { 22, 25, 31, 34 };
    const int wwait[4] = { 9, 6, 3, 0 };
    for (int r = 0; r < 4; ++r) {
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_readlane_b32    s36, v%d, 8\n"
            "  ds_bpermute_b32   v41, v28, v%d\n"
            "  ds_bpermute_b32   v42, v29, v%d\n"
            "  v_cvt_f32_f16_e32 v40, s36\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_bfe_i32         v41, v41, v30, 8\n"
            "  v_bfe_i32         v42, v42, v30, 8\n"
            "  v_cvt_f32_i32_e32 v41, v41\n"
            "  v_cvt_f32_i32_e32 v42, v42\n"
            "  v_mul_f32_e32     v41, v40, v41\n"
            "  v_mul_f32_e32     v42, v40, v42\n"
            "  v_lshrrev_b32_e32 v43, v10, v%d\n"
            "  v_lshrrev_b32_e32 v44, v11, v%d\n"
            "  v_mov_b32_e32     v40, v38\n"
            "  v_mov_b32_e32     v47, v39\n",
            wwait[r], r_hdr[r], r_hdr[r], r_hdr[r], r_qh[r], r_qh[r]);
        s += buf;
        for (int b = 0; b < 4; ++b) {
            char bbuf[1024];
            std::snprintf(bbuf, sizeof(bbuf),
                "  v_bfe_u32         v45, v%d, %d, 4\n"
                "  v_bfe_u32         v46, v43, %d, 2\n"
                "  v_lshl_or_b32     v45, v46, 4, v45\n"
                "  v_cvt_f32_u32_e32 v45, v45\n"
                "  v_fmac_f32_e32    v40, v45, v%d\n"
                "  v_bfe_u32         v45, v%d, %d, 4\n"
                "  v_bfe_u32         v46, v44, %d, 2\n"
                "  v_lshl_or_b32     v45, v46, 4, v45\n"
                "  v_cvt_f32_u32_e32 v45, v45\n"
                "  v_fmac_f32_e32    v47, v45, v%d\n",
                r_ql[r], b * 8, b * 8, 12 + b,
                r_ql[r], b * 8 + 4, b * 8, 16 + b);
            s += bbuf;
        }
        char acc[256];
        std::snprintf(acc, sizeof(acc),
            "  v_fmac_f32_e32    v%d, v41, v40\n"
            "  v_fmac_f32_e32    v%d, v42, v47\n",
            r + 1, r + 1);
        s += acc;
    }
    s += R"ASM(  v_add_nc_u32_e32  v6,  210,  v6
  v_add_nc_u32_e32  v7,  210,  v7
  v_add_nc_u32_e32  v8,  210,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
  s_branch )ASM" + pfx + R"ASM(qloop

)ASM" + pfx + R"ASM(reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 )ASM" + pfx + R"ASM(exit
  global_store_b32 v32, v4, s[30:31] offset:12
)ASM" + pfx + R"ASM(exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_small_k_f32: Zero-LDS, zero-s_barrier small-K batched F32 matmul!
//   Handles K <= 32, 1 <= M <= 8 (passed in ka.pad), arbitrary N & ne2!
//   Each thread owns 1 row n = wg_x*64 + tid and computes ALL M outputs at once,
//   reading src0[k, n] ONCE and broadcasting src1[k, m] via scalar s_load_b32!
//   Grid = { ceil(N/64), 1, ne2 }, WG = { 64, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_small_k_f32(std::string & s) {
    s += R"ASM(
.kernel mul_mat_small_k_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K (<=32), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=M (1..8)
  s_load_b128 s[24:27], s[0:1], 0x30      ; s24=nb02, s25=nb12, s26=nb2, s27=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmsk_no_z
  s_mul_i32    s28, s4, s25
  s_mul_hi_u32 s29, s4, s25
  s_add_u32    s10, s10, s28
  s_addc_u32   s11, s11, s29
  s_mul_i32    s28, s4, s26
  s_mul_hi_u32 s29, s4, s26
  s_add_u32    s14, s14, s28
  s_addc_u32   s15, s15, s29
  s_mov_b32    s30, s4
  s_cmp_le_u32 s27, 1
  s_cbranch_scc1 .Lmmsk_z_div_done
  s_mov_b32    s30, 0
  s_mov_b32    s31, s4
.Lmmsk_z_div:
  s_cmp_ge_u32 s31, s27
  s_cbranch_scc0 .Lmmsk_z_div_done
  s_sub_u32    s31, s31, s27
  s_add_u32    s30, s30, 1
  s_branch .Lmmsk_z_div
.Lmmsk_z_div_done:
  s_mul_i32    s28, s30, s24
  s_mul_hi_u32 s29, s30, s24
  s_add_u32    s8,  s8,  s28
  s_addc_u32   s9,  s9,  s29
.Lmmsk_no_z:

  ; n = wg_x * 64 + tid -> v9
  s_lshl_b32        s28, s2, 6
  v_add_nc_u32_e32  v9,  s28, v0
  v_cmp_gt_u32_e32  vcc_lo, s17, v9
  s_and_saveexec_b32 s29, vcc_lo
  s_cbranch_execz   .Lmmsk_exit

  ; src0_row_ptr = src0 + n * nb01 -> v[10:11]
  v_mul_lo_u32      v12, v9, s20
  v_mul_hi_u32      v13, v9, s20
  v_add_co_u32      v10, vcc_lo, s8, v12
  v_add_co_ci_u32_e32 v11, vcc_lo, s9, v13, vcc_lo

  ; Zero 8 accumulators v[1:8]
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0

  s_mov_b32 s30, 0                        ; k = 0
.Lmmsk_klp:
  s_cmp_lt_u32 s30, s16
  s_cbranch_scc0 .Lmmsk_store
  s_lshl_b32    s31, s30, 2               ; k * 4
  v_add_co_u32  v12, vcc_lo, s31, v10
  v_add_co_ci_u32_e32 v13, vcc_lo, 0, v11, vcc_lo
  global_load_b32 v14, v[12:13], off      ; a = src0[k, n]
  ; Load src1[k, 0..M-1] into scalar s[36..43]
  s_load_b32    s36, s[10:11], s31
)ASM";
    for (int m = 1; m < 8; ++m) {
        char mb[256];
        std::snprintf(mb, sizeof(mb),
            "  s_cmp_lt_u32 %d, s23\n"
            "  s_cbranch_scc0 .Lmmsk_kld_dn\n"
            "  s_mul_i32  s32, %d, s21\n"
            "  s_add_u32  s32, s32, s31\n"
            "  s_load_b32 s%d, s[10:11], s32\n",
            m, m, 36 + m);
        s += mb;
    }
    s += ".Lmmsk_kld_dn:\n  s_waitcnt vmcnt(0) lgkmcnt(0)\n  v_fmac_f32_e32 v1, s36, v14\n";
    for (int m = 1; m < 8; ++m) {
        char fb[128];
        std::snprintf(fb, sizeof(fb),
            "  s_cmp_lt_u32 %d, s23\n"
            "  s_cbranch_scc0 .Lmmsk_knx\n"
            "  v_fmac_f32_e32 v%d, s%d, v14\n",
            m, 1 + m, 36 + m);
        s += fb;
    }
    s += R"ASM(.Lmmsk_knx:
  s_add_u32 s30, s30, 1
  s_branch .Lmmsk_klp

.Lmmsk_store:
  v_lshlrev_b32_e32 v12, 2, v9            ; n * 4
  global_store_b32  v12, v1, s[14:15]
)ASM";
    for (int m = 1; m < 8; ++m) {
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  s_cmp_lt_u32 %d, s23\n"
            "  s_cbranch_scc0 .Lmmsk_exit\n"
            "  s_add_u32  s14, s14, s22\n"
            "  s_addc_u32 s15, s15, 0\n"
            "  global_store_b32 v12, v%d, s[14:15]\n",
            m, 1 + m);
        s += sb;
    }
    s += R"ASM(.Lmmsk_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_w32_r8_q8_0: Zero-LDS, zero-s_barrier WG=128 (4 waves x 8 rows = 32 rows/WG)
//   Specialized for K_blk == 8 (K = 256, e.g. Qwen4 hc_*_up [256, 8192]):
//   Loads x[0..255] ONCE into VGPRs v[12:19] and streams 8 weight rows (2 x 4-row
//   passes, 16 VMEM loads in flight per pass) with 8x activation reuse!
//   Grid = { ceil(N/32), M, ne2 }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_w32_r8_q8_0(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_r8_q8_0
  .workgroup_id x y z
  .vgprs 44
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk (8), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id = tid >> 5 (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane = tid & 31 (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmw32r8q8_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmw32r8q8_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmw32r8q8_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmw32r8q8_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmw32r8q8_zdiv
.Lmmw32r8q8_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmw32r8q8_noz:

  s_lshl_b32   s28, s2,  5                ; wg_x * 32
  s_lshl_b32   s29, s29, 3                ; wave_id * 8
  s_add_u32    s28, s28, s29              ; s28 = r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmw32r8q8_exit

  ; x_ptr = src1 + m*nb11 -> s[34:35]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  ; Issue ALL 256 floats of x ONCE into v[12:19]!
  v_lshlrev_b32_e32 v5, 4, v0             ; x_off = lane * 16
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:512

  ; dst_ptr = dst + m*nb1 + r0*4 -> s[30:31]
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; Save src0_base in s[36:37], N-1 in s24
  s_mov_b32    s36, s8
  s_mov_b32    s37, s9
  s_sub_u32    s24, s17, 1

  ; Compute Q8_0 byte offsets: d_off -> v6, q_off -> v7
  v_lshrrev_b32_e32 v36, 3, v0            ; grp (0..3)
  v_and_b32_e32     v37, 7, v0            ; q4 (0..7)
  v_mul_lo_u32      v6,  v36, 34          ; d_off = grp * 34
  v_lshlrev_b32_e32 v7,  2, v37
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7           ; q_off = grp * 34 + 2 + q4 * 4
)ASM";
    const int acc_base[2] = { 1, 8 };
    for (int pass = 0; pass < 2; ++pass) {
        int ro = pass * 4;
        char pbuf[2048];
        std::snprintf(pbuf, sizeof(pbuf),
            "  s_add_u32    s25, s28, %d\n"
            "  s_min_u32    s25, s25, s24\n"
            "  s_add_u32    s26, s28, %d\n"
            "  s_min_u32    s26, s26, s24\n"
            "  s_add_u32    s27, s28, %d\n"
            "  s_min_u32    s27, s27, s24\n"
            "  s_add_u32    s29, s28, %d\n"
            "  s_min_u32    s29, s29, s24\n"
            "  s_mul_i32    s32, s25, s20\n"
            "  s_mul_hi_u32 s33, s25, s20\n"
            "  s_add_u32    s8,  s36, s32\n"
            "  s_addc_u32   s9,  s37, s33\n"
            "  s_mul_i32    s32, s26, s20\n"
            "  s_mul_hi_u32 s33, s26, s20\n"
            "  s_add_u32    s10, s36, s32\n"
            "  s_addc_u32   s11, s37, s33\n"
            "  s_mul_i32    s32, s27, s20\n"
            "  s_mul_hi_u32 s33, s27, s20\n"
            "  s_add_u32    s12, s36, s32\n"
            "  s_addc_u32   s13, s37, s33\n"
            "  s_mul_i32    s32, s29, s20\n"
            "  s_mul_hi_u32 s33, s29, s20\n"
            "  s_add_u32    s14, s36, s32\n"
            "  s_addc_u32   s15, s37, s33\n"
            "  global_load_u16 v20, v6, s[8:9]\n"
            "  global_load_b32 v21, v7, s[8:9]\n"
            "  global_load_u16 v22, v6, s[8:9]   offset:136\n"
            "  global_load_b32 v23, v7, s[8:9]   offset:136\n"
            "  global_load_u16 v24, v6, s[10:11]\n"
            "  global_load_b32 v25, v7, s[10:11]\n"
            "  global_load_u16 v26, v6, s[10:11] offset:136\n"
            "  global_load_b32 v27, v7, s[10:11] offset:136\n"
            "  global_load_u16 v28, v6, s[12:13]\n"
            "  global_load_b32 v29, v7, s[12:13]\n"
            "  global_load_u16 v30, v6, s[12:13] offset:136\n"
            "  global_load_b32 v31, v7, s[12:13] offset:136\n"
            "  global_load_u16 v32, v6, s[14:15]\n"
            "  global_load_b32 v33, v7, s[14:15]\n"
            "  global_load_u16 v34, v6, s[14:15] offset:136\n"
            "  global_load_b32 v35, v7, s[14:15] offset:136\n",
            ro, ro + 1, ro + 2, ro + 3);
        s += pbuf;
        for (int r = 0; r < 4; ++r) {
            int vd0 = 20 + r * 4;
            int vq0 = vd0 + 1;
            int vd1 = vd0 + 2;
            int vq1 = vd0 + 3;
            int va  = acc_base[pass] + r;
            char rbuf[2048];
            std::snprintf(rbuf, sizeof(rbuf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_cvt_f32_f16_e32 v36, v%d\n"
                "  v_bfe_i32         v37, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_mul_f32_e32     v38, v37, v12\n"
                "  v_bfe_i32         v37, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_fmac_f32_e32    v38, v37, v13\n"
                "  v_bfe_i32         v37, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_fmac_f32_e32    v38, v37, v14\n"
                "  v_bfe_i32         v37, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_fmac_f32_e32    v38, v37, v15\n"
                "  v_mul_f32_e32     v%d, v36, v38\n"
                "  v_cvt_f32_f16_e32 v36, v%d\n"
                "  v_bfe_i32         v37, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_mul_f32_e32     v38, v37, v16\n"
                "  v_bfe_i32         v37, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_fmac_f32_e32    v38, v37, v17\n"
                "  v_bfe_i32         v37, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_fmac_f32_e32    v38, v37, v18\n"
                "  v_bfe_i32         v37, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v37, v37\n"
                "  v_fmac_f32_e32    v38, v37, v19\n"
                "  v_fmac_f32_e32    v%d, v36, v38\n",
                12 - r * 4,
                vd0, vq0, vq0, vq0, vq0, va,
                vd1, vq1, vq1, vq1, vq1, va);
            s += rbuf;
        }
    }
    static const char * kSwiz[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        char sbuf[1024];
        std::snprintf(sbuf, sizeof(sbuf),
            "  ds_swizzle_b32 v36, v1  offset:%s\n"
            "  ds_swizzle_b32 v37, v2  offset:%s\n"
            "  ds_swizzle_b32 v38, v3  offset:%s\n"
            "  ds_swizzle_b32 v39, v4  offset:%s\n"
            "  ds_swizzle_b32 v40, v8  offset:%s\n"
            "  ds_swizzle_b32 v41, v9  offset:%s\n"
            "  ds_swizzle_b32 v42, v10 offset:%s\n"
            "  ds_swizzle_b32 v43, v11 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1,  v1,  v36\n"
            "  v_add_f32_e32 v2,  v2,  v37\n"
            "  v_add_f32_e32 v3,  v3,  v38\n"
            "  v_add_f32_e32 v4,  v4,  v39\n"
            "  v_add_f32_e32 v8,  v8,  v40\n"
            "  v_add_f32_e32 v9,  v9,  v41\n"
            "  v_add_f32_e32 v10, v10, v42\n"
            "  v_add_f32_e32 v11, v11, v43\n",
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step],
            kSwiz[step], kSwiz[step], kSwiz[step], kSwiz[step]);
        s += sbuf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmw32r8q8_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v36, 0
  s_cmp_lt_u32  s25, 8
  s_cbranch_scc1 .Lmmw32r8q8_tail_st
  global_store_b128 v36, v[1:4],  s[30:31]
  global_store_b128 v36, v[8:11], s[30:31] offset:16
  s_branch .Lmmw32r8q8_exit
.Lmmw32r8q8_tail_st:
  global_store_b32 v36, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmw32r8q8_exit
  global_store_b32 v36, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmmw32r8q8_exit
  global_store_b32 v36, v3, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmw32r8q8_exit
  global_store_b32 v36, v4, s[30:31] offset:12
  s_cmp_lt_u32  s25, 5
  s_cbranch_scc1 .Lmmw32r8q8_exit
  global_store_b32 v36, v8, s[30:31] offset:16
  s_cmp_lt_u32  s25, 6
  s_cbranch_scc1 .Lmmw32r8q8_exit
  global_store_b32 v36, v9, s[30:31] offset:20
  s_cmp_lt_u32  s25, 7
  s_cbranch_scc1 .Lmmw32r8q8_exit
  global_store_b32 v36, v10, s[30:31] offset:24
.Lmmw32r8q8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_vec1_bf16: 8-wave (256 threads/WG) Split-K 1-row/WG BF16 matvec!
//   256 threads x 8 BF16s = 2,048 elements/iter! Eliminates GPU underutilization
//   on skinny BF16 matrices like hc_*_inject (8192, 4) & ffn_gate_inp_shexp (2048, 1).
//   Grid = { N, M, ne2 }, WG = { 256, 1, 1 }, LDS = 32 B.
// =============================================================================
inline void append_mul_mat_vec1_bf16(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_bf16
  .workgroup_id x y z
  .vgprs 24
  .sgprs 48
  .lds 32
  .kernarg_size 64
  .max_workgroup_size 256
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K, N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; nb02, nb12, nb2, r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmv1_bf16_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmv1_bf16_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmv1_bf16_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmv1_bf16_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmv1_bf16_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmv1_bf16_zdiv
.Lmmv1_bf16_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmv1_bf16_noz:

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

  v_mov_b32_e32 v1, 0
  s_and_b32     s18, s16, 0xfffff800      ; K_2048 = K & ~2047
  s_mov_b32     s19, 0
  v_lshlrev_b32_e32 v5, 5, v0             ; x_off = tid * 32 (8 floats)
  v_lshlrev_b32_e32 v6, 4, v0             ; w_off = tid * 16 (8 bf16)
.Lmmv1_bf16_lp:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 .Lmmv1_bf16_tail
  global_load_b128 v[8:11],  v5, s[34:35]
  global_load_b128 v[12:15], v5, s[34:35] offset:16
  global_load_b128 v[16:19], v6, s[8:9]
  s_waitcnt vmcnt(0)
  v_and_b32_e32     v20, 0xffff0000, v16
  v_lshlrev_b32_e32 v21, 16, v16
  v_fmac_f32_e32    v1, v21, v8
  v_fmac_f32_e32    v1, v20, v9
  v_and_b32_e32     v20, 0xffff0000, v17
  v_lshlrev_b32_e32 v21, 16, v17
  v_fmac_f32_e32    v1, v21, v10
  v_fmac_f32_e32    v1, v20, v11
  v_and_b32_e32     v20, 0xffff0000, v18
  v_lshlrev_b32_e32 v21, 16, v18
  v_fmac_f32_e32    v1, v21, v12
  v_fmac_f32_e32    v1, v20, v13
  v_and_b32_e32     v20, 0xffff0000, v19
  v_lshlrev_b32_e32 v21, 16, v19
  v_fmac_f32_e32    v1, v21, v14
  v_fmac_f32_e32    v1, v20, v15
  v_add_nc_u32_e32  v5, 8192, v5
  v_add_nc_u32_e32  v6, 4096, v6
  s_add_u32         s19, s19, 2048
  s_branch .Lmmv1_bf16_lp

.Lmmv1_bf16_tail:
  v_add_nc_u32_e32 v7, s19, v0
.Lmmv1_bf16_tlp:
  s_cmp_lt_u32 s19, s16
  s_cbranch_scc0 .Lmmv1_bf16_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v7
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_bf16_tnx
  v_lshlrev_b32_e32 v5, 2, v7
  v_lshlrev_b32_e32 v6, 1, v7
  global_load_b32 v8, v5, s[34:35]
  global_load_u16 v16, v6, s[8:9]
  s_waitcnt vmcnt(0)
  v_lshlrev_b32_e32 v16, 16, v16
  v_fmac_f32_e32    v1, v16, v8
.Lmmv1_bf16_tnx:
  s_mov_b32 exec_lo, s24
  v_add_nc_u32_e32 v7, 256, v7
  s_add_u32 s19, s19, 256
  s_branch .Lmmv1_bf16_tlp

.Lmmv1_bf16_red:
  ds_swizzle_b32 v20, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20
  ds_swizzle_b32 v20, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v20

  v_and_b32_e32     v20, 31, v0
  v_lshrrev_b32_e32 v21, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v20
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_bf16_after_ws
  v_lshlrev_b32_e32 v22, 2, v21
  ds_store_b32      v22, v1
  s_waitcnt lgkmcnt(0)
.Lmmv1_bf16_after_ws:
  s_mov_b32 exec_lo, s24
  s_barrier

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1_bf16_exit
  v_mov_b32_e32 v22, 0
  ds_load_b128  v[16:19], v22
  ds_load_b128  v[20:23], v22 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v16, v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v20, v20, v21
  v_add_f32_e32 v22, v22, v23
  v_add_f32_e32 v16, v16, v18
  v_add_f32_e32 v20, v20, v22
  v_add_f32_e32 v1,  v16, v20
  v_mov_b32_e32 v22, 0
  global_store_b32 v22, v1, s[30:31]
.Lmmv1_bf16_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_glu_w32_q4_K: Zero-LDS, zero-s_barrier WG=128 fused MoE Q4_K SwiGLU!
//   4 independent wave32s/WG x 2 output rows/wave = 8 output rows/WG.
//   Each wave computes gate[r0..r1] (v1, v2) and up[r0..r1] (v3, v4) reading
//   activations x and expert id ONCE, then silu(v1)*v3, silu(v2)*v4 -> b64 store!
//   Grid = { ceil(N/8), n_used, n_tok }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_id_glu_w32_q4_K(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_glu_w32_q4_K
  .workgroup_id x y z
  .vgprs 40
  .sgprs 56
  .lds 0
  .kernarg_size 96
  .max_workgroup_size 128
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate, s[10:11]=up
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1, s[14:15]=ids
  s_load_b64  s[30:31], s[0:1], 0x20      ; s[30:31]=dst
  s_load_b128 s[16:19], s[0:1], 0x28      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x38      ; s20=nb_g1, s21=nb_g2, s22=nb_u1, s23=nb_u2
  s_load_b128 s[24:27], s[0:1], 0x48      ; s24=nb11, s25=nb12, s26=ids_nb0, s27=ids_nb1
  s_load_b64  s[40:41], s[0:1], 0x58      ; s40=dst_nb1, s41=dst_nb2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidgluq4k_exit

  s_mul_i32    s32, s3, s40
  s_mul_hi_u32 s33, s3, s40
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s26
  s_mul_i32    s33, s4, s27
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[14:15], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidgluq4k_zero

  s_mov_b32    s34, s12
  s_mov_b32    s35, s13
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidgluq4k_nox
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidgluq4k_nox:
  s_mul_i32    s32, s4, s25
  s_mul_hi_u32 s33, s4, s25
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s29, s23
  s_mul_hi_u32 s33, s29, s23
  s_add_u32    s12, s10, s32
  s_addc_u32   s13, s11, s33

  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36

  s_mul_i32    s32, s37, s20
  s_mul_hi_u32 s33, s37, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_mul_i32    s32, s37, s22
  s_mul_hi_u32 s33, s37, s22
  s_add_u32    s14, s12, s32
  s_addc_u32   s15, s13, s33
  s_mul_i32    s32, s28, s22
  s_mul_hi_u32 s33, s28, s22
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v27, 3,  v0           ; g = lane >> 3 (0..3)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16
  v_and_b32_e32     v7,  7,  v0           ; sub = lane & 7
  v_lshlrev_b32_e32 v7,  2,  v7           ; l4 = sub * 4
  v_lshlrev_b32_e32 v5,  6,  v27
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5           ; x_lo byte off
  v_lshlrev_b32_e32 v8,  2,  v0
  v_add_nc_u32_e32  v8,  16, v8           ; qs_off = 16 + lane * 4
  v_and_b32_e32     v6,  3,  v0
  v_lshlrev_b32_e32 v6,  2,  v6           ; hdr_off = (lane & 3) * 4
  s_mov_b32         s25, 0
.Lmmidgluq4k_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidgluq4k_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v9,  v6, s[8:9]
  global_load_b32  v10, v6, s[10:11]
  global_load_b32  v11, v6, s[12:13]
  global_load_b32  v31, v6, s[14:15]
  global_load_b32  v20, v8, s[8:9]
  global_load_b32  v21, v8, s[10:11]
  global_load_b32  v22, v8, s[12:13]
  global_load_b32  v23, v8, s[14:15]
  s_waitcnt vmcnt(8)
  v_add_f32_e32    v24, v12, v13
  v_add_f32_e32    v28, v14, v15
  v_add_f32_e32    v24, v24, v28
  v_add_f32_e32    v25, v16, v17
  v_add_f32_e32    v28, v18, v19
  v_add_f32_e32    v25, v25, v28
)ASM";
    const int hvgpr[4] = { 9, 10, 11, 31 };
    const int wwait[4] = { 3, 2, 1, 0 };
    for (int r = 0; r < 4; ++r) {
        int hv = hvgpr[r];
        int vq = 20 + r;
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_readlane_b32    s36, v%d, 0\n"
            "  v_readlane_b32    s37, v%d, 1\n"
            "  v_readlane_b32    s38, v%d, 2\n"
            "  v_readlane_b32    s39, v%d, 3\n"
            "  v_mov_b32_e32     v32, s36\n"
            "  v_lshrrev_b32_e32 v33, 16,     v32\n"
            "  v_and_b32_e32     v32, 0xffff, v32\n"
            "  v_cvt_f32_f16_e32 v32, v32\n"
            "  v_cvt_f32_f16_e32 v33, v33\n"
            "  v_mov_b32_e32     v28, s37\n"
            "  v_mov_b32_e32     v29, s38\n"
            "  v_mov_b32_e32     v30, s39\n"
            "  v_lshrrev_b32_e32 v28, v26, v28\n"
            "  v_lshrrev_b32_e32 v29, v26, v29\n"
            "  v_lshrrev_b32_e32 v30, v26, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
            "  v_and_b32_e32     v34, 63, v28\n"
            "  v_and_b32_e32     v35, 63, v29\n"
            "  v_bfe_u32         v36, v28, 8, 6\n"
            "  v_bfe_u32         v37, v29, 8, 6\n"
            "  v_and_b32_e32     v38, 15, v30\n"
            "  v_lshrrev_b32_e32 v39, 2,  v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 4, 4\n"
            "  v_lshrrev_b32_e32 v39, 2,  v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 8, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 12, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_cvt_f32_u32_e32 v36, v36\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_mul_f32_e32     v34, v32, v34\n"
            "  v_mul_f32_e32     v35, v33, v35\n"
            "  v_mul_f32_e32     v36, v32, v36\n"
            "  v_mul_f32_e32     v37, v33, v37\n"
            "  v_and_b32_e32     v38, 15, v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v28, v38, v12\n"
            "  v_bfe_u32         v38, v%d, 8,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v13\n"
            "  v_bfe_u32         v38, v%d, 16, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v14\n"
            "  v_bfe_u32         v38, v%d, 24, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v15\n"
            "  v_bfe_u32         v38, v%d, 4,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v29, v38, v16\n"
            "  v_bfe_u32         v38, v%d, 12, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v17\n"
            "  v_bfe_u32         v38, v%d, 20, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v18\n"
            "  v_lshrrev_b32_e32 v38, 28,  v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v19\n"
            "  v_fmac_f32_e32    v%d, v34, v28\n"
            "  v_fmac_f32_e32    v%d, v36, v29\n"
            "  v_mul_f32_e32     v38, v35, v24\n"
            "  v_fmac_f32_e32    v38, v37, v25\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            wwait[r], hv, hv, hv, hv,
            vq, vq, vq, vq, vq, vq, vq, vq,
            r + 1, r + 1, r + 1, r + 1);
        s += buf;
    }
    s += R"ASM(  v_add_nc_u32_e32  v6,  144,  v6
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
  s_branch .Lmmidgluq4k_qloop

.Lmmidgluq4k_reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidgluq4k_exit

  ; SwiGLU: out0 = silu(v1) * v3, out1 = silu(v2) * v4
  v_mul_f32_e32 v5, 0xbfb8aa3b, v1
  v_exp_f32_e32 v5, v5
  v_add_f32_e32 v5, 0x3f800000, v5
  v_rcp_f32_e32 v5, v5
  v_mul_f32_e32 v1, v1, v5
  v_mul_f32_e32 v1, v1, v3

  v_mul_f32_e32 v6, 0xbfb8aa3b, v2
  v_exp_f32_e32 v6, v6
  v_add_f32_e32 v6, 0x3f800000, v6
  v_rcp_f32_e32 v6, v6
  v_mul_f32_e32 v2, v2, v6
  v_mul_f32_e32 v2, v2, v4

  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 .Lmmidgluq4k_st1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidgluq4k_exit
.Lmmidgluq4k_st1:
  global_store_b32 v32, v1, s[30:31]
  s_branch .Lmmidgluq4k_exit

.Lmmidgluq4k_zero:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 .Lmmidgluq4k_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidgluq4k_exit
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 .Lmmidgluq4k_z1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidgluq4k_exit
.Lmmidgluq4k_z1:
  global_store_b32 v32, v1, s[30:31]
.Lmmidgluq4k_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_w32_q6_K_r2: Zero-LDS, zero-s_barrier WG=128 (4 waves x 2 rows = 8 rows/WG)
//   Double-buffered 2-block-unrolled Q6_K matvec (16 VMEM loads in flight per iter)!
//   Doubles wave occupancy on N=2048 (25.6 waves/CU) & hides LPDDR5X latency across blocks.
//   Grid = { ceil(N/8), M, ne2 }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
// Shared zero-LDS ping-pong Q6_K 2-row/wave inner body.
// Expects: s[8:9]=w_base, s[34:35]=x_ptr, s[30:31]=dst_r0_ptr, s16=K_blk, s17=N, s20=nb01, s28=r0, v0=lane(0..31).
inline void emit_mul_mat_w32_q6_K_r2_body(std::string & s, const std::string & pfx) {
    s += R"ASM(  s_sub_u32    s24, s17, 1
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

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0

  v_lshrrev_b32_e32 v20, 4,  v0           ; h
  v_bfe_u32         v21, v0, 3, 1         ; sub
  v_and_b32_e32     v22, 7,  v0
  v_lshlrev_b32_e32 v22, 2,  v22          ; l4

  v_lshlrev_b32_e32 v5,  7,  v20
  v_lshlrev_b32_e32 v23, 5,  v21
  v_add_nc_u32_e32  v5,  v5, v23
  v_add_nc_u32_e32  v5,  v5, v22
  v_lshlrev_b32_e32 v5,  2,  v5

  v_lshlrev_b32_e32 v7,  2,  v0
  v_lshlrev_b32_e32 v8,  5,  v20
  v_add_nc_u32_e32  v8,  v8, v22
  v_add_nc_u32_e32  v8,  128, v8

  v_min_u32_e32     v6,  8,   v0
  v_lshlrev_b32_e32 v6,  1,   v6
  v_add_nc_u32_e32  v6,  192, v6

  v_lshlrev_b32_e32 v28, 2,  v20
  v_add_nc_u32_e32  v28, v28, v21
  v_add_nc_u32_e32  v29, 2,  v28
  v_lshlrev_b32_e32 v28, 2,  v28
  v_lshlrev_b32_e32 v29, 2,  v29
  v_lshrrev_b32_e32 v30, 4,  v22
  v_lshlrev_b32_e32 v30, 3,  v30

  v_lshlrev_b32_e32 v10, 1,  v21
  v_add_nc_u32_e32  v11, 4,  v10

  ; Software-pipelined ping-pong Q6_K loop (8-16 VMEM loads continuously in flight, zero boundary bubbles!)
  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    )ASM" + pfx + R"ASM(reduce
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[34:35] offset:256
  global_load_u16   v20, v6, s[8:9]
  global_load_b32   v21, v7, s[8:9]
  global_load_b32   v22, v8, s[8:9]
  global_load_u16   v23, v6, s[10:11]
  global_load_b32   v24, v7, s[10:11]
  global_load_b32   v25, v8, s[10:11]
  v_add_nc_u32_e32  v6,  210,  v6
  v_add_nc_u32_e32  v7,  210,  v7
  v_add_nc_u32_e32  v8,  210,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_mov_b32         s25, 1
)ASM" + pfx + R"ASM(pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    )ASM" + pfx + R"ASM(last_a
  global_load_b128  v[31:34], v5, s[34:35]
  global_load_b128  v[35:38], v5, s[34:35] offset:256
  global_load_u16   v39, v6, s[8:9]
  global_load_b32   v40, v7, s[8:9]
  global_load_b32   v41, v8, s[8:9]
  global_load_u16   v42, v6, s[10:11]
  global_load_b32   v43, v7, s[10:11]
  global_load_b32   v44, v8, s[10:11]
  v_add_nc_u32_e32  v6,  210,  v6
  v_add_nc_u32_e32  v7,  210,  v7
  v_add_nc_u32_e32  v8,  210,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
)ASM";
    auto emit_q6_blk = [&](int vx_lo, int vx_hi, int w_x,
                           int r0_hdr, int r0_ql, int r0_qh, int w_r0,
                           int r1_hdr, int r1_ql, int r1_qh, int w_r1) {
        char xbuf[512];
        std::snprintf(xbuf, sizeof(xbuf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_add_f32_e32 v3, v%d, v%d\n"
            "  v_add_f32_e32 v9, v%d, v%d\n"
            "  v_add_f32_e32 v3, v3, v9\n"
            "  v_mul_f32_e32 v3, 0xc2000000, v3\n"
            "  v_add_f32_e32 v4, v%d, v%d\n"
            "  v_add_f32_e32 v9, v%d, v%d\n"
            "  v_add_f32_e32 v4, v4, v9\n"
            "  v_mul_f32_e32 v4, 0xc2000000, v4\n",
            w_x,
            vx_lo, vx_lo + 1, vx_lo + 2, vx_lo + 3,
            vx_hi, vx_hi + 1, vx_hi + 2, vx_hi + 3);
        s += xbuf;
        const int hdrs[2] = { r0_hdr, r1_hdr };
        const int qls[2]  = { r0_ql,  r1_ql  };
        const int qhs[2]  = { r0_qh,  r1_qh  };
        const int ws[2]   = { w_r0,   w_r1   };
        for (int r = 0; r < 2; ++r) {
            char rbuf[1024];
            std::snprintf(rbuf, sizeof(rbuf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_readlane_b32    s36, v%d, 8\n"
                "  ds_bpermute_b32   v26, v28, v%d\n"
                "  ds_bpermute_b32   v27, v29, v%d\n"
                "  v_cvt_f32_f16_e32 v9,  s36\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_bfe_i32         v26, v26, v30, 8\n"
                "  v_bfe_i32         v27, v27, v30, 8\n"
                "  v_cvt_f32_i32_e32 v26, v26\n"
                "  v_cvt_f32_i32_e32 v27, v27\n"
                "  v_mul_f32_e32     v26, v9, v26\n"
                "  v_mul_f32_e32     v27, v9, v27\n"
                "  v_lshrrev_b32_e32 v47, v11, v%d\n"
                "  v_lshrrev_b32_e32 v%d, v10, v%d\n"
                "  v_mov_b32_e32     v9,  v3\n"
                "  v_mov_b32_e32     v45, v4\n",
                ws[r], hdrs[r], hdrs[r], hdrs[r], qhs[r], qhs[r], qhs[r]);
            s += rbuf;
            for (int b = 0; b < 4; ++b) {
                char bbuf[768];
                if (b == 0) {
                    std::snprintf(bbuf, sizeof(bbuf),
                        "  v_and_b32_e32     v46, 15, v%d\n"
                        "  v_and_b32_e32     v%d, 3,  v%d\n"
                        "  v_lshl_or_b32     v46, v%d, 4, v46\n"
                        "  v_cvt_f32_u32_e32 v46, v46\n"
                        "  v_fmac_f32_e32    v9,  v46, v%d\n"
                        "  v_bfe_u32         v46, v%d, 4, 4\n"
                        "  v_and_b32_e32     v%d, 3,  v47\n"
                        "  v_lshl_or_b32     v46, v%d, 4, v46\n"
                        "  v_cvt_f32_u32_e32 v46, v46\n"
                        "  v_fmac_f32_e32    v45, v46, v%d\n",
                        qls[r], hdrs[r], qhs[r], hdrs[r], vx_lo,
                        qls[r], hdrs[r], hdrs[r], vx_hi);
                } else {
                    std::snprintf(bbuf, sizeof(bbuf),
                        "  v_bfe_u32         v46, v%d, %d, 4\n"
                        "  v_bfe_u32         v%d, v%d, %d, 2\n"
                        "  v_lshl_or_b32     v46, v%d, 4, v46\n"
                        "  v_cvt_f32_u32_e32 v46, v46\n"
                        "  v_fmac_f32_e32    v9,  v46, v%d\n"
                        "  v_bfe_u32         v46, v%d, %d, 4\n"
                        "  v_bfe_u32         v%d, v47, %d, 2\n"
                        "  v_lshl_or_b32     v46, v%d, 4, v46\n"
                        "  v_cvt_f32_u32_e32 v46, v46\n"
                        "  v_fmac_f32_e32    v45, v46, v%d\n",
                        qls[r], b * 8, hdrs[r], qhs[r], b * 8, hdrs[r], vx_lo + b,
                        qls[r], b * 8 + 4, hdrs[r], b * 8, hdrs[r], vx_hi + b);
                }
                s += bbuf;
            }
            char abuf[128];
            std::snprintf(abuf, sizeof(abuf),
                "  v_fmac_f32_e32 v%d, v26, v9\n"
                "  v_fmac_f32_e32 v%d, v27, v45\n",
                r + 1, r + 1);
            s += abuf;
        }
    };
    emit_q6_blk(12, 16, 14, 20, 21, 22, 11, 23, 24, 25, 8);
    s += "  s_cmp_lt_u32      s25, s16\n"
         "  s_cbranch_scc0    " + pfx + "last_b\n"
         "  global_load_b128  v[12:15], v5, s[34:35]\n"
         "  global_load_b128  v[16:19], v5, s[34:35] offset:256\n"
         "  global_load_u16   v20, v6, s[8:9]\n"
         "  global_load_b32   v21, v7, s[8:9]\n"
         "  global_load_b32   v22, v8, s[8:9]\n"
         "  global_load_u16   v23, v6, s[10:11]\n"
         "  global_load_b32   v24, v7, s[10:11]\n"
         "  global_load_b32   v25, v8, s[10:11]\n"
         "  v_add_nc_u32_e32  v6,  210,  v6\n"
         "  v_add_nc_u32_e32  v7,  210,  v7\n"
         "  v_add_nc_u32_e32  v8,  210,  v8\n"
         "  v_add_nc_u32_e32  v5,  1024, v5\n"
         "  s_add_u32         s25, s25,  1\n";
    emit_q6_blk(31, 35, 14, 39, 40, 41, 11, 42, 43, 44, 8);
    s += "  s_branch          " + pfx + "pipe\n\n" + pfx + "last_a:\n";
    emit_q6_blk(12, 16, 6, 20, 21, 22, 3, 23, 24, 25, 0);
    s += "  s_branch          " + pfx + "reduce\n\n" + pfx + "last_b:\n";
    emit_q6_blk(31, 35, 6, 39, 40, 41, 3, 42, 43, 44, 0);
    s += pfx + "reduce:\n";
    static const char * kSwiz2[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        char sbuf[256];
        std::snprintf(sbuf, sizeof(sbuf),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v2, v2, v33\n",
            kSwiz2[step], kSwiz2[step]);
        s += sbuf;
    }
    s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n"
         "  s_sub_u32     s25, s17, s28\n"
         "  v_mov_b32_e32 v32, 0\n"
         "  s_cmp_ge_u32  s25, 2\n"
         "  s_cbranch_scc0 " + pfx + "st1\n"
         "  global_store_b64 v32, v[1:2], s[30:31]\n"
         "  s_branch " + pfx + "exit\n" +
         pfx + "st1:\n"
         "  global_store_b32 v32, v1, s[30:31]\n" +
         pfx + "exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

inline void append_mul_mat_w32_q6_K_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q6_K_r2
  .workgroup_id x y z
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk, s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmw32q6r2_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmw32q6r2_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmw32q6r2_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmw32q6r2_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmw32q6r2_zdiv
.Lmmw32q6r2_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmw32q6r2_noz:

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmw32q6r2_exit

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
)ASM";
    emit_mul_mat_w32_q6_K_r2_body(s, ".Lmmw32q6r2_");
}

// =============================================================================
// mul_mat_qkv3_q6_K_r2: Fused 3-output Q6_K matvec sharing x (bs=1)!
//   Zero-LDS, zero-barrier, ping-pong software-pipelined (4 waves x 2 rows = 8 rows/WG).
//   Eliminates 80 Q6_K launches/tok on Qwen4 (30x wqkv+z+beta + 10x wq+wk+wv).
//   Grid = { ceil(n0/8) + ceil(n1/8) + ceil(n2/8), 1, 1 }, WG = { 128, 1, 1 }.
// =============================================================================
inline void append_mul_mat_qkv3_q6_K_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv3_q6_K_r2
  .workgroup_id x
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; w0_va, w1_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w2_va, x_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; d0_va, d1_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; d2_va(16:17), K_blk(18), n0(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; n1(20), n2(21), nb01(22), pad(23)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_mov_b64  s[34:35], s[10:11]           ; x_ptr
  s_add_u32  s24, s19, 7
  s_lshr_b32 s24, s24, 3                  ; g0 = ceil(n0/8)
  s_add_u32  s25, s20, 7
  s_lshr_b32 s25, s25, 3
  s_add_u32  s25, s24, s25                ; g1 = g0 + ceil(n1/8)

  s_cmp_lt_u32 s2, s24
  s_cbranch_scc1 .Lmmqkv3q6_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lmmqkv3q6_sel1
  ; matrix 2: w2_va already in s[8:9]
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s21
  s_sub_u32  s28,      s2, s25
  s_branch   .Lmmqkv3q6_go
.Lmmqkv3q6_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[12:13]
  s_mov_b32  s17,      s19
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv3q6_go
.Lmmqkv3q6_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s20
  s_sub_u32  s28,      s2, s24

.Lmmqkv3q6_go:
  s_mov_b32    s16, s18                   ; K_blk
  s_mov_b32    s20, s22                   ; nb01
  s_lshl_b32   s28, s28, 3                ; local_wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv3q6_exit
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
)ASM";
    emit_mul_mat_w32_q6_K_r2_body(s, ".Lmmqkv3q6_");
}

// =============================================================================
// mul_mat_id_w32_q4_K_r2: Zero-LDS, zero-s_barrier WG=128 (4 waves x 2 rows = 8 rows/WG)
//   Double-buffered 2-block-unrolled Q4_K MoE matvec (12 VMEM loads in flight)!
//   Doubles wave occupancy on gate/up (51.2 waves/CU) & completes down (K_blk=2)
//   in a single unrolled 2-block pass with zero inter-block stall!
//   Grid = { ceil(N/8), n_used, n_tok }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_id_w32_q4_K_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_q4_K_r2
  .workgroup_id x y z
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=ids, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidq4r2_exit

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidq4r2_zero

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidq4r2_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidq4r2_nox:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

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

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0

  v_lshrrev_b32_e32 v27, 3,  v0           ; g = lane >> 3 (0..3)
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26          ; sh = (g & 1) * 16
  v_and_b32_e32     v7,  7,  v0
  v_lshlrev_b32_e32 v7,  2,  v7           ; l4 = (lane & 7) * 4
  v_lshlrev_b32_e32 v5,  6,  v27
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5           ; x_lo byte off
  v_lshlrev_b32_e32 v8,  2,  v0
  v_add_nc_u32_e32  v8,  16, v8           ; qs_off = 16 + lane * 4
  v_and_b32_e32     v6,  3,  v0
  v_lshlrev_b32_e32 v6,  2,  v6           ; hdr_off = (lane & 3) * 4

  s_and_b32         s18, s16, 0xfffffffe  ; K_2 = K_blk & ~1
  s_mov_b32         s25, 0
.Lmmidq4r2_lp2:
  s_cmp_lt_u32  s25, s18
  s_cbranch_scc0 .Lmmidq4r2_tail
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v9,  v6, s[8:9]
  global_load_b32  v20, v8, s[8:9]
  global_load_b32  v10, v6, s[10:11]
  global_load_b32  v21, v8, s[10:11]
  global_load_b128 v[32:35], v5, s[34:35] offset:1024
  global_load_b128 v[36:39], v5, s[34:35] offset:1152
  global_load_b32  v11, v6, s[8:9]   offset:144
  global_load_b32  v22, v8, s[8:9]   offset:144
  global_load_b32  v23, v6, s[10:11] offset:144
  global_load_b32  v24, v8, s[10:11] offset:144
)ASM";
    auto emit_q4_blk = [&](int vx_lo, int vx_hi, int w_x,
                           int r0_hdr, int r0_qs, int w_r0,
                           int r1_hdr, int r1_qs, int w_r1) {
        char xbuf[512];
        std::snprintf(xbuf, sizeof(xbuf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_add_f32_e32 v3,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v3,  v3,  v28\n"
            "  v_add_f32_e32 v4,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v4,  v4,  v28\n",
            w_x,
            vx_lo, vx_lo + 1, vx_lo + 2, vx_lo + 3,
            vx_hi, vx_hi + 1, vx_hi + 2, vx_hi + 3);
        s += xbuf;
        const int hdrs[2] = { r0_hdr, r1_hdr };
        const int qss[2]  = { r0_qs,  r1_qs  };
        const int ws[2]   = { w_r0,   w_r1   };
        for (int r = 0; r < 2; ++r) {
            int hv = hdrs[r], vq = qss[r];
            char rbuf[4096];
            std::snprintf(rbuf, sizeof(rbuf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_readlane_b32    s36, v%d, 0\n"
                "  v_readlane_b32    s37, v%d, 1\n"
                "  v_readlane_b32    s38, v%d, 2\n"
                "  v_readlane_b32    s39, v%d, 3\n"
                "  v_mov_b32_e32     v40, s36\n"
                "  v_lshrrev_b32_e32 v41, 16,     v40\n"
                "  v_and_b32_e32     v40, 0xffff, v40\n"
                "  v_cvt_f32_f16_e32 v40, v40\n"
                "  v_cvt_f32_f16_e32 v41, v41\n"
                "  v_mov_b32_e32     v28, s37\n"
                "  v_mov_b32_e32     v29, s38\n"
                "  v_mov_b32_e32     v30, s39\n"
                "  v_lshrrev_b32_e32 v28, v26, v28\n"
                "  v_lshrrev_b32_e32 v29, v26, v29\n"
                "  v_lshrrev_b32_e32 v30, v26, v30\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
                "  v_and_b32_e32     v42, 63, v28\n"
                "  v_and_b32_e32     v43, 63, v29\n"
                "  v_bfe_u32         v44, v28, 8, 6\n"
                "  v_bfe_u32         v45, v29, 8, 6\n"
                "  v_and_b32_e32     v46, 15, v30\n"
                "  v_lshrrev_b32_e32 v47, 2,  v28\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v42, v46, v42, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 4, 4\n"
                "  v_lshrrev_b32_e32 v47, 2,  v29\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v43, v46, v43, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 8, 4\n"
                "  v_lshrrev_b32_e32 v47, 10, v28\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v44, v46, v44, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 12, 4\n"
                "  v_lshrrev_b32_e32 v47, 10, v29\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v45, v46, v45, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v42, v42\n"
                "  v_cvt_f32_u32_e32 v43, v43\n"
                "  v_cvt_f32_u32_e32 v44, v44\n"
                "  v_cvt_f32_u32_e32 v45, v45\n"
                "  v_mul_f32_e32     v42, v40, v42\n"
                "  v_mul_f32_e32     v43, v41, v43\n"
                "  v_mul_f32_e32     v44, v40, v44\n"
                "  v_mul_f32_e32     v45, v41, v45\n"
                "  v_and_b32_e32     v46, 15, v%d\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_mul_f32_e32     v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 8,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 16, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 24, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 4,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_mul_f32_e32     v29, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 12, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 20, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_lshrrev_b32_e32 v46, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_fmac_f32_e32    v%d, v42, v28\n"
                "  v_fmac_f32_e32    v%d, v44, v29\n"
                "  v_mul_f32_e32     v46, v43, v3\n"
                "  v_fmac_f32_e32    v46, v45, v4\n"
                "  v_sub_f32_e32     v%d, v%d, v46\n",
                ws[r], hv, hv, hv, hv,
                vq, vx_lo, vq, vx_lo + 1, vq, vx_lo + 2, vq, vx_lo + 3,
                vq, vx_hi, vq, vx_hi + 1, vq, vx_hi + 2, vq, vx_hi + 3,
                r + 1, r + 1, r + 1, r + 1);
            s += rbuf;
        }
    };
    emit_q4_blk(12, 16, 10, 9,  20, 8, 10, 21, 6);
    emit_q4_blk(32, 36, 4,  11, 22, 2, 23, 24, 0);
    s += R"ASM(  v_add_nc_u32_e32  v6,  288,  v6
  v_add_nc_u32_e32  v8,  288,  v8
  v_add_nc_u32_e32  v5,  2048, v5
  s_add_u32         s25, s25,  2
  s_branch .Lmmidq4r2_lp2

.Lmmidq4r2_tail:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidq4r2_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v9,  v6, s[8:9]
  global_load_b32  v20, v8, s[8:9]
  global_load_b32  v10, v6, s[10:11]
  global_load_b32  v21, v8, s[10:11]
)ASM";
    emit_q4_blk(12, 16, 4, 9, 20, 2, 10, 21, 0);
    s += ".Lmmidq4r2_reduce:\n";
    static const char * kSwizQ4[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        char sbuf[256];
        std::snprintf(sbuf, sizeof(sbuf),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v2, v2, v33\n",
            kSwizQ4[step], kSwizQ4[step]);
        s += sbuf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4r2_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 .Lmmidq4r2_st1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidq4r2_exit
.Lmmidq4r2_st1:
  global_store_b32 v32, v1, s[30:31]
  s_branch .Lmmidq4r2_exit

.Lmmidq4r2_zero:
  s_bitcmp1_b32 s19, 31
  s_cbranch_scc1 .Lmmidq4r2_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4r2_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 .Lmmidq4r2_z1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidq4r2_exit
.Lmmidq4r2_z1:
  global_store_b32 v32, v1, s[30:31]
.Lmmidq4r2_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_w32_q4_K_bias_se: Zero-LDS WG=128 (16 rows/WG) Q4_K MoE + healed
//   bias + super-expert early skip! Skips ALL super-expert slots in ~5 instructions
//   (0 weight/bias DRAM reads) and fuses +lb.bias inline before b128 store!
//   Grid = { ceil(N/16), n_used, n_tok }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_id_w32_q4_K_bias_se(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_q4_K_bias_se
  .workgroup_id x y z
  .vgprs 40
  .sgprs 64
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=ids, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; s[48:49]=bias_va, s[50:51]=seslot_or_seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; s52=bias_nb1, s53=seslot_nb0, s54=seslot_nb1, s55=n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s29, s29, 2                ; wave_id * 4
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidq4bse_exit

  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32         ; e = ids[slot, tok]
  s_and_b32    s35, s55, 0xffff           ; n_se

  s_bitcmp1_b32 s55, 19
  s_cbranch_scc1 .Lmmidq4bse_direct_se

  ; Legacy se_slot mode: skip if se_slot[slot, tok] < n_se
  s_mul_i32    s32, s3, s53
  s_mul_i32    s33, s4, s54
  s_add_u32    s32, s32, s33
  s_load_b32   s34, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_lt_u32 s34, s35
  s_cbranch_scc1 .Lmmidq4bse_exit
  s_branch .Lmmidq4bse_se_ok

.Lmmidq4bse_direct_se:
  s_cmp_eq_u32 s35, 4
  s_cbranch_scc0 .Lmmidq4bse_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0    ; se_ids[0..3] in parallel with e!
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidq4bse_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidq4bse_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidq4bse_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidq4bse_se_hit
  s_branch .Lmmidq4bse_se_ok
.Lmmidq4bse_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
.Lmmidq4bse_se_loop:
  s_cmp_lt_u32 s42, s35
  s_cbranch_scc0 .Lmmidq4bse_se_ok
  s_lshl_b32   s32, s42, 2
  s_load_b32   s34, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s34, s29
  s_cbranch_scc1 .Lmmidq4bse_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidq4bse_se_loop

.Lmmidq4bse_se_hit:
  s_bitcmp1_b32 s55, 18
  s_cbranch_scc0 .Lmmidq4bse_exit

  ; Inline Q8_0 SE path (no bias, s44 = 0)
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x70     ; s[56:57]=se_w_va, s58=se_nb1, s59=se_nb2
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidq4bse_se_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidq4bse_se_nox:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s42, s59
  s_mul_hi_u32 s33, s42, s59
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33

  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s58
  s_mul_hi_u32 s33, s25, s58
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s58
  s_mul_hi_u32 s33, s26, s58
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s58
  s_mul_hi_u32 s33, s27, s58
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s58
  s_mul_hi_u32 s33, s28, s58
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_lshrrev_b32_e32 v27, 3, v0
  v_and_b32_e32     v26, 7, v0
  v_mul_lo_u32      v6,  v27, 34
  v_lshlrev_b32_e32 v7,  2, v26
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7
  v_lshlrev_b32_e32 v5,  4, v0
  s_lshl_b32        s16, s16, 3           ; K_q8 = K_blk * 8 (multiple of 8)
  s_mov_b32         s25, 0
.Lmmidq4bse_se_lp:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidq4bse_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_u16  v22, v6, s[10:11]
  global_load_b32  v23, v7, s[10:11]
  global_load_u16  v24, v6, s[12:13]
  global_load_b32  v25, v7, s[12:13]
  global_load_u16  v28, v6, s[14:15]
  global_load_b32  v29, v7, s[14:15]
  s_waitcnt vmcnt(6)
  v_cvt_f32_f16_e32 v36, v20
  v_bfe_i32         v37, v21, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v12
  v_bfe_i32         v37, v21, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v13
  v_bfe_i32         v37, v21, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v14
  v_bfe_i32         v37, v21, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v15
  v_fmac_f32_e32    v1,  v36, v38
  s_waitcnt vmcnt(4)
  v_cvt_f32_f16_e32 v36, v22
  v_bfe_i32         v37, v23, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v12
  v_bfe_i32         v37, v23, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v13
  v_bfe_i32         v37, v23, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v14
  v_bfe_i32         v37, v23, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v15
  v_fmac_f32_e32    v2,  v36, v38
  s_waitcnt vmcnt(2)
  v_cvt_f32_f16_e32 v36, v24
  v_bfe_i32         v37, v25, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v12
  v_bfe_i32         v37, v25, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v13
  v_bfe_i32         v37, v25, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v14
  v_bfe_i32         v37, v25, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v15
  v_fmac_f32_e32    v3,  v36, v38
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v36, v28
  v_bfe_i32         v37, v29, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v12
  v_bfe_i32         v37, v29, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v13
  v_bfe_i32         v37, v29, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v14
  v_bfe_i32         v37, v29, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v15
  v_fmac_f32_e32    v4,  v36, v38
  v_add_nc_u32_e32  v6,  136, v6
  v_add_nc_u32_e32  v7,  136, v7
  v_add_nc_u32_e32  v5,  512, v5
  s_add_u32         s25, s25, 4
  s_branch .Lmmidq4bse_se_lp

.Lmmidq4bse_se_ok:
  s_mov_b32    s44, 1                     ; add bias on Q4_K path
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidq4bse_zero

  ; bias_ptr = bias_va + e * bias_nb1 + r0 * (f16 ? 2 : 4) -> s[48:49]
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidq4bse_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidq4bse_boff_done
.Lmmidq4bse_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidq4bse_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidq4bse_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidq4bse_nox:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_add_u32    s26, s28, 2
  s_min_u32    s26, s26, s24
  s_add_u32    s27, s28, 3
  s_min_u32    s27, s27, s24

  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s26, s20
  s_mul_hi_u32 s33, s26, s20
  s_add_u32    s12, s8,  s32
  s_addc_u32   s13, s9,  s33
  s_mul_i32    s32, s27, s20
  s_mul_hi_u32 s33, s27, s20
  s_add_u32    s14, s8,  s32
  s_addc_u32   s15, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0

  v_lshrrev_b32_e32 v27, 3,  v0
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26
  v_and_b32_e32     v7,  7,  v0
  v_lshlrev_b32_e32 v7,  2,  v7
  v_lshlrev_b32_e32 v5,  6,  v27
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5
  v_lshlrev_b32_e32 v8,  2,  v0
  v_add_nc_u32_e32  v8,  16, v8
  v_and_b32_e32     v6,  3,  v0
  v_lshlrev_b32_e32 v6,  2,  v6
  s_mov_b32         s25, 0
.Lmmidq4bse_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidq4bse_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:128
  global_load_b32  v9,  v6, s[8:9]
  global_load_b32  v10, v6, s[10:11]
  global_load_b32  v11, v6, s[12:13]
  global_load_b32  v31, v6, s[14:15]
  global_load_b32  v20, v8, s[8:9]
  global_load_b32  v21, v8, s[10:11]
  global_load_b32  v22, v8, s[12:13]
  global_load_b32  v23, v8, s[14:15]
  s_waitcnt vmcnt(8)
  v_add_f32_e32    v24, v12, v13
  v_add_f32_e32    v28, v14, v15
  v_add_f32_e32    v24, v24, v28
  v_add_f32_e32    v25, v16, v17
  v_add_f32_e32    v28, v18, v19
  v_add_f32_e32    v25, v25, v28
)ASM";
    const int hvgpr[4] = { 9, 10, 11, 31 };
    const int wwait[4] = { 3, 2, 1, 0 };
    for (int r = 0; r < 4; ++r) {
        int hv = hvgpr[r];
        int vq = 20 + r;
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_readlane_b32    s36, v%d, 0\n"
            "  v_readlane_b32    s37, v%d, 1\n"
            "  v_readlane_b32    s38, v%d, 2\n"
            "  v_readlane_b32    s39, v%d, 3\n"
            "  v_mov_b32_e32     v32, s36\n"
            "  v_lshrrev_b32_e32 v33, 16,     v32\n"
            "  v_and_b32_e32     v32, 0xffff, v32\n"
            "  v_cvt_f32_f16_e32 v32, v32\n"
            "  v_cvt_f32_f16_e32 v33, v33\n"
            "  v_mov_b32_e32     v28, s37\n"
            "  v_mov_b32_e32     v29, s38\n"
            "  v_mov_b32_e32     v30, s39\n"
            "  v_lshrrev_b32_e32 v28, v26, v28\n"
            "  v_lshrrev_b32_e32 v29, v26, v29\n"
            "  v_lshrrev_b32_e32 v30, v26, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
            "  v_and_b32_e32     v34, 63, v28\n"
            "  v_and_b32_e32     v35, 63, v29\n"
            "  v_bfe_u32         v36, v28, 8, 6\n"
            "  v_bfe_u32         v37, v29, 8, 6\n"
            "  v_and_b32_e32     v38, 15, v30\n"
            "  v_lshrrev_b32_e32 v39, 2,  v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v34, v38, v34, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 4, 4\n"
            "  v_lshrrev_b32_e32 v39, 2,  v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v35, v38, v35, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 8, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v28\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v36, v38, v36, vcc_lo\n"
            "  v_bfe_u32         v38, v30, 12, 4\n"
            "  v_lshrrev_b32_e32 v39, 10, v29\n"
            "  v_and_b32_e32     v39, 48, v39\n"
            "  v_or_b32_e32      v38, v38, v39\n"
            "  v_cndmask_b32_e32 v37, v38, v37, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_cvt_f32_u32_e32 v36, v36\n"
            "  v_cvt_f32_u32_e32 v37, v37\n"
            "  v_mul_f32_e32     v34, v32, v34\n"
            "  v_mul_f32_e32     v35, v33, v35\n"
            "  v_mul_f32_e32     v36, v32, v36\n"
            "  v_mul_f32_e32     v37, v33, v37\n"
            "  v_and_b32_e32     v38, 15, v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v28, v38, v12\n"
            "  v_bfe_u32         v38, v%d, 8,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v13\n"
            "  v_bfe_u32         v38, v%d, 16, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v14\n"
            "  v_bfe_u32         v38, v%d, 24, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v28, v38, v15\n"
            "  v_bfe_u32         v38, v%d, 4,  4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_mul_f32_e32     v29, v38, v16\n"
            "  v_bfe_u32         v38, v%d, 12, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v17\n"
            "  v_bfe_u32         v38, v%d, 20, 4\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v18\n"
            "  v_lshrrev_b32_e32 v38, 28,  v%d\n"
            "  v_cvt_f32_u32_e32 v38, v38\n"
            "  v_fmac_f32_e32    v29, v38, v19\n"
            "  v_fmac_f32_e32    v%d, v34, v28\n"
            "  v_fmac_f32_e32    v%d, v36, v29\n"
            "  v_mul_f32_e32     v38, v35, v24\n"
            "  v_fmac_f32_e32    v38, v37, v25\n"
            "  v_sub_f32_e32     v%d, v%d, v38\n",
            wwait[r], hv, hv, hv, hv,
            vq, vq, vq, vq, vq, vq, vq, vq,
            r + 1, r + 1, r + 1, r + 1);
        s += buf;
    }
    s += R"ASM(  v_add_nc_u32_e32  v6,  144,  v6
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
  s_branch .Lmmidq4bse_qloop

.Lmmidq4bse_reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4bse_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc0 .Lmmidq4bse_with_bias
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmidq4bse_nobias_tail
  global_store_b128 v32, v[1:4], s[30:31]
  s_branch .Lmmidq4bse_exit
.Lmmidq4bse_nobias_tail:
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_store_b32 v32, v3, s[30:31] offset:8
  s_branch .Lmmidq4bse_exit

.Lmmidq4bse_with_bias:
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmidq4bse_tail_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidq4bse_st4_f16
  global_load_b128 v[33:36], v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v34
  v_add_f32_e32 v3, v3, v35
  v_add_f32_e32 v4, v4, v36
  global_store_b128 v32, v[1:4], s[30:31]
  s_branch .Lmmidq4bse_exit
.Lmmidq4bse_st4_f16:
  global_load_b64 v[33:34], v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v35, 16, v33
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v35, v35
  v_lshrrev_b32_e32 v36, 16, v34
  v_cvt_f32_f16_e32 v34, v34
  v_cvt_f32_f16_e32 v36, v36
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v35
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v36
  global_store_b128 v32, v[1:4], s[30:31]
  s_branch .Lmmidq4bse_exit

.Lmmidq4bse_tail_st:
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidq4bse_tail_f16
  global_load_b32 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v33
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32 s25, 2
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_load_b32 v34, v32, s[48:49] offset:4
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v2, v2, v34
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32 s25, 3
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_load_b32 v35, v32, s[48:49] offset:8
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v3, v3, v35
  global_store_b32 v32, v3, s[30:31] offset:8
  s_branch .Lmmidq4bse_exit

.Lmmidq4bse_tail_f16:
  global_load_u16 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v33, v33
  v_add_f32_e32 v1, v1, v33
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32 s25, 2
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_load_u16 v34, v32, s[48:49] offset:2
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v34, v34
  v_add_f32_e32 v2, v2, v34
  global_store_b32 v32, v2, s[30:31] offset:4
  s_cmp_lt_u32 s25, 3
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_load_u16 v35, v32, s[48:49] offset:4
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v35, v35
  v_add_f32_e32 v3, v3, v35
  global_store_b32 v32, v3, s[30:31] offset:8
  s_branch .Lmmidq4bse_exit

.Lmmidq4bse_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4bse_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  global_store_b32 v32, v1, s[30:31]
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_store_b32 v32, v1, s[30:31] offset:4
  s_cmp_lt_u32  s25, 3
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_store_b32 v32, v1, s[30:31] offset:8
  s_cmp_lt_u32  s25, 4
  s_cbranch_scc1 .Lmmidq4bse_exit
  global_store_b32 v32, v1, s[30:31] offset:12
.Lmmidq4bse_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_w32_q4_K_bias_se_r2: Zero-LDS WG=128 (4 waves x 2 rows = 8 rows/WG)
//   Software-pipelined ping-pong Q4_K MoE + lb.bias + inline Q8_0 SE4!
//   Grid = { ceil(N/8), n_used, n_tok }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_id_w32_q4_K_bias_se_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_q4_K_bias_se_r2
  .workgroup_id x y z
  .vgprs 48
  .sgprs 64
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=ids, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; s[48:49]=bias_va, s[50:51]=seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; s52=bias_nb1, s53=seslot_nb0, s54=seslot_nb1, s55=n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidq4bser2_exit

  ; dst_ptr -> s[30:31]
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; x_ptr -> s[34:35]
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidq4bser2_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidq4bser2_nox:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  ; Load e = ids[slot, tok] and check se_ids[0..n_se-1]
  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidq4bser2_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidq4bser2_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidq4bser2_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidq4bser2_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidq4bser2_se_hit
  s_branch .Lmmidq4bser2_q4k
.Lmmidq4bser2_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
.Lmmidq4bser2_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidq4bser2_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidq4bser2_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidq4bser2_se_lp0

.Lmmidq4bser2_se_hit:
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x70     ; se_w_va, se_nb1, se_nb2
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s42, s59
  s_mul_hi_u32 s33, s42, s59
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33
  s_mul_i32    s32, s25, s58
  s_mul_hi_u32 s33, s25, s58
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s58
  s_mul_hi_u32 s33, s28, s58
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v27, 3, v0
  v_and_b32_e32     v26, 7, v0
  v_mul_lo_u32      v6,  v27, 34
  v_lshlrev_b32_e32 v7,  2, v26
  v_add_nc_u32_e32  v7,  2, v7
  v_add_nc_u32_e32  v7,  v6, v7
  v_lshlrev_b32_e32 v5,  4, v0
  s_lshl_b32        s16, s16, 3           ; K_q8 = K_blk * 8 (multiple of 8)
  s_mov_b32         s25, 0
.Lmmidq4bser2_se_lp:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidq4bser2_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_u16  v22, v6, s[10:11]
  global_load_b32  v23, v7, s[10:11]
  global_load_b128 v[32:35], v5, s[34:35] offset:512
  global_load_u16  v24, v6, s[8:9]   offset:136
  global_load_b32  v25, v7, s[8:9]   offset:136
  global_load_u16  v28, v6, s[10:11] offset:136
  global_load_b32  v29, v7, s[10:11] offset:136
  s_waitcnt vmcnt(7)
  v_cvt_f32_f16_e32 v36, v20
  v_bfe_i32         v37, v21, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v12
  v_bfe_i32         v37, v21, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v13
  v_bfe_i32         v37, v21, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v14
  v_bfe_i32         v37, v21, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v15
  v_fmac_f32_e32    v1,  v36, v38
  s_waitcnt vmcnt(5)
  v_cvt_f32_f16_e32 v36, v22
  v_bfe_i32         v37, v23, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v12
  v_bfe_i32         v37, v23, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v13
  v_bfe_i32         v37, v23, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v14
  v_bfe_i32         v37, v23, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v15
  v_fmac_f32_e32    v2,  v36, v38
  s_waitcnt vmcnt(2)
  v_cvt_f32_f16_e32 v36, v24
  v_bfe_i32         v37, v25, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v32
  v_bfe_i32         v37, v25, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v33
  v_bfe_i32         v37, v25, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v34
  v_bfe_i32         v37, v25, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v35
  v_fmac_f32_e32    v1,  v36, v38
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v36, v28
  v_bfe_i32         v37, v29, 0,  8
  v_cvt_f32_i32_e32 v37, v37
  v_mul_f32_e32     v38, v37, v32
  v_bfe_i32         v37, v29, 8,  8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v33
  v_bfe_i32         v37, v29, 16, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v34
  v_bfe_i32         v37, v29, 24, 8
  v_cvt_f32_i32_e32 v37, v37
  v_fmac_f32_e32    v38, v37, v35
  v_fmac_f32_e32    v2,  v36, v38
  v_add_nc_u32_e32  v6,  272,  v6
  v_add_nc_u32_e32  v7,  272,  v7
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  8
  s_branch .Lmmidq4bser2_se_lp

.Lmmidq4bser2_q4k:
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidq4bser2_zero
  s_mov_b32    s44, 1

  ; bias_ptr = bias_va + e * bias_nb1 + r0 * (f16 ? 2 : 4) -> s[48:49]
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidq4bser2_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidq4bser2_boff_done
.Lmmidq4bser2_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidq4bser2_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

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

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v27, 3,  v0
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26
  v_and_b32_e32     v7,  7,  v0
  v_lshlrev_b32_e32 v7,  2,  v7
  v_lshlrev_b32_e32 v5,  6,  v27
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5
  v_lshlrev_b32_e32 v8,  2,  v0
  v_add_nc_u32_e32  v8,  16, v8
  v_and_b32_e32     v6,  3,  v0
  v_lshlrev_b32_e32 v6,  2,  v6

  ; Software-pipelined ping-pong Q4_K loop (6-12 VMEM loads continuously in flight!)
  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    .Lmmidq4bser2_reduce
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[34:35] offset:128
  global_load_b32   v9,  v6, s[8:9]
  global_load_b32   v20, v8, s[8:9]
  global_load_b32   v10, v6, s[10:11]
  global_load_b32   v21, v8, s[10:11]
  v_add_nc_u32_e32  v6,  144,  v6
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_mov_b32         s25, 1
.Lmmidq4bser2_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidq4bser2_last_a
  global_load_b128  v[32:35], v5, s[34:35]
  global_load_b128  v[36:39], v5, s[34:35] offset:128
  global_load_b32   v11, v6, s[8:9]
  global_load_b32   v22, v8, s[8:9]
  global_load_b32   v23, v6, s[10:11]
  global_load_b32   v24, v8, s[10:11]
  v_add_nc_u32_e32  v6,  144,  v6
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
)ASM";
    auto emit_q4b_blk = [&](int vx_lo, int vx_hi, int w_x,
                            int r0_hdr, int r0_qs, int w_r0,
                            int r1_hdr, int r1_qs, int w_r1) {
        char xbuf[512];
        std::snprintf(xbuf, sizeof(xbuf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_add_f32_e32 v3,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v3,  v3,  v28\n"
            "  v_add_f32_e32 v4,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v4,  v4,  v28\n",
            w_x,
            vx_lo, vx_lo + 1, vx_lo + 2, vx_lo + 3,
            vx_hi, vx_hi + 1, vx_hi + 2, vx_hi + 3);
        s += xbuf;
        const int hdrs[2] = { r0_hdr, r1_hdr };
        const int qss[2]  = { r0_qs,  r1_qs  };
        const int ws[2]   = { w_r0,   w_r1   };
        for (int r = 0; r < 2; ++r) {
            int hv = hdrs[r], vq = qss[r];
            char rbuf[4096];
            std::snprintf(rbuf, sizeof(rbuf),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_readlane_b32    s36, v%d, 0\n"
                "  v_readlane_b32    s37, v%d, 1\n"
                "  v_readlane_b32    s38, v%d, 2\n"
                "  v_readlane_b32    s39, v%d, 3\n"
                "  v_mov_b32_e32     v40, s36\n"
                "  v_lshrrev_b32_e32 v41, 16,     v40\n"
                "  v_and_b32_e32     v40, 0xffff, v40\n"
                "  v_cvt_f32_f16_e32 v40, v40\n"
                "  v_cvt_f32_f16_e32 v41, v41\n"
                "  v_mov_b32_e32     v28, s37\n"
                "  v_mov_b32_e32     v29, s38\n"
                "  v_mov_b32_e32     v30, s39\n"
                "  v_lshrrev_b32_e32 v28, v26, v28\n"
                "  v_lshrrev_b32_e32 v29, v26, v29\n"
                "  v_lshrrev_b32_e32 v30, v26, v30\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
                "  v_and_b32_e32     v42, 63, v28\n"
                "  v_and_b32_e32     v43, 63, v29\n"
                "  v_bfe_u32         v44, v28, 8, 6\n"
                "  v_bfe_u32         v45, v29, 8, 6\n"
                "  v_and_b32_e32     v46, 15, v30\n"
                "  v_lshrrev_b32_e32 v47, 2,  v28\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v42, v46, v42, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 4, 4\n"
                "  v_lshrrev_b32_e32 v47, 2,  v29\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v43, v46, v43, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 8, 4\n"
                "  v_lshrrev_b32_e32 v47, 10, v28\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v44, v46, v44, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 12, 4\n"
                "  v_lshrrev_b32_e32 v47, 10, v29\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v45, v46, v45, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v42, v42\n"
                "  v_cvt_f32_u32_e32 v43, v43\n"
                "  v_cvt_f32_u32_e32 v44, v44\n"
                "  v_cvt_f32_u32_e32 v45, v45\n"
                "  v_mul_f32_e32     v42, v40, v42\n"
                "  v_mul_f32_e32     v43, v41, v43\n"
                "  v_mul_f32_e32     v44, v40, v44\n"
                "  v_mul_f32_e32     v45, v41, v45\n"
                "  v_and_b32_e32     v46, 15, v%d\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_mul_f32_e32     v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 8,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 16, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 24, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 4,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_mul_f32_e32     v29, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 12, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 20, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_lshrrev_b32_e32 v46, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_fmac_f32_e32    v%d, v42, v28\n"
                "  v_fmac_f32_e32    v%d, v44, v29\n"
                "  v_mul_f32_e32     v46, v43, v3\n"
                "  v_fmac_f32_e32    v46, v45, v4\n"
                "  v_sub_f32_e32     v%d, v%d, v46\n",
                ws[r], hv, hv, hv, hv,
                vq, vx_lo, vq, vx_lo + 1, vq, vx_lo + 2, vq, vx_lo + 3,
                vq, vx_hi, vq, vx_hi + 1, vq, vx_hi + 2, vq, vx_hi + 3,
                r + 1, r + 1, r + 1, r + 1);
            s += rbuf;
        }
    };
    emit_q4b_blk(12, 16, 10, 9,  20, 8, 10, 21, 6);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidq4bser2_last_b
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[34:35] offset:128
  global_load_b32   v9,  v6, s[8:9]
  global_load_b32   v20, v8, s[8:9]
  global_load_b32   v10, v6, s[10:11]
  global_load_b32   v21, v8, s[10:11]
  v_add_nc_u32_e32  v6,  144,  v6
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
)ASM";
    emit_q4b_blk(32, 36, 10, 11, 22, 8, 23, 24, 6);
    s += R"ASM(  s_branch          .Lmmidq4bser2_pipe

.Lmmidq4bser2_last_a:
)ASM";
    emit_q4b_blk(12, 16, 4, 9,  20, 2, 10, 21, 0);
    s += R"ASM(  s_branch          .Lmmidq4bser2_reduce

.Lmmidq4bser2_last_b:
)ASM";
    emit_q4b_blk(32, 36, 4, 11, 22, 2, 23, 24, 0);
    s += ".Lmmidq4bser2_reduce:\n";
    static const char * kSwiz2b[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int step = 0; step < 5; ++step) {
        char sbuf[256];
        std::snprintf(sbuf, sizeof(sbuf),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v2, v2, v33\n",
            kSwiz2b[step], kSwiz2b[step]);
        s += sbuf;
    }
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4bser2_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidq4bser2_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidq4bser2_bf16
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4bser2_bf32_1
  global_load_b64 v[33:34], v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v34
  s_branch .Lmmidq4bser2_st
.Lmmidq4bser2_bf32_1:
  global_load_b32 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v33
  s_branch .Lmmidq4bser2_st
.Lmmidq4bser2_bf16:
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4bser2_bf16_1
  global_load_b32 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v34, 16, v33
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v34, v34
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v34
  s_branch .Lmmidq4bser2_st
.Lmmidq4bser2_bf16_1:
  global_load_u16 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v33, v33
  v_add_f32_e32 v1, v1, v33
.Lmmidq4bser2_st:
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4bser2_st1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidq4bser2_exit
.Lmmidq4bser2_st1:
  global_store_b32 v32, v1, s[30:31]
  s_branch .Lmmidq4bser2_exit

.Lmmidq4bser2_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4bser2_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4bser2_z1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidq4bser2_exit
.Lmmidq4bser2_z1:
  global_store_b32 v32, v1, s[30:31]
.Lmmidq4bser2_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_w32_q6_K_m8: Zero-LDS WG=128 (4 waves x 1 row = 4 rows/WG) multi-token
//   Q6_K matmul for M in 2..8 (speculative verify / small-batch prefill).
//   Reads each 210B Q6_K block ONCE and FMAs against M double-buffered x vectors!
//   Uses ka_mul_mat_vec4_t with pad = M (1..8). Grid = { ceil(N/4), 1, ne2 }.
// =============================================================================
inline void append_mul_mat_w32_q6_K_m8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q6_K_m8
  .workgroup_id x y z
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk, s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=M(|0x100=scale+silu)
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02(or sc_bits), s41=nb12, s42=nb2, s43=r2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)
  s_and_b32   s46, s23, 0x100             ; fuse_scale_silu flag
  s_and_b32   s23, s23, 0xff              ; M (1..8)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmq6m8_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmq6m8_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmq6m8_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmq6m8_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmq6m8_zdiv
.Lmmq6m8_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmq6m8_noz:

  s_lshl_b32   s28, s2, 2                 ; wg_x * 4
  s_add_u32    s28, s28, s29              ; r = wg_x*4 + wave_id
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq6m8_exit

  ; src0_row -> s[8:9]
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; dst_col = dst + r*4 -> s[30:31]
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0

  v_lshrrev_b32_e32 v20, 4,  v0           ; h
  v_bfe_u32         v21, v0, 3, 1         ; sub
  v_and_b32_e32     v22, 7,  v0
  v_lshlrev_b32_e32 v22, 2,  v22          ; l4

  v_lshlrev_b32_e32 v9,  7,  v20
  v_lshlrev_b32_e32 v23, 5,  v21
  v_add_nc_u32_e32  v9,  v9, v23
  v_add_nc_u32_e32  v9,  v9, v22
  v_lshlrev_b32_e32 v9,  2,  v9           ; x_lo_off (x_hi = offset:256)

  v_lshlrev_b32_e32 v10, 2,  v0           ; ql_off
  v_lshlrev_b32_e32 v11, 5,  v20
  v_add_nc_u32_e32  v11, v11, v22
  v_add_nc_u32_e32  v11, 128, v11         ; qh_off

  v_min_u32_e32     v12, 8,   v0
  v_lshlrev_b32_e32 v12, 1,   v12
  v_add_nc_u32_e32  v12, 192, v12         ; hdr_off

  v_lshlrev_b32_e32 v13, 2,  v20
  v_add_nc_u32_e32  v13, v13, v21
  v_add_nc_u32_e32  v14, 2,  v13
  v_lshlrev_b32_e32 v13, 2,  v13          ; bperm_sc0
  v_lshlrev_b32_e32 v14, 2,  v14          ; bperm_sc1
  v_lshrrev_b32_e32 v15, 4,  v22
  v_lshlrev_b32_e32 v15, 3,  v15          ; sc_bit_sh

  v_lshlrev_b32_e32 v16, 1,  v21          ; qh_sh0
  v_add_nc_u32_e32  v17, 4,  v16          ; qh_sh1

  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    .Lmmq6m8_red
  ; Prefetch block 0 weights into v45..v47
  global_load_u16   v45, v12, s[8:9]
  global_load_b32   v46, v10, s[8:9]
  global_load_b32   v47, v11, s[8:9]
  v_add_nc_u32_e32  v10, 210, v10
  v_add_nc_u32_e32  v11, 210, v11
  v_add_nc_u32_e32  v12, 210, v12
  s_mov_b32         s25, 1
.Lmmq6m8_loop:
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v36, v45
  v_mov_b32_e32     v37, v46
  v_mov_b32_e32     v38, v47
  ; Issue x[0] first, then immediately prefetch next block's weights into v45..v47!
  global_load_b128  v[28:31], v9, s[10:11]
  global_load_b128  v[32:35], v9, s[10:11] offset:256
  s_mov_b32         s37, 0
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmq6m8_nopref
  global_load_u16   v45, v12, s[8:9]
  global_load_b32   v46, v10, s[8:9]
  global_load_b32   v47, v11, s[8:9]
  v_add_nc_u32_e32  v10, 210, v10
  v_add_nc_u32_e32  v11, 210, v11
  v_add_nc_u32_e32  v12, 210, v12
  s_mov_b32         s37, 1
.Lmmq6m8_nopref:
  ; Decode Q6_K block (v36..v38 -> v20..v27) 100% overlapped with x[0] & next block DRAM load!
  v_readlane_b32    s36, v36, 8
  ds_bpermute_b32   v40, v13, v36
  ds_bpermute_b32   v41, v14, v36
  v_cvt_f32_f16_e32 v42, s36
  s_waitcnt lgkmcnt(0)
  v_bfe_i32         v40, v40, v15, 8
  v_bfe_i32         v41, v41, v15, 8
  v_cvt_f32_i32_e32 v40, v40
  v_cvt_f32_i32_e32 v41, v41
  v_mul_f32_e32     v40, v42, v40         ; d * sc0
  v_mul_f32_e32     v41, v42, v41         ; d * sc1
  v_lshrrev_b32_e32 v39, v17, v38
  v_lshrrev_b32_e32 v38, v16, v38
)ASM";
    for (int b = 0; b < 4; ++b) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  v_bfe_u32         v43, v37, %d, 4\n"
            "  v_bfe_u32         v44, v38, %d, 2\n"
            "  v_lshl_or_b32     v43, v44, 4, v43\n"
            "  v_add_nc_u32_e32  v43, -32, v43\n"
            "  v_cvt_f32_i32_e32 v43, v43\n"
            "  v_mul_f32_e32     v%d, v40, v43\n"
            "  v_bfe_u32         v43, v37, %d, 4\n"
            "  v_bfe_u32         v44, v39, %d, 2\n"
            "  v_lshl_or_b32     v43, v44, 4, v43\n"
            "  v_add_nc_u32_e32  v43, -32, v43\n"
            "  v_cvt_f32_i32_e32 v43, v43\n"
            "  v_mul_f32_e32     v%d, v41, v43\n",
            b * 8, b * 8, 20 + b,
            b * 8 + 4, b * 8, 24 + b);
        s += buf;
    }
    s += R"ASM(  ; Wait for x[0] only (keep next block's 3 weight loads in flight during m=0 FMAs!)
  s_cmp_eq_u32      s37, 0
  s_cbranch_scc1    .Lmmq6m8_wx0_0
  s_waitcnt vmcnt(3)
  s_branch          .Lmmq6m8_wx0_dn
.Lmmq6m8_wx0_0:
  s_waitcnt vmcnt(0)
.Lmmq6m8_wx0_dn:
  s_mov_b32 s34, s10
  s_mov_b32 s35, s11
)ASM";
    for (int m = 0; m < 8; ++m) {
        int cur = (m & 1) ? 36 : 28;
        int nxt = (m & 1) ? 28 : 36;
        char mbuf[1024];
        if (m < 7) {
            std::snprintf(mbuf, sizeof(mbuf),
                "  s_cmp_lt_u32 %d, s23\n"
                "  s_cbranch_scc0 .Lmmq6m8_last_%d\n"
                "  s_add_u32  s34, s34, s21\n"
                "  s_addc_u32 s35, s35, 0\n"
                "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
                "  global_load_b128 v[%d:%d], v9, s[34:35] offset:256\n"
                "  v_fmac_f32_e32 v%d, v20, v%d\n"
                "  v_fmac_f32_e32 v%d, v21, v%d\n"
                "  v_fmac_f32_e32 v%d, v22, v%d\n"
                "  v_fmac_f32_e32 v%d, v23, v%d\n"
                "  v_fmac_f32_e32 v%d, v24, v%d\n"
                "  v_fmac_f32_e32 v%d, v25, v%d\n"
                "  v_fmac_f32_e32 v%d, v26, v%d\n"
                "  v_fmac_f32_e32 v%d, v27, v%d\n"
                "  s_waitcnt vmcnt(0)\n"
                "  s_branch .Lmmq6m8_m%d\n"
                ".Lmmq6m8_last_%d:\n"
                "  v_fmac_f32_e32 v%d, v20, v%d\n"
                "  v_fmac_f32_e32 v%d, v21, v%d\n"
                "  v_fmac_f32_e32 v%d, v22, v%d\n"
                "  v_fmac_f32_e32 v%d, v23, v%d\n"
                "  v_fmac_f32_e32 v%d, v24, v%d\n"
                "  v_fmac_f32_e32 v%d, v25, v%d\n"
                "  v_fmac_f32_e32 v%d, v26, v%d\n"
                "  v_fmac_f32_e32 v%d, v27, v%d\n"
                "  s_branch .Lmmq6m8_next\n"
                ".Lmmq6m8_m%d:\n",
                m + 1, m,
                nxt, nxt + 3, nxt + 4, nxt + 7,
                1 + m, cur, 1 + m, cur + 1, 1 + m, cur + 2, 1 + m, cur + 3,
                1 + m, cur + 4, 1 + m, cur + 5, 1 + m, cur + 6, 1 + m, cur + 7,
                m + 1, m,
                1 + m, cur, 1 + m, cur + 1, 1 + m, cur + 2, 1 + m, cur + 3,
                1 + m, cur + 4, 1 + m, cur + 5, 1 + m, cur + 6, 1 + m, cur + 7,
                m + 1);
        } else {
            std::snprintf(mbuf, sizeof(mbuf),
                "  v_fmac_f32_e32 v8, v20, v%d\n"
                "  v_fmac_f32_e32 v8, v21, v%d\n"
                "  v_fmac_f32_e32 v8, v22, v%d\n"
                "  v_fmac_f32_e32 v8, v23, v%d\n"
                "  v_fmac_f32_e32 v8, v24, v%d\n"
                "  v_fmac_f32_e32 v8, v25, v%d\n"
                "  v_fmac_f32_e32 v8, v26, v%d\n"
                "  v_fmac_f32_e32 v8, v27, v%d\n",
                cur, cur + 1, cur + 2, cur + 3,
                cur + 4, cur + 5, cur + 6, cur + 7);
        }
        s += mbuf;
    }
    s += R"ASM(.Lmmq6m8_next:
  v_add_nc_u32_e32  v9,  1024, v9
  s_add_u32         s25, s25,  1
  s_cmp_eq_u32      s37, 0
  s_cbranch_scc0    .Lmmq6m8_loop

.Lmmq6m8_red:
)ASM";
    static const char * kSwQ6m8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int grp = 0; grp < 4; ++grp) {
        const int va = 1 + grp * 2;
        const int vb = 2 + grp * 2;
        if (grp > 0) {
            char rbuf[128];
            std::snprintf(rbuf, sizeof(rbuf),
                "  s_cmp_gt_u32 s23, %d\n"
                "  s_cbranch_scc0 .Lmmq6m8_store\n",
                grp * 2);
            s += rbuf;
        }
        for (int st = 0; st < 5; ++st) {
            char sw[256];
            std::snprintf(sw, sizeof(sw),
                "  ds_swizzle_b32 v44, v%d offset:%s\n"
                "  ds_swizzle_b32 v45, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v44\n"
                "  v_add_f32_e32 v%d, v%d, v45\n",
                va, kSwQ6m8[st], vb, kSwQ6m8[st], va, va, vb, vb);
            s += sw;
        }
    }
    s += R"ASM(.Lmmq6m8_store:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmq6m8_exit
  v_mov_b32_e32 v44, 0
)ASM";
    for (int m = 0; m < 8; ++m) {
        char sb[160];
        std::snprintf(sb, sizeof(sb),
            "  s_cmp_lt_u32 %d, s23\n"
            "  s_cbranch_scc0 .Lmmq6m8_exit\n"
            "  global_store_b32 v44, v%d, s[30:31]\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            m, 1 + m);
        s += sb;
    }
    s += R"ASM(.Lmmq6m8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_w32_q8_0_m8: Zero-LDS WG=128 (4 waves x 1 row = 4 rows/WG) multi-token
//   Q8_0 matmul for M in 2..8 (speculative verify / small-batch prefill).
//   Reads each 4-block Q8_0 chunk ONCE and FMAs against M double-buffered x vectors!
//   Uses ka_mul_mat_vec4_t with pad = M (1..8). Grid = { ceil(N/4), 1, ne2 }.
// =============================================================================
inline void append_mul_mat_w32_q8_0_m8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q8_0_m8
  .workgroup_id x y z
  .vgprs 40
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk, s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=M(|0x100=scale+silu)
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02(or sc_bits), s41=nb12, s42=nb2, s43=r2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)
  s_and_b32   s46, s23, 0x100             ; fuse_scale_silu flag
  s_and_b32   s23, s23, 0xff              ; M (1..8)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmq8m8_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmq8m8_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmq8m8_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmq8m8_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmq8m8_zdiv
.Lmmq8m8_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmq8m8_noz:

  s_lshl_b32   s28, s2, 2                 ; wg_x * 4
  s_add_u32    s28, s28, s29              ; r = wg_x*4 + wave_id
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq8m8_exit

  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0

  v_and_b32_e32     v12, 7, v0            ; sub (0..7)
  v_lshrrev_b32_e32 v13, 3, v0            ; blk (0..3)
  v_mul_lo_u32      v10, v13, 34          ; d_off = blk * 34
  v_lshlrev_b32_e32 v11, 2, v12
  v_add_nc_u32_e32  v11, 2, v11
  v_add_nc_u32_e32  v11, v10, v11         ; q4_off = blk*34 + 2 + sub*4
  v_lshlrev_b32_e32 v9,  4, v0            ; x_off = lane * 16
  s_and_b32         s26, s16, 0xfffffffc  ; K_blk & ~3 (fast 4-block aligned loop)
  s_mov_b32         s25, 0
  s_cmp_eq_u32      s26, 0
  s_cbranch_scc1    .Lmmq8m8_tail
  ; Prefetch chunk 0 weights into v36, v37
  global_load_u16   v36, v10, s[8:9]
  global_load_b32   v37, v11, s[8:9]
  v_add_nc_u32_e32  v10, 136, v10
  v_add_nc_u32_e32  v11, 136, v11
  s_mov_b32         s25, 4
.Lmmq8m8_fast:
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v14, v36
  v_mov_b32_e32     v15, v37
  global_load_b128  v[24:27], v9, s[10:11]
  s_mov_b32         s37, 0
  s_cmp_lt_u32      s25, s26
  s_cbranch_scc0    .Lmmq8m8_nopref
  global_load_u16   v36, v10, s[8:9]
  global_load_b32   v37, v11, s[8:9]
  v_add_nc_u32_e32  v10, 136, v10
  v_add_nc_u32_e32  v11, 136, v11
  s_mov_b32         s37, 1
.Lmmq8m8_nopref:
  v_cvt_f32_f16_e32 v14, v14
  v_bfe_i32         v20, v15, 0,  8
  v_bfe_i32         v21, v15, 8,  8
  v_bfe_i32         v22, v15, 16, 8
  v_bfe_i32         v23, v15, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v20, v14, v20
  v_mul_f32_e32     v21, v14, v21
  v_mul_f32_e32     v22, v14, v22
  v_mul_f32_e32     v23, v14, v23
  s_cmp_eq_u32      s37, 0
  s_cbranch_scc1    .Lmmq8m8_wx0_0
  s_waitcnt vmcnt(2)
  s_branch          .Lmmq8m8_wx0_dn
.Lmmq8m8_wx0_0:
  s_waitcnt vmcnt(0)
.Lmmq8m8_wx0_dn:
  s_mov_b32 s34, s10
  s_mov_b32 s35, s11
)ASM";
    for (int m = 0; m < 8; ++m) {
        int cur = (m & 1) ? 28 : 24;
        int nxt = (m & 1) ? 24 : 28;
        char mbuf[768];
        if (m < 7) {
            std::snprintf(mbuf, sizeof(mbuf),
                "  s_cmp_lt_u32 %d, s23\n"
                "  s_cbranch_scc0 .Lmmq8m8_flast_%d\n"
                "  s_add_u32  s34, s34, s21\n"
                "  s_addc_u32 s35, s35, 0\n"
                "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
                "  v_fmac_f32_e32 v%d, v20, v%d\n"
                "  v_fmac_f32_e32 v%d, v21, v%d\n"
                "  v_fmac_f32_e32 v%d, v22, v%d\n"
                "  v_fmac_f32_e32 v%d, v23, v%d\n"
                "  s_waitcnt vmcnt(0)\n"
                "  s_branch .Lmmq8m8_fm%d\n"
                ".Lmmq8m8_flast_%d:\n"
                "  v_fmac_f32_e32 v%d, v20, v%d\n"
                "  v_fmac_f32_e32 v%d, v21, v%d\n"
                "  v_fmac_f32_e32 v%d, v22, v%d\n"
                "  v_fmac_f32_e32 v%d, v23, v%d\n"
                "  s_branch .Lmmq8m8_fnext\n"
                ".Lmmq8m8_fm%d:\n",
                m + 1, m,
                nxt, nxt + 3,
                1 + m, cur, 1 + m, cur + 1, 1 + m, cur + 2, 1 + m, cur + 3,
                m + 1, m,
                1 + m, cur, 1 + m, cur + 1, 1 + m, cur + 2, 1 + m, cur + 3,
                m + 1);
        } else {
            std::snprintf(mbuf, sizeof(mbuf),
                "  v_fmac_f32_e32 v8, v20, v%d\n"
                "  v_fmac_f32_e32 v8, v21, v%d\n"
                "  v_fmac_f32_e32 v8, v22, v%d\n"
                "  v_fmac_f32_e32 v8, v23, v%d\n",
                cur, cur + 1, cur + 2, cur + 3);
        }
        s += mbuf;
    }
    s += R"ASM(.Lmmq8m8_fnext:
  v_add_nc_u32_e32  v9,  512, v9
  v_add_nc_u32_e32  v13, 4,   v13
  s_add_u32         s25, s25, 4
  s_cmp_eq_u32      s37, 0
  s_cbranch_scc0    .Lmmq8m8_fast

.Lmmq8m8_tail:
  s_sub_u32         s25, s26, 0
.Lmmq8m8_loop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmq8m8_red
  v_cmp_gt_u32_e32 vcc_lo, s16, v13
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmq8m8_next

  global_load_u16  v14, v10, s[8:9]
  global_load_b32  v15, v11, s[8:9]
  global_load_b128 v[24:27], v9, s[10:11]
  s_waitcnt vmcnt(1)
  v_cvt_f32_f16_e32 v14, v14
  v_bfe_i32         v20, v15, 0,  8
  v_bfe_i32         v21, v15, 8,  8
  v_bfe_i32         v22, v15, 16, 8
  v_bfe_i32         v23, v15, 24, 8
  v_cvt_f32_i32_e32 v20, v20
  v_cvt_f32_i32_e32 v21, v21
  v_cvt_f32_i32_e32 v22, v22
  v_cvt_f32_i32_e32 v23, v23
  v_mul_f32_e32     v20, v14, v20
  v_mul_f32_e32     v21, v14, v21
  v_mul_f32_e32     v22, v14, v22
  v_mul_f32_e32     v23, v14, v23

  s_mov_b32 s34, s10
  s_mov_b32 s35, s11
)ASM";
    for (int m = 0; m < 8; ++m) {
        int cur = (m & 1) ? 28 : 24;
        int nxt = (m & 1) ? 24 : 28;
        char mbuf[768];
        if (m < 7) {
            std::snprintf(mbuf, sizeof(mbuf),
                "  s_cmp_lt_u32 %d, s23\n"
                "  s_cbranch_scc0 .Lmmq8m8_last_%d\n"
                "  s_add_u32  s34, s34, s21\n"
                "  s_addc_u32 s35, s35, 0\n"
                "  global_load_b128 v[%d:%d], v9, s[34:35]\n"
                "  s_waitcnt vmcnt(1)\n"
                "  v_fmac_f32_e32 v%d, v20, v%d\n"
                "  v_fmac_f32_e32 v%d, v21, v%d\n"
                "  v_fmac_f32_e32 v%d, v22, v%d\n"
                "  v_fmac_f32_e32 v%d, v23, v%d\n"
                "  s_branch .Lmmq8m8_m%d\n"
                ".Lmmq8m8_last_%d:\n"
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32 v%d, v20, v%d\n"
                "  v_fmac_f32_e32 v%d, v21, v%d\n"
                "  v_fmac_f32_e32 v%d, v22, v%d\n"
                "  v_fmac_f32_e32 v%d, v23, v%d\n"
                "  s_branch .Lmmq8m8_next\n"
                ".Lmmq8m8_m%d:\n",
                m + 1, m,
                nxt, nxt + 3,
                1 + m, cur, 1 + m, cur + 1, 1 + m, cur + 2, 1 + m, cur + 3,
                m + 1, m,
                1 + m, cur, 1 + m, cur + 1, 1 + m, cur + 2, 1 + m, cur + 3,
                m + 1);
        } else {
            std::snprintf(mbuf, sizeof(mbuf),
                "  s_waitcnt vmcnt(0)\n"
                "  v_fmac_f32_e32 v8, v20, v%d\n"
                "  v_fmac_f32_e32 v8, v21, v%d\n"
                "  v_fmac_f32_e32 v8, v22, v%d\n"
                "  v_fmac_f32_e32 v8, v23, v%d\n",
                cur, cur + 1, cur + 2, cur + 3);
        }
        s += mbuf;
    }
    s += R"ASM(.Lmmq8m8_next:
  s_mov_b32         exec_lo, s24
  v_add_nc_u32_e32  v10, 136, v10
  v_add_nc_u32_e32  v11, 136, v11
  v_add_nc_u32_e32  v9,  512, v9
  v_add_nc_u32_e32  v13, 4,   v13
  s_add_u32         s25, s25, 4
  s_branch .Lmmq8m8_loop

.Lmmq8m8_red:
)ASM";
    static const char * kSwQ8m8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int grp = 0; grp < 4; ++grp) {
        const int va = 1 + grp * 2;
        const int vb = 2 + grp * 2;
        if (grp > 0) {
            char rbuf[128];
            std::snprintf(rbuf, sizeof(rbuf),
                "  s_cmp_gt_u32 s23, %d\n"
                "  s_cbranch_scc0 .Lmmq8m8_store\n",
                grp * 2);
            s += rbuf;
        }
        for (int st = 0; st < 5; ++st) {
            char sw[256];
            std::snprintf(sw, sizeof(sw),
                "  ds_swizzle_b32 v36, v%d offset:%s\n"
                "  ds_swizzle_b32 v37, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v36\n"
                "  v_add_f32_e32 v%d, v%d, v37\n",
                va, kSwQ8m8[st], vb, kSwQ8m8[st], va, va, vb, vb);
            s += sw;
        }
    }
    s += R"ASM(.Lmmq8m8_store:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmq8m8_exit
  v_mov_b32_e32 v36, 0
  s_cmp_eq_u32  s46, 0
  s_cbranch_scc1 .Lmmq8m8_st_raw
)ASM";
    for (int m = 0; m < 8; ++m) {
        char sb[384];
        std::snprintf(sb, sizeof(sb),
            "  s_cmp_lt_u32 %d, s23\n"
            "  s_cbranch_scc0 .Lmmq8m8_exit\n"
            "  v_mul_f32_e32 v37, s40, v%d\n"
            "  v_mul_f32_e32 v38, 0xbfb8aa3b, v37\n"
            "  v_exp_f32_e32 v38, v38\n"
            "  v_add_f32_e32 v38, 0x3f800000, v38\n"
            "  v_rcp_f32_e32 v38, v38\n"
            "  v_mul_f32_e32 v37, v37, v38\n"
            "  global_store_b32 v36, v37, s[30:31]\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            m, 1 + m);
        s += sb;
    }
    s += "  s_branch .Lmmq8m8_exit\n.Lmmq8m8_st_raw:\n";
    for (int m = 0; m < 8; ++m) {
        char sb[160];
        std::snprintf(sb, sizeof(sb),
            "  s_cmp_lt_u32 %d, s23\n"
            "  s_cbranch_scc0 .Lmmq8m8_exit\n"
            "  global_store_b32 v36, v%d, s[30:31]\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            m, 1 + m);
        s += sb;
    }
    s += R"ASM(.Lmmq8m8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_t8_q4_K_bias_se: Zero-LDS WG=128 (4 waves x 1 row = 4 rows/WG)
//   Expert-grouped (moe_plan_t8) Q4_K MoE + lb.bias + inline Q8_0 SE4!
//   Reads each distinct expert (and super-expert) weight ONCE for up to 8
//   (slot, tok) pairs sharing that expert (n_tok in 2..8).
//   Grid = { ceil(N/4), max_tasks, 1 }, WG = { 128, 1, 1 }, LDS = 0.
//   Uses ka_mul_mat_id_q4k_bias_se_t (128 B) with ids_va = moe_plan_t8 tasks.
// =============================================================================
inline void append_mul_mat_id_t8_q4_K_bias_se(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_t8_q4_K_bias_se
  .workgroup_id x y z
  .vgprs 48
  .sgprs 80
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=tasks_va, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; s[48:49]=bias_va, s[50:51]=seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; s52=bias_nb1, s53..s54, s55=n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  2                ; wg_x * 4
  s_add_u32    s28, s28, s29              ; row = wg_x * 4 + wave_id
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidt8_exit

  ; Load task header { expert (s29), count (s30) } from tasks_va + wg_y * 40
  s_mul_i32    s32, s3, 40
  s_load_b64   s[36:37], s[12:13], s32
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s29, s36
  s_mov_b32    s30, s37
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lmmidt8_exit
  s_min_u32    s30, s30, 8

  ; Load all 8 pairs -> s[64:71]
  s_add_u32    s33, s32, 8
  s_load_b128  s[64:67], s[12:13], s33
  s_add_u32    s33, s32, 24
  s_load_b128  s[68:71], s[12:13], s33

  ; Pre-advance dst_va += row * 4 -> s[14:15]
  s_lshl_b32   s34, s28, 2
  s_lshr_b32   s35, s28, 30
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35

  ; s31 = (n_x > 1) ? nb11 : 0
  s_and_b32    s34, s19, 0x7fffffff
  s_cmp_gt_u32 s34, 1
  s_cselect_b32 s31, s22, 0

  ; Zero accumulators v1..v8 while pairs load
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0
  v_mov_b32_e32 v6, 0
  v_mov_b32_e32 v7, 0
  v_mov_b32_e32 v8, 0
  s_waitcnt lgkmcnt(0)

  ; Precompute x_off[0..7] -> s[72:79]
)ASM";
    for (int j = 0; j < 8; ++j) {
        char pbuf[256];
        std::snprintf(pbuf, sizeof(pbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s31\n"
            "  s_mul_i32  s33, s33, s23\n"
            "  s_add_u32  s%d, s32, s33\n",
            64 + j, 64 + j, 72 + j);
        s += pbuf;
    }
    s += R"ASM(
  ; Check se_ids[0..n_se-1] for Super-Expert hit
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidt8_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidt8_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidt8_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidt8_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidt8_se_hit
  s_branch .Lmmidt8_q4k
.Lmmidt8_se_gen:
  s_mov_b32    s42, 0
.Lmmidt8_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidt8_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidt8_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidt8_se_lp0

.Lmmidt8_se_hit:
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x70     ; se_w_va, se_nb1, se_nb2
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s42, s59
  s_mul_hi_u32 s33, s42, s59
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33
  s_mul_i32    s32, s28, s58
  s_mul_hi_u32 s33, s28, s58
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_lshrrev_b32_e32 v17, 3, v0
  v_and_b32_e32     v16, 7, v0
  v_mul_lo_u32      v14, v17, 34          ; d byte off
  v_lshlrev_b32_e32 v15, 2, v16
  v_add_nc_u32_e32  v15, 2, v15
  v_add_nc_u32_e32  v15, v14, v15         ; qs byte off
  v_lshlrev_b32_e32 v13, 4, v0            ; x byte off

  s_lshl_b32   s16, s16, 3                ; K_q8 = K_blk * 8 (multiple of 8)
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc1 .Lmmidt8_reduce
  global_load_u16   v9,  v14, s[8:9]
  global_load_b32   v11, v15, s[8:9]
  v_add_nc_u32_e32  v14, 136, v14
  v_add_nc_u32_e32  v15, 136, v15
  s_mov_b32         s25, 4
.Lmmidt8_se_pipe:
)ASM";
    auto emit_se_step = [&](const char * tag, int vd_cur, int vq_cur, int vd_nxt, int vq_nxt, bool has_nxt) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v18, s72, v13\n"
            "  global_load_b128  v[20:23], v18, s[10:11]\n");
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_u16   v%d, v14, s[8:9]\n"
                "  global_load_b32   v%d, v15, s[8:9]\n"
                "  v_add_nc_u32_e32  v14, 136, v14\n"
                "  v_add_nc_u32_e32  v15, 136, v15\n"
                "  s_add_u32         s25, s25, 4\n"
                "  s_waitcnt vmcnt(3)\n",
                vd_nxt, vq_nxt);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(1)\n";
        }
        std::snprintf(buf, sizeof(buf),
            "  v_cvt_f32_f16_e32 v44, v%d\n"
            "  v_bfe_i32         v36, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v36, v36\n"
            "  v_mul_f32_e32     v36, v36, v44\n"
            "  v_bfe_i32         v37, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v37, v37\n"
            "  v_mul_f32_e32     v37, v37, v44\n"
            "  v_bfe_i32         v38, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v38, v38\n"
            "  v_mul_f32_e32     v38, v38, v44\n"
            "  v_bfe_i32         v39, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v39, v39\n"
            "  v_mul_f32_e32     v39, v39, v44\n"
            "  s_waitcnt vmcnt(%d)\n",
            vd_cur, vq_cur, vq_cur, vq_cur, vq_cur, has_nxt ? 2 : 0);
        s += buf;
        for (int j = 0; j < 8; ++j) {
            const int cur = (j & 1) ? 28 : 20;
            const int nxt = (j & 1) ? 20 : 28;
            if (j < 7) {
                std::snprintf(buf, sizeof(buf),
                    "  s_cmp_gt_u32      s30, %d\n"
                    "  s_cbranch_scc0    .Lmmidt8_%s_last%d\n"
                    "  v_add_nc_u32_e32  v18, s%d, v13\n"
                    "  global_load_b128  v[%d:%d], v18, s[10:11]\n"
                    "  v_fmac_f32_e32    v%d, v36, v%d\n"
                    "  v_fmac_f32_e32    v%d, v37, v%d\n"
                    "  v_fmac_f32_e32    v%d, v38, v%d\n"
                    "  v_fmac_f32_e32    v%d, v39, v%d\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "  s_branch          .Lmmidt8_%s_nx%d\n"
                    ".Lmmidt8_%s_last%d:\n"
                    "  v_fmac_f32_e32    v%d, v36, v%d\n"
                    "  v_fmac_f32_e32    v%d, v37, v%d\n"
                    "  v_fmac_f32_e32    v%d, v38, v%d\n"
                    "  v_fmac_f32_e32    v%d, v39, v%d\n"
                    "  s_branch          .Lmmidt8_%s_jdn\n"
                    ".Lmmidt8_%s_nx%d:\n",
                    j + 1, tag, j, 72 + j + 1, nxt, nxt + 3,
                    1 + j, cur, 1 + j, cur + 1, 1 + j, cur + 2, 1 + j, cur + 3,
                    tag, j, tag, j,
                    1 + j, cur, 1 + j, cur + 1, 1 + j, cur + 2, 1 + j, cur + 3,
                    tag, tag, j);
                s += buf;
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_fmac_f32_e32    v8, v36, v%d\n"
                    "  v_fmac_f32_e32    v8, v37, v%d\n"
                    "  v_fmac_f32_e32    v8, v38, v%d\n"
                    "  v_fmac_f32_e32    v8, v39, v%d\n",
                    cur, cur + 1, cur + 2, cur + 3);
                s += buf;
            }
        }
        std::snprintf(buf, sizeof(buf),
            ".Lmmidt8_%s_jdn:\n"
            "  v_add_nc_u32_e32  v13, 512, v13\n",
            tag);
        s += buf;
    };
    emit_se_step("sea", 9, 11, 10, 12, true);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8_se_last_b
)ASM";
    emit_se_step("seb", 10, 12, 9, 11, true);
    s += R"ASM(  s_branch          .Lmmidt8_se_pipe
.Lmmidt8_se_last_b:
)ASM";
    emit_se_step("sela", 10, 12, 9, 11, false);
    s += R"ASM(  s_branch          .Lmmidt8_reduce

.Lmmidt8_q4k:
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidt8_zero
  s_mov_b32    s44, 1

  ; bias_ptr = bias_va + e * bias_nb1 + row * (f16 ? 2 : 4) -> s[48:49]
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidt8_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidt8_boff_done
.Lmmidt8_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidt8_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  ; w_ptr = src0_va + e * nb02 + row * nb01 -> s[8:9]
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_lshrrev_b32_e32 v17, 3,  v0           ; sub = lane >> 3 (0..3)
  v_and_b32_e32     v16, 1,  v17
  v_lshlrev_b32_e32 v16, 4,  v16          ; (sub & 1) << 4
  v_and_b32_e32     v18, 7,  v0
  v_lshlrev_b32_e32 v18, 2,  v18
  v_lshlrev_b32_e32 v13, 6,  v17
  v_add_nc_u32_e32  v13, v13, v18
  v_lshlrev_b32_e32 v13, 2,  v13          ; x_lo byte off (x_hi = offset:128)
  v_lshlrev_b32_e32 v15, 2,  v0
  v_add_nc_u32_e32  v15, 16, v15          ; qs byte off
  v_and_b32_e32     v14, 3,  v0
  v_lshlrev_b32_e32 v14, 2,  v14          ; hdr byte off

  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    .Lmmidt8_reduce
  global_load_b32   v9,  v14, s[8:9]
  global_load_b32   v11, v15, s[8:9]
  v_add_nc_u32_e32  v14, 144, v14
  v_add_nc_u32_e32  v15, 144, v15
  s_mov_b32         s25, 1
.Lmmidt8_q4_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8_q4_last_a
)ASM";
    auto emit_q4_step = [&](const char * tag, int vhdr_cur, int vqs_cur, int vhdr_nxt, int vqs_nxt, bool has_nxt) {
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v18, s72, v13\n"
            "  global_load_b128  v[20:23], v18, s[10:11]\n"
            "  global_load_b128  v[24:27], v18, s[10:11] offset:128\n");
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32   v%d, v14, s[8:9]\n"
                "  global_load_b32   v%d, v15, s[8:9]\n"
                "  v_add_nc_u32_e32  v14, 144, v14\n"
                "  v_add_nc_u32_e32  v15, 144, v15\n"
                "  s_add_u32         s25, s25, 1\n"
                "  s_waitcnt vmcnt(4)\n",
                vhdr_nxt, vqs_nxt);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(2)\n";
        }
        // Decode Q4_K block ONCE into 8 float weights v36..v43 (using v28..v35, v44..v47 as scratch)
        std::snprintf(buf, sizeof(buf),
            "  v_readlane_b32    s36, v%d, 0\n"
            "  v_readlane_b32    s37, v%d, 1\n"
            "  v_readlane_b32    s38, v%d, 2\n"
            "  v_readlane_b32    s39, v%d, 3\n"
            "  v_mov_b32_e32     v44, s36\n"
            "  v_lshrrev_b32_e32 v45, 16,     v44\n"
            "  v_and_b32_e32     v44, 0xffff, v44\n"
            "  v_cvt_f32_f16_e32 v44, v44\n"
            "  v_cvt_f32_f16_e32 v45, v45\n"
            "  v_mov_b32_e32     v28, s37\n"
            "  v_mov_b32_e32     v29, s38\n"
            "  v_mov_b32_e32     v30, s39\n"
            "  v_lshrrev_b32_e32 v28, v16, v28\n"
            "  v_lshrrev_b32_e32 v29, v16, v29\n"
            "  v_lshrrev_b32_e32 v30, v16, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v17\n"
            "  v_and_b32_e32     v32, 63, v28\n"
            "  v_and_b32_e32     v33, 63, v29\n"
            "  v_bfe_u32         v34, v28, 8, 6\n"
            "  v_bfe_u32         v35, v29, 8, 6\n"
            "  v_and_b32_e32     v46, 15, v30\n"
            "  v_lshrrev_b32_e32 v47, 2,  v28\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v32, v46, v32, vcc_lo\n"
            "  v_bfe_u32         v46, v30, 4, 4\n"
            "  v_lshrrev_b32_e32 v47, 2,  v29\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v33, v46, v33, vcc_lo\n"
            "  v_bfe_u32         v46, v30, 8, 4\n"
            "  v_lshrrev_b32_e32 v47, 10, v28\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v34, v46, v34, vcc_lo\n"
            "  v_bfe_u32         v46, v30, 12, 4\n"
            "  v_lshrrev_b32_e32 v47, 10, v29\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v35, v46, v35, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v32, v32\n"
            "  v_cvt_f32_u32_e32 v33, v33\n"
            "  v_cvt_f32_u32_e32 v34, v34\n"
            "  v_cvt_f32_u32_e32 v35, v35\n"
            "  v_mul_f32_e32     v32, v44, v32\n"
            "  v_mul_f32_e32     v33, v45, v33\n"
            "  v_sub_f32_e32     v33, 0,   v33\n"
            "  v_mul_f32_e32     v34, v44, v34\n"
            "  v_mul_f32_e32     v35, v45, v35\n"
            "  v_sub_f32_e32     v35, 0,   v35\n"
            "  v_and_b32_e32     v46, 15, v%d\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v36, v33\n"
            "  v_fmac_f32_e32    v36, v46, v32\n"
            "  v_bfe_u32         v46, v%d, 8,  4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v37, v33\n"
            "  v_fmac_f32_e32    v37, v46, v32\n"
            "  v_bfe_u32         v46, v%d, 16, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v38, v33\n"
            "  v_fmac_f32_e32    v38, v46, v32\n"
            "  v_bfe_u32         v46, v%d, 24, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v39, v33\n"
            "  v_fmac_f32_e32    v39, v46, v32\n"
            "  v_bfe_u32         v46, v%d, 4,  4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v40, v35\n"
            "  v_fmac_f32_e32    v40, v46, v34\n"
            "  v_bfe_u32         v46, v%d, 12, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v41, v35\n"
            "  v_fmac_f32_e32    v41, v46, v34\n"
            "  v_bfe_u32         v46, v%d, 20, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v42, v35\n"
            "  v_fmac_f32_e32    v42, v46, v34\n"
            "  v_lshrrev_b32_e32 v46, 28,  v%d\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mov_b32_e32     v43, v35\n"
            "  v_fmac_f32_e32    v43, v46, v34\n"
            "  s_waitcnt vmcnt(%d)\n",
            vhdr_cur, vhdr_cur, vhdr_cur, vhdr_cur,
            vqs_cur, vqs_cur, vqs_cur, vqs_cur,
            vqs_cur, vqs_cur, vqs_cur, vqs_cur,
            has_nxt ? 2 : 0);
        s += buf;
        for (int j = 0; j < 8; ++j) {
            const int cur = (j & 1) ? 28 : 20;
            const int nxt = (j & 1) ? 20 : 28;
            if (j < 7) {
                std::snprintf(buf, sizeof(buf),
                    "  s_cmp_gt_u32      s30, %d\n"
                    "  s_cbranch_scc0    .Lmmidt8_%s_last%d\n"
                    "  v_add_nc_u32_e32  v18, s%d, v13\n"
                    "  global_load_b128  v[%d:%d], v18, s[10:11]\n"
                    "  global_load_b128  v[%d:%d], v18, s[10:11] offset:128\n"
                    "  v_fmac_f32_e32    v%d, v36, v%d\n"
                    "  v_fmac_f32_e32    v%d, v37, v%d\n"
                    "  v_fmac_f32_e32    v%d, v38, v%d\n"
                    "  v_fmac_f32_e32    v%d, v39, v%d\n"
                    "  v_fmac_f32_e32    v%d, v40, v%d\n"
                    "  v_fmac_f32_e32    v%d, v41, v%d\n"
                    "  v_fmac_f32_e32    v%d, v42, v%d\n"
                    "  v_fmac_f32_e32    v%d, v43, v%d\n"
                    "  s_waitcnt vmcnt(0)\n"
                    "  s_branch          .Lmmidt8_%s_nx%d\n"
                    ".Lmmidt8_%s_last%d:\n"
                    "  v_fmac_f32_e32    v%d, v36, v%d\n"
                    "  v_fmac_f32_e32    v%d, v37, v%d\n"
                    "  v_fmac_f32_e32    v%d, v38, v%d\n"
                    "  v_fmac_f32_e32    v%d, v39, v%d\n"
                    "  v_fmac_f32_e32    v%d, v40, v%d\n"
                    "  v_fmac_f32_e32    v%d, v41, v%d\n"
                    "  v_fmac_f32_e32    v%d, v42, v%d\n"
                    "  v_fmac_f32_e32    v%d, v43, v%d\n"
                    "  s_branch          .Lmmidt8_%s_jdn\n"
                    ".Lmmidt8_%s_nx%d:\n",
                    j + 1, tag, j, 72 + j + 1, nxt, nxt + 3, nxt + 4, nxt + 7,
                    1 + j, cur, 1 + j, cur + 1, 1 + j, cur + 2, 1 + j, cur + 3,
                    1 + j, cur + 4, 1 + j, cur + 5, 1 + j, cur + 6, 1 + j, cur + 7,
                    tag, j, tag, j,
                    1 + j, cur, 1 + j, cur + 1, 1 + j, cur + 2, 1 + j, cur + 3,
                    1 + j, cur + 4, 1 + j, cur + 5, 1 + j, cur + 6, 1 + j, cur + 7,
                    tag, tag, j);
                s += buf;
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_fmac_f32_e32    v8, v36, v%d\n"
                    "  v_fmac_f32_e32    v8, v37, v%d\n"
                    "  v_fmac_f32_e32    v8, v38, v%d\n"
                    "  v_fmac_f32_e32    v8, v39, v%d\n"
                    "  v_fmac_f32_e32    v8, v40, v%d\n"
                    "  v_fmac_f32_e32    v8, v41, v%d\n"
                    "  v_fmac_f32_e32    v8, v42, v%d\n"
                    "  v_fmac_f32_e32    v8, v43, v%d\n",
                    cur, cur + 1, cur + 2, cur + 3, cur + 4, cur + 5, cur + 6, cur + 7);
                s += buf;
            }
        }
        std::snprintf(buf, sizeof(buf),
            ".Lmmidt8_%s_jdn:\n"
            "  v_add_nc_u32_e32  v13, 1024, v13\n",
            tag);
        s += buf;
    };
    emit_q4_step("q4a", 9, 11, 10, 12, true);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8_q4_last_b
)ASM";
    emit_q4_step("q4b", 10, 12, 9, 11, true);
    s += R"ASM(  s_branch          .Lmmidt8_q4_pipe
.Lmmidt8_q4_last_a:
)ASM";
    emit_q4_step("q4la", 9, 11, 10, 12, false);
    s += R"ASM(  s_branch          .Lmmidt8_reduce
.Lmmidt8_q4_last_b:
)ASM";
    emit_q4_step("q4lb", 10, 12, 9, 11, false);
    s += ".Lmmidt8_reduce:\n";
    static const char * kSwizT8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int grp = 0; grp < 4; ++grp) {
        const int va = 1 + grp * 2;
        const int vb = 2 + grp * 2;
        if (grp > 0) {
            char gbuf[128];
            std::snprintf(gbuf, sizeof(gbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidt8_red_done\n",
                grp * 2);
            s += gbuf;
        }
        for (int step = 0; step < 5; ++step) {
            char sbuf[256];
            std::snprintf(sbuf, sizeof(sbuf),
                "  ds_swizzle_b32 v32, v%d offset:%s\n"
                "  ds_swizzle_b32 v33, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v32\n"
                "  v_add_f32_e32 v%d, v%d, v33\n",
                va, kSwizT8[step], vb, kSwizT8[step], va, va, vb, vb);
            s += sbuf;
        }
    }
    s += R"ASM(.Lmmidt8_red_done:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidt8_exit
  v_mov_b32_e32 v18, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidt8_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidt8_bf16
  global_load_b32 v40, v18, s[48:49]
  s_waitcnt vmcnt(0)
  s_branch .Lmmidt8_badd
.Lmmidt8_bf16:
  global_load_u16 v40, v18, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v40, v40
.Lmmidt8_badd:
  v_add_f32_e32 v1, v1, v40
  v_add_f32_e32 v2, v2, v40
  v_add_f32_e32 v3, v3, v40
  v_add_f32_e32 v4, v4, v40
  v_add_f32_e32 v5, v5, v40
  v_add_f32_e32 v6, v6, v40
  v_add_f32_e32 v7, v7, v40
  v_add_f32_e32 v8, v8, v40
  s_branch .Lmmidt8_st

.Lmmidt8_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidt8_exit
.Lmmidt8_st:
)ASM";
    for (int j = 0; j < 8; ++j) {
        char stbuf[256];
        if (j > 0) {
            std::snprintf(stbuf, sizeof(stbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidt8_exit\n", j);
            s += stbuf;
        }
        std::snprintf(stbuf, sizeof(stbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s26\n"
            "  s_mul_i32  s33, s33, s27\n"
            "  s_add_u32  s32, s32, s33\n"
            "  v_mov_b32_e32 v18, s32\n"
            "  global_store_b32 v18, v%d, s[14:15]\n",
            64 + j, 64 + j, 1 + j);
        s += stbuf;
    }
    s += R"ASM(.Lmmidt8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// emit_mul_mat_w32_q6_K_r2_m5_body: Zero-LDS WG=128 (4 waves x 2 rows = 8 rows/WG)
//   True ping-pong software-pipelined Q6_K matmul for M in 2..5 (MTP verify!).
//   Keeps all M x-vectors resident in v32..v71 across BOTH rows r0 and r1,
//   overlapping 6 weight loads of block k+1 with ~200 cycles of VALU (zero vmcnt(0) stalls!).
//   Inputs: s[8:9]=w_base, s[10:11]=x_ptr, s[30:31]=dst_ptr+r0*4,
//           s16=K_blk, s17=N, s20=nb01, s21=nb11, s22=nb1, s23=M (2..5), s28=r0 (<N), v0=lane.
// =============================================================================
inline void emit_mul_mat_w32_q6_K_r2_m5_body(std::string & s, const std::string & pfx, bool glu = false, bool fixed_m3 = false) {
    const int acc_r1 = fixed_m3 ? 4 : 6;
    const int x_base = 32;
    const int t_base = fixed_m3 ? 56 : 72;
    const int max_m  = fixed_m3 ? 3 : 5;
    if (!glu) {
        s += "  ; w_r1 -> s[34:35], w_r0 -> s[8:9]\n"
             "  s_sub_u32    s24, s17, 1\n"
             "  s_add_u32    s25, s28, 1\n"
             "  s_min_u32    s25, s25, s24\n"
             "  s_mul_i32    s32, s25, s20\n"
             "  s_mul_hi_u32 s33, s25, s20\n"
             "  s_add_u32    s34, s8,  s32\n"
             "  s_addc_u32   s35, s9,  s33\n"
             "  s_mul_i32    s32, s28, s20\n"
             "  s_mul_hi_u32 s33, s28, s20\n"
             "  s_add_u32    s8,  s8,  s32\n"
             "  s_addc_u32   s9,  s9,  s33\n";
    }
    s += "  ; Precompute x pointers -> s[46:53]\n"
         "  s_add_u32    s46, s10, s21\n"
         "  s_addc_u32   s47, s11, 0\n"
         "  s_add_u32    s48, s46, s21\n"
         "  s_addc_u32   s49, s47, 0\n";
    if (!fixed_m3) {
        s += "  s_add_u32    s50, s48, s21\n"
             "  s_addc_u32   s51, s49, 0\n"
             "  s_add_u32    s52, s50, s21\n"
             "  s_addc_u32   s53, s51, 0\n";
    }
    for (int i = 1; i <= max_m * 2; ++i) {
        char zbuf[32];
        std::snprintf(zbuf, sizeof(zbuf), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zbuf;
    }
    {
        char lbuf[1536];
        std::snprintf(lbuf, sizeof(lbuf),
            "  v_lshrrev_b32_e32 v%d, 4,  v0\n"
            "  v_bfe_u32         v%d, v0, 3, 1\n"
            "  v_and_b32_e32     v%d, 7,  v0\n"
            "  v_lshlrev_b32_e32 v%d, 2,  v%d\n"
            "  v_lshlrev_b32_e32 v11, 7,  v%d\n"
            "  v_lshlrev_b32_e32 v%d, 5,  v%d\n"
            "  v_add_nc_u32_e32  v11, v11, v%d\n"
            "  v_add_nc_u32_e32  v11, v11, v%d\n"
            "  v_lshlrev_b32_e32 v11, 2,  v11\n"
            "  v_lshlrev_b32_e32 v12, 2,  v0\n"
            "  v_lshlrev_b32_e32 v13, 5,  v%d\n"
            "  v_add_nc_u32_e32  v13, v13, v%d\n"
            "  v_add_nc_u32_e32  v13, 128, v13\n"
            "  v_min_u32_e32     v14, 8,   v0\n"
            "  v_lshlrev_b32_e32 v14, 1,   v14\n"
            "  v_add_nc_u32_e32  v14, 192, v14\n"
            "  v_lshlrev_b32_e32 v15, 2,   v%d\n"
            "  v_add_nc_u32_e32  v15, v15, v%d\n"
            "  v_add_nc_u32_e32  v16, 2,   v15\n"
            "  v_lshlrev_b32_e32 v15, 2,   v15\n"
            "  v_lshlrev_b32_e32 v16, 2,   v16\n"
            "  v_lshrrev_b32_e32 v17, 4,   v%d\n"
            "  v_lshlrev_b32_e32 v17, 3,   v17\n"
            "  v_lshlrev_b32_e32 v18, 1,   v%d\n"
            "  v_add_nc_u32_e32  v19, 4,   v18\n",
            t_base + 0, t_base + 1, t_base + 2, t_base + 2, t_base + 2,
            t_base + 0, t_base + 3, t_base + 1, t_base + 3, t_base + 2,
            t_base + 0, t_base + 2, t_base + 0, t_base + 1, t_base + 2, t_base + 1);
        s += lbuf;
    }
    s += "  s_cmp_eq_u32      s16, 0\n"
         "  s_cbranch_scc1    " + pfx + "red\n"
         "  global_load_u16   v20, v14, s[8:9]\n"
         "  global_load_b32   v21, v12, s[8:9]\n"
         "  global_load_b32   v22, v13, s[8:9]\n"
         "  global_load_u16   v23, v14, s[34:35]\n"
         "  global_load_b32   v24, v12, s[34:35]\n"
         "  global_load_b32   v25, v13, s[34:35]\n"
         "  v_add_nc_u32_e32  v12, 210, v12\n"
         "  v_add_nc_u32_e32  v13, 210, v13\n"
         "  v_add_nc_u32_e32  v14, 210, v14\n"
         "  s_mov_b32         s25, 1\n" +
         pfx + "pipe:\n"
         "  s_cmp_lt_u32      s25, s16\n"
         "  s_cbranch_scc0    " + pfx + "last_a\n";

    auto emit_step = [&](const char * tag, int w_cur, int w_nxt, bool has_nxt) {
        char buf[2048];
        if (fixed_m3) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b128  v[%d:%d], v11, s[10:11]\n"
                "  global_load_b128  v[%d:%d], v11, s[10:11] offset:256\n"
                "  global_load_b128  v[%d:%d], v11, s[46:47]\n"
                "  global_load_b128  v[%d:%d], v11, s[46:47] offset:256\n"
                "  global_load_b128  v[%d:%d], v11, s[48:49]\n"
                "  global_load_b128  v[%d:%d], v11, s[48:49] offset:256\n"
                "  v_add_nc_u32_e32  v11, 1024, v11\n",
                x_base + 0,  x_base + 3,  x_base + 4,  x_base + 7,
                x_base + 8,  x_base + 11, x_base + 12, x_base + 15,
                x_base + 16, x_base + 19, x_base + 20, x_base + 23);
        } else {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b128  v[32:35], v11, s[10:11]\n"
                "  global_load_b128  v[36:39], v11, s[10:11] offset:256\n"
                "  global_load_b128  v[40:43], v11, s[46:47]\n"
                "  global_load_b128  v[44:47], v11, s[46:47] offset:256\n"
                "  s_cmp_ge_u32      s23, 3\n"
                "  s_cbranch_scc0    %s%s_xdn\n"
                "  global_load_b128  v[48:51], v11, s[48:49]\n"
                "  global_load_b128  v[52:55], v11, s[48:49] offset:256\n"
                "  s_cmp_ge_u32      s23, 4\n"
                "  s_cbranch_scc0    %s%s_xdn\n"
                "  global_load_b128  v[56:59], v11, s[50:51]\n"
                "  global_load_b128  v[60:63], v11, s[50:51] offset:256\n"
                "  s_cmp_ge_u32      s23, 5\n"
                "  s_cbranch_scc0    %s%s_xdn\n"
                "  global_load_b128  v[64:67], v11, s[52:53]\n"
                "  global_load_b128  v[68:71], v11, s[52:53] offset:256\n"
                "%s%s_xdn:\n"
                "  v_add_nc_u32_e32  v11, 1024, v11\n",
                pfx.c_str(), tag, pfx.c_str(), tag, pfx.c_str(), tag, pfx.c_str(), tag);
        }
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_u16   v%d, v14, s[8:9]\n"
                "  global_load_b32   v%d, v12, s[8:9]\n"
                "  global_load_b32   v%d, v13, s[8:9]\n"
                "  global_load_u16   v%d, v14, s[34:35]\n"
                "  global_load_b32   v%d, v12, s[34:35]\n"
                "  global_load_b32   v%d, v13, s[34:35]\n"
                "  v_add_nc_u32_e32  v12, 210, v12\n"
                "  v_add_nc_u32_e32  v13, 210, v13\n"
                "  v_add_nc_u32_e32  v14, 210, v14\n"
                "  s_add_u32         s25, s25, 1\n"
                "  s_waitcnt vmcnt(6)\n",
                w_nxt, w_nxt + 1, w_nxt + 2, w_nxt + 3, w_nxt + 4, w_nxt + 5);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
        }
        for (int r = 0; r < 2; ++r) {
            const int vhdr = w_cur + r * 3;
            const int vql  = w_cur + r * 3 + 1;
            const int vqh  = w_cur + r * 3 + 2;
            const int acc  = (r == 0) ? 1 : acc_r1;
            std::snprintf(buf, sizeof(buf),
                "  v_readlane_b32    s36, v%d, 8\n"
                "  ds_bpermute_b32   v%d, v15, v%d\n"
                "  ds_bpermute_b32   v%d, v16, v%d\n"
                "  v_cvt_f32_f16_e32 v%d, s36\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_bfe_i32         v%d, v%d, v17, 8\n"
                "  v_bfe_i32         v%d, v%d, v17, 8\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  v_lshrrev_b32_e32 v%d, v19, v%d\n"
                "  v_lshrrev_b32_e32 v%d, v18, v%d\n",
                vhdr, t_base + 0, vhdr, t_base + 1, vhdr, t_base + 2,
                t_base + 0, t_base + 0, t_base + 1, t_base + 1,
                t_base + 0, t_base + 0, t_base + 1, t_base + 1,
                t_base + 0, t_base + 2, t_base + 0,
                t_base + 1, t_base + 2, t_base + 1,
                t_base + 4, vqh, t_base + 3, vqh);
            s += buf;
            for (int b = 0; b < 4; ++b) {
                if (fixed_m3) {
                    std::snprintf(buf, sizeof(buf),
                        "  v_bfe_u32         v%d, v%d, %d, 4\n"
                        "  v_bfe_u32         v%d, v%d, %d, 2\n"
                        "  v_lshl_or_b32     v%d, v%d, 4, v%d\n"
                        "  v_add_nc_u32_e32  v%d, -32, v%d\n"
                        "  v_cvt_f32_i32_e32 v%d, v%d\n"
                        "  v_mul_f32_e32     v%d, v%d, v%d\n"
                        "  v_bfe_u32         v%d, v%d, %d, 4\n"
                        "  v_bfe_u32         v%d, v%d, %d, 2\n"
                        "  v_lshl_or_b32     v%d, v%d, 4, v%d\n"
                        "  v_add_nc_u32_e32  v%d, -32, v%d\n"
                        "  v_cvt_f32_i32_e32 v%d, v%d\n"
                        "  v_mul_f32_e32     v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32    v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32    v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32    v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32    v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32    v%d, v%d, v%d\n"
                        "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                        t_base + 5, vql, b * 8,
                        t_base + 7, t_base + 3, b * 8,
                        t_base + 5, t_base + 7, t_base + 5,
                        t_base + 5, t_base + 5,
                        t_base + 5, t_base + 5,
                        t_base + 5, t_base + 0, t_base + 5,
                        t_base + 6, vql, b * 8 + 4,
                        t_base + 7, t_base + 4, b * 8,
                        t_base + 6, t_base + 7, t_base + 6,
                        t_base + 6, t_base + 6,
                        t_base + 6, t_base + 6,
                        t_base + 6, t_base + 1, t_base + 6,
                        acc + 0, t_base + 5, x_base + 0 + b,  acc + 0, t_base + 6, x_base + 4 + b,
                        acc + 1, t_base + 5, x_base + 8 + b,  acc + 1, t_base + 6, x_base + 12 + b,
                        acc + 2, t_base + 5, x_base + 16 + b, acc + 2, t_base + 6, x_base + 20 + b);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_bfe_u32         v77, v%d, %d, 4\n"
                        "  v_bfe_u32         v79, v75, %d, 2\n"
                        "  v_lshl_or_b32     v77, v79, 4, v77\n"
                        "  v_add_nc_u32_e32  v77, -32, v77\n"
                        "  v_cvt_f32_i32_e32 v77, v77\n"
                        "  v_mul_f32_e32     v77, v72, v77\n"
                        "  v_bfe_u32         v78, v%d, %d, 4\n"
                        "  v_bfe_u32         v79, v76, %d, 2\n"
                        "  v_lshl_or_b32     v78, v79, 4, v78\n"
                        "  v_add_nc_u32_e32  v78, -32, v78\n"
                        "  v_cvt_f32_i32_e32 v78, v78\n"
                        "  v_mul_f32_e32     v78, v73, v78\n"
                        "  v_fmac_f32_e32    v%d, v77, v%d\n"
                        "  v_fmac_f32_e32    v%d, v78, v%d\n"
                        "  v_fmac_f32_e32    v%d, v77, v%d\n"
                        "  v_fmac_f32_e32    v%d, v78, v%d\n"
                        "  s_cmp_ge_u32      s23, 3\n"
                        "  s_cbranch_scc0    %s%s_r%db%d\n"
                        "  v_fmac_f32_e32    v%d, v77, v%d\n"
                        "  v_fmac_f32_e32    v%d, v78, v%d\n"
                        "  s_cmp_ge_u32      s23, 4\n"
                        "  s_cbranch_scc0    %s%s_r%db%d\n"
                        "  v_fmac_f32_e32    v%d, v77, v%d\n"
                        "  v_fmac_f32_e32    v%d, v78, v%d\n"
                        "  s_cmp_ge_u32      s23, 5\n"
                        "  s_cbranch_scc0    %s%s_r%db%d\n"
                        "  v_fmac_f32_e32    v%d, v77, v%d\n"
                        "  v_fmac_f32_e32    v%d, v78, v%d\n"
                        "%s%s_r%db%d:\n",
                        vql, b * 8, b * 8,
                        vql, b * 8 + 4, b * 8,
                        acc + 0, 32 + b, acc + 0, 36 + b,
                        acc + 1, 40 + b, acc + 1, 44 + b,
                        pfx.c_str(), tag, r, b,
                        acc + 2, 48 + b, acc + 2, 52 + b,
                        pfx.c_str(), tag, r, b,
                        acc + 3, 56 + b, acc + 3, 60 + b,
                        pfx.c_str(), tag, r, b,
                        acc + 4, 64 + b, acc + 4, 68 + b,
                        pfx.c_str(), tag, r, b);
                }
                s += buf;
            }
        }
    };
    emit_step("a", 20, 26, true);
    s += "  s_cmp_lt_u32      s25, s16\n"
         "  s_cbranch_scc0    " + pfx + "last_b\n";
    emit_step("b", 26, 20, true);
    s += "  s_branch          " + pfx + "pipe\n" +
         pfx + "last_a:\n";
    emit_step("la", 20, 26, false);
    s += "  s_branch          " + pfx + "red\n" +
         pfx + "last_b:\n";
    emit_step("lb", 26, 20, false);

    s += pfx + "red:\n";
    static const char * kSwR2m5[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int m = 0; m < max_m; ++m) {
        if (!fixed_m3 && m >= 2) {
            char cbuf[128];
            std::snprintf(cbuf, sizeof(cbuf),
                "  s_cmp_gt_u32 s23, %d\n"
                "  s_cbranch_scc0 %sstore\n", m, pfx.c_str());
            s += cbuf;
        }
        for (int st = 0; st < 5; ++st) {
            char sw[256];
            std::snprintf(sw, sizeof(sw),
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n",
                t_base + 0, 1 + m, kSwR2m5[st], t_base + 1, acc_r1 + m, kSwR2m5[st],
                1 + m, 1 + m, t_base + 0, acc_r1 + m, acc_r1 + m, t_base + 1);
            s += sw;
        }
    }
    if (glu) {
        char hd[256];
        std::snprintf(hd, sizeof(hd),
            "%sstore:\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_cbranch_execz %sexit\n"
            "  v_mov_b32_e32 v%d, 0\n",
            pfx.c_str(), pfx.c_str(), t_base + 2);
        s += hd;
        for (int m = 0; m < max_m; ++m) {
            char sb[512];
            if (!fixed_m3 && m >= 2) {
                std::snprintf(sb, sizeof(sb),
                    "  s_cmp_gt_u32 s23, %d\n"
                    "  s_cbranch_scc0 %sexit\n", m, pfx.c_str());
                s += sb;
            }
            std::snprintf(sb, sizeof(sb),
                "  v_mul_f32_e32    v%d, 0xbfb8aa3b, v%d\n"
                "  v_exp_f32_e32    v%d, v%d\n"
                "  v_add_f32_e32    v%d, 0x3f800000, v%d\n"
                "  v_rcp_f32_e32    v%d, v%d\n"
                "  v_mul_f32_e32    v%d, v%d, v%d\n"
                "  v_mul_f32_e32    v%d, v%d, v%d\n"
                "  global_store_b32 v%d, v%d, s[30:31]\n"
                "  s_add_u32        s30, s30, s22\n"
                "  s_addc_u32       s31, s31, 0\n",
                t_base + 0, 1 + m, t_base + 0, t_base + 0, t_base + 0, t_base + 0,
                t_base + 0, t_base + 0, t_base + 0, 1 + m, t_base + 0,
                t_base + 0, t_base + 0, acc_r1 + m, t_base + 2, t_base + 0);
            s += sb;
        }
    } else {
        char hd[256];
        std::snprintf(hd, sizeof(hd),
            "%sstore:\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_cbranch_execz %sexit\n"
            "  s_sub_u32     s25, s17, s28\n"
            "  v_mov_b32_e32 v%d, 0\n"
            "  s_cmp_ge_u32  s25, 2\n"
            "  s_cbranch_scc0 %sst1\n",
            pfx.c_str(), pfx.c_str(), t_base + 2, pfx.c_str());
        s += hd;
        for (int m = 0; m < max_m; ++m) {
            char sb[256];
            if (!fixed_m3 && m >= 2) {
                std::snprintf(sb, sizeof(sb),
                    "  s_cmp_gt_u32 s23, %d\n"
                    "  s_cbranch_scc0 %sexit\n", m, pfx.c_str());
                s += sb;
            }
            std::snprintf(sb, sizeof(sb),
                "  v_mov_b32_e32    v%d, v%d\n"
                "  v_mov_b32_e32    v%d, v%d\n"
                "  global_store_b64 v%d, v[%d:%d], s[30:31]\n"
                "  s_add_u32        s30, s30, s22\n"
                "  s_addc_u32       s31, s31, 0\n",
                t_base + 0, 1 + m, t_base + 1, acc_r1 + m, t_base + 2, t_base + 0, t_base + 1);
            s += sb;
        }
        s += "  s_branch " + pfx + "exit\n" +
             pfx + "st1:\n";
        for (int m = 0; m < max_m; ++m) {
            char sb[192];
            if (!fixed_m3 && m >= 2) {
                std::snprintf(sb, sizeof(sb),
                    "  s_cmp_gt_u32 s23, %d\n"
                    "  s_cbranch_scc0 %sexit\n", m, pfx.c_str());
                s += sb;
            }
            std::snprintf(sb, sizeof(sb),
                "  global_store_b32 v%d, v%d, s[30:31]\n"
                "  s_add_u32        s30, s30, s22\n"
                "  s_addc_u32       s31, s31, 0\n",
                t_base + 2, 1 + m);
            s += sb;
        }
    }
    s += pfx + "exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

inline void append_mul_mat_glu_q6_K_m3(std::string & s) {
    s += R"ASM(
.kernel mul_mat_glu_q6_K_m3
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_and_b32    s16, s16, 0xffff
  s_lshl_b32   s28, s2,  2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmgluq6m3_exit

  s_mul_i32    s32, s28, s19
  s_mul_hi_u32 s33, s28, s19
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_mul_i32    s32, s28, s18
  s_mul_hi_u32 s33, s28, s18
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  s_mov_b32    s22, s21
  s_mov_b32    s21, s20
  s_mov_b64    s[10:11], s[12:13]
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
)ASM";
    emit_mul_mat_w32_q6_K_r2_m5_body(s, ".Lmmgluq6m3_", true, true);
}

inline void append_mul_mat_w32_q6_K_r2_m3(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q6_K_r2_m3
  .workgroup_id x y z
  .vgprs 64
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  s_load_b128 s[40:43], s[0:1], 0x30
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmq6r2m3_no_z
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmq6r2m3_z_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmq6r2m3_z_div:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmq6r2m3_z_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmq6r2m3_z_div
.Lmmq6r2m3_z_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmq6r2m3_no_z:

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq6r2m3_exit
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
)ASM";
    emit_mul_mat_w32_q6_K_r2_m5_body(s, ".Lmmq6r2m3_", false, true);
}

inline void append_mul_mat_qkv3_q6_K_r2_m3(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv3_q6_K_r2_m3
  .workgroup_id x
  .vgprs 64
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_add_u32  s24, s19, 7
  s_lshr_b32 s24, s24, 3
  s_add_u32  s25, s20, 7
  s_lshr_b32 s25, s25, 3
  s_add_u32  s25, s24, s25

  s_cmp_lt_u32 s2, s24
  s_cbranch_scc1 .Lmmqkv3q6m3_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lmmqkv3q6m3_sel1
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s21
  s_sub_u32  s28,      s2, s25
  s_branch   .Lmmqkv3q6m3_go
.Lmmqkv3q6m3_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[12:13]
  s_mov_b32  s17,      s19
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv3q6m3_go
.Lmmqkv3q6m3_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s20
  s_sub_u32  s28,      s2, s24
.Lmmqkv3q6m3_go:
  s_mov_b32  s16, s18
  s_mov_b32  s20, s22
  s_lshl_b32 s21, s16, 10
  s_lshl_b32 s22, s17, 2
  s_lshl_b32 s28, s28, 3
  s_lshl_b32 s29, s29, 1
  s_add_u32  s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv3q6m3_exit
  s_lshl_b32 s32, s28, 2
  s_lshr_b32 s33, s28, 30
  s_add_u32  s30, s30, s32
  s_addc_u32 s31, s31, s33
)ASM";
    emit_mul_mat_w32_q6_K_r2_m5_body(s, ".Lmmqkv3q6m3_", false, true);
}

// =============================================================================
// mul_mat_glu_q6_K_m5: Fused gate+up+SwiGLU for Q6_K at M in 2..5!
//   Grid = { ceil(N/4), 1, 1 }, WG = { 128, 1, 1 } (4 waves x 1 row).
//   Uses ka_mul_mat_glu_t (56 B) with M passed in K high 16 bits (K | (M<<16)).
// =============================================================================
inline void append_mul_mat_glu_q6_K_m5(std::string & s) {
    s += R"ASM(
.kernel mul_mat_glu_q6_K_m5
  .workgroup_id x y z
  .vgprs 80
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate_va, s[10:11]=up_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1_va(x), s[14:15]=dst_va
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K|(M<<16), s17=N, s18=nb_g1, s19=nb_u1
  s_load_b64  s[20:21], s[0:1], 0x30      ; s20=nb11(x), s21=nb1(dst)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshr_b32   s23, s16, 16               ; M (2..5)
  s_and_b32    s16, s16, 0xffff           ; K_blk
  s_lshl_b32   s28, s2,  2                ; wg_x * 4
  s_add_u32    s28, s28, s29              ; r = wg_x * 4 + wave_id
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmgluq6m5_exit

  ; w_r0 (gate) -> s[8:9], w_r1 (up) -> s[34:35]
  s_mul_i32    s32, s28, s19
  s_mul_hi_u32 s33, s28, s19
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_mul_i32    s32, s28, s18
  s_mul_hi_u32 s33, s28, s18
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; Move x -> s[10:11], dst + r*4 -> s[30:31], nb11 -> s21, nb1 -> s22
  s_mov_b32    s22, s21
  s_mov_b32    s21, s20
  s_mov_b64    s[10:11], s[12:13]
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
)ASM";
    emit_mul_mat_w32_q6_K_r2_m5_body(s, ".Lmmgluq6m5_", true);
}

inline void append_mul_mat_w32_q6_K_r2_m5(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q6_K_r2_m5
  .workgroup_id x y z
  .vgprs 80
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk, s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=M (2..5)
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmq6r2m5_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmq6r2m5_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmq6r2m5_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmq6r2m5_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmq6r2m5_zdiv
.Lmmq6r2m5_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmq6r2m5_noz:

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq6r2m5_exit

  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
)ASM";
    emit_mul_mat_w32_q6_K_r2_m5_body(s, ".Lmmq6r2m5_");
}

inline void append_mul_mat_qkv3_q6_K_r2_m5(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv3_q6_K_r2_m5
  .workgroup_id x
  .vgprs 80
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0       ; w0_va, w1_va
  s_load_b128 s[8:11],  s[0:1], 0x10      ; w2_va, x_va
  s_load_b128 s[12:15], s[0:1], 0x20      ; d0_va, d1_va
  s_load_b128 s[16:19], s[0:1], 0x30      ; d2_va(16:17), K_blk(18), n0(19)
  s_load_b128 s[20:23], s[0:1], 0x40      ; n1(20), n2(21), nb01(22), M(23)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_add_u32  s24, s19, 7
  s_lshr_b32 s24, s24, 3                  ; g0 = ceil(n0/8)
  s_add_u32  s25, s20, 7
  s_lshr_b32 s25, s25, 3
  s_add_u32  s25, s24, s25                ; g1 = g0 + ceil(n1/8)

  s_cmp_lt_u32 s2, s24
  s_cbranch_scc1 .Lmmqkv3q6m5_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lmmqkv3q6m5_sel1
  ; matrix 2: w2_va in s[8:9]
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s21
  s_sub_u32  s28,      s2, s25
  s_branch   .Lmmqkv3q6m5_go
.Lmmqkv3q6m5_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[12:13]
  s_mov_b32  s17,      s19
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv3q6m5_go
.Lmmqkv3q6m5_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s20
  s_sub_u32  s28,      s2, s24
.Lmmqkv3q6m5_go:
  s_mov_b32  s16, s18                     ; K_blk
  s_mov_b32  s20, s22                     ; nb01
  s_lshl_b32 s21, s16, 10                 ; nb11 = K_blk * 1024 (contiguous F32 x)
  s_lshl_b32 s22, s17, 2                  ; nb1  = N * 4 (contiguous F32 dst)
  s_lshl_b32 s28, s28, 3                  ; local_wg * 8
  s_lshl_b32 s29, s29, 1                  ; wave_id * 2
  s_add_u32  s28, s28, s29                ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv3q6m5_exit
  s_lshl_b32 s32, s28, 2
  s_lshr_b32 s33, s28, 30
  s_add_u32  s30, s30, s32
  s_addc_u32 s31, s31, s33
)ASM";
    emit_mul_mat_w32_q6_K_r2_m5_body(s, ".Lmmqkv3q6m5_");
}

// =============================================================================
// mul_mat_id_t8_q4_K_bias_se_r2_m5: Zero-LDS WG=128 (4 waves x 2 rows = 8 rows/WG)
//   True ping-pong software-pipelined expert-grouped Q4_K + lb.bias + SE Q8_0
//   for n_tok in 2..5 (count <= 5 guaranteed). Keeps all count x-vectors resident
//   in v25..v64 across BOTH rows r0 and r1 with zero vmcnt(0) stalls in-loop!
//   Grid = { ceil(N/8), max_tasks, 1 }, WG = { 128, 1, 1 }, .vgprs 80 (16 w/SIMD).
// =============================================================================
inline void append_mul_mat_id_t8_q4_K_bias_se_r2_m5(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_t8_q4_K_bias_se_r2_m5
  .workgroup_id x y z
  .vgprs 80
  .sgprs 96
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=tasks_va, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; s[48:49]=bias_va, s[50:51]=seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; s52=bias_nb1, s53..s54, s55=n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidt8r2_exit

  ; Load task header { expert (s29), count (s30) }
  s_mul_i32    s32, s3, 40
  s_load_b64   s[36:37], s[12:13], s32
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s29, s36
  s_mov_b32    s30, s37
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lmmidt8r2_exit
  s_min_u32    s30, s30, 5

  ; Load pair[0..4] -> s[64:68]
  s_add_u32    s33, s32, 8
  s_load_b128  s[64:67], s[12:13], s33
  s_add_u32    s33, s32, 24
  s_load_b32   s68, s[12:13], s33

  ; Pre-advance dst_va += r0 * 4 -> s[14:15]
  s_lshl_b32   s34, s28, 2
  s_lshr_b32   s35, s28, 30
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35

  ; s31 = (n_x > 1) ? nb11 : 0
  s_and_b32    s34, s19, 0x7fffffff
  s_cmp_gt_u32 s34, 1
  s_cselect_b32 s31, s22, 0

  ; Zero accumulators v1..v10 while pairs load
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  v_mov_b32_e32 v3,  0
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  s_waitcnt lgkmcnt(0)

  ; Precompute x_off[0..4] -> s[72:76]
)ASM";
    for (int j = 0; j < 5; ++j) {
        char pbuf[256];
        std::snprintf(pbuf, sizeof(pbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s31\n"
            "  s_mul_i32  s33, s33, s23\n"
            "  s_add_u32  s%d, s32, s33\n",
            64 + j, 64 + j, 72 + j);
        s += pbuf;
    }
    s += R"ASM(
  ; Check se_ids[0..n_se-1] for Super-Expert hit
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidt8r2_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidt8r2_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidt8r2_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidt8r2_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidt8r2_se_hit
  s_branch .Lmmidt8r2_q4k
.Lmmidt8r2_se_gen:
  s_mov_b32    s42, 0
.Lmmidt8r2_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidt8r2_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidt8r2_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidt8r2_se_lp0

.Lmmidt8r2_se_hit:
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x70     ; se_w_va, se_nb1, se_nb2
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s42, s59
  s_mul_hi_u32 s33, s42, s59
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33
  s_mul_i32    s32, s25, s58
  s_mul_hi_u32 s33, s25, s58
  s_add_u32    s34, s8,  s32              ; w_r1 -> s[34:35]
  s_addc_u32   s35, s9,  s33
  s_mul_i32    s32, s28, s58
  s_mul_hi_u32 s33, s28, s58
  s_add_u32    s8,  s8,  s32              ; w_r0 -> s[8:9]
  s_addc_u32   s9,  s9,  s33

  v_lshrrev_b32_e32 v15, 3, v0
  v_and_b32_e32     v14, 7, v0
  v_mul_lo_u32      v12, v15, 34          ; d byte off
  v_lshlrev_b32_e32 v13, 2, v14
  v_add_nc_u32_e32  v13, 2, v13
  v_add_nc_u32_e32  v13, v12, v13         ; qs byte off
  v_lshlrev_b32_e32 v11, 4, v0            ; x byte off

  s_lshl_b32   s16, s16, 3                ; K_q8 = K_blk * 8 (multiple of 8)
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc1 .Lmmidt8r2_reduce
  ; Preload chunk 0 (r0 & r1) -> Buffer A (v17..v20)
  global_load_u16   v17, v12, s[8:9]
  global_load_b32   v18, v13, s[8:9]
  global_load_u16   v19, v12, s[34:35]
  global_load_b32   v20, v13, s[34:35]
  v_add_nc_u32_e32  v12, 136, v12
  v_add_nc_u32_e32  v13, 136, v13
  s_mov_b32         s25, 4
.Lmmidt8r2_se_pipe:
)ASM";
    auto emit_se_r2 = [&](const char * tag, int w_cur, int w_nxt, bool has_nxt) {
        char buf[2048];
        // Load all count x-vectors into v25, v33, v41, v49, v57
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v16, s72, v11\n"
            "  global_load_b128  v[25:28], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 2\n"
            "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s73, v11\n"
            "  global_load_b128  v[33:36], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 3\n"
            "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s74, v11\n"
            "  global_load_b128  v[41:44], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 4\n"
            "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s75, v11\n"
            "  global_load_b128  v[49:52], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 5\n"
            "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s76, v11\n"
            "  global_load_b128  v[57:60], v16, s[10:11]\n"
            ".Lmmidt8r2_%s_xdn:\n"
            "  v_add_nc_u32_e32  v11, 512, v11\n",
            tag, tag, tag, tag, tag);
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_u16   v%d, v12, s[8:9]\n"
                "  global_load_b32   v%d, v13, s[8:9]\n"
                "  global_load_u16   v%d, v12, s[34:35]\n"
                "  global_load_b32   v%d, v13, s[34:35]\n"
                "  v_add_nc_u32_e32  v12, 136, v12\n"
                "  v_add_nc_u32_e32  v13, 136, v13\n"
                "  s_add_u32         s25, s25, 4\n"
                "  s_waitcnt vmcnt(4)\n",
                w_nxt, w_nxt + 1, w_nxt + 2, w_nxt + 3);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
        }
        for (int r = 0; r < 2; ++r) {
            const int vd  = w_cur + r * 2;
            const int vq  = w_cur + r * 2 + 1;
            const int acc = (r == 0) ? 1 : 6;
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v69, v%d\n"
                "  v_bfe_i32         v65, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v65, v65\n"
                "  v_mul_f32_e32     v65, v65, v69\n"
                "  v_bfe_i32         v66, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v66, v66\n"
                "  v_mul_f32_e32     v66, v66, v69\n"
                "  v_bfe_i32         v67, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v67, v67\n"
                "  v_mul_f32_e32     v67, v67, v69\n"
                "  v_bfe_i32         v68, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v68, v68\n"
                "  v_mul_f32_e32     v68, v68, v69\n"
                "  v_fmac_f32_e32    v%d, v65, v25\n"
                "  v_fmac_f32_e32    v%d, v66, v26\n"
                "  v_fmac_f32_e32    v%d, v67, v27\n"
                "  v_fmac_f32_e32    v%d, v68, v28\n"
                "  s_cmp_ge_u32      s30, 2\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v33\n"
                "  v_fmac_f32_e32    v%d, v66, v34\n"
                "  v_fmac_f32_e32    v%d, v67, v35\n"
                "  v_fmac_f32_e32    v%d, v68, v36\n"
                "  s_cmp_ge_u32      s30, 3\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v41\n"
                "  v_fmac_f32_e32    v%d, v66, v42\n"
                "  v_fmac_f32_e32    v%d, v67, v43\n"
                "  v_fmac_f32_e32    v%d, v68, v44\n"
                "  s_cmp_ge_u32      s30, 4\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v49\n"
                "  v_fmac_f32_e32    v%d, v66, v50\n"
                "  v_fmac_f32_e32    v%d, v67, v51\n"
                "  v_fmac_f32_e32    v%d, v68, v52\n"
                "  s_cmp_ge_u32      s30, 5\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v57\n"
                "  v_fmac_f32_e32    v%d, v66, v58\n"
                "  v_fmac_f32_e32    v%d, v67, v59\n"
                "  v_fmac_f32_e32    v%d, v68, v60\n"
                ".Lmmidt8r2_%s_r%d_dn:\n",
                vd, vq, vq, vq, vq,
                acc + 0, acc + 0, acc + 0, acc + 0, tag, r,
                acc + 1, acc + 1, acc + 1, acc + 1, tag, r,
                acc + 2, acc + 2, acc + 2, acc + 2, tag, r,
                acc + 3, acc + 3, acc + 3, acc + 3, tag, r,
                acc + 4, acc + 4, acc + 4, acc + 4, tag, r);
            s += buf;
        }
    };
    emit_se_r2("sea", 17, 21, true);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r2_se_last_b
)ASM";
    emit_se_r2("seb", 21, 17, true);
    s += R"ASM(  s_branch          .Lmmidt8r2_se_pipe
.Lmmidt8r2_se_last_b:
)ASM";
    emit_se_r2("sela", 21, 17, false);
    s += R"ASM(  s_branch          .Lmmidt8r2_reduce

.Lmmidt8r2_q4k:
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidt8r2_zero
  s_mov_b32    s44, 1

  ; bias_ptr = bias_va + e * bias_nb1 + r0 * (f16 ? 2 : 4) -> s[48:49]
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidt8r2_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidt8r2_boff_done
.Lmmidt8r2_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidt8r2_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  ; w_r0 -> s[8:9], w_r1 -> s[34:35]
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s34, s8,  s32
  s_addc_u32   s35, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_lshrrev_b32_e32 v15, 3,  v0           ; sub = lane >> 3 (0..3)
  v_and_b32_e32     v14, 1,  v15
  v_lshlrev_b32_e32 v14, 4,  v14          ; (sub & 1) << 4
  v_and_b32_e32     v16, 7,  v0
  v_lshlrev_b32_e32 v16, 2,  v16
  v_lshlrev_b32_e32 v11, 6,  v15
  v_add_nc_u32_e32  v11, v11, v16
  v_lshlrev_b32_e32 v11, 2,  v11          ; x_lo byte off (x_hi = offset:128)
  v_lshlrev_b32_e32 v13, 2,  v0
  v_add_nc_u32_e32  v13, 16, v13          ; qs byte off
  v_and_b32_e32     v12, 3,  v0
  v_lshlrev_b32_e32 v12, 2,  v12          ; hdr byte off

  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    .Lmmidt8r2_reduce
  ; Preload block 0 (r0 & r1) -> SMEM Buffer A (s[80:87]) + VMEM qs (v18, v20)
  s_mov_b32         s40, 0
  s_load_b128       s[80:83], s[8:9],   s40
  s_load_b128       s[84:87], s[34:35], s40
  global_load_b32   v18, v13, s[8:9]
  global_load_b32   v20, v13, s[34:35]
  s_add_u32         s40, s40, 144
  v_add_nc_u32_e32  v13, 144, v13
  s_mov_b32         s25, 1
  s_cmp_eq_u32      s30, 1
  s_cbranch_scc1    .Lmmidt8r2_q4c1_pipe
.Lmmidt8r2_q4_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r2_q4_last_a
)ASM";
    auto emit_q4_r2 = [&](const char * tag, int w_cur, int w_nxt, int hs_cur, int hs_nxt, bool has_nxt, bool c1) {
        char buf[4096];
        // Load all count x-vectors (lo+hi) into v25..v64
        if (c1) {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32  v16, s72, v11\n"
                "  global_load_b128  v[25:28], v16, s[10:11]\n"
                "  global_load_b128  v[29:32], v16, s[10:11] offset:128\n"
                "  v_add_nc_u32_e32  v11, 1024, v11\n");
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32  v16, s72, v11\n"
                "  global_load_b128  v[25:28], v16, s[10:11]\n"
                "  global_load_b128  v[29:32], v16, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 2\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
                "  v_add_nc_u32_e32  v16, s73, v11\n"
                "  global_load_b128  v[33:36], v16, s[10:11]\n"
                "  global_load_b128  v[37:40], v16, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 3\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
                "  v_add_nc_u32_e32  v16, s74, v11\n"
                "  global_load_b128  v[41:44], v16, s[10:11]\n"
                "  global_load_b128  v[45:48], v16, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 4\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
                "  v_add_nc_u32_e32  v16, s75, v11\n"
                "  global_load_b128  v[49:52], v16, s[10:11]\n"
                "  global_load_b128  v[53:56], v16, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 5\n"
                "  s_cbranch_scc0    .Lmmidt8r2_%s_xdn\n"
                "  v_add_nc_u32_e32  v16, s76, v11\n"
                "  global_load_b128  v[57:60], v16, s[10:11]\n"
                "  global_load_b128  v[61:64], v16, s[10:11] offset:128\n"
                ".Lmmidt8r2_%s_xdn:\n"
                "  v_add_nc_u32_e32  v11, 1024, v11\n",
                tag, tag, tag, tag, tag);
        }
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  s_load_b128       s[%d:%d], s[8:9],   s40\n"
                "  s_load_b128       s[%d:%d], s[34:35], s40\n"
                "  global_load_b32   v%d, v13, s[8:9]\n"
                "  global_load_b32   v%d, v13, s[34:35]\n"
                "  s_add_u32         s40, s40, 144\n"
                "  v_add_nc_u32_e32  v13, 144, v13\n"
                "  s_add_u32         s25, s25, 1\n"
                "  s_waitcnt vmcnt(2) lgkmcnt(2)\n",
                hs_nxt, hs_nxt + 3, hs_nxt + 4, hs_nxt + 7,
                w_nxt + 1, w_nxt + 3);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0) lgkmcnt(0)\n";
        }
        if (c1) {
            s += "  v_add_f32_e32     v17, v25, v26\n"
                 "  v_add_f32_e32     v76, v27, v28\n"
                 "  v_add_f32_e32     v17, v17, v76\n"
                 "  v_add_f32_e32     v19, v29, v30\n"
                 "  v_add_f32_e32     v76, v31, v32\n"
                 "  v_add_f32_e32     v19, v19, v76\n";
        }
        for (int r = 0; r < 2; ++r) {
            const int hs   = hs_cur + r * 4;
            const int vqs  = w_cur + r * 2 + 1;
            const int acc  = (r == 0) ? 1 : 6;
            if (c1) {
                std::snprintf(buf, sizeof(buf),
                    "  v_mov_b32_e32     v65, s%d\n"
                    "  v_lshrrev_b32_e32 v66, 16,     v65\n"
                    "  v_and_b32_e32     v65, 0xffff, v65\n"
                    "  v_cvt_f32_f16_e32 v65, v65\n"
                    "  v_cvt_f32_f16_e32 v66, v66\n"
                    "  v_mov_b32_e32     v67, s%d\n"
                    "  v_mov_b32_e32     v68, s%d\n"
                    "  v_mov_b32_e32     v69, s%d\n"
                    "  v_lshrrev_b32_e32 v67, v14, v67\n"
                    "  v_lshrrev_b32_e32 v68, v14, v68\n"
                    "  v_lshrrev_b32_e32 v69, v14, v69\n"
                    "  v_cmp_gt_u32_e32  vcc_lo, 2, v15\n"
                    "  v_and_b32_e32     v70, 63, v67\n"
                    "  v_and_b32_e32     v71, 63, v68\n"
                    "  v_bfe_u32         v72, v67, 8, 6\n"
                    "  v_bfe_u32         v73, v68, 8, 6\n"
                    "  v_and_b32_e32     v76, 15, v69\n"
                    "  v_lshrrev_b32_e32 v77, 2,  v67\n"
                    "  v_and_b32_e32     v77, 48, v77\n"
                    "  v_or_b32_e32      v76, v76, v77\n"
                    "  v_cndmask_b32_e32 v70, v76, v70, vcc_lo\n"
                    "  v_bfe_u32         v76, v69, 4, 4\n"
                    "  v_lshrrev_b32_e32 v77, 2,  v68\n"
                    "  v_and_b32_e32     v77, 48, v77\n"
                    "  v_or_b32_e32      v76, v76, v77\n"
                    "  v_cndmask_b32_e32 v71, v76, v71, vcc_lo\n"
                    "  v_bfe_u32         v76, v69, 8, 4\n"
                    "  v_lshrrev_b32_e32 v77, 10, v67\n"
                    "  v_and_b32_e32     v77, 48, v77\n"
                    "  v_or_b32_e32      v76, v76, v77\n"
                    "  v_cndmask_b32_e32 v72, v76, v72, vcc_lo\n"
                    "  v_bfe_u32         v76, v69, 12, 4\n"
                    "  v_lshrrev_b32_e32 v77, 10, v68\n"
                    "  v_and_b32_e32     v77, 48, v77\n"
                    "  v_or_b32_e32      v76, v76, v77\n"
                    "  v_cndmask_b32_e32 v73, v76, v73, vcc_lo\n"
                    "  v_cvt_f32_u32_e32 v70, v70\n"
                    "  v_cvt_f32_u32_e32 v71, v71\n"
                    "  v_cvt_f32_u32_e32 v72, v72\n"
                    "  v_cvt_f32_u32_e32 v73, v73\n"
                    "  v_mul_f32_e32     v70, v65, v70\n"
                    "  v_mul_f32_e32     v71, v66, v71\n"
                    "  v_mul_f32_e32     v72, v65, v72\n"
                    "  v_mul_f32_e32     v73, v66, v73\n"
                    "  v_and_b32_e32     v76, 15, v%d\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_mul_f32_e32     v74, v76, v25\n"
                    "  v_bfe_u32         v76, v%d, 8,  4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_fmac_f32_e32    v74, v76, v26\n"
                    "  v_bfe_u32         v76, v%d, 16, 4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_fmac_f32_e32    v74, v76, v27\n"
                    "  v_bfe_u32         v76, v%d, 24, 4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_fmac_f32_e32    v74, v76, v28\n"
                    "  v_bfe_u32         v76, v%d, 4,  4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_mul_f32_e32     v75, v76, v29\n"
                    "  v_bfe_u32         v76, v%d, 12, 4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_fmac_f32_e32    v75, v76, v30\n"
                    "  v_bfe_u32         v76, v%d, 20, 4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_fmac_f32_e32    v75, v76, v31\n"
                    "  v_lshrrev_b32_e32 v76, 28,  v%d\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_fmac_f32_e32    v75, v76, v32\n"
                    "  v_fmac_f32_e32    v%d, v70, v74\n"
                    "  v_fmac_f32_e32    v%d, v72, v75\n"
                    "  v_mul_f32_e32     v76, v71, v17\n"
                    "  v_fmac_f32_e32    v76, v73, v19\n"
                    "  v_sub_f32_e32     v%d, v%d, v76\n",
                    hs, hs + 1, hs + 2, hs + 3,
                    vqs, vqs, vqs, vqs, vqs, vqs, vqs, vqs,
                    acc, acc, acc, acc);
                s += buf;
                continue;
            }
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_e32     v65, s%d\n"
                "  v_lshrrev_b32_e32 v66, 16,     v65\n"
                "  v_and_b32_e32     v65, 0xffff, v65\n"
                "  v_cvt_f32_f16_e32 v65, v65\n"
                "  v_cvt_f32_f16_e32 v66, v66\n"
                "  v_mov_b32_e32     v67, s%d\n"
                "  v_mov_b32_e32     v68, s%d\n"
                "  v_mov_b32_e32     v69, s%d\n"
                "  v_lshrrev_b32_e32 v67, v14, v67\n"
                "  v_lshrrev_b32_e32 v68, v14, v68\n"
                "  v_lshrrev_b32_e32 v69, v14, v69\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v15\n"
                "  v_and_b32_e32     v70, 63, v67\n"
                "  v_and_b32_e32     v71, 63, v68\n"
                "  v_bfe_u32         v72, v67, 8, 6\n"
                "  v_bfe_u32         v73, v68, 8, 6\n"
                "  v_and_b32_e32     v76, 15, v69\n"
                "  v_lshrrev_b32_e32 v77, 2,  v67\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v70, v76, v70, vcc_lo\n"
                "  v_bfe_u32         v76, v69, 4, 4\n"
                "  v_lshrrev_b32_e32 v77, 2,  v68\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v71, v76, v71, vcc_lo\n"
                "  v_bfe_u32         v76, v69, 8, 4\n"
                "  v_lshrrev_b32_e32 v77, 10, v67\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v72, v76, v72, vcc_lo\n"
                "  v_bfe_u32         v76, v69, 12, 4\n"
                "  v_lshrrev_b32_e32 v77, 10, v68\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v73, v76, v73, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v70, v70\n"
                "  v_cvt_f32_u32_e32 v71, v71\n"
                "  v_cvt_f32_u32_e32 v72, v72\n"
                "  v_cvt_f32_u32_e32 v73, v73\n"
                "  v_mul_f32_e32     v70, v65, v70\n"
                "  v_mul_f32_e32     v71, v66, v71\n"
                "  v_sub_f32_e32     v71, 0,   v71\n"
                "  v_mul_f32_e32     v72, v65, v72\n"
                "  v_mul_f32_e32     v73, v66, v73\n"
                "  v_sub_f32_e32     v73, 0,   v73\n",
                hs, hs + 1, hs + 2, hs + 3);
            s += buf;
            for (int b = 0; b < 4; ++b) {
                std::snprintf(buf, sizeof(buf),
                    "  v_bfe_u32         v76, v%d, %d, 4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_mov_b32_e32     v74, v71\n"
                    "  v_fmac_f32_e32    v74, v76, v70\n"
                    "  v_bfe_u32         v76, v%d, %d, 4\n"
                    "  v_cvt_f32_u32_e32 v76, v76\n"
                    "  v_mov_b32_e32     v75, v73\n"
                    "  v_fmac_f32_e32    v75, v76, v72\n"
                    "  v_fmac_f32_e32    v%d, v74, v%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  s_cmp_ge_u32      s30, 2\n"
                    "  s_cbranch_scc0    .Lmmidt8r2_%s_r%db%d\n"
                    "  v_fmac_f32_e32    v%d, v74, v%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  s_cmp_ge_u32      s30, 3\n"
                    "  s_cbranch_scc0    .Lmmidt8r2_%s_r%db%d\n"
                    "  v_fmac_f32_e32    v%d, v74, v%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  s_cmp_ge_u32      s30, 4\n"
                    "  s_cbranch_scc0    .Lmmidt8r2_%s_r%db%d\n"
                    "  v_fmac_f32_e32    v%d, v74, v%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  s_cmp_ge_u32      s30, 5\n"
                    "  s_cbranch_scc0    .Lmmidt8r2_%s_r%db%d\n"
                    "  v_fmac_f32_e32    v%d, v74, v%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    ".Lmmidt8r2_%s_r%db%d:\n",
                    vqs, b * 8, vqs, b * 8 + 4,
                    acc + 0, 25 + b, acc + 0, 29 + b, tag, r, b,
                    acc + 1, 33 + b, acc + 1, 37 + b, tag, r, b,
                    acc + 2, 41 + b, acc + 2, 45 + b, tag, r, b,
                    acc + 3, 49 + b, acc + 3, 53 + b, tag, r, b,
                    acc + 4, 57 + b, acc + 4, 61 + b, tag, r, b);
                s += buf;
            }
        }
    };
    emit_q4_r2("q4a", 17, 21, 80, 88, true, false);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r2_q4_last_b
)ASM";
    emit_q4_r2("q4b", 21, 17, 88, 80, true, false);
    s += R"ASM(  s_branch          .Lmmidt8r2_q4_pipe
.Lmmidt8r2_q4_last_a:
)ASM";
    emit_q4_r2("q4la", 17, 21, 80, 88, false, false);
    s += R"ASM(  s_branch          .Lmmidt8r2_reduce
.Lmmidt8r2_q4_last_b:
)ASM";
    emit_q4_r2("q4lb", 21, 17, 88, 80, false, false);
    s += R"ASM(  s_branch          .Lmmidt8r2_reduce

.Lmmidt8r2_q4c1_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r2_q4c1_last_a
)ASM";
    emit_q4_r2("q4c1a", 17, 21, 80, 88, true, true);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r2_q4c1_last_b
)ASM";
    emit_q4_r2("q4c1b", 21, 17, 88, 80, true, true);
    s += R"ASM(  s_branch          .Lmmidt8r2_q4c1_pipe
.Lmmidt8r2_q4c1_last_a:
)ASM";
    emit_q4_r2("q4c1la", 17, 21, 80, 88, false, true);
    s += R"ASM(  s_branch          .Lmmidt8r2_reduce
.Lmmidt8r2_q4c1_last_b:
)ASM";
    emit_q4_r2("q4c1lb", 21, 17, 88, 80, false, true);

    s += ".Lmmidt8r2_reduce:\n";
    static const char * kSwT8r2[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int j = 0; j < 5; ++j) {
        if (j > 0) {
            char gbuf[128];
            std::snprintf(gbuf, sizeof(gbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidt8r2_red_done\n", j);
            s += gbuf;
        }
        for (int step = 0; step < 5; ++step) {
            char sbuf[256];
            std::snprintf(sbuf, sizeof(sbuf),
                "  ds_swizzle_b32 v72, v%d offset:%s\n"
                "  ds_swizzle_b32 v73, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v72\n"
                "  v_add_f32_e32 v%d, v%d, v73\n",
                1 + j, kSwT8r2[step], 6 + j, kSwT8r2[step],
                1 + j, 1 + j, 6 + j, 6 + j);
            s += sbuf;
        }
    }
    s += R"ASM(.Lmmidt8r2_red_done:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidt8r2_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v16, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidt8r2_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidt8r2_bf16
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidt8r2_bf32_1
  global_load_b64 v[74:75], v16, s[48:49]
  s_waitcnt vmcnt(0)
  s_branch .Lmmidt8r2_badd
.Lmmidt8r2_bf32_1:
  global_load_b32 v74, v16, s[48:49]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v75, 0
  s_branch .Lmmidt8r2_badd
.Lmmidt8r2_bf16:
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidt8r2_bf16_1
  global_load_b32 v74, v16, s[48:49]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v75, 16, v74
  v_cvt_f32_f16_e32 v74, v74
  v_cvt_f32_f16_e32 v75, v75
  s_branch .Lmmidt8r2_badd
.Lmmidt8r2_bf16_1:
  global_load_u16 v74, v16, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v74, v74
  v_mov_b32_e32 v75, 0
.Lmmidt8r2_badd:
  v_add_f32_e32 v1,  v1,  v74
  v_add_f32_e32 v2,  v2,  v74
  v_add_f32_e32 v3,  v3,  v74
  v_add_f32_e32 v4,  v4,  v74
  v_add_f32_e32 v5,  v5,  v74
  v_add_f32_e32 v6,  v6,  v75
  v_add_f32_e32 v7,  v7,  v75
  v_add_f32_e32 v8,  v8,  v75
  v_add_f32_e32 v9,  v9,  v75
  v_add_f32_e32 v10, v10, v75
  s_branch .Lmmidt8r2_st

.Lmmidt8r2_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidt8r2_exit
  s_sub_u32     s25, s17, s28
.Lmmidt8r2_st:
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 .Lmmidt8r2_st1
)ASM";
    for (int j = 0; j < 5; ++j) {
        char stbuf[320];
        if (j > 0) {
            std::snprintf(stbuf, sizeof(stbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidt8r2_exit\n", j);
            s += stbuf;
        }
        std::snprintf(stbuf, sizeof(stbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s26\n"
            "  s_mul_i32  s33, s33, s27\n"
            "  s_add_u32  s32, s32, s33\n"
            "  v_mov_b32_e32 v16, s32\n"
            "  v_mov_b32_e32 v72, v%d\n"
            "  v_mov_b32_e32 v73, v%d\n"
            "  global_store_b64 v16, v[72:73], s[14:15]\n",
            64 + j, 64 + j, 1 + j, 6 + j);
        s += stbuf;
    }
    s += "  s_branch .Lmmidt8r2_exit\n.Lmmidt8r2_st1:\n";
    for (int j = 0; j < 5; ++j) {
        char stbuf[256];
        if (j > 0) {
            std::snprintf(stbuf, sizeof(stbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidt8r2_exit\n", j);
            s += stbuf;
        }
        std::snprintf(stbuf, sizeof(stbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s26\n"
            "  s_mul_i32  s33, s33, s27\n"
            "  s_add_u32  s32, s32, s33\n"
            "  v_mov_b32_e32 v16, s32\n"
            "  global_store_b32 v16, v%d, s[14:15]\n",
            64 + j, 64 + j, 1 + j);
        s += stbuf;
    }
    s += R"ASM(.Lmmidt8r2_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_id_glu_t8_q4_K_bias_se_m5: Fused Q4_K + lb.bias + SE Q8_0 gate + up +
//   SwiGLU for M in 1..5 (count <= 5). 4 waves/WG x 1 output row = 4 rows/WG.
//   Each wave computes gate[r] (v1..v5) and up[r] (v6..v10) simultaneously with
//   true ping-pong weight prefetch, reading x ONCE and writing SwiGLU(gate, up)!
//   Includes a branchless count==1 Q4_K fast path for sparse 256-expert routing!
//   Grid = { ceil(N/4), max_tasks, 1 }, WG = { 128, 1, 1 }, .vgprs 80.
// =============================================================================
inline void append_mul_mat_id_glu_t8_q4_K_bias_se_m5(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_glu_t8_q4_K_bias_se_m5
  .workgroup_id x y z
  .vgprs 80
  .sgprs 80
  .lds 0
  .kernarg_size 144
  .max_workgroup_size 128
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate_va, s[10:11]=up_va (moved to s[40:41])
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1_va, s[14:15]=tasks_va
  s_load_b128 s[48:51], s[0:1], 0x20      ; s[48:49]=dst_va, s[50:51]=gbias_va
  s_load_b128 s[60:63], s[0:1], 0x30      ; s[60:61]=ubias_va, s[62:63]=seids_va
  s_load_b128 s[16:19], s[0:1], 0x50      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x60      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x70      ; s24=dst_nb1, s25=dst_nb2, s26=bias_nb1, s27=n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  ; Reorganize pointers to canonical slots:
  ; s[8:9]=gate_va, s[40:41]=up_va, s[10:11]=src1_va, s[12:13]=tasks_va, s[14:15]=dst_va
  ; s[48:49]=gbias_va, s[60:61]=ubias_va, s[50:51]=seids_va
  ; s52=bias_nb1, s55=n_se_flags, s26=dst_nb1, s27=dst_nb2
  s_mov_b64    s[40:41], s[10:11]
  s_mov_b64    s[10:11], s[12:13]
  s_mov_b64    s[12:13], s[14:15]
  s_mov_b64    s[14:15], s[48:49]
  s_mov_b64    s[48:49], s[50:51]
  s_mov_b64    s[50:51], s[62:63]
  s_mov_b32    s52, s26
  s_mov_b32    s55, s27
  s_mov_b32    s26, s24
  s_mov_b32    s27, s25

  s_lshl_b32   s28, s2,  2                ; wg_x * 4
  s_add_u32    s28, s28, s29              ; r = wg_x * 4 + wave_id
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidglut8_exit

  ; Load task header { expert (s29), count (s30) }
  s_mul_i32    s32, s3, 40
  s_load_b64   s[36:37], s[12:13], s32
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s29, s36
  s_mov_b32    s30, s37
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lmmidglut8_exit
  s_min_u32    s30, s30, 5

  ; Load pair[0..4] -> s[64:68]
  s_add_u32    s33, s32, 8
  s_load_b128  s[64:67], s[12:13], s33
  s_add_u32    s33, s32, 24
  s_load_b32   s68, s[12:13], s33

  ; Pre-advance dst_va += r * 4 -> s[14:15]
  s_lshl_b32   s34, s28, 2
  s_lshr_b32   s35, s28, 30
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35

  ; s31 = (n_x > 1) ? nb11 : 0
  s_and_b32    s34, s19, 0x7fffffff
  s_cmp_gt_u32 s34, 1
  s_cselect_b32 s31, s22, 0

  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  v_mov_b32_e32 v3,  0
  v_mov_b32_e32 v4,  0
  v_mov_b32_e32 v5,  0
  v_mov_b32_e32 v6,  0
  v_mov_b32_e32 v7,  0
  v_mov_b32_e32 v8,  0
  v_mov_b32_e32 v9,  0
  v_mov_b32_e32 v10, 0
  s_waitcnt lgkmcnt(0)
)ASM";
    for (int j = 0; j < 5; ++j) {
        char pbuf[256];
        std::snprintf(pbuf, sizeof(pbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s31\n"
            "  s_mul_i32  s33, s33, s23\n"
            "  s_add_u32  s%d, s32, s33\n",
            64 + j, 64 + j, 72 + j);
        s += pbuf;
    }
    s += R"ASM(
  ; Check se_ids[0..n_se-1] for Super-Expert hit
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidglut8_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidglut8_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidglut8_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidglut8_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidglut8_se_hit
  s_branch .Lmmidglut8_q4k
.Lmmidglut8_se_gen:
  s_mov_b32    s42, 0
.Lmmidglut8_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidglut8_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidglut8_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidglut8_se_lp0

.Lmmidglut8_se_hit:
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x40     ; se_gate_va(56:57), se_up_va(58:59)
  s_load_b64   s[24:25], s[0:1], 0x80     ; se_nb1(24), se_nb2(25)
  s_waitcnt lgkmcnt(0)
  ; off = se_slot * se_nb2 + r * se_nb1
  s_mul_i32    s32, s42, s25
  s_mul_hi_u32 s33, s42, s25
  s_mul_i32    s36, s28, s24
  s_mul_hi_u32 s37, s28, s24
  s_add_u32    s32, s32, s36
  s_addc_u32   s33, s33, s37
  s_add_u32    s8,  s56, s32              ; w_gate -> s[8:9]
  s_addc_u32   s9,  s57, s33
  s_add_u32    s34, s58, s32              ; w_up   -> s[34:35]
  s_addc_u32   s35, s59, s33

  v_lshrrev_b32_e32 v15, 3, v0
  v_and_b32_e32     v14, 7, v0
  v_mul_lo_u32      v12, v15, 34
  v_lshlrev_b32_e32 v13, 2, v14
  v_add_nc_u32_e32  v13, 2, v13
  v_add_nc_u32_e32  v13, v12, v13
  v_lshlrev_b32_e32 v11, 4, v0

  s_lshl_b32   s16, s16, 3
  s_cmp_eq_u32 s16, 0
  s_cbranch_scc1 .Lmmidglut8_reduce
  global_load_u16   v17, v12, s[8:9]
  global_load_b32   v18, v13, s[8:9]
  global_load_u16   v19, v12, s[34:35]
  global_load_b32   v20, v13, s[34:35]
  v_add_nc_u32_e32  v12, 136, v12
  v_add_nc_u32_e32  v13, 136, v13
  s_mov_b32         s25, 4
.Lmmidglut8_se_pipe:
)ASM";
    auto emit_gse = [&](const char * tag, int w_cur, int w_nxt, bool has_nxt) {
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  v_add_nc_u32_e32  v16, s72, v11\n"
            "  global_load_b128  v[25:28], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 2\n"
            "  s_cbranch_scc0    .Lmmidglut8_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s73, v11\n"
            "  global_load_b128  v[33:36], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 3\n"
            "  s_cbranch_scc0    .Lmmidglut8_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s74, v11\n"
            "  global_load_b128  v[41:44], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 4\n"
            "  s_cbranch_scc0    .Lmmidglut8_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s75, v11\n"
            "  global_load_b128  v[49:52], v16, s[10:11]\n"
            "  s_cmp_ge_u32      s30, 5\n"
            "  s_cbranch_scc0    .Lmmidglut8_%s_xdn\n"
            "  v_add_nc_u32_e32  v16, s76, v11\n"
            "  global_load_b128  v[57:60], v16, s[10:11]\n"
            ".Lmmidglut8_%s_xdn:\n"
            "  v_add_nc_u32_e32  v11, 512, v11\n",
            tag, tag, tag, tag, tag);
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_u16   v%d, v12, s[8:9]\n"
                "  global_load_b32   v%d, v13, s[8:9]\n"
                "  global_load_u16   v%d, v12, s[34:35]\n"
                "  global_load_b32   v%d, v13, s[34:35]\n"
                "  v_add_nc_u32_e32  v12, 136, v12\n"
                "  v_add_nc_u32_e32  v13, 136, v13\n"
                "  s_add_u32         s25, s25, 4\n"
                "  s_waitcnt vmcnt(4)\n",
                w_nxt, w_nxt + 1, w_nxt + 2, w_nxt + 3);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
        }
        for (int r = 0; r < 2; ++r) {
            const int vd  = w_cur + r * 2;
            const int vq  = w_cur + r * 2 + 1;
            const int acc = (r == 0) ? 1 : 6;
            std::snprintf(buf, sizeof(buf),
                "  v_cvt_f32_f16_e32 v69, v%d\n"
                "  v_bfe_i32         v65, v%d, 0,  8\n"
                "  v_cvt_f32_i32_e32 v65, v65\n"
                "  v_mul_f32_e32     v65, v65, v69\n"
                "  v_bfe_i32         v66, v%d, 8,  8\n"
                "  v_cvt_f32_i32_e32 v66, v66\n"
                "  v_mul_f32_e32     v66, v66, v69\n"
                "  v_bfe_i32         v67, v%d, 16, 8\n"
                "  v_cvt_f32_i32_e32 v67, v67\n"
                "  v_mul_f32_e32     v67, v67, v69\n"
                "  v_bfe_i32         v68, v%d, 24, 8\n"
                "  v_cvt_f32_i32_e32 v68, v68\n"
                "  v_mul_f32_e32     v68, v68, v69\n"
                "  v_fmac_f32_e32    v%d, v65, v25\n"
                "  v_fmac_f32_e32    v%d, v66, v26\n"
                "  v_fmac_f32_e32    v%d, v67, v27\n"
                "  v_fmac_f32_e32    v%d, v68, v28\n"
                "  s_cmp_ge_u32      s30, 2\n"
                "  s_cbranch_scc0    .Lmmidglut8_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v33\n"
                "  v_fmac_f32_e32    v%d, v66, v34\n"
                "  v_fmac_f32_e32    v%d, v67, v35\n"
                "  v_fmac_f32_e32    v%d, v68, v36\n"
                "  s_cmp_ge_u32      s30, 3\n"
                "  s_cbranch_scc0    .Lmmidglut8_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v41\n"
                "  v_fmac_f32_e32    v%d, v66, v42\n"
                "  v_fmac_f32_e32    v%d, v67, v43\n"
                "  v_fmac_f32_e32    v%d, v68, v44\n"
                "  s_cmp_ge_u32      s30, 4\n"
                "  s_cbranch_scc0    .Lmmidglut8_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v49\n"
                "  v_fmac_f32_e32    v%d, v66, v50\n"
                "  v_fmac_f32_e32    v%d, v67, v51\n"
                "  v_fmac_f32_e32    v%d, v68, v52\n"
                "  s_cmp_ge_u32      s30, 5\n"
                "  s_cbranch_scc0    .Lmmidglut8_%s_r%d_dn\n"
                "  v_fmac_f32_e32    v%d, v65, v57\n"
                "  v_fmac_f32_e32    v%d, v66, v58\n"
                "  v_fmac_f32_e32    v%d, v67, v59\n"
                "  v_fmac_f32_e32    v%d, v68, v60\n"
                ".Lmmidglut8_%s_r%d_dn:\n",
                vd, vq, vq, vq, vq,
                acc + 0, acc + 0, acc + 0, acc + 0, tag, r,
                acc + 1, acc + 1, acc + 1, acc + 1, tag, r,
                acc + 2, acc + 2, acc + 2, acc + 2, tag, r,
                acc + 3, acc + 3, acc + 3, acc + 3, tag, r,
                acc + 4, acc + 4, acc + 4, acc + 4, tag, r);
            s += buf;
        }
    };
    emit_gse("sea", 17, 21, true);
    s += "  s_cmp_lt_u32 s25, s16\n  s_cbranch_scc0 .Lmmidglut8_se_last_b\n";
    emit_gse("seb", 21, 17, true);
    s += "  s_branch .Lmmidglut8_se_pipe\n.Lmmidglut8_se_last_b:\n";
    emit_gse("sela", 21, 17, false);
    s += R"ASM(  s_branch .Lmmidglut8_reduce

.Lmmidglut8_q4k:
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidglut8_zero
  s_mov_b32    s44, 1

  ; bias offset = e * bias_nb1 + r * (f16 ? 2 : 4)
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidglut8_bf16off
  s_lshl_b32   s36, s28, 2
  s_lshr_b32   s37, s28, 30
  s_branch .Lmmidglut8_boff_done
.Lmmidglut8_bf16off:
  s_lshl_b32   s36, s28, 1
  s_lshr_b32   s37, s28, 31
.Lmmidglut8_boff_done:
  s_add_u32    s32, s32, s36
  s_addc_u32   s33, s33, s37
  s_add_u32    s48, s48, s32              ; gbias_ptr -> s[48:49]
  s_addc_u32   s49, s49, s33
  s_add_u32    s60, s60, s32              ; ubias_ptr -> s[60:61]
  s_addc_u32   s61, s61, s33

  ; w offset = e * nb02 + r * nb01
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_mul_i32    s36, s28, s20
  s_mul_hi_u32 s37, s28, s20
  s_add_u32    s32, s32, s36
  s_addc_u32   s33, s33, s37
  s_add_u32    s8,  s8,  s32              ; w_gate -> s[8:9]
  s_addc_u32   s9,  s9,  s33
  s_add_u32    s34, s40, s32              ; w_up   -> s[34:35]
  s_addc_u32   s35, s41, s33

  v_lshrrev_b32_e32 v15, 3,  v0
  v_and_b32_e32     v14, 1,  v15
  v_lshlrev_b32_e32 v14, 4,  v14
  v_and_b32_e32     v16, 7,  v0
  v_lshlrev_b32_e32 v16, 2,  v16
  v_lshlrev_b32_e32 v11, 6,  v15
  v_add_nc_u32_e32  v11, v11, v16
  v_lshlrev_b32_e32 v11, 2,  v11
  v_lshlrev_b32_e32 v13, 2,  v0
  v_add_nc_u32_e32  v13, 16, v13
  v_and_b32_e32     v12, 3,  v0
  v_lshlrev_b32_e32 v12, 2,  v12

  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    .Lmmidglut8_reduce
  global_load_b32   v17, v12, s[8:9]
  global_load_b32   v18, v13, s[8:9]
  global_load_b32   v19, v12, s[34:35]
  global_load_b32   v20, v13, s[34:35]
  v_add_nc_u32_e32  v12, 144, v12
  v_add_nc_u32_e32  v13, 144, v13
  s_mov_b32         s25, 1
  s_cmp_eq_u32      s30, 1
  s_cbranch_scc1    .Lmmidglut8_q4s1_pipe
.Lmmidglut8_q4_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidglut8_q4_last_a
)ASM";
    auto emit_gq4 = [&](const char * tag, int w_cur, int w_nxt, bool has_nxt, bool single_tok) {
        char buf[4096];
        if (single_tok) {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32  v16, s72, v11\n"
                "  global_load_b128  v[25:28], v16, s[10:11]\n"
                "  global_load_b128  v[29:32], v16, s[10:11] offset:128\n"
                "  v_add_nc_u32_e32  v11, 1024, v11\n");
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32  v16, s72, v11\n"
                "  global_load_b128  v[25:28], v16, s[10:11]\n"
                "  global_load_b128  v[29:32], v16, s[10:11] offset:128\n"
                "  v_add_nc_u32_e32  v16, s73, v11\n"
                "  global_load_b128  v[33:36], v16, s[10:11]\n"
                "  global_load_b128  v[37:40], v16, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 3\n"
                "  s_cbranch_scc0    .Lmmidglut8_%s_xdn\n"
                "  v_add_nc_u32_e32  v16, s74, v11\n"
                "  global_load_b128  v[41:44], v16, s[10:11]\n"
                "  global_load_b128  v[45:48], v16, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 4\n"
                "  s_cbranch_scc0    .Lmmidglut8_%s_xdn\n"
                "  v_add_nc_u32_e32  v16, s75, v11\n"
                "  global_load_b128  v[49:52], v16, s[10:11]\n"
                "  global_load_b128  v[53:56], v16, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 5\n"
                "  s_cbranch_scc0    .Lmmidglut8_%s_xdn\n"
                "  v_add_nc_u32_e32  v16, s76, v11\n"
                "  global_load_b128  v[57:60], v16, s[10:11]\n"
                "  global_load_b128  v[61:64], v16, s[10:11] offset:128\n"
                ".Lmmidglut8_%s_xdn:\n"
                "  v_add_nc_u32_e32  v11, 1024, v11\n",
                tag, tag, tag, tag);
        }
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b32   v%d, v12, s[8:9]\n"
                "  global_load_b32   v%d, v13, s[8:9]\n"
                "  global_load_b32   v%d, v12, s[34:35]\n"
                "  global_load_b32   v%d, v13, s[34:35]\n"
                "  v_add_nc_u32_e32  v12, 144, v12\n"
                "  v_add_nc_u32_e32  v13, 144, v13\n"
                "  s_add_u32         s25, s25, 1\n"
                "  s_waitcnt vmcnt(4)\n",
                w_nxt, w_nxt + 1, w_nxt + 2, w_nxt + 3);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
        }
        for (int r = 0; r < 2; ++r) {
            const int vhdr = w_cur + r * 2;
            const int vqs  = w_cur + r * 2 + 1;
            const int acc  = (r == 0) ? 1 : 6;
            std::snprintf(buf, sizeof(buf),
                "  v_readlane_b32    s36, v%d, 0\n"
                "  v_readlane_b32    s37, v%d, 1\n"
                "  v_readlane_b32    s38, v%d, 2\n"
                "  v_readlane_b32    s39, v%d, 3\n"
                "  v_mov_b32_e32     v65, s36\n"
                "  v_lshrrev_b32_e32 v66, 16,     v65\n"
                "  v_and_b32_e32     v65, 0xffff, v65\n"
                "  v_cvt_f32_f16_e32 v65, v65\n"
                "  v_cvt_f32_f16_e32 v66, v66\n"
                "  v_mov_b32_e32     v67, s37\n"
                "  v_mov_b32_e32     v68, s38\n"
                "  v_mov_b32_e32     v69, s39\n"
                "  v_lshrrev_b32_e32 v67, v14, v67\n"
                "  v_lshrrev_b32_e32 v68, v14, v68\n"
                "  v_lshrrev_b32_e32 v69, v14, v69\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v15\n"
                "  v_and_b32_e32     v70, 63, v67\n"
                "  v_and_b32_e32     v71, 63, v68\n"
                "  v_bfe_u32         v72, v67, 8, 6\n"
                "  v_bfe_u32         v73, v68, 8, 6\n"
                "  v_and_b32_e32     v76, 15, v69\n"
                "  v_lshrrev_b32_e32 v77, 2,  v67\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v70, v76, v70, vcc_lo\n"
                "  v_bfe_u32         v76, v69, 4, 4\n"
                "  v_lshrrev_b32_e32 v77, 2,  v68\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v71, v76, v71, vcc_lo\n"
                "  v_bfe_u32         v76, v69, 8, 4\n"
                "  v_lshrrev_b32_e32 v77, 10, v67\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v72, v76, v72, vcc_lo\n"
                "  v_bfe_u32         v76, v69, 12, 4\n"
                "  v_lshrrev_b32_e32 v77, 10, v68\n"
                "  v_and_b32_e32     v77, 48, v77\n"
                "  v_or_b32_e32      v76, v76, v77\n"
                "  v_cndmask_b32_e32 v73, v76, v73, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v70, v70\n"
                "  v_cvt_f32_u32_e32 v71, v71\n"
                "  v_cvt_f32_u32_e32 v72, v72\n"
                "  v_cvt_f32_u32_e32 v73, v73\n"
                "  v_mul_f32_e32     v70, v65, v70\n"
                "  v_mul_f32_e32     v71, v66, v71\n"
                "  v_sub_f32_e32     v71, 0,   v71\n"
                "  v_mul_f32_e32     v72, v65, v72\n"
                "  v_mul_f32_e32     v73, v66, v73\n"
                "  v_sub_f32_e32     v73, 0,   v73\n",
                vhdr, vhdr, vhdr, vhdr);
            s += buf;
            for (int b = 0; b < 4; ++b) {
                if (single_tok) {
                    std::snprintf(buf, sizeof(buf),
                        "  v_bfe_u32         v76, v%d, %d, 4\n"
                        "  v_cvt_f32_u32_e32 v76, v76\n"
                        "  v_mov_b32_e32     v74, v71\n"
                        "  v_fmac_f32_e32    v74, v76, v70\n"
                        "  v_bfe_u32         v76, v%d, %d, 4\n"
                        "  v_cvt_f32_u32_e32 v76, v76\n"
                        "  v_mov_b32_e32     v75, v73\n"
                        "  v_fmac_f32_e32    v75, v76, v72\n"
                        "  v_fmac_f32_e32    v%d, v74, v%d\n"
                        "  v_fmac_f32_e32    v%d, v75, v%d\n",
                        vqs, b * 8, vqs, b * 8 + 4,
                        acc + 0, 25 + b, acc + 0, 29 + b);
                } else {
                    std::snprintf(buf, sizeof(buf),
                        "  v_bfe_u32         v76, v%d, %d, 4\n"
                        "  v_cvt_f32_u32_e32 v76, v76\n"
                        "  v_mov_b32_e32     v74, v71\n"
                        "  v_fmac_f32_e32    v74, v76, v70\n"
                        "  v_bfe_u32         v76, v%d, %d, 4\n"
                        "  v_cvt_f32_u32_e32 v76, v76\n"
                        "  v_mov_b32_e32     v75, v73\n"
                        "  v_fmac_f32_e32    v75, v76, v72\n"
                        "  v_fmac_f32_e32    v%d, v74, v%d\n"
                        "  v_fmac_f32_e32    v%d, v75, v%d\n"
                        "  v_fmac_f32_e32    v%d, v74, v%d\n"
                        "  v_fmac_f32_e32    v%d, v75, v%d\n"
                        "  s_cmp_ge_u32      s30, 3\n"
                        "  s_cbranch_scc0    .Lmmidglut8_%s_r%db%d\n"
                        "  v_fmac_f32_e32    v%d, v74, v%d\n"
                        "  v_fmac_f32_e32    v%d, v75, v%d\n"
                        "  s_cmp_ge_u32      s30, 4\n"
                        "  s_cbranch_scc0    .Lmmidglut8_%s_r%db%d\n"
                        "  v_fmac_f32_e32    v%d, v74, v%d\n"
                        "  v_fmac_f32_e32    v%d, v75, v%d\n"
                        "  s_cmp_ge_u32      s30, 5\n"
                        "  s_cbranch_scc0    .Lmmidglut8_%s_r%db%d\n"
                        "  v_fmac_f32_e32    v%d, v74, v%d\n"
                        "  v_fmac_f32_e32    v%d, v75, v%d\n"
                        ".Lmmidglut8_%s_r%db%d:\n",
                        vqs, b * 8, vqs, b * 8 + 4,
                        acc + 0, 25 + b, acc + 0, 29 + b,
                        acc + 1, 33 + b, acc + 1, 37 + b, tag, r, b,
                        acc + 2, 41 + b, acc + 2, 45 + b, tag, r, b,
                        acc + 3, 49 + b, acc + 3, 53 + b, tag, r, b,
                        acc + 4, 57 + b, acc + 4, 61 + b, tag, r, b);
                }
                s += buf;
            }
        }
    };
    emit_gq4("q4a", 17, 21, true, false);
    s += "  s_cmp_lt_u32 s25, s16\n  s_cbranch_scc0 .Lmmidglut8_q4_last_b\n";
    emit_gq4("q4b", 21, 17, true, false);
    s += "  s_branch .Lmmidglut8_q4_pipe\n.Lmmidglut8_q4_last_a:\n";
    emit_gq4("q4la", 17, 21, false, false);
    s += "  s_branch .Lmmidglut8_reduce\n.Lmmidglut8_q4_last_b:\n";
    emit_gq4("q4lb", 21, 17, false, false);
    s += "  s_branch .Lmmidglut8_reduce\n.Lmmidglut8_q4s1_pipe:\n"
         "  s_cmp_lt_u32 s25, s16\n  s_cbranch_scc0 .Lmmidglut8_q4s1_last_a\n";
    emit_gq4("s1a", 17, 21, true, true);
    s += "  s_cmp_lt_u32 s25, s16\n  s_cbranch_scc0 .Lmmidglut8_q4s1_last_b\n";
    emit_gq4("s1b", 21, 17, true, true);
    s += "  s_branch .Lmmidglut8_q4s1_pipe\n.Lmmidglut8_q4s1_last_a:\n";
    emit_gq4("s1la", 17, 21, false, true);
    s += "  s_branch .Lmmidglut8_reduce\n.Lmmidglut8_q4s1_last_b:\n";
    emit_gq4("s1lb", 21, 17, false, true);

    s += ".Lmmidglut8_reduce:\n";
    static const char * kSwGT8[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int j = 0; j < 5; ++j) {
        if (j > 0) {
            char gbuf[128];
            std::snprintf(gbuf, sizeof(gbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidglut8_red_done\n", j);
            s += gbuf;
        }
        for (int step = 0; step < 5; ++step) {
            char sbuf[256];
            std::snprintf(sbuf, sizeof(sbuf),
                "  ds_swizzle_b32 v72, v%d offset:%s\n"
                "  ds_swizzle_b32 v73, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v72\n"
                "  v_add_f32_e32 v%d, v%d, v73\n",
                1 + j, kSwGT8[step], 6 + j, kSwGT8[step],
                1 + j, 1 + j, 6 + j, 6 + j);
            s += sbuf;
        }
    }
    s += R"ASM(.Lmmidglut8_red_done:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidglut8_exit
  v_mov_b32_e32 v16, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidglut8_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidglut8_bf16
  global_load_b32 v74, v16, s[48:49]
  global_load_b32 v75, v16, s[60:61]
  s_waitcnt vmcnt(0)
  s_branch .Lmmidglut8_badd
.Lmmidglut8_bf16:
  global_load_u16 v74, v16, s[48:49]
  global_load_u16 v75, v16, s[60:61]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v74, v74
  v_cvt_f32_f16_e32 v75, v75
.Lmmidglut8_badd:
  v_add_f32_e32 v1,  v1,  v74
  v_add_f32_e32 v2,  v2,  v74
  v_add_f32_e32 v3,  v3,  v74
  v_add_f32_e32 v4,  v4,  v74
  v_add_f32_e32 v5,  v5,  v74
  v_add_f32_e32 v6,  v6,  v75
  v_add_f32_e32 v7,  v7,  v75
  v_add_f32_e32 v8,  v8,  v75
  v_add_f32_e32 v9,  v9,  v75
  v_add_f32_e32 v10, v10, v75
  s_branch .Lmmidglut8_st

.Lmmidglut8_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidglut8_exit
.Lmmidglut8_st:
)ASM";
    for (int j = 0; j < 5; ++j) {
        char stbuf[512];
        if (j > 0) {
            std::snprintf(stbuf, sizeof(stbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidglut8_exit\n", j);
            s += stbuf;
        }
        std::snprintf(stbuf, sizeof(stbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s26\n"
            "  s_mul_i32  s33, s33, s27\n"
            "  s_add_u32  s32, s32, s33\n"
            "  v_mov_b32_e32 v16, s32\n"
            "  v_mul_f32_e32 v72, 0xbfb8aa3b, v%d\n"
            "  v_exp_f32_e32 v72, v72\n"
            "  v_add_f32_e32 v72, 0x3f800000, v72\n"
            "  v_rcp_f32_e32 v72, v72\n"
            "  v_mul_f32_e32 v72, v%d, v72\n"
            "  v_mul_f32_e32 v72, v72, v%d\n"
            "  global_store_b32 v16, v72, s[14:15]\n",
            64 + j, 64 + j, 1 + j, 1 + j, 6 + j);
        s += stbuf;
    }
    s += R"ASM(.Lmmidglut8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_vec1_q8_0_m5: 4-wave Split-K per row (gx=N, gy=1), reads Q8_0 weights
//   ONCE for M in 2..5 tokens, with optional fused scale+silu (pad bit 8, nb02=scale).
//   Eliminates M-fold weight reloads on Qwen4 hc_*_down (N=256, K=2048)!
// =============================================================================
inline void append_mul_mat_vec1_q8_0_m5(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_q8_0_m5
  .workgroup_id x y z
  .vgprs 48
  .sgprs 64
  .lds 80
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K (n_blocks), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=M(|0x100=scale+silu)
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02(or sc_bits), s41=nb12, s42=nb2, s43=r2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmv1q8m5_exit
  s_and_b32    s44, s23, 0x100            ; fuse_scale_silu
  s_and_b32    s23, s23, 0xff             ; M (2..5)

  ; src0_row = src0 + r*nb01 -> s[8:9]
  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s8,  s8, s32
  s_addc_u32   s9,  s9, s33

  ; dst_ptr = dst + r*4 -> s[30:31]
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33

  ; x pointers for m=1..4 -> s[46:53]
  s_add_u32    s46, s10, s21
  s_addc_u32   s47, s11, 0
  s_add_u32    s48, s46, s21
  s_addc_u32   s49, s47, 0
  s_add_u32    s50, s48, s21
  s_addc_u32   s51, s49, 0
  s_add_u32    s52, s50, s21
  s_addc_u32   s53, s51, 0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v5, 0

  v_and_b32_e32     v6, 7, v0             ; sub = tid & 7
  v_lshrrev_b32_e32 v7, 3, v0             ; blk = tid >> 3 (0..15)
  v_mul_lo_u32      v8, v7, 34            ; d_off = blk * 34
  v_lshlrev_b32_e32 v9, 2, v6
  v_add_nc_u32_e32  v9, 2, v9
  v_add_nc_u32_e32  v9, v8, v9            ; q4_off = blk*34 + 2 + sub*4
  v_lshlrev_b32_e32 v10, 4, v0            ; x_off = tid * 16

  s_and_b32    s18, s16, 0xfffffff0       ; K_16 = n_blocks & ~15
  s_mov_b32    s19, 0
  s_cmp_eq_u32 s18, 0
  s_cbranch_scc1 .Lmmv1q8m5_tail
  ; Preload chunk 0 weights -> A (v12, v13)
  global_load_u16  v12, v8, s[8:9]
  global_load_b32  v13, v9, s[8:9]
  v_add_nc_u32_e32 v8,  544, v8
  v_add_nc_u32_e32 v9,  544, v9
  s_mov_b32        s19, 16
.Lmmv1q8m5_pipe:
  s_cmp_lt_u32     s19, s18
  s_cbranch_scc0   .Lmmv1q8m5_last_a
)ASM";
    auto emit_v1_step = [&](const char * tag, int vd_c, int vq_c, int vd_n, int vq_n, bool has_nxt) {
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  global_load_b128 v[20:23], v10, s[10:11]\n"
            "  global_load_b128 v[24:27], v10, s[46:47]\n"
            "  s_cmp_ge_u32     s23, 3\n"
            "  s_cbranch_scc0   .Lmmv1q8m5_%s_xdn\n"
            "  global_load_b128 v[28:31], v10, s[48:49]\n"
            "  s_cmp_ge_u32     s23, 4\n"
            "  s_cbranch_scc0   .Lmmv1q8m5_%s_xdn\n"
            "  global_load_b128 v[32:35], v10, s[50:51]\n"
            "  s_cmp_ge_u32     s23, 5\n"
            "  s_cbranch_scc0   .Lmmv1q8m5_%s_xdn\n"
            "  global_load_b128 v[36:39], v10, s[52:53]\n"
            ".Lmmv1q8m5_%s_xdn:\n"
            "  v_add_nc_u32_e32 v10, 2048, v10\n",
            tag, tag, tag, tag);
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_u16  v%d, v8, s[8:9]\n"
                "  global_load_b32  v%d, v9, s[8:9]\n"
                "  v_add_nc_u32_e32 v8,  544, v8\n"
                "  v_add_nc_u32_e32 v9,  544, v9\n"
                "  s_add_u32        s19, s19, 16\n"
                "  s_waitcnt vmcnt(2)\n",
                vd_n, vq_n);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
        }
        std::snprintf(buf, sizeof(buf),
            "  v_cvt_f32_f16_e32 v44, v%d\n"
            "  v_bfe_i32         v40, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v40, v40\n"
            "  v_mul_f32_e32     v40, v40, v44\n"
            "  v_bfe_i32         v41, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v41, v41\n"
            "  v_mul_f32_e32     v41, v41, v44\n"
            "  v_bfe_i32         v42, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v42, v42\n"
            "  v_mul_f32_e32     v42, v42, v44\n"
            "  v_bfe_i32         v43, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v43, v43\n"
            "  v_mul_f32_e32     v43, v43, v44\n"
            "  v_fmac_f32_e32    v1, v40, v20\n"
            "  v_fmac_f32_e32    v1, v41, v21\n"
            "  v_fmac_f32_e32    v1, v42, v22\n"
            "  v_fmac_f32_e32    v1, v43, v23\n"
            "  v_fmac_f32_e32    v2, v40, v24\n"
            "  v_fmac_f32_e32    v2, v41, v25\n"
            "  v_fmac_f32_e32    v2, v42, v26\n"
            "  v_fmac_f32_e32    v2, v43, v27\n"
            "  s_cmp_ge_u32      s23, 3\n"
            "  s_cbranch_scc0    .Lmmv1q8m5_%s_fdn\n"
            "  v_fmac_f32_e32    v3, v40, v28\n"
            "  v_fmac_f32_e32    v3, v41, v29\n"
            "  v_fmac_f32_e32    v3, v42, v30\n"
            "  v_fmac_f32_e32    v3, v43, v31\n"
            "  s_cmp_ge_u32      s23, 4\n"
            "  s_cbranch_scc0    .Lmmv1q8m5_%s_fdn\n"
            "  v_fmac_f32_e32    v4, v40, v32\n"
            "  v_fmac_f32_e32    v4, v41, v33\n"
            "  v_fmac_f32_e32    v4, v42, v34\n"
            "  v_fmac_f32_e32    v4, v43, v35\n"
            "  s_cmp_ge_u32      s23, 5\n"
            "  s_cbranch_scc0    .Lmmv1q8m5_%s_fdn\n"
            "  v_fmac_f32_e32    v5, v40, v36\n"
            "  v_fmac_f32_e32    v5, v41, v37\n"
            "  v_fmac_f32_e32    v5, v42, v38\n"
            "  v_fmac_f32_e32    v5, v43, v39\n"
            ".Lmmv1q8m5_%s_fdn:\n",
            vd_c, vq_c, vq_c, vq_c, vq_c, tag, tag, tag, tag);
        s += buf;
    };
    emit_v1_step("a", 12, 13, 14, 15, true);
    s += R"ASM(  s_cmp_lt_u32     s19, s18
  s_cbranch_scc0   .Lmmv1q8m5_last_b
)ASM";
    emit_v1_step("b", 14, 15, 12, 13, true);
    s += R"ASM(  s_branch         .Lmmv1q8m5_pipe
.Lmmv1q8m5_last_a:
)ASM";
    emit_v1_step("la", 12, 13, 14, 15, false);
    s += R"ASM(  s_branch         .Lmmv1q8m5_tail
.Lmmv1q8m5_last_b:
)ASM";
    emit_v1_step("lb", 14, 15, 12, 13, false);
    s += R"ASM(.Lmmv1q8m5_tail:
  s_cmp_lt_u32     s18, s16
  s_cbranch_scc0   .Lmmv1q8m5_red
  v_add_nc_u32_e32 v7, s18, v7
  v_cmp_gt_u32_e32 vcc_lo, s16, v7
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz  .Lmmv1q8m5_tail_dn
  global_load_u16  v12, v8, s[8:9]
  global_load_b32  v13, v9, s[8:9]
)ASM";
    emit_v1_step("tl", 12, 13, 14, 15, false);
    s += R"ASM(.Lmmv1q8m5_tail_dn:
  s_mov_b32 exec_lo, s24

.Lmmv1q8m5_red:
)ASM";
    static const char * kSwV1m5[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char sw[384];
        std::snprintf(sw, sizeof(sw),
            "  ds_swizzle_b32 v40, v1 offset:%s\n"
            "  ds_swizzle_b32 v41, v2 offset:%s\n"
            "  ds_swizzle_b32 v42, v3 offset:%s\n"
            "  ds_swizzle_b32 v43, v4 offset:%s\n"
            "  ds_swizzle_b32 v44, v5 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v40\n"
            "  v_add_f32_e32 v2, v2, v41\n"
            "  v_add_f32_e32 v3, v3, v42\n"
            "  v_add_f32_e32 v4, v4, v43\n"
            "  v_add_f32_e32 v5, v5, v44\n",
            kSwV1m5[st], kSwV1m5[st], kSwV1m5[st], kSwV1m5[st], kSwV1m5[st]);
        s += sw;
    }
    s += R"ASM(  ; Wave lane 0 writes v1..v5 to LDS[wave*20 + m*4]
  v_and_b32_e32     v40, 31, v0
  v_lshrrev_b32_e32 v41, 5,  v0
  v_cmp_eq_u32_e32  vcc_lo, 0, v40
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz   .Lmmv1q8m5_lds_sk
  v_mul_lo_u32      v42, v41, 20
  ds_store_b32      v42, v1 offset:0
  ds_store_b32      v42, v2 offset:4
  ds_store_b32      v42, v3 offset:8
  ds_store_b32      v42, v4 offset:12
  ds_store_b32      v42, v5 offset:16
  s_waitcnt lgkmcnt(0)
.Lmmv1q8m5_lds_sk:
  s_mov_b32 exec_lo, s24
  s_barrier

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz   .Lmmv1q8m5_exit
  v_mov_b32_e32     v45, 0
)ASM";
    for (int m = 0; m < 5; ++m) {
        char mb[1024];
        if (m >= 2) {
            std::snprintf(mb, sizeof(mb),
                "  s_cmp_gt_u32 s23, %d\n"
                "  s_cbranch_scc0 .Lmmv1q8m5_exit\n", m);
            s += mb;
        }
        std::snprintf(mb, sizeof(mb),
            "  ds_load_b32   v40, v45 offset:%d\n"
            "  ds_load_b32   v41, v45 offset:%d\n"
            "  ds_load_b32   v42, v45 offset:%d\n"
            "  ds_load_b32   v43, v45 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v40, v40, v41\n"
            "  v_add_f32_e32 v42, v42, v43\n"
            "  v_add_f32_e32 v40, v40, v42\n"
            "  s_cmp_eq_u32  s44, 0\n"
            "  s_cbranch_scc1 .Lmmv1q8m5_st%d\n"
            "  v_mul_f32_e32 v40, s40, v40\n"
            "  v_mul_f32_e32 v41, 0xbfb8aa3b, v40\n"
            "  v_exp_f32_e32 v41, v41\n"
            "  v_add_f32_e32 v41, 0x3f800000, v41\n"
            "  v_rcp_f32_e32 v41, v41\n"
            "  v_mul_f32_e32 v40, v40, v41\n"
            ".Lmmv1q8m5_st%d:\n"
            "  global_store_b32 v45, v40, s[30:31]\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            m * 4, 20 + m * 4, 40 + m * 4, 60 + m * 4, m, m);
        s += mb;
    }
    s += R"ASM(.Lmmv1q8m5_exit:
  s_endpgm
.end_kernel
)ASM";
}

// ============================================================================
// mul_mat_w32_q8_0_r2_m5 / _m3: Zero-LDS WG=128 (4 waves x 2 rows = 8 rows/WG)
// True Buffer A/B ping-pong Q8_0 matmul for M = 2..5 (or exact branchless M=3).
// Eliminates WMMA 16-row padding + LDS overhead on target output.weight [2048, 248320].
// ============================================================================
inline void append_mul_mat_w32_q8_0_r2_m5_impl(std::string & s, const char * kname, const char * pfx, bool fixed_m3) {
    const int max_m  = fixed_m3 ? 3 : 5;
    const int acc_r1 = 1 + max_m;
    const int t_base = fixed_m3 ? 36 : 44;
    const int n_vgpr = fixed_m3 ? 48 : 56;
    char hdr[1024];
    std::snprintf(hdr, sizeof(hdr),
        "\n.kernel %s\n"
        "  .workgroup_id x y z\n"
        "  .vgprs %d\n"
        "  .sgprs 64\n"
        "  .lds 0\n"
        "  .kernarg_size 64\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 64\n\n",
        kname, n_vgpr);
    s += hdr;
    s += std::string(R"ASM(  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K_blk, s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=M
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)
  s_and_b32   s23, s23, 0xff

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 )ASM") + pfx + "noz\n"
      "  s_mul_i32    s32, s4, s41\n"
      "  s_mul_hi_u32 s33, s4, s41\n"
      "  s_add_u32    s10, s10, s32\n"
      "  s_addc_u32   s11, s11, s33\n"
      "  s_mul_i32    s32, s4, s42\n"
      "  s_mul_hi_u32 s33, s4, s42\n"
      "  s_add_u32    s14, s14, s32\n"
      "  s_addc_u32   s15, s15, s33\n"
      "  s_mov_b32    s44, s4\n"
      "  s_cmp_le_u32 s43, 1\n"
      "  s_cbranch_scc1 " + pfx + "zdiv_dn\n"
      "  s_mov_b32    s44, 0\n"
      "  s_mov_b32    s45, s4\n" +
      pfx + "zdiv:\n"
      "  s_cmp_ge_u32 s45, s43\n"
      "  s_cbranch_scc0 " + pfx + "zdiv_dn\n"
      "  s_sub_u32    s45, s45, s43\n"
      "  s_add_u32    s44, s44, 1\n"
      "  s_branch " + pfx + "zdiv\n" +
      pfx + "zdiv_dn:\n"
      "  s_mul_i32    s32, s44, s40\n"
      "  s_mul_hi_u32 s33, s44, s40\n"
      "  s_add_u32    s8,  s8,  s32\n"
      "  s_addc_u32   s9,  s9,  s33\n" +
      pfx + "noz:\n"
      "  s_lshl_b32   s28, s2,  3\n"
      "  s_lshl_b32   s29, s29, 1\n"
      "  s_add_u32    s28, s28, s29\n"
      "  s_cmp_ge_u32 s28, s17\n"
      "  s_cbranch_scc1 " + pfx + "exit\n"
      "  s_lshl_b32   s32, s28, 2\n"
      "  s_lshr_b32   s33, s28, 30\n"
      "  s_add_u32    s30, s14, s32\n"
      "  s_addc_u32   s31, s15, s33\n"
      "  s_sub_u32    s24, s17, 1\n"
      "  s_add_u32    s25, s28, 1\n"
      "  s_min_u32    s25, s25, s24\n"
      "  s_mul_i32    s32, s25, s20\n"
      "  s_mul_hi_u32 s33, s25, s20\n"
      "  s_add_u32    s34, s8,  s32\n"
      "  s_addc_u32   s35, s9,  s33\n"
      "  s_mul_i32    s32, s28, s20\n"
      "  s_mul_hi_u32 s33, s28, s20\n"
      "  s_add_u32    s8,  s8,  s32\n"
      "  s_addc_u32   s9,  s9,  s33\n"
      "  s_add_u32    s46, s10, s21\n"
      "  s_addc_u32   s47, s11, 0\n"
      "  s_add_u32    s48, s46, s21\n"
      "  s_addc_u32   s49, s47, 0\n";
    if (!fixed_m3) {
        s += "  s_add_u32    s50, s48, s21\n"
             "  s_addc_u32   s51, s49, 0\n"
             "  s_add_u32    s52, s50, s21\n"
             "  s_addc_u32   s53, s51, 0\n";
    }
    for (int i = 1; i <= max_m * 2; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += std::string("  v_lshrrev_b32_e32 v15, 3, v0\n"
         "  v_and_b32_e32     v14, 7, v0\n"
         "  v_mul_lo_u32      v12, v15, 34\n"
         "  v_lshlrev_b32_e32 v13, 2, v14\n"
         "  v_add_nc_u32_e32  v13, 2, v13\n"
         "  v_add_nc_u32_e32  v13, v12, v13\n"
         "  v_lshlrev_b32_e32 v11, 4, v0\n"
         "  s_and_b32         s18, s16, 0xfffffffc\n"
         "  s_cmp_eq_u32      s18, 0\n"
         "  s_cbranch_scc1    ") + pfx + "tail\n"
         "  global_load_u16   v16, v12, s[8:9]\n"
         "  global_load_b32   v17, v13, s[8:9]\n"
         "  global_load_u16   v18, v12, s[34:35]\n"
         "  global_load_b32   v19, v13, s[34:35]\n"
         "  v_add_nc_u32_e32  v12, 136, v12\n"
         "  v_add_nc_u32_e32  v13, 136, v13\n"
         "  s_mov_b32         s25, 4\n" +
         pfx + "pipe:\n"
         "  s_cmp_lt_u32      s25, s18\n"
         "  s_cbranch_scc0    " + pfx + "last_a\n";

    auto emit_q8_step = [&](const char * tag, int w_cur, int w_nxt, bool has_nxt) {
        char buf[2048];
        if (fixed_m3) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b128  v[24:27], v11, s[10:11]\n"
                "  global_load_b128  v[28:31], v11, s[46:47]\n"
                "  global_load_b128  v[32:35], v11, s[48:49]\n"
                "  v_add_nc_u32_e32  v11, 512, v11\n");
        } else {
            std::snprintf(buf, sizeof(buf),
                "  global_load_b128  v[24:27], v11, s[10:11]\n"
                "  s_cmp_ge_u32      s23, 2\n"
                "  s_cbranch_scc0    %s%s_xdn\n"
                "  global_load_b128  v[28:31], v11, s[46:47]\n"
                "  s_cmp_ge_u32      s23, 3\n"
                "  s_cbranch_scc0    %s%s_xdn\n"
                "  global_load_b128  v[32:35], v11, s[48:49]\n"
                "  s_cmp_ge_u32      s23, 4\n"
                "  s_cbranch_scc0    %s%s_xdn\n"
                "  global_load_b128  v[36:39], v11, s[50:51]\n"
                "  s_cmp_ge_u32      s23, 5\n"
                "  s_cbranch_scc0    %s%s_xdn\n"
                "  global_load_b128  v[40:43], v11, s[52:53]\n"
                "%s%s_xdn:\n"
                "  v_add_nc_u32_e32  v11, 512, v11\n",
                pfx, tag, pfx, tag, pfx, tag, pfx, tag, pfx, tag);
        }
        s += buf;
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  global_load_u16   v%d, v12, s[8:9]\n"
                "  global_load_b32   v%d, v13, s[8:9]\n"
                "  global_load_u16   v%d, v12, s[34:35]\n"
                "  global_load_b32   v%d, v13, s[34:35]\n"
                "  v_add_nc_u32_e32  v12, 136, v12\n"
                "  v_add_nc_u32_e32  v13, 136, v13\n"
                "  s_add_u32         s25, s25, 4\n"
                "  s_waitcnt vmcnt(4)\n",
                w_nxt, w_nxt + 1, w_nxt + 2, w_nxt + 3);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0)\n";
        }
        for (int r = 0; r < 2; ++r) {
            const int vd  = w_cur + r * 2;
            const int vq  = w_cur + r * 2 + 1;
            const int acc = (r == 0) ? 1 : acc_r1;
            if (fixed_m3) {
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 0,  8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 8,  8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 16, 8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 24, 8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_fmac_f32_e32    v%d, v%d, v24\n"
                    "  v_fmac_f32_e32    v%d, v%d, v25\n"
                    "  v_fmac_f32_e32    v%d, v%d, v26\n"
                    "  v_fmac_f32_e32    v%d, v%d, v27\n"
                    "  v_fmac_f32_e32    v%d, v%d, v28\n"
                    "  v_fmac_f32_e32    v%d, v%d, v29\n"
                    "  v_fmac_f32_e32    v%d, v%d, v30\n"
                    "  v_fmac_f32_e32    v%d, v%d, v31\n"
                    "  v_fmac_f32_e32    v%d, v%d, v32\n"
                    "  v_fmac_f32_e32    v%d, v%d, v33\n"
                    "  v_fmac_f32_e32    v%d, v%d, v34\n"
                    "  v_fmac_f32_e32    v%d, v%d, v35\n",
                    t_base + 0, vd,
                    t_base + 1, vq, t_base + 1, t_base + 1, t_base + 1, t_base + 1, t_base + 0,
                    t_base + 2, vq, t_base + 2, t_base + 2, t_base + 2, t_base + 2, t_base + 0,
                    t_base + 3, vq, t_base + 3, t_base + 3, t_base + 3, t_base + 3, t_base + 0,
                    t_base + 4, vq, t_base + 4, t_base + 4, t_base + 4, t_base + 4, t_base + 0,
                    acc + 0, t_base + 1, acc + 0, t_base + 2, acc + 0, t_base + 3, acc + 0, t_base + 4,
                    acc + 1, t_base + 1, acc + 1, t_base + 2, acc + 1, t_base + 3, acc + 1, t_base + 4,
                    acc + 2, t_base + 1, acc + 2, t_base + 2, acc + 2, t_base + 3, acc + 2, t_base + 4);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "  v_cvt_f32_f16_e32 v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 0,  8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 8,  8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 16, 8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_bfe_i32         v%d, v%d, 24, 8\n"
                    "  v_cvt_f32_i32_e32 v%d, v%d\n"
                    "  v_mul_f32_e32     v%d, v%d, v%d\n"
                    "  v_fmac_f32_e32    v%d, v%d, v24\n"
                    "  v_fmac_f32_e32    v%d, v%d, v25\n"
                    "  v_fmac_f32_e32    v%d, v%d, v26\n"
                    "  v_fmac_f32_e32    v%d, v%d, v27\n"
                    "  s_cmp_ge_u32      s23, 2\n"
                    "  s_cbranch_scc0    %s%s_r%d_dn\n"
                    "  v_fmac_f32_e32    v%d, v%d, v28\n"
                    "  v_fmac_f32_e32    v%d, v%d, v29\n"
                    "  v_fmac_f32_e32    v%d, v%d, v30\n"
                    "  v_fmac_f32_e32    v%d, v%d, v31\n"
                    "  s_cmp_ge_u32      s23, 3\n"
                    "  s_cbranch_scc0    %s%s_r%d_dn\n"
                    "  v_fmac_f32_e32    v%d, v%d, v32\n"
                    "  v_fmac_f32_e32    v%d, v%d, v33\n"
                    "  v_fmac_f32_e32    v%d, v%d, v34\n"
                    "  v_fmac_f32_e32    v%d, v%d, v35\n"
                    "  s_cmp_ge_u32      s23, 4\n"
                    "  s_cbranch_scc0    %s%s_r%d_dn\n"
                    "  v_fmac_f32_e32    v%d, v%d, v36\n"
                    "  v_fmac_f32_e32    v%d, v%d, v37\n"
                    "  v_fmac_f32_e32    v%d, v%d, v38\n"
                    "  v_fmac_f32_e32    v%d, v%d, v39\n"
                    "  s_cmp_ge_u32      s23, 5\n"
                    "  s_cbranch_scc0    %s%s_r%d_dn\n"
                    "  v_fmac_f32_e32    v%d, v%d, v40\n"
                    "  v_fmac_f32_e32    v%d, v%d, v41\n"
                    "  v_fmac_f32_e32    v%d, v%d, v42\n"
                    "  v_fmac_f32_e32    v%d, v%d, v43\n"
                    "%s%s_r%d_dn:\n",
                    t_base + 0, vd,
                    t_base + 1, vq, t_base + 1, t_base + 1, t_base + 1, t_base + 1, t_base + 0,
                    t_base + 2, vq, t_base + 2, t_base + 2, t_base + 2, t_base + 2, t_base + 0,
                    t_base + 3, vq, t_base + 3, t_base + 3, t_base + 3, t_base + 3, t_base + 0,
                    t_base + 4, vq, t_base + 4, t_base + 4, t_base + 4, t_base + 4, t_base + 0,
                    acc + 0, t_base + 1, acc + 0, t_base + 2, acc + 0, t_base + 3, acc + 0, t_base + 4, pfx, tag, r,
                    acc + 1, t_base + 1, acc + 1, t_base + 2, acc + 1, t_base + 3, acc + 1, t_base + 4, pfx, tag, r,
                    acc + 2, t_base + 1, acc + 2, t_base + 2, acc + 2, t_base + 3, acc + 2, t_base + 4, pfx, tag, r,
                    acc + 3, t_base + 1, acc + 3, t_base + 2, acc + 3, t_base + 3, acc + 3, t_base + 4, pfx, tag, r,
                    acc + 4, t_base + 1, acc + 4, t_base + 2, acc + 4, t_base + 3, acc + 4, t_base + 4, pfx, tag, r);
            }
            s += buf;
        }
    };

    emit_q8_step("a", 16, 20, true);
    s += std::string("  s_cmp_lt_u32      s25, s18\n"
                     "  s_cbranch_scc0    ") + pfx + "last_b\n";
    emit_q8_step("b", 20, 16, true);
    s += std::string("  s_branch          ") + pfx + "pipe\n" +
         pfx + "last_a:\n";
    emit_q8_step("la", 16, 20, false);
    s += std::string("  s_branch          ") + pfx + "tail\n" +
         pfx + "last_b:\n";
    emit_q8_step("lb", 20, 16, false);

    s += std::string(pfx) + "tail:\n"
         "  s_cmp_lt_u32      s18, s16\n"
         "  s_cbranch_scc0    " + pfx + "red\n"
         "  v_add_nc_u32_e32  v15, s18, v15\n"
         "  v_cmp_gt_u32_e32  vcc_lo, s16, v15\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz   " + pfx + "tail_dn\n"
         "  global_load_u16   v16, v12, s[8:9]\n"
         "  global_load_b32   v17, v13, s[8:9]\n"
         "  global_load_u16   v18, v12, s[34:35]\n"
         "  global_load_b32   v19, v13, s[34:35]\n";
    emit_q8_step("tl", 16, 20, false);
    s += std::string(pfx) + "tail_dn:\n"
         "  s_mov_b32 exec_lo, s24\n" +
         pfx + "red:\n";

    static const char * kSwQ8r2[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int m = 0; m < max_m; ++m) {
        if (!fixed_m3 && m > 0) {
            char gb[96];
            std::snprintf(gb, sizeof(gb),
                "  s_cmp_gt_u32 s23, %d\n"
                "  s_cbranch_scc0 %sred_dn\n", m, pfx);
            s += gb;
        }
        for (int st = 0; st < 5; ++st) {
            char sb[256];
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n",
                t_base + 0, 1 + m, kSwQ8r2[st],
                t_base + 1, acc_r1 + m, kSwQ8r2[st],
                1 + m, 1 + m, t_base + 0,
                acc_r1 + m, acc_r1 + m, t_base + 1);
            s += sb;
        }
    }
    s += std::string(pfx) + "red_dn:\n"
         "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n"
         "  s_sub_u32     s25, s17, s28\n"
         "  v_mov_b32_e32 v16, 0\n";
    for (int m = 0; m < max_m; ++m) {
        char st[256];
        if (!fixed_m3 && m > 0) {
            std::snprintf(st, sizeof(st),
                "  s_cmp_gt_u32 s23, %d\n"
                "  s_cbranch_scc0 %sexit\n", m, pfx);
            s += st;
        }
        std::snprintf(st, sizeof(st),
            "  global_store_b32 v16, v%d, s[30:31]\n"
            "  s_cmp_ge_u32 s25, 2\n"
            "  s_cbranch_scc0 %sst_%d_dn\n"
            "  global_store_b32 v16, v%d, s[30:31] offset:4\n"
            "%sst_%d_dn:\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            1 + m, pfx, m, acc_r1 + m, pfx, m);
        s += st;
    }
    s += std::string(pfx) + "exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

// ============================================================================
// mul_mat_id_t8_q4_K_bias_se_r4_m4: Zero-LDS WG=128 (4 waves x 4 rows = 16 rows/WG)
// Processes n_tok in 2..4 (count <= 4) with s_load_b128 ping-pong Q4_K headers,
// branchless sum_x fast path for count == 1, and inline SE Q8_0 bypass.
// ============================================================================
inline void append_mul_mat_id_t8_q4_K_bias_se_r4_m4(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_t8_q4_K_bias_se_r4_m4
  .workgroup_id x y z
  .vgprs 80
  .sgprs 96
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=tasks_va, s[14:15]=dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; s20=nb01, s21=nb02, s22=nb11, s23=nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; s24=ids_nb0, s25=ids_nb1, s26=dst_nb1, s27=dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; s[48:49]=bias_va, s[50:51]=seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; s52=bias_nb1, s53..s54, s55=n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  4                ; wg_x * 16
  s_lshl_b32   s29, s29, 2                ; wave_id * 4
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidt8r4_exit

  ; Load task header { expert (s29), count (s30) }
  s_mul_i32    s32, s3, 40
  s_load_b64   s[36:37], s[12:13], s32
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s29, s36
  s_mov_b32    s30, s37
  s_cmp_eq_u32 s30, 0
  s_cbranch_scc1 .Lmmidt8r4_exit
  s_min_u32    s30, s30, 4

  ; Load pair[0..3] -> s[64:67]
  s_add_u32    s33, s32, 8
  s_load_b128  s[64:67], s[12:13], s33

  ; Pre-advance dst_va += r0 * 4 -> s[14:15]
  s_lshl_b32   s34, s28, 2
  s_lshr_b32   s35, s28, 30
  s_add_u32    s14, s14, s34
  s_addc_u32   s15, s15, s35

  ; s31 = (n_x > 1) ? nb11 : 0
  s_and_b32    s34, s19, 0x7fffffff
  s_cmp_gt_u32 s34, 1
  s_cselect_b32 s31, s22, 0

  ; Zero accumulators v1..v16 while pairs load
)ASM";
    for (int i = 1; i <= 16; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    s += "  s_waitcnt lgkmcnt(0)\n";
    for (int j = 0; j < 4; ++j) {
        char pbuf[256];
        std::snprintf(pbuf, sizeof(pbuf),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s31\n"
            "  s_mul_i32  s33, s33, s23\n"
            "  s_add_u32  s%d, s32, s33\n",
            64 + j, 64 + j, 72 + j);
        s += pbuf;
    }
    s += R"ASM(
  ; Check se_ids[0..n_se-1] for Super-Expert hit
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidt8r4_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidt8r4_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidt8r4_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidt8r4_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidt8r4_se_hit
  s_branch .Lmmidt8r4_q4k
.Lmmidt8r4_se_gen:
  s_mov_b32    s42, 0
.Lmmidt8r4_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidt8r4_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidt8r4_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidt8r4_se_lp0

.Lmmidt8r4_se_hit:
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x70     ; se_w_va, se_nb1, se_nb2
  s_sub_u32    s24, s17, 1
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s42, s59
  s_mul_hi_u32 s33, s42, s59
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s58
  s_mul_hi_u32 s33, s25, s58
  s_add_u32    s34, s8,  s32              ; w_r1 -> s[34:35]
  s_addc_u32   s35, s9,  s33
  s_add_u32    s25, s28, 2
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s58
  s_mul_hi_u32 s33, s25, s58
  s_add_u32    s36, s8,  s32              ; w_r2 -> s[36:37]
  s_addc_u32   s37, s9,  s33
  s_add_u32    s25, s28, 3
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s58
  s_mul_hi_u32 s33, s25, s58
  s_add_u32    s38, s8,  s32              ; w_r3 -> s[38:39]
  s_addc_u32   s39, s9,  s33
  s_mul_i32    s32, s28, s58
  s_mul_hi_u32 s33, s28, s58
  s_add_u32    s8,  s8,  s32              ; w_r0 -> s[8:9]
  s_addc_u32   s9,  s9,  s33

  v_lshrrev_b32_e32 v19, 3, v0
  v_and_b32_e32     v20, 7, v0
  v_mul_lo_u32      v22, v19, 34          ; d_off
  v_lshlrev_b32_e32 v18, 2, v20
  v_add_nc_u32_e32  v18, 2, v18
  v_add_nc_u32_e32  v18, v22, v18         ; qs_off
  v_lshlrev_b32_e32 v17, 4, v0            ; x_off
  s_lshl_b32        s16, s16, 3           ; K_q8 = K_blk * 8
  s_mov_b32         s25, 0
.Lmmidt8r4_se_lp:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r4_reduce
  v_add_nc_u32_e32  v21, s72, v17
  global_load_b128  v[24:27], v21, s[10:11]
  s_cmp_ge_u32      s30, 2
  s_cbranch_scc0    .Lmmidt8r4_se_xdn
  v_add_nc_u32_e32  v21, s73, v17
  global_load_b128  v[32:35], v21, s[10:11]
  s_cmp_ge_u32      s30, 3
  s_cbranch_scc0    .Lmmidt8r4_se_xdn
  v_add_nc_u32_e32  v21, s74, v17
  global_load_b128  v[40:43], v21, s[10:11]
  s_cmp_ge_u32      s30, 4
  s_cbranch_scc0    .Lmmidt8r4_se_xdn
  v_add_nc_u32_e32  v21, s75, v17
  global_load_b128  v[48:51], v21, s[10:11]
.Lmmidt8r4_se_xdn:
  v_add_nc_u32_e32  v17, 512, v17
  global_load_u16   v56, v22, s[8:9]
  global_load_b32   v57, v18, s[8:9]
  global_load_u16   v58, v22, s[34:35]
  global_load_b32   v59, v18, s[34:35]
  global_load_u16   v60, v22, s[36:37]
  global_load_b32   v61, v18, s[36:37]
  global_load_u16   v62, v22, s[38:39]
  global_load_b32   v63, v18, s[38:39]
  v_add_nc_u32_e32  v22, 136, v22
  v_add_nc_u32_e32  v18, 136, v18
  s_add_u32         s25, s25, 4
)ASM";
    for (int r = 0; r < 4; ++r) {
        const int vd  = 56 + r * 2;
        const int vq  = vd + 1;
        const int acc = 1 + r * 4;
        char sbuf[2048];
        std::snprintf(sbuf, sizeof(sbuf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_cvt_f32_f16_e32 v66, v%d\n"
            "  v_bfe_i32         v67, v%d, 0,  8\n"
            "  v_cvt_f32_i32_e32 v67, v67\n"
            "  v_mul_f32_e32     v67, v67, v66\n"
            "  v_bfe_i32         v68, v%d, 8,  8\n"
            "  v_cvt_f32_i32_e32 v68, v68\n"
            "  v_mul_f32_e32     v68, v68, v66\n"
            "  v_bfe_i32         v69, v%d, 16, 8\n"
            "  v_cvt_f32_i32_e32 v69, v69\n"
            "  v_mul_f32_e32     v69, v69, v66\n"
            "  v_bfe_i32         v70, v%d, 24, 8\n"
            "  v_cvt_f32_i32_e32 v70, v70\n"
            "  v_mul_f32_e32     v70, v70, v66\n"
            "  v_fmac_f32_e32    v%d, v67, v24\n"
            "  v_fmac_f32_e32    v%d, v68, v25\n"
            "  v_fmac_f32_e32    v%d, v69, v26\n"
            "  v_fmac_f32_e32    v%d, v70, v27\n"
            "  s_cmp_ge_u32      s30, 2\n"
            "  s_cbranch_scc0    .Lmmidt8r4_se_r%d\n"
            "  v_fmac_f32_e32    v%d, v67, v32\n"
            "  v_fmac_f32_e32    v%d, v68, v33\n"
            "  v_fmac_f32_e32    v%d, v69, v34\n"
            "  v_fmac_f32_e32    v%d, v70, v35\n"
            "  s_cmp_ge_u32      s30, 3\n"
            "  s_cbranch_scc0    .Lmmidt8r4_se_r%d\n"
            "  v_fmac_f32_e32    v%d, v67, v40\n"
            "  v_fmac_f32_e32    v%d, v68, v41\n"
            "  v_fmac_f32_e32    v%d, v69, v42\n"
            "  v_fmac_f32_e32    v%d, v70, v43\n"
            "  s_cmp_ge_u32      s30, 4\n"
            "  s_cbranch_scc0    .Lmmidt8r4_se_r%d\n"
            "  v_fmac_f32_e32    v%d, v67, v48\n"
            "  v_fmac_f32_e32    v%d, v68, v49\n"
            "  v_fmac_f32_e32    v%d, v69, v50\n"
            "  v_fmac_f32_e32    v%d, v70, v51\n"
            ".Lmmidt8r4_se_r%d:\n",
            6 - r * 2, vd, vq, vq, vq, vq,
            acc + 0, acc + 0, acc + 0, acc + 0, r,
            acc + 1, acc + 1, acc + 1, acc + 1, r,
            acc + 2, acc + 2, acc + 2, acc + 2, r,
            acc + 3, acc + 3, acc + 3, acc + 3, r);
        s += sbuf;
    }
    s += R"ASM(  s_branch .Lmmidt8r4_se_lp

.Lmmidt8r4_q4k:
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidt8r4_zero
  s_mov_b32    s44, 1

  ; bias_ptr = bias_va + e * bias_nb1 + r0 * (f16 ? 2 : 4) -> s[48:49]
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidt8r4_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidt8r4_boff_done
.Lmmidt8r4_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidt8r4_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  ; w_r0..r3 -> s[8:9], s[34:35], s[36:37], s[38:39]
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s34, s8,  s32
  s_addc_u32   s35, s9,  s33
  s_add_u32    s25, s28, 2
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s36, s8,  s32
  s_addc_u32   s37, s9,  s33
  s_add_u32    s25, s28, 3
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s38, s8,  s32
  s_addc_u32   s39, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_lshrrev_b32_e32 v19, 3,  v0           ; sub = lane >> 3 (0..3)
  v_and_b32_e32     v20, 1,  v19
  v_lshlrev_b32_e32 v20, 4,  v20          ; (sub & 1) << 4
  v_and_b32_e32     v21, 7,  v0
  v_lshlrev_b32_e32 v21, 2,  v21
  v_lshlrev_b32_e32 v17, 6,  v19
  v_add_nc_u32_e32  v17, v17, v21
  v_lshlrev_b32_e32 v17, 2,  v17          ; x_lo byte off
  v_lshlrev_b32_e32 v18, 2,  v0
  v_add_nc_u32_e32  v18, 16, v18          ; qs byte off

  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    .Lmmidt8r4_reduce
  ; Preload block 0 -> Buffer A: SMEM headers (s56, s60, s68, s76) + VMEM qs (v56..v59)
  s_mov_b32         s40, 0
  s_load_b128       s[56:59], s[8:9],   s40
  s_load_b128       s[60:63], s[34:35], s40
  s_load_b128       s[68:71], s[36:37], s40
  s_load_b128       s[76:79], s[38:39], s40
  global_load_b32   v56, v18, s[8:9]
  global_load_b32   v57, v18, s[34:35]
  global_load_b32   v58, v18, s[36:37]
  global_load_b32   v59, v18, s[38:39]
  s_add_u32         s40, s40, 144
  v_add_nc_u32_e32  v18, 144, v18
  s_mov_b32         s25, 1
  s_cmp_eq_u32      s30, 1
  s_cbranch_scc1    .Lmmidt8r4_q4c1_pipe
.Lmmidt8r4_q4_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r4_q4_last_a
)ASM";
    const int hsA[4] = { 56, 60, 68, 76 };
    const int hsB[4] = { 80, 84, 88, 92 };
    auto emit_q4_r4 = [&](const char * tag, int qs_cur, int qs_nxt, const int * hcur, const int * hnxt, bool has_nxt, bool c1) {
        char buf[4096];
        if (c1) {
            s += "  v_add_nc_u32_e32  v21, s72, v17\n"
                 "  global_load_b128  v[24:27], v21, s[10:11]\n"
                 "  global_load_b128  v[28:31], v21, s[10:11] offset:128\n"
                 "  v_add_nc_u32_e32  v17, 1024, v17\n";
        } else {
            std::snprintf(buf, sizeof(buf),
                "  v_add_nc_u32_e32  v21, s72, v17\n"
                "  global_load_b128  v[24:27], v21, s[10:11]\n"
                "  global_load_b128  v[28:31], v21, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 2\n"
                "  s_cbranch_scc0    .Lmmidt8r4_%s_xdn\n"
                "  v_add_nc_u32_e32  v21, s73, v17\n"
                "  global_load_b128  v[32:35], v21, s[10:11]\n"
                "  global_load_b128  v[36:39], v21, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 3\n"
                "  s_cbranch_scc0    .Lmmidt8r4_%s_xdn\n"
                "  v_add_nc_u32_e32  v21, s74, v17\n"
                "  global_load_b128  v[40:43], v21, s[10:11]\n"
                "  global_load_b128  v[44:47], v21, s[10:11] offset:128\n"
                "  s_cmp_ge_u32      s30, 4\n"
                "  s_cbranch_scc0    .Lmmidt8r4_%s_xdn\n"
                "  v_add_nc_u32_e32  v21, s75, v17\n"
                "  global_load_b128  v[48:51], v21, s[10:11]\n"
                "  global_load_b128  v[52:55], v21, s[10:11] offset:128\n"
                ".Lmmidt8r4_%s_xdn:\n"
                "  v_add_nc_u32_e32  v17, 1024, v17\n",
                tag, tag, tag, tag);
            s += buf;
        }
        if (has_nxt) {
            std::snprintf(buf, sizeof(buf),
                "  s_load_b128       s[%d:%d], s[8:9],   s40\n"
                "  s_load_b128       s[%d:%d], s[34:35], s40\n"
                "  s_load_b128       s[%d:%d], s[36:37], s40\n"
                "  s_load_b128       s[%d:%d], s[38:39], s40\n"
                "  global_load_b32   v%d, v18, s[8:9]\n"
                "  global_load_b32   v%d, v18, s[34:35]\n"
                "  global_load_b32   v%d, v18, s[36:37]\n"
                "  global_load_b32   v%d, v18, s[38:39]\n"
                "  s_add_u32         s40, s40, 144\n"
                "  v_add_nc_u32_e32  v18, 144, v18\n"
                "  s_add_u32         s25, s25, 1\n"
                "  s_waitcnt vmcnt(4) lgkmcnt(4)\n",
                hnxt[0], hnxt[0] + 3, hnxt[1], hnxt[1] + 3,
                hnxt[2], hnxt[2] + 3, hnxt[3], hnxt[3] + 3,
                qs_nxt + 0, qs_nxt + 1, qs_nxt + 2, qs_nxt + 3);
            s += buf;
        } else {
            s += "  s_waitcnt vmcnt(0) lgkmcnt(0)\n";
        }
        if (c1) {
            s += "  v_add_f32_e32     v64, v24, v25\n"
                 "  v_add_f32_e32     v77, v26, v27\n"
                 "  v_add_f32_e32     v64, v64, v77\n"
                 "  v_add_f32_e32     v65, v28, v29\n"
                 "  v_add_f32_e32     v77, v30, v31\n"
                 "  v_add_f32_e32     v65, v65, v77\n";
        }
        for (int r = 0; r < 4; ++r) {
            const int hs  = hcur[r];
            const int vqs = qs_cur + r;
            const int acc = 1 + r * 4;
            if (c1) {
                std::snprintf(buf, sizeof(buf),
                    "  v_mov_b32_e32     v66, s%d\n"
                    "  v_lshrrev_b32_e32 v67, 16,     v66\n"
                    "  v_and_b32_e32     v66, 0xffff, v66\n"
                    "  v_cvt_f32_f16_e32 v66, v66\n"
                    "  v_cvt_f32_f16_e32 v67, v67\n"
                    "  v_mov_b32_e32     v68, s%d\n"
                    "  v_mov_b32_e32     v69, s%d\n"
                    "  v_mov_b32_e32     v70, s%d\n"
                    "  v_lshrrev_b32_e32 v68, v20, v68\n"
                    "  v_lshrrev_b32_e32 v69, v20, v69\n"
                    "  v_lshrrev_b32_e32 v70, v20, v70\n"
                    "  v_cmp_gt_u32_e32  vcc_lo, 2, v19\n"
                    "  v_and_b32_e32     v71, 63, v68\n"
                    "  v_and_b32_e32     v72, 63, v69\n"
                    "  v_bfe_u32         v73, v68, 8, 6\n"
                    "  v_bfe_u32         v74, v69, 8, 6\n"
                    "  v_and_b32_e32     v77, 15, v70\n"
                    "  v_lshrrev_b32_e32 v78, 2,  v68\n"
                    "  v_and_b32_e32     v78, 48, v78\n"
                    "  v_or_b32_e32      v77, v77, v78\n"
                    "  v_cndmask_b32_e32 v71, v77, v71, vcc_lo\n"
                    "  v_bfe_u32         v77, v70, 4, 4\n"
                    "  v_lshrrev_b32_e32 v78, 2,  v69\n"
                    "  v_and_b32_e32     v78, 48, v78\n"
                    "  v_or_b32_e32      v77, v77, v78\n"
                    "  v_cndmask_b32_e32 v72, v77, v72, vcc_lo\n"
                    "  v_bfe_u32         v77, v70, 8, 4\n"
                    "  v_lshrrev_b32_e32 v78, 10, v68\n"
                    "  v_and_b32_e32     v78, 48, v78\n"
                    "  v_or_b32_e32      v77, v77, v78\n"
                    "  v_cndmask_b32_e32 v73, v77, v73, vcc_lo\n"
                    "  v_bfe_u32         v77, v70, 12, 4\n"
                    "  v_lshrrev_b32_e32 v78, 10, v69\n"
                    "  v_and_b32_e32     v78, 48, v78\n"
                    "  v_or_b32_e32      v77, v77, v78\n"
                    "  v_cndmask_b32_e32 v74, v77, v74, vcc_lo\n"
                    "  v_cvt_f32_u32_e32 v71, v71\n"
                    "  v_cvt_f32_u32_e32 v72, v72\n"
                    "  v_cvt_f32_u32_e32 v73, v73\n"
                    "  v_cvt_f32_u32_e32 v74, v74\n"
                    "  v_mul_f32_e32     v71, v66, v71\n"
                    "  v_mul_f32_e32     v72, v67, v72\n"
                    "  v_mul_f32_e32     v73, v66, v73\n"
                    "  v_mul_f32_e32     v74, v67, v74\n"
                    "  v_and_b32_e32     v77, 15, v%d\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_mul_f32_e32     v75, v77, v24\n"
                    "  v_bfe_u32         v77, v%d, 8,  4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_fmac_f32_e32    v75, v77, v25\n"
                    "  v_bfe_u32         v77, v%d, 16, 4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_fmac_f32_e32    v75, v77, v26\n"
                    "  v_bfe_u32         v77, v%d, 24, 4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_fmac_f32_e32    v75, v77, v27\n"
                    "  v_bfe_u32         v77, v%d, 4,  4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_mul_f32_e32     v76, v77, v28\n"
                    "  v_bfe_u32         v77, v%d, 12, 4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_fmac_f32_e32    v76, v77, v29\n"
                    "  v_bfe_u32         v77, v%d, 20, 4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_fmac_f32_e32    v76, v77, v30\n"
                    "  v_lshrrev_b32_e32 v77, 28,  v%d\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_fmac_f32_e32    v76, v77, v31\n"
                    "  v_fmac_f32_e32    v%d, v71, v75\n"
                    "  v_fmac_f32_e32    v%d, v73, v76\n"
                    "  v_mul_f32_e32     v77, v72, v64\n"
                    "  v_fmac_f32_e32    v77, v74, v65\n"
                    "  v_sub_f32_e32     v%d, v%d, v77\n",
                    hs, hs + 1, hs + 2, hs + 3,
                    vqs, vqs, vqs, vqs, vqs, vqs, vqs, vqs,
                    acc, acc, acc, acc);
                s += buf;
                continue;
            }
            std::snprintf(buf, sizeof(buf),
                "  v_mov_b32_e32     v66, s%d\n"
                "  v_lshrrev_b32_e32 v67, 16,     v66\n"
                "  v_and_b32_e32     v66, 0xffff, v66\n"
                "  v_cvt_f32_f16_e32 v66, v66\n"
                "  v_cvt_f32_f16_e32 v67, v67\n"
                "  v_mov_b32_e32     v68, s%d\n"
                "  v_mov_b32_e32     v69, s%d\n"
                "  v_mov_b32_e32     v70, s%d\n"
                "  v_lshrrev_b32_e32 v68, v20, v68\n"
                "  v_lshrrev_b32_e32 v69, v20, v69\n"
                "  v_lshrrev_b32_e32 v70, v20, v70\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v19\n"
                "  v_and_b32_e32     v71, 63, v68\n"
                "  v_and_b32_e32     v72, 63, v69\n"
                "  v_bfe_u32         v73, v68, 8, 6\n"
                "  v_bfe_u32         v74, v69, 8, 6\n"
                "  v_and_b32_e32     v77, 15, v70\n"
                "  v_lshrrev_b32_e32 v78, 2,  v68\n"
                "  v_and_b32_e32     v78, 48, v78\n"
                "  v_or_b32_e32      v77, v77, v78\n"
                "  v_cndmask_b32_e32 v71, v77, v71, vcc_lo\n"
                "  v_bfe_u32         v77, v70, 4, 4\n"
                "  v_lshrrev_b32_e32 v78, 2,  v69\n"
                "  v_and_b32_e32     v78, 48, v78\n"
                "  v_or_b32_e32      v77, v77, v78\n"
                "  v_cndmask_b32_e32 v72, v77, v72, vcc_lo\n"
                "  v_bfe_u32         v77, v70, 8, 4\n"
                "  v_lshrrev_b32_e32 v78, 10, v68\n"
                "  v_and_b32_e32     v78, 48, v78\n"
                "  v_or_b32_e32      v77, v77, v78\n"
                "  v_cndmask_b32_e32 v73, v77, v73, vcc_lo\n"
                "  v_bfe_u32         v77, v70, 12, 4\n"
                "  v_lshrrev_b32_e32 v78, 10, v69\n"
                "  v_and_b32_e32     v78, 48, v78\n"
                "  v_or_b32_e32      v77, v77, v78\n"
                "  v_cndmask_b32_e32 v74, v77, v74, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v71, v71\n"
                "  v_cvt_f32_u32_e32 v72, v72\n"
                "  v_cvt_f32_u32_e32 v73, v73\n"
                "  v_cvt_f32_u32_e32 v74, v74\n"
                "  v_mul_f32_e32     v71, v66, v71\n"
                "  v_mul_f32_e32     v72, v67, v72\n"
                "  v_sub_f32_e32     v72, 0,   v72\n"
                "  v_mul_f32_e32     v73, v66, v73\n"
                "  v_mul_f32_e32     v74, v67, v74\n"
                "  v_sub_f32_e32     v74, 0,   v74\n",
                hs, hs + 1, hs + 2, hs + 3);
            s += buf;
            for (int b = 0; b < 4; ++b) {
                std::snprintf(buf, sizeof(buf),
                    "  v_bfe_u32         v77, v%d, %d, 4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_mov_b32_e32     v75, v72\n"
                    "  v_fmac_f32_e32    v75, v77, v71\n"
                    "  v_bfe_u32         v77, v%d, %d, 4\n"
                    "  v_cvt_f32_u32_e32 v77, v77\n"
                    "  v_mov_b32_e32     v76, v74\n"
                    "  v_fmac_f32_e32    v76, v77, v73\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  v_fmac_f32_e32    v%d, v76, v%d\n"
                    "  s_cmp_ge_u32      s30, 2\n"
                    "  s_cbranch_scc0    .Lmmidt8r4_%s_r%db%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  v_fmac_f32_e32    v%d, v76, v%d\n"
                    "  s_cmp_ge_u32      s30, 3\n"
                    "  s_cbranch_scc0    .Lmmidt8r4_%s_r%db%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  v_fmac_f32_e32    v%d, v76, v%d\n"
                    "  s_cmp_ge_u32      s30, 4\n"
                    "  s_cbranch_scc0    .Lmmidt8r4_%s_r%db%d\n"
                    "  v_fmac_f32_e32    v%d, v75, v%d\n"
                    "  v_fmac_f32_e32    v%d, v76, v%d\n"
                    ".Lmmidt8r4_%s_r%db%d:\n",
                    vqs, b * 8, vqs, b * 8 + 4,
                    acc + 0, 24 + b, acc + 0, 28 + b, tag, r, b,
                    acc + 1, 32 + b, acc + 1, 36 + b, tag, r, b,
                    acc + 2, 40 + b, acc + 2, 44 + b, tag, r, b,
                    acc + 3, 48 + b, acc + 3, 52 + b, tag, r, b);
                s += buf;
            }
        }
    };
    emit_q4_r4("q4a", 56, 60, hsA, hsB, true, false);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r4_q4_last_b
)ASM";
    emit_q4_r4("q4b", 60, 56, hsB, hsA, true, false);
    s += R"ASM(  s_branch          .Lmmidt8r4_q4_pipe
.Lmmidt8r4_q4_last_a:
)ASM";
    emit_q4_r4("q4la", 56, 60, hsA, hsB, false, false);
    s += R"ASM(  s_branch          .Lmmidt8r4_reduce
.Lmmidt8r4_q4_last_b:
)ASM";
    emit_q4_r4("q4lb", 60, 56, hsB, hsA, false, false);
    s += R"ASM(  s_branch          .Lmmidt8r4_reduce

.Lmmidt8r4_q4c1_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r4_q4c1_last_a
)ASM";
    emit_q4_r4("q4c1a", 56, 60, hsA, hsB, true, true);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmidt8r4_q4c1_last_b
)ASM";
    emit_q4_r4("q4c1b", 60, 56, hsB, hsA, true, true);
    s += R"ASM(  s_branch          .Lmmidt8r4_q4c1_pipe
.Lmmidt8r4_q4c1_last_a:
)ASM";
    emit_q4_r4("q4c1la", 56, 60, hsA, hsB, false, true);
    s += R"ASM(  s_branch          .Lmmidt8r4_reduce
.Lmmidt8r4_q4c1_last_b:
)ASM";
    emit_q4_r4("q4c1lb", 60, 56, hsB, hsA, false, true);

    s += ".Lmmidt8r4_reduce:\n";
    static const char * kSwT8r4[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int j = 0; j < 4; ++j) {
        if (j > 0) {
            char gbuf[128];
            std::snprintf(gbuf, sizeof(gbuf),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidt8r4_red_done\n", j);
            s += gbuf;
        }
        for (int step = 0; step < 5; ++step) {
            char sbuf[1024];
            std::snprintf(sbuf, sizeof(sbuf),
                "  ds_swizzle_b32 v71, v%d offset:%s\n"
                "  ds_swizzle_b32 v72, v%d offset:%s\n"
                "  ds_swizzle_b32 v73, v%d offset:%s\n"
                "  ds_swizzle_b32 v74, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v71\n"
                "  v_add_f32_e32 v%d, v%d, v72\n"
                "  v_add_f32_e32 v%d, v%d, v73\n"
                "  v_add_f32_e32 v%d, v%d, v74\n",
                1 + j, kSwT8r4[step], 5 + j, kSwT8r4[step],
                9 + j, kSwT8r4[step], 13 + j, kSwT8r4[step],
                1 + j, 1 + j, 5 + j, 5 + j,
                9 + j, 9 + j, 13 + j, 13 + j);
            s += sbuf;
        }
    }
    s += R"ASM(.Lmmidt8r4_red_done:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidt8r4_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v21, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidt8r4_store
  v_mov_b32_e32 v71, 0
  v_mov_b32_e32 v72, 0
  v_mov_b32_e32 v73, 0
  v_mov_b32_e32 v74, 0
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidt8r4_bf16
  global_load_b32 v71, v21, s[48:49]
  s_cmp_ge_u32 s25, 2
  s_cbranch_scc0 .Lmmidt8r4_bwait
  global_load_b32 v72, v21, s[48:49] offset:4
  s_cmp_ge_u32 s25, 3
  s_cbranch_scc0 .Lmmidt8r4_bwait
  global_load_b32 v73, v21, s[48:49] offset:8
  s_cmp_ge_u32 s25, 4
  s_cbranch_scc0 .Lmmidt8r4_bwait
  global_load_b32 v74, v21, s[48:49] offset:12
  s_branch .Lmmidt8r4_bwait
.Lmmidt8r4_bf16:
  global_load_u16 v71, v21, s[48:49]
  s_cmp_ge_u32 s25, 2
  s_cbranch_scc0 .Lmmidt8r4_bf16w
  global_load_u16 v72, v21, s[48:49] offset:2
  s_cmp_ge_u32 s25, 3
  s_cbranch_scc0 .Lmmidt8r4_bf16w
  global_load_u16 v73, v21, s[48:49] offset:4
  s_cmp_ge_u32 s25, 4
  s_cbranch_scc0 .Lmmidt8r4_bf16w
  global_load_u16 v74, v21, s[48:49] offset:6
.Lmmidt8r4_bf16w:
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v71, v71
  v_cvt_f32_f16_e32 v72, v72
  v_cvt_f32_f16_e32 v73, v73
  v_cvt_f32_f16_e32 v74, v74
  s_branch .Lmmidt8r4_badd
.Lmmidt8r4_bwait:
  s_waitcnt vmcnt(0)
.Lmmidt8r4_badd:
)ASM";
    for (int j = 0; j < 4; ++j) {
        char ab[256];
        std::snprintf(ab, sizeof(ab),
            "  v_add_f32_e32 v%d, v%d, v71\n"
            "  v_add_f32_e32 v%d, v%d, v72\n"
            "  v_add_f32_e32 v%d, v%d, v73\n"
            "  v_add_f32_e32 v%d, v%d, v74\n",
            1 + j, 1 + j, 5 + j, 5 + j, 9 + j, 9 + j, 13 + j, 13 + j);
        s += ab;
    }
    s += ".Lmmidt8r4_store:\n";
    for (int j = 0; j < 4; ++j) {
        char sb[1024];
        if (j > 0) {
            std::snprintf(sb, sizeof(sb),
                "  s_cmp_gt_u32 s30, %d\n"
                "  s_cbranch_scc0 .Lmmidt8r4_exit\n", j);
            s += sb;
        }
        std::snprintf(sb, sizeof(sb),
            "  s_and_b32  s32, s%d, 0xff\n"
            "  s_lshr_b32 s33, s%d, 8\n"
            "  s_mul_i32  s32, s32, s26\n"
            "  s_mul_i32  s33, s33, s27\n"
            "  s_add_u32  s32, s32, s33\n"
            "  v_mov_b32_e32 v21, s32\n"
            "  global_store_b32 v21, v%d, s[14:15]\n"
            "  s_cmp_ge_u32 s25, 2\n"
            "  s_cbranch_scc0 .Lmmidt8r4_st%d\n"
            "  global_store_b32 v21, v%d, s[14:15] offset:4\n"
            "  s_cmp_ge_u32 s25, 3\n"
            "  s_cbranch_scc0 .Lmmidt8r4_st%d\n"
            "  global_store_b32 v21, v%d, s[14:15] offset:8\n"
            "  s_cmp_ge_u32 s25, 4\n"
            "  s_cbranch_scc0 .Lmmidt8r4_st%d\n"
            "  global_store_b32 v21, v%d, s[14:15] offset:12\n"
            ".Lmmidt8r4_st%d:\n",
            64 + j, 64 + j,
            1 + j, j, 5 + j, j, 9 + j, j, 13 + j, j);
        s += sb;
    }
    s += R"ASM(  s_branch .Lmmidt8r4_exit

.Lmmidt8r4_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidt8r4_exit
  s_sub_u32     s25, s17, s28
  s_mov_b32     s44, 0
  s_branch      .Lmmidt8r4_store

.Lmmidt8r4_exit:
  s_endpgm
.end_kernel
)ASM";
}

// ============================================================================
// emit_mul_mat_w32_q6_K_r4_body: Zero-LDS WG=128 (4 waves x 4 rows = 16 rows/WG)
// Exact M==3 or M==4 branchless Q6_K matmul (50% fewer x loads & WGs than r2).
// ============================================================================
inline void emit_mul_mat_w32_q6_K_r4_body(std::string & s, const std::string & pfx, int fixed_m) {
    const int off_base = 1 + 4 * fixed_m;        // 13 (m=3) or 17 (m=4)
    const int w_base   = off_base + 9;           // 22 (m=3) or 26 (m=4)
    const int x_base   = w_base + 12;            // 34 (m=3) or 38 (m=4)
    const int t_base   = x_base + 8 * fixed_m;   // 58 (m=3) or 70 (m=4)
    s += "  s_sub_u32    s24, s17, 1\n"
         "  s_add_u32    s25, s28, 1\n"
         "  s_min_u32    s25, s25, s24\n"
         "  s_mul_i32    s32, s25, s20\n"
         "  s_mul_hi_u32 s33, s25, s20\n"
         "  s_add_u32    s34, s8,  s32\n"
         "  s_addc_u32   s35, s9,  s33\n"
         "  s_add_u32    s25, s28, 2\n"
         "  s_min_u32    s25, s25, s24\n"
         "  s_mul_i32    s32, s25, s20\n"
         "  s_mul_hi_u32 s33, s25, s20\n"
         "  s_add_u32    s36, s8,  s32\n"
         "  s_addc_u32   s37, s9,  s33\n"
         "  s_add_u32    s25, s28, 3\n"
         "  s_min_u32    s25, s25, s24\n"
         "  s_mul_i32    s32, s25, s20\n"
         "  s_mul_hi_u32 s33, s25, s20\n"
         "  s_add_u32    s38, s8,  s32\n"
         "  s_addc_u32   s39, s9,  s33\n"
         "  s_mul_i32    s32, s28, s20\n"
         "  s_mul_hi_u32 s33, s28, s20\n"
         "  s_add_u32    s8,  s8,  s32\n"
         "  s_addc_u32   s9,  s9,  s33\n"
         "  s_add_u32    s46, s10, s21\n"
         "  s_addc_u32   s47, s11, 0\n"
         "  s_add_u32    s48, s46, s21\n"
         "  s_addc_u32   s49, s47, 0\n";
    if (fixed_m >= 4) {
        s += "  s_add_u32    s50, s48, s21\n"
             "  s_addc_u32   s51, s49, 0\n";
    }
    for (int i = 1; i <= 4 * fixed_m; ++i) {
        char zb[32];
        std::snprintf(zb, sizeof(zb), "  v_mov_b32_e32 v%d, 0\n", i);
        s += zb;
    }
    {
        char ibuf[2048];
        std::snprintf(ibuf, sizeof(ibuf),
            "  v_lshrrev_b32_e32 v%d, 4,   v0\n"
            "  v_bfe_u32         v%d, v0,  3, 1\n"
            "  v_and_b32_e32     v%d, 7,   v0\n"
            "  v_lshlrev_b32_e32 v%d, 2,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 7,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 5,   v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_lshlrev_b32_e32 v%d, 2,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 2,   v0\n"
            "  v_lshlrev_b32_e32 v%d, 5,   v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_add_nc_u32_e32  v%d, 128, v%d\n"
            "  v_min_u32_e32     v%d, 8,   v0\n"
            "  v_lshlrev_b32_e32 v%d, 1,   v%d\n"
            "  v_add_nc_u32_e32  v%d, 192, v%d\n"
            "  v_lshlrev_b32_e32 v%d, 2,   v%d\n"
            "  v_add_nc_u32_e32  v%d, v%d, v%d\n"
            "  v_add_nc_u32_e32  v%d, 2,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 2,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 2,   v%d\n"
            "  v_lshrrev_b32_e32 v%d, 4,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 3,   v%d\n"
            "  v_lshlrev_b32_e32 v%d, 1,   v%d\n"
            "  v_add_nc_u32_e32  v%d, 4,   v%d\n"
            "  s_mov_b32         s25, 0\n",
            t_base + 0, t_base + 1, t_base + 2, t_base + 2, t_base + 2,
            off_base + 0, t_base + 0, t_base + 3, t_base + 1,
            off_base + 0, off_base + 0, t_base + 3,
            off_base + 0, off_base + 0, t_base + 2,
            off_base + 0, off_base + 0,
            off_base + 1,
            off_base + 2, t_base + 0, off_base + 2, off_base + 2, t_base + 2,
            off_base + 2, off_base + 2,
            off_base + 3, off_base + 3, off_base + 3, off_base + 3, off_base + 3,
            off_base + 4, t_base + 0, off_base + 4, off_base + 4, t_base + 1,
            off_base + 5, off_base + 4,
            off_base + 4, off_base + 4, off_base + 5, off_base + 5,
            off_base + 6, t_base + 2, off_base + 6, off_base + 6,
            off_base + 7, t_base + 1, off_base + 8, off_base + 7);
        s += ibuf;
    }
    s += pfx + "lp:\n"
         "  s_cmp_lt_u32      s25, s16\n"
         "  s_cbranch_scc0    " + pfx + "red\n";
    {
        static const int x_sreg[4] = { 10, 46, 48, 50 };
        for (int m = 0; m < fixed_m; ++m) {
            char xb[256];
            std::snprintf(xb, sizeof(xb),
                "  global_load_b128  v[%d:%d], v%d, s[%d:%d]\n"
                "  global_load_b128  v[%d:%d], v%d, s[%d:%d] offset:256\n",
                x_base + m * 8 + 0, x_base + m * 8 + 3, off_base + 0, x_sreg[m], x_sreg[m] + 1,
                x_base + m * 8 + 4, x_base + m * 8 + 7, off_base + 0, x_sreg[m], x_sreg[m] + 1);
            s += xb;
        }
        char wb[1024];
        std::snprintf(wb, sizeof(wb),
            "  v_add_nc_u32_e32  v%d, 1024, v%d\n"
            "  global_load_u16   v%d, v%d, s[8:9]\n"
            "  global_load_b32   v%d, v%d, s[8:9]\n"
            "  global_load_b32   v%d, v%d, s[8:9]\n"
            "  global_load_u16   v%d, v%d, s[34:35]\n"
            "  global_load_b32   v%d, v%d, s[34:35]\n"
            "  global_load_b32   v%d, v%d, s[34:35]\n"
            "  global_load_u16   v%d, v%d, s[36:37]\n"
            "  global_load_b32   v%d, v%d, s[36:37]\n"
            "  global_load_b32   v%d, v%d, s[36:37]\n"
            "  global_load_u16   v%d, v%d, s[38:39]\n"
            "  global_load_b32   v%d, v%d, s[38:39]\n"
            "  global_load_b32   v%d, v%d, s[38:39]\n"
            "  v_add_nc_u32_e32  v%d, 210, v%d\n"
            "  v_add_nc_u32_e32  v%d, 210, v%d\n"
            "  v_add_nc_u32_e32  v%d, 210, v%d\n"
            "  s_add_u32         s25, s25, 1\n",
            off_base + 0, off_base + 0,
            w_base + 0, off_base + 3, w_base + 1, off_base + 1, w_base + 2, off_base + 2,
            w_base + 3, off_base + 3, w_base + 4, off_base + 1, w_base + 5, off_base + 2,
            w_base + 6, off_base + 3, w_base + 7, off_base + 1, w_base + 8, off_base + 2,
            w_base + 9, off_base + 3, w_base + 10, off_base + 1, w_base + 11, off_base + 2,
            off_base + 1, off_base + 1, off_base + 2, off_base + 2, off_base + 3, off_base + 3);
        s += wb;
    }
    for (int r = 0; r < 4; ++r) {
        const int vhdr = w_base + r * 3;
        const int vql  = vhdr + 1;
        const int vqh  = vhdr + 2;
        const int acc  = 1 + r * fixed_m;
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_readlane_b32    s54, v%d, 8\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  ds_bpermute_b32   v%d, v%d, v%d\n"
            "  v_cvt_f32_f16_e32 v%d, s54\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_bfe_i32         v%d, v%d, v%d, 8\n"
            "  v_bfe_i32         v%d, v%d, v%d, 8\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_cvt_f32_i32_e32 v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_mul_f32_e32     v%d, v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, v%d, v%d\n"
            "  v_lshrrev_b32_e32 v%d, v%d, v%d\n",
            9 - r * 3, vhdr,
            t_base + 0, off_base + 4, vhdr,
            t_base + 1, off_base + 5, vhdr,
            t_base + 2,
            t_base + 0, t_base + 0, off_base + 6,
            t_base + 1, t_base + 1, off_base + 6,
            t_base + 0, t_base + 0,
            t_base + 1, t_base + 1,
            t_base + 0, t_base + 2, t_base + 0,
            t_base + 1, t_base + 2, t_base + 1,
            t_base + 4, off_base + 8, vqh,
            t_base + 3, off_base + 7, vqh);
        s += buf;
        for (int b = 0; b < 4; ++b) {
            std::snprintf(buf, sizeof(buf),
                "  v_bfe_u32         v%d, v%d, %d, 4\n"
                "  v_bfe_u32         v%d, v%d, %d, 2\n"
                "  v_lshl_or_b32     v%d, v%d, 4, v%d\n"
                "  v_add_nc_u32_e32  v%d, -32, v%d\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n"
                "  v_bfe_u32         v%d, v%d, %d, 4\n"
                "  v_bfe_u32         v%d, v%d, %d, 2\n"
                "  v_lshl_or_b32     v%d, v%d, 4, v%d\n"
                "  v_add_nc_u32_e32  v%d, -32, v%d\n"
                "  v_cvt_f32_i32_e32 v%d, v%d\n"
                "  v_mul_f32_e32     v%d, v%d, v%d\n",
                t_base + 5, vql, b * 8,
                t_base + 7, t_base + 3, b * 8,
                t_base + 5, t_base + 7, t_base + 5,
                t_base + 5, t_base + 5,
                t_base + 5, t_base + 5,
                t_base + 5, t_base + 0, t_base + 5,
                t_base + 6, vql, b * 8 + 4,
                t_base + 7, t_base + 4, b * 8,
                t_base + 6, t_base + 7, t_base + 6,
                t_base + 6, t_base + 6,
                t_base + 6, t_base + 6,
                t_base + 6, t_base + 1, t_base + 6);
            s += buf;
            for (int m = 0; m < fixed_m; ++m) {
                char fb[128];
                std::snprintf(fb, sizeof(fb),
                    "  v_fmac_f32_e32    v%d, v%d, v%d\n"
                    "  v_fmac_f32_e32    v%d, v%d, v%d\n",
                    acc + m, t_base + 5, x_base + m * 8 + b,
                    acc + m, t_base + 6, x_base + m * 8 + 4 + b);
                s += fb;
            }
        }
    }
    s += "  s_branch " + pfx + "lp\n" + pfx + "red:\n";
    static const char * kSwQ6r4[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int m = 0; m < fixed_m; ++m) {
        for (int st = 0; st < 5; ++st) {
            char sw[512];
            std::snprintf(sw, sizeof(sw),
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  ds_swizzle_b32 v%d, v%d offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n"
                "  v_add_f32_e32 v%d, v%d, v%d\n",
                t_base + 0, 1 + m, kSwQ6r4[st],
                t_base + 1, 1 + fixed_m + m, kSwQ6r4[st],
                t_base + 2, 1 + 2 * fixed_m + m, kSwQ6r4[st],
                t_base + 3, 1 + 3 * fixed_m + m, kSwQ6r4[st],
                1 + m, 1 + m, t_base + 0,
                1 + fixed_m + m, 1 + fixed_m + m, t_base + 1,
                1 + 2 * fixed_m + m, 1 + 2 * fixed_m + m, t_base + 2,
                1 + 3 * fixed_m + m, 1 + 3 * fixed_m + m, t_base + 3);
            s += sw;
        }
    }
    {
        char eb[256];
        std::snprintf(eb, sizeof(eb),
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s24, vcc_lo\n"
            "  s_cbranch_execz %sexit\n"
            "  s_sub_u32     s25, s17, s28\n"
            "  v_mov_b32_e32 v%d, 0\n",
            pfx.c_str(), t_base + 0);
        s += eb;
    }
    for (int m = 0; m < fixed_m; ++m) {
        char st[512];
        std::snprintf(st, sizeof(st),
            "  global_store_b32 v%d, v%d, s[30:31]\n"
            "  s_cmp_ge_u32 s25, 2\n"
            "  s_cbranch_scc0 %sst%d\n"
            "  global_store_b32 v%d, v%d, s[30:31] offset:4\n"
            "  s_cmp_ge_u32 s25, 3\n"
            "  s_cbranch_scc0 %sst%d\n"
            "  global_store_b32 v%d, v%d, s[30:31] offset:8\n"
            "  s_cmp_ge_u32 s25, 4\n"
            "  s_cbranch_scc0 %sst%d\n"
            "  global_store_b32 v%d, v%d, s[30:31] offset:12\n"
            "%sst%d:\n"
            "  s_add_u32  s30, s30, s22\n"
            "  s_addc_u32 s31, s31, 0\n",
            t_base + 0, 1 + m, pfx.c_str(), m,
            t_base + 0, 1 + fixed_m + m, pfx.c_str(), m,
            t_base + 0, 1 + 2 * fixed_m + m, pfx.c_str(), m,
            t_base + 0, 1 + 3 * fixed_m + m, pfx.c_str(), m);
        s += st;
    }
    s += pfx + "exit:\n  s_endpgm\n.end_kernel\n";
}

inline void append_mul_mat_w32_q6_K_r4_m(std::string & s, const char * kname, const char * pfx, int fixed_m) {
    char hdr[1536];
    std::snprintf(hdr, sizeof(hdr),
        "\n.kernel %s\n"
        "  .workgroup_id x y z\n"
        "  .vgprs %d\n"
        "  .sgprs 64\n"
        "  .lds 0\n"
        "  .kernarg_size 64\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 64\n\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x0\n"
        "  s_load_b64  s[14:15], s[0:1], 0x10\n"
        "  s_load_b64  s[16:17], s[0:1], 0x18\n"
        "  s_load_b128 s[20:23], s[0:1], 0x20\n"
        "  s_load_b128 s[40:43], s[0:1], 0x30\n"
        "  v_lshrrev_b32_e32 v1, 5, v0\n"
        "  v_and_b32_e32     v0, 31, v0\n"
        "  v_readfirstlane_b32 s29, v1\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_cmp_eq_u32 s4, 0\n"
        "  s_cbranch_scc1 %sno_z\n"
        "  s_mul_i32    s32, s4, s41\n"
        "  s_mul_hi_u32 s33, s4, s41\n"
        "  s_add_u32    s10, s10, s32\n"
        "  s_addc_u32   s11, s11, s33\n"
        "  s_mul_i32    s32, s4, s42\n"
        "  s_mul_hi_u32 s33, s4, s42\n"
        "  s_add_u32    s14, s14, s32\n"
        "  s_addc_u32   s15, s15, s33\n"
        "  s_mov_b32    s44, s4\n"
        "  s_cmp_le_u32 s43, 1\n"
        "  s_cbranch_scc1 %sz_done\n"
        "  s_mov_b32    s44, 0\n"
        "  s_mov_b32    s45, s4\n"
        "%sz_div:\n"
        "  s_cmp_ge_u32 s45, s43\n"
        "  s_cbranch_scc0 %sz_done\n"
        "  s_sub_u32    s45, s45, s43\n"
        "  s_add_u32    s44, s44, 1\n"
        "  s_branch %sz_div\n"
        "%sz_done:\n"
        "  s_mul_i32    s32, s44, s40\n"
        "  s_mul_hi_u32 s33, s44, s40\n"
        "  s_add_u32    s8,  s8,  s32\n"
        "  s_addc_u32   s9,  s9,  s33\n"
        "%sno_z:\n"
        "  s_lshl_b32   s28, s2,  4\n"
        "  s_lshl_b32   s29, s29, 2\n"
        "  s_add_u32    s28, s28, s29\n"
        "  s_cmp_ge_u32 s28, s17\n"
        "  s_cbranch_scc1 %sexit\n"
        "  s_lshl_b32   s32, s28, 2\n"
        "  s_lshr_b32   s33, s28, 30\n"
        "  s_add_u32    s30, s14, s32\n"
        "  s_addc_u32   s31, s15, s33\n",
        kname, fixed_m == 3 ? 72 : 80,
        pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx);
    s += hdr;
    emit_mul_mat_w32_q6_K_r4_body(s, pfx, fixed_m);
}

inline void append_mul_mat_qkv3_q6_K_r4_m(std::string & s, const char * kname, const char * pfx, int fixed_m) {
    char hdr[1536];
    std::snprintf(hdr, sizeof(hdr),
        "\n.kernel %s\n"
        "  .workgroup_id x\n"
        "  .vgprs %d\n"
        "  .sgprs 64\n"
        "  .lds 0\n"
        "  .kernarg_size 80\n"
        "  .max_workgroup_size 128\n"
        "  .arg by_value 0 80\n\n"
        "  s_load_b128 s[4:7],   s[0:1], 0x0\n"
        "  s_load_b128 s[8:11],  s[0:1], 0x10\n"
        "  s_load_b128 s[12:15], s[0:1], 0x20\n"
        "  s_load_b128 s[16:19], s[0:1], 0x30\n"
        "  s_load_b128 s[20:23], s[0:1], 0x40\n"
        "  v_lshrrev_b32_e32 v1, 5, v0\n"
        "  v_and_b32_e32     v0, 31, v0\n"
        "  v_readfirstlane_b32 s29, v1\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  s_add_u32  s24, s19, 15\n"
        "  s_lshr_b32 s24, s24, 4\n"
        "  s_add_u32  s25, s20, 15\n"
        "  s_lshr_b32 s25, s25, 4\n"
        "  s_add_u32  s25, s24, s25\n"
        "  s_cmp_lt_u32 s2, s24\n"
        "  s_cbranch_scc1 %ssel0\n"
        "  s_cmp_lt_u32 s2, s25\n"
        "  s_cbranch_scc1 %ssel1\n"
        "  s_mov_b64  s[30:31], s[16:17]\n"
        "  s_mov_b32  s17,      s21\n"
        "  s_sub_u32  s28,      s2, s25\n"
        "  s_branch   %sgo\n"
        "%ssel0:\n"
        "  s_mov_b64  s[8:9],   s[4:5]\n"
        "  s_mov_b64  s[30:31], s[12:13]\n"
        "  s_mov_b32  s17,      s19\n"
        "  s_mov_b32  s28,      s2\n"
        "  s_branch   %sgo\n"
        "%ssel1:\n"
        "  s_mov_b64  s[8:9],   s[6:7]\n"
        "  s_mov_b64  s[30:31], s[14:15]\n"
        "  s_mov_b32  s17,      s20\n"
        "  s_sub_u32  s28,      s2, s24\n"
        "%sgo:\n"
        "  s_mov_b32  s16, s18\n"
        "  s_mov_b32  s20, s22\n"
        "  s_lshl_b32 s21, s16, 10\n"
        "  s_lshl_b32 s22, s17, 2\n"
        "  s_lshl_b32 s28, s28, 4\n"
        "  s_lshl_b32 s29, s29, 2\n"
        "  s_add_u32  s28, s28, s29\n"
        "  s_cmp_ge_u32 s28, s17\n"
        "  s_cbranch_scc1 %sexit\n"
        "  s_lshl_b32 s32, s28, 2\n"
        "  s_lshr_b32 s33, s28, 30\n"
        "  s_add_u32  s30, s30, s32\n"
        "  s_addc_u32 s31, s31, s33\n",
        kname, fixed_m == 3 ? 72 : 80,
        pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx);
    s += hdr;
    emit_mul_mat_w32_q6_K_r4_body(s, pfx, fixed_m);
}


inline void emit_mul_mat_w32_q4_K_r2_body(std::string & s, const std::string & pfx, bool is_glu = false) {
    s += R"ASM(  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0

  v_lshrrev_b32_e32 v27, 3,  v0
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26
  v_and_b32_e32     v7,  7,  v0
  v_lshlrev_b32_e32 v7,  2,  v7
  v_lshlrev_b32_e32 v5,  6,  v27
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5
  v_lshlrev_b32_e32 v8,  2,  v0
  v_add_nc_u32_e32  v8,  16, v8
  s_mov_b32         s26, 0

  s_cmp_eq_u32      s16, 0
  s_cbranch_scc1    )ASM" + pfx + R"ASM(reduce
  s_load_b128       s[36:39], s[8:9],   s26
  s_load_b128       s[40:43], s[10:11], s26
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[34:35] offset:128
  global_load_b32   v20, v8, s[8:9]
  global_load_b32   v21, v8, s[10:11]
  s_add_u32         s26, s26,  144
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_mov_b32         s25, 1
)ASM" + pfx + R"ASM(pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    )ASM" + pfx + R"ASM(last_a
  s_load_b128       s[44:47], s[8:9],   s26
  s_load_b128       s[48:51], s[10:11], s26
  global_load_b128  v[32:35], v5, s[34:35]
  global_load_b128  v[36:39], v5, s[34:35] offset:128
  global_load_b32   v22, v8, s[8:9]
  global_load_b32   v23, v8, s[10:11]
  s_add_u32         s26, s26,  144
  v_add_nc_u32_e32  v8,  144,  v8
  v_add_nc_u32_e32  v5,  1024, v5
  s_add_u32         s25, s25,  1
)ASM";
    auto emit_q4_blk = [&](int vx_lo, int vx_hi, int w_x, int w_lgkm,
                           int s_h0, int v_q0, int w_r0,
                           int s_h1, int v_q1, int w_r1) {
        char xb[512];
        std::snprintf(xb, sizeof(xb),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_add_f32_e32 v3,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v3,  v3,  v28\n"
            "  v_add_f32_e32 v4,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v4,  v4,  v28\n"
            "  s_waitcnt lgkmcnt(%d)\n",
            w_x, vx_lo, vx_lo+1, vx_lo+2, vx_lo+3,
            vx_hi, vx_hi+1, vx_hi+2, vx_hi+3, w_lgkm);
        s += xb;
        const int hs_arr[2] = { s_h0, s_h1 };
        const int vq_arr[2] = { v_q0, v_q1 };
        const int wm_arr[2] = { w_r0, w_r1 };
        for (int r = 0; r < 2; ++r) {
            int hs = hs_arr[r], vq = vq_arr[r];
            char rb[4096];
            std::snprintf(rb, sizeof(rb),
                "  s_waitcnt vmcnt(%d)\n"
                "  v_mov_b32_e32     v40, s%d\n"
                "  v_lshrrev_b32_e32 v41, 16,     v40\n"
                "  v_and_b32_e32     v40, 0xffff, v40\n"
                "  v_cvt_f32_f16_e32 v40, v40\n"
                "  v_cvt_f32_f16_e32 v41, v41\n"
                "  v_mov_b32_e32     v28, s%d\n"
                "  v_mov_b32_e32     v29, s%d\n"
                "  v_mov_b32_e32     v30, s%d\n"
                "  v_lshrrev_b32_e32 v28, v26, v28\n"
                "  v_lshrrev_b32_e32 v29, v26, v29\n"
                "  v_lshrrev_b32_e32 v30, v26, v30\n"
                "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
                "  v_and_b32_e32     v42, 63, v28\n"
                "  v_and_b32_e32     v43, 63, v29\n"
                "  v_bfe_u32         v44, v28, 8, 6\n"
                "  v_bfe_u32         v45, v29, 8, 6\n"
                "  v_and_b32_e32     v46, 15, v30\n"
                "  v_lshrrev_b32_e32 v47, 2,  v28\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v42, v46, v42, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 4, 4\n"
                "  v_lshrrev_b32_e32 v47, 2,  v29\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v43, v46, v43, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 8, 4\n"
                "  v_lshrrev_b32_e32 v47, 10, v28\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v44, v46, v44, vcc_lo\n"
                "  v_bfe_u32         v46, v30, 12, 4\n"
                "  v_lshrrev_b32_e32 v47, 10, v29\n"
                "  v_and_b32_e32     v47, 48, v47\n"
                "  v_or_b32_e32      v46, v46, v47\n"
                "  v_cndmask_b32_e32 v45, v46, v45, vcc_lo\n"
                "  v_cvt_f32_u32_e32 v42, v42\n"
                "  v_cvt_f32_u32_e32 v43, v43\n"
                "  v_cvt_f32_u32_e32 v44, v44\n"
                "  v_cvt_f32_u32_e32 v45, v45\n"
                "  v_mul_f32_e32     v42, v40, v42\n"
                "  v_mul_f32_e32     v43, v41, v43\n"
                "  v_mul_f32_e32     v44, v40, v44\n"
                "  v_mul_f32_e32     v45, v41, v45\n"
                "  v_and_b32_e32     v46, 15, v%d\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_mul_f32_e32     v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 8,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 16, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 24, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v28, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 4,  4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_mul_f32_e32     v29, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 12, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_bfe_u32         v46, v%d, 20, 4\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_lshrrev_b32_e32 v46, 28,  v%d\n"
                "  v_cvt_f32_u32_e32 v46, v46\n"
                "  v_fmac_f32_e32    v29, v46, v%d\n"
                "  v_fmac_f32_e32    v%d, v42, v28\n"
                "  v_fmac_f32_e32    v%d, v44, v29\n"
                "  v_mul_f32_e32     v46, v43, v3\n"
                "  v_fmac_f32_e32    v46, v45, v4\n"
                "  v_sub_f32_e32     v%d, v%d, v46\n",
                wm_arr[r], hs, hs+1, hs+2, hs+3,
                vq, vx_lo, vq, vx_lo+1, vq, vx_lo+2, vq, vx_lo+3,
                vq, vx_hi, vq, vx_hi+1, vq, vx_hi+2, vq, vx_hi+3,
                r+1, r+1, r+1, r+1);
            s += rb;
        }
    };
    emit_q4_blk(12, 16, 6, 2, 36, 20, 5, 40, 21, 4);
    s += "  s_cmp_lt_u32      s25, s16\n"
         "  s_cbranch_scc0    " + pfx + "last_b\n"
         "  s_load_b128       s[36:39], s[8:9],   s26\n"
         "  s_load_b128       s[40:43], s[10:11], s26\n"
         "  global_load_b128  v[12:15], v5, s[34:35]\n"
         "  global_load_b128  v[16:19], v5, s[34:35] offset:128\n"
         "  global_load_b32   v20, v8, s[8:9]\n"
         "  global_load_b32   v21, v8, s[10:11]\n"
         "  s_add_u32         s26, s26,  144\n"
         "  v_add_nc_u32_e32  v8,  144,  v8\n"
         "  v_add_nc_u32_e32  v5,  1024, v5\n"
         "  s_add_u32         s25, s25,  1\n";
    emit_q4_blk(32, 36, 6, 2, 44, 22, 5, 48, 23, 4);
    s += "  s_branch          " + pfx + "pipe\n"
         + pfx + "last_a:\n";
    emit_q4_blk(12, 16, 2, 0, 36, 20, 1, 40, 21, 0);
    s += "  s_branch          " + pfx + "reduce\n"
         + pfx + "last_b:\n";
    emit_q4_blk(32, 36, 2, 0, 44, 22, 1, 48, 23, 0);
    s += pfx + "reduce:\n";
    static const char * kSw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  ds_swizzle_b32 v28, v1 offset:%s\n"
            "  ds_swizzle_b32 v29, v2 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v28\n"
            "  v_add_f32_e32 v2, v2, v29\n",
            kSw[st], kSw[st]);
        s += sb;
    }
    s += "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
         "  s_and_saveexec_b32 s24, vcc_lo\n"
         "  s_cbranch_execz " + pfx + "exit\n"
         "  v_mov_b32_e32 v28, 0\n";
    if (is_glu) {
        s += "  v_mul_f32_e32 v29, 0xbfb8aa3b, v1\n"
             "  v_exp_f32_e32 v29, v29\n"
             "  v_add_f32_e32 v29, 0x3f800000, v29\n"
             "  v_rcp_f32_e32 v29, v29\n"
             "  v_mul_f32_e32 v1,  v1, v29\n"
             "  v_mul_f32_e32 v1,  v1, v2\n"
             "  global_store_b32 v28, v1, s[30:31]\n";
    } else {
        s += "  s_sub_u32 s25, s17, s28\n"
             "  global_store_b32 v28, v1, s[30:31]\n"
             "  s_cmp_lt_u32 s25, 2\n"
             "  s_cbranch_scc1 " + pfx + "exit\n"
             "  global_store_b32 v28, v2, s[30:31] offset:4\n";
    }
    s += pfx + "exit:\n"
         "  s_endpgm\n"
         ".end_kernel\n";
}

inline void append_mul_mat_w32_q4_K_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q4_K_r2
  .workgroup_id x y z
  .vgprs 48
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  s_load_b128 s[40:43], s[0:1], 0x30
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmq4r2_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmq4r2_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmq4r2_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmq4r2_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmq4r2_zdiv
.Lmmq4r2_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmq4r2_noz:

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq4r2_exit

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
    emit_mul_mat_w32_q4_K_r2_body(s, ".Lmmq4r2_", false);
}

inline void append_mul_mat_qkv3_q4_K_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv3_q4_K_r2
  .workgroup_id x
  .vgprs 48
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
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
  s_cbranch_scc1 .Lmmqkv3q4_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lmmqkv3q4_sel1
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s21
  s_sub_u32  s28,      s2, s25
  s_branch   .Lmmqkv3q4_go
.Lmmqkv3q4_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[12:13]
  s_mov_b32  s17,      s19
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv3q4_go
.Lmmqkv3q4_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s20
  s_sub_u32  s28,      s2, s24

.Lmmqkv3q4_go:
  s_mov_b32    s16, s18
  s_mov_b32    s20, s22
  s_lshl_b32   s28, s28, 3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv3q4_exit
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
    emit_mul_mat_w32_q4_K_r2_body(s, ".Lmmqkv3q4_", false);
}

inline void append_mul_mat_glu_q4_K(std::string & s) {
    s += R"ASM(
.kernel mul_mat_glu_q4_K
  .workgroup_id x y
  .vgprs 48
  .sgprs 64
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 128
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmgluq4_exit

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
    emit_mul_mat_w32_q4_K_r2_body(s, ".Lmmgluq4_", true);
}

inline void append_mul_mat_vec1_q4_K(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_q4_K
  .workgroup_id x y z
  .vgprs 48
  .sgprs 64
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  s_load_b128 s[40:43], s[0:1], 0x30
  v_lshrrev_b32_e32 v2, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmv1q4_exit

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmv1q4_noz
  s_mul_i32    s32, s4, s41
  s_mul_hi_u32 s33, s4, s41
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
  s_mul_i32    s32, s4, s42
  s_mul_hi_u32 s33, s4, s42
  s_add_u32    s14, s14, s32
  s_addc_u32   s15, s15, s33
  s_mov_b32    s44, s4
  s_cmp_le_u32 s43, 1
  s_cbranch_scc1 .Lmmv1q4_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmv1q4_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmv1q4_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmv1q4_zdiv
.Lmmv1q4_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmv1q4_noz:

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

  v_mov_b32_e32     v1,  0
  v_lshrrev_b32_e32 v27, 3,  v0
  v_and_b32_e32     v26, 1,  v27
  v_lshlrev_b32_e32 v26, 4,  v26
  v_and_b32_e32     v7,  7,  v0
  v_lshlrev_b32_e32 v7,  2,  v7
  v_lshlrev_b32_e32 v5,  6,  v27
  v_add_nc_u32_e32  v5,  v5, v7
  v_lshlrev_b32_e32 v5,  2,  v5
  s_lshl_b32        s32, s29, 10
  v_add_nc_u32_e32  v5,  s32, v5
  s_mul_i32         s26, s29, 144
  v_lshlrev_b32_e32 v8,  2,  v0
  v_add_nc_u32_e32  v8,  16, v8
  v_add_nc_u32_e32  v8,  s26, v8

  s_mov_b32         s25, s29
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmv1q4_reduce
  s_load_b128       s[36:39], s[8:9], s26
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[34:35] offset:128
  global_load_b32   v20, v8, s[8:9]
  s_add_u32         s26, s26,  576
  v_add_nc_u32_e32  v8,  576,  v8
  v_add_nc_u32_e32  v5,  4096, v5
  s_add_u32         s25, s25,  4
.Lmmv1q4_pipe:
  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmv1q4_last_a
  s_load_b128       s[44:47], s[8:9], s26
  global_load_b128  v[32:35], v5, s[34:35]
  global_load_b128  v[36:39], v5, s[34:35] offset:128
  global_load_b32   v22, v8, s[8:9]
  s_add_u32         s26, s26,  576
  v_add_nc_u32_e32  v8,  576,  v8
  v_add_nc_u32_e32  v5,  4096, v5
  s_add_u32         s25, s25,  4
)ASM";
    auto emit_v1_blk = [&](int vx_lo, int vx_hi, int w_x, int w_lgkm, int hs, int vq, int w_q) {
        char rb[4096];
        std::snprintf(rb, sizeof(rb),
            "  s_waitcnt vmcnt(%d)\n"
            "  v_add_f32_e32 v3,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v3,  v3,  v28\n"
            "  v_add_f32_e32 v4,  v%d, v%d\n"
            "  v_add_f32_e32 v28, v%d, v%d\n"
            "  v_add_f32_e32 v4,  v4,  v28\n"
            "  s_waitcnt lgkmcnt(%d)\n"
            "  s_waitcnt vmcnt(%d)\n"
            "  v_mov_b32_e32     v40, s%d\n"
            "  v_lshrrev_b32_e32 v41, 16,     v40\n"
            "  v_and_b32_e32     v40, 0xffff, v40\n"
            "  v_cvt_f32_f16_e32 v40, v40\n"
            "  v_cvt_f32_f16_e32 v41, v41\n"
            "  v_mov_b32_e32     v28, s%d\n"
            "  v_mov_b32_e32     v29, s%d\n"
            "  v_mov_b32_e32     v30, s%d\n"
            "  v_lshrrev_b32_e32 v28, v26, v28\n"
            "  v_lshrrev_b32_e32 v29, v26, v29\n"
            "  v_lshrrev_b32_e32 v30, v26, v30\n"
            "  v_cmp_gt_u32_e32  vcc_lo, 2, v27\n"
            "  v_and_b32_e32     v42, 63, v28\n"
            "  v_and_b32_e32     v43, 63, v29\n"
            "  v_bfe_u32         v44, v28, 8, 6\n"
            "  v_bfe_u32         v45, v29, 8, 6\n"
            "  v_and_b32_e32     v46, 15, v30\n"
            "  v_lshrrev_b32_e32 v47, 2,  v28\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v42, v46, v42, vcc_lo\n"
            "  v_bfe_u32         v46, v30, 4, 4\n"
            "  v_lshrrev_b32_e32 v47, 2,  v29\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v43, v46, v43, vcc_lo\n"
            "  v_bfe_u32         v46, v30, 8, 4\n"
            "  v_lshrrev_b32_e32 v47, 10, v28\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v44, v46, v44, vcc_lo\n"
            "  v_bfe_u32         v46, v30, 12, 4\n"
            "  v_lshrrev_b32_e32 v47, 10, v29\n"
            "  v_and_b32_e32     v47, 48, v47\n"
            "  v_or_b32_e32      v46, v46, v47\n"
            "  v_cndmask_b32_e32 v45, v46, v45, vcc_lo\n"
            "  v_cvt_f32_u32_e32 v42, v42\n"
            "  v_cvt_f32_u32_e32 v43, v43\n"
            "  v_cvt_f32_u32_e32 v44, v44\n"
            "  v_cvt_f32_u32_e32 v45, v45\n"
            "  v_mul_f32_e32     v42, v40, v42\n"
            "  v_mul_f32_e32     v43, v41, v43\n"
            "  v_mul_f32_e32     v44, v40, v44\n"
            "  v_mul_f32_e32     v45, v41, v45\n"
            "  v_and_b32_e32     v46, 15, v%d\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mul_f32_e32     v28, v46, v%d\n"
            "  v_bfe_u32         v46, v%d, 8,  4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_fmac_f32_e32    v28, v46, v%d\n"
            "  v_bfe_u32         v46, v%d, 16, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_fmac_f32_e32    v28, v46, v%d\n"
            "  v_bfe_u32         v46, v%d, 24, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_fmac_f32_e32    v28, v46, v%d\n"
            "  v_bfe_u32         v46, v%d, 4,  4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_mul_f32_e32     v29, v46, v%d\n"
            "  v_bfe_u32         v46, v%d, 12, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_fmac_f32_e32    v29, v46, v%d\n"
            "  v_bfe_u32         v46, v%d, 20, 4\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_fmac_f32_e32    v29, v46, v%d\n"
            "  v_lshrrev_b32_e32 v46, 28,  v%d\n"
            "  v_cvt_f32_u32_e32 v46, v46\n"
            "  v_fmac_f32_e32    v29, v46, v%d\n"
            "  v_fmac_f32_e32    v1,  v42, v28\n"
            "  v_fmac_f32_e32    v1,  v44, v29\n"
            "  v_mul_f32_e32     v46, v43, v3\n"
            "  v_fmac_f32_e32    v46, v45, v4\n"
            "  v_sub_f32_e32     v1,  v1,  v46\n",
            w_x, vx_lo, vx_lo+1, vx_lo+2, vx_lo+3,
            vx_hi, vx_hi+1, vx_hi+2, vx_hi+3,
            w_lgkm, w_q, hs, hs+1, hs+2, hs+3,
            vq, vx_lo, vq, vx_lo+1, vq, vx_lo+2, vq, vx_lo+3,
            vq, vx_hi, vq, vx_hi+1, vq, vx_hi+2, vq, vx_hi+3);
        s += rb;
    };
    emit_v1_blk(12, 16, 4, 1, 36, 20, 3);
    s += R"ASM(  s_cmp_lt_u32      s25, s16
  s_cbranch_scc0    .Lmmv1q4_last_b
  s_load_b128       s[36:39], s[8:9], s26
  global_load_b128  v[12:15], v5, s[34:35]
  global_load_b128  v[16:19], v5, s[34:35] offset:128
  global_load_b32   v20, v8, s[8:9]
  s_add_u32         s26, s26,  576
  v_add_nc_u32_e32  v8,  576,  v8
  v_add_nc_u32_e32  v5,  4096, v5
  s_add_u32         s25, s25,  4
)ASM";
    emit_v1_blk(32, 36, 4, 1, 44, 22, 3);
    s += R"ASM(  s_branch          .Lmmv1q4_pipe
.Lmmv1q4_last_a:
)ASM";
    emit_v1_blk(12, 16, 1, 0, 36, 20, 0);
    s += R"ASM(  s_branch          .Lmmv1q4_reduce
.Lmmv1q4_last_b:
)ASM";
    emit_v1_blk(32, 36, 1, 0, 44, 22, 0);
    s += R"ASM(.Lmmv1q4_reduce:
  ds_swizzle_b32 v28, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v28
  ds_swizzle_b32 v28, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v28
  ds_swizzle_b32 v28, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v28
  ds_swizzle_b32 v28, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v28
  ds_swizzle_b32 v28, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v1, v1, v28

  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1q4_after_ws
  v_lshlrev_b32_e32 v28, 2, v2
  ds_store_b32      v28, v1
  s_waitcnt lgkmcnt(0)
.Lmmv1q4_after_ws:
  s_mov_b32 exec_lo, s24
  s_barrier

  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lmmv1q4_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmv1q4_exit
  v_mov_b32_e32 v28, 0
  ds_load_b128  v[16:19], v28
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1,  v16, v17
  v_add_f32_e32 v18, v18, v19
  v_add_f32_e32 v1,  v1,  v18
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lmmv1q4_store
  v_mul_f32_e32 v1,  s23, v1
  v_mul_f32_e32 v2,  0xbfb8aa3b, v1
  v_exp_f32_e32 v2,  v2
  v_add_f32_e32 v2,  0x3f800000, v2
  v_rcp_f32_e32 v2,  v2
  v_mul_f32_e32 v1,  v1,  v2
.Lmmv1q4_store:
  global_store_b32 v28, v1, s[30:31]
.Lmmv1q4_exit:
  s_endpgm
.end_kernel
)ASM";
}


// =========================================================================
// Fast Q8_1 (48B per 32-elem block: qs[32], d_x, s_x0, s_x1, s_x) +
// GFX11 v_dot4_i32_iu8 Q4_K kernels (8 lanes/block -> 4 blocks/wave32,
// 2 rows/wave32 ping-pong double-buffered, ~6.6x fewer VALU ops/weight).
// =========================================================================
inline void append_quantize_f32_to_q8_1_fast(std::string & s) {
    s += R"ASM(
.kernel quantize_f32_to_q8_1_fast
  .workgroup_id x y
  .vgprs 16
  .sgprs 32
  .lds 0
  .kernarg_size 32
  .max_workgroup_size 128
  .arg by_value 0 32

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s16, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s17, s2, 2
  s_add_u32    s16, s16, s17
  s_cmp_ge_u32 s16, s12
  s_cbranch_scc1 .Lq8f_done
  s_cmp_ge_u32 s3, s15
  s_cbranch_scc1 .Lq8f_done

  s_mul_i32    s18, s3, s13
  s_mul_hi_u32 s19, s3, s13
  s_add_u32    s8,  s8,  s18
  s_addc_u32   s9,  s9,  s19
  s_lshl_b32   s18, s16, 7
  s_lshr_b32   s19, s16, 25
  s_add_u32    s8,  s8,  s18
  s_addc_u32   s9,  s9,  s19

  s_mul_i32    s18, s3, s14
  s_mul_hi_u32 s19, s3, s14
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19
  s_mul_i32    s18, s16, 48
  s_mul_hi_u32 s19, s16, 48
  s_add_u32    s10, s10, s18
  s_addc_u32   s11, s11, s19

  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32   v3, v2, s[8:9]
  s_mov_b32         s20, 0x7fffffff
  s_mov_b32         s21, 0x3c010204
  s_mov_b32         s22, 0x42fe0000
  s_mov_b32         s23, -127
  s_mov_b32         s24, 127
  s_waitcnt         vmcnt(0)

  v_and_b32_e32 v4, s20, v3
  ds_swizzle_b32 v5, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5

  v_mul_f32_e32 v6, s21, v4
  v_rcp_f32_e32 v7, v4
  v_mul_f32_e32 v7, s22, v7
  v_cmp_lt_f32_e32 vcc_lo, 0, v4
  v_cndmask_b32_e32 v7, 0, v7, vcc_lo

  v_mul_f32_e32 v8, v3, v7
  v_rndne_f32_e32 v8, v8
  v_cvt_i32_f32_e32 v8, v8
  v_min_i32_e32 v8, s24, v8
  v_max_i32_e32 v8, s23, v8

  global_store_b8 v0, v8, s[10:11]

  v_mov_b32_e32 v9, v8
  ds_swizzle_b32 v10, v9 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10

  v_cvt_f32_i32_e32 v9, v9
  v_mul_f32_e32 v9, v9, v6
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v11, v9, v10

  v_mov_b32_e32 v12, v6
  v_mov_b32_e32 v13, v9
  v_mov_b32_e32 v14, v10
  v_mov_b32_e32 v15, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s25, vcc_lo
  s_cbranch_execz .Lq8f_done
  global_store_b128 v0, v[12:15], s[10:11] offset:32
.Lq8f_done:
  s_endpgm
.end_kernel
)ASM";
}

inline void emit_q4_K_q8_r2_body(std::string & s, const std::string & pfx, bool is_glu = false) {
    auto emit_load_x = [&]() {
        s +=
            "  global_load_b128 v[16:19], v9, s[34:35]\n"
            "  global_load_b128 v[20:23], v8, s[34:35] offset:32\n"
            "  global_load_b128 v[24:27], v9, s[34:35] offset:48\n"
            "  global_load_b128 v[28:31], v8, s[34:35] offset:80\n";
    };
    auto emit_load_w = [&](int base) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v6, s[8:9]\n"
            "  global_load_b128 v[%d:%d], v7, s[8:9]\n"
            "  global_load_b128 v[%d:%d], v6, s[10:11]\n"
            "  global_load_b128 v[%d:%d], v7, s[10:11]\n",
            base, base + 3, base + 4, base + 7,
            base + 8, base + 11, base + 12, base + 15);
        s += b;
    };
    auto emit_sel_sx = [&]() {
        s +=
            "  v_cndmask_b32_e64 v21, v21, v22, s52\n"
            "  v_cndmask_b32_e64 v29, v29, v30, s52\n";
    };
    auto emit_row_dot = [&](int h0, int q0, int dst_sum) {
        char b[4096];
        std::snprintf(b, sizeof(b),
            "  v_mov_b32_e32 v64, 0\n"
            "  v_mov_b32_e32 v65, 0\n"
            "  v_and_b32_e32 v66, s48, v%d\n"
            "  v_lshrrev_b32_e32 v67, 4, v%d\n"
            "  v_and_b32_e32 v67, s48, v67\n"
            "  v_dot4_i32_iu8 v64, v66, v16, v64 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v65, v67, v24, v65 neg_lo:[1,1,0]\n"
            "  v_and_b32_e32 v66, s48, v%d\n"
            "  v_lshrrev_b32_e32 v67, 4, v%d\n"
            "  v_and_b32_e32 v67, s48, v67\n"
            "  v_dot4_i32_iu8 v64, v66, v17, v64 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v65, v67, v25, v65 neg_lo:[1,1,0]\n"
            "  v_and_b32_e32 v66, s48, v%d\n"
            "  v_lshrrev_b32_e32 v67, 4, v%d\n"
            "  v_and_b32_e32 v67, s48, v67\n"
            "  v_dot4_i32_iu8 v64, v66, v18, v64 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v65, v67, v26, v65 neg_lo:[1,1,0]\n"
            "  v_and_b32_e32 v66, s48, v%d\n"
            "  v_lshrrev_b32_e32 v67, 4, v%d\n"
            "  v_and_b32_e32 v67, s48, v67\n"
            "  v_dot4_i32_iu8 v64, v66, v19, v64 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v65, v67, v27, v65 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v64, v64\n"
            "  v_cvt_f32_i32_e32 v65, v65\n"
            "  v_mul_f32_e32 v64, v64, v20\n"
            "  v_mul_f32_e32 v65, v65, v28\n"
            "  v_lshrrev_b32_e32 v66, v5, v%d\n"
            "  v_lshrrev_b32_e32 v67, v5, v%d\n"
            "  v_lshrrev_b32_e32 v68, v5, v%d\n"
            "  v_and_b32_e32 v69, s49, v66\n"
            "  v_lshrrev_b32_e32 v70, 2, v66\n"
            "  v_and_b32_e32 v70, s50, v70\n"
            "  v_and_b32_e32 v71, s54, v68\n"
            "  v_or_b32_e32 v70, v70, v71\n"
            "  v_cndmask_b32_e64 v69, v69, v70, s51\n"
            "  v_and_b32_e32 v70, s49, v67\n"
            "  v_lshrrev_b32_e32 v71, 4, v68\n"
            "  v_and_b32_e32 v71, s54, v71\n"
            "  v_lshrrev_b32_e32 v67, 2, v67\n"
            "  v_and_b32_e32 v67, s50, v67\n"
            "  v_or_b32_e32 v71, v71, v67\n"
            "  v_cndmask_b32_e64 v70, v70, v71, s51\n"
            "  v_and_b32_e32 v66, s53, v69\n"
            "  v_lshrrev_b32_e32 v67, 8, v69\n"
            "  v_and_b32_e32 v68, s53, v70\n"
            "  v_lshrrev_b32_e32 v69, 8, v70\n"
            "  v_cvt_f32_u32_e32 v66, v66\n"
            "  v_cvt_f32_u32_e32 v67, v67\n"
            "  v_cvt_f32_u32_e32 v68, v68\n"
            "  v_cvt_f32_u32_e32 v69, v69\n"
            "  v_mul_f32_e32 v64, v64, v66\n"
            "  v_fmac_f32_e32 v64, v65, v67\n"
            "  v_mul_f32_e32 v68, v68, v21\n"
            "  v_fmac_f32_e32 v68, v69, v29\n"
            "  v_cvt_f32_f16_e32 v70, v%d\n"
            "  v_lshrrev_b32_e32 v71, 16, v%d\n"
            "  v_cvt_f32_f16_e32 v71, v71\n"
            "  v_mul_f32_e32 v64, v64, v70\n"
            "  v_mul_f32_e32 v68, v68, v71\n"
            "  v_sub_f32_e32 v64, v64, v68\n"
            "  v_add_f32_e32 v%d, v%d, v64\n",
            q0, q0, q0 + 1, q0 + 1, q0 + 2, q0 + 2, q0 + 3, q0 + 3,
            h0 + 1, h0 + 2, h0 + 3,
            h0, h0,
            dst_sum, dst_sum);
        s += b;
    };

    s +=
        "  v_mov_b32_e32 v1, 0\n"
        "  v_mov_b32_e32 v2, 0\n"
        "  v_lshrrev_b32_e32 v3, 3, v0\n"
        "  v_and_b32_e32     v4, 7, v0\n"
        "  v_and_b32_e32     v5, 2, v4\n"
        "  v_lshlrev_b32_e32 v5, 3, v5\n"
        "  v_mul_lo_u32      v6, v3, 144\n"
        "  v_lshlrev_b32_e32 v7, 4, v4\n"
        "  v_add_nc_u32_e32  v7, 16, v7\n"
        "  v_add_nc_u32_e32  v7, v6, v7\n"
        "  v_mul_lo_u32      v8, v3, 384\n"
        "  v_and_b32_e32     v10, 6, v4\n"
        "  v_mul_lo_u32      v10, v10, 48\n"
        "  v_add_nc_u32_e32  v8, v8, v10\n"
        "  v_and_b32_e32     v9, 1, v4\n"
        "  v_lshlrev_b32_e32 v9, 4, v9\n"
        "  v_add_nc_u32_e32  v9, v8, v9\n"
        "  v_mov_b32_e32     v10, 0\n"
        "  s_mov_b32 s48, 0x0f0f0f0f\n"
        "  s_mov_b32 s49, 0x3f3f\n"
        "  s_mov_b32 s50, 0x3030\n"
        "  s_mov_b32 s51, 0xf0f0f0f0\n"
        "  s_mov_b32 s52, 0xaaaaaaaa\n"
        "  s_mov_b32 s53, 0xff\n"
        "  s_mov_b32 s54, 0x0f0f\n"
        "  s_lshr_b32 s55, s16, 2\n"
        "  s_and_b32  s56, s16, 3\n"
        "";
    if (!is_glu) {
        s +=
            "  s_cmp_eq_u32 s16, 2\n"
            "  s_cbranch_scc0 " + pfx + "kgen\n"
            "  s_add_u32 s57, s28, 1\n"
            "  s_cmp_lt_u32 s57, s17\n"
            "  s_cbranch_scc0 " + pfx + "kgen\n"
            "  v_and_b32_e32     v11, 1, v3\n"
            "  v_lshrrev_b32_e32 v12, 1, v3\n"
            "  v_mul_lo_u32      v6, v11, 144\n"
            "  v_mul_lo_u32      v12, v12, s20\n"
            "  v_add_nc_u32_e32  v6, v6, v12\n"
            "  v_lshlrev_b32_e32 v7, 4, v4\n"
            "  v_add_nc_u32_e32  v7, 16, v7\n"
            "  v_add_nc_u32_e32  v7, v6, v7\n"
            "  v_mul_lo_u32      v8, v11, 384\n"
            "  v_and_b32_e32     v12, 6, v4\n"
            "  v_mul_lo_u32      v12, v12, 48\n"
            "  v_add_nc_u32_e32  v8, v8, v12\n"
            "  v_and_b32_e32     v9, 1, v4\n"
            "  v_lshlrev_b32_e32 v9, 4, v9\n"
            "  v_add_nc_u32_e32  v9, v8, v9\n";
        emit_load_x();
        s +=
            "  global_load_b128 v[32:35], v6, s[8:9]\n"
            "  global_load_b128 v[36:39], v7, s[8:9]\n"
            "  s_waitcnt vmcnt(0)\n";
        emit_sel_sx();
        emit_row_dot(32, 36, 1);
        s +=
            "  ds_swizzle_b32 v64, v1 offset:0x201f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v64\n"
            "  ds_swizzle_b32 v64, v1 offset:0x101f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v64\n"
            "  ds_swizzle_b32 v64, v1 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v64\n"
            "  ds_swizzle_b32 v64, v1 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v64\n"
            "  ds_swizzle_b32 v2, v1 offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  s_branch " + pfx + "store_out\n"
            + pfx + "kgen:\n";
    }
    s += "  s_cmp_eq_u32 s55, 0\n  s_cbranch_scc1 " + pfx + "tail_chk\n";

    emit_load_x();
    emit_load_w(32);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_sel_sx();

    s += pfx + "loop:\n"
        "  s_sub_u32 s55, s55, 1\n"
        "  s_cmp_eq_u32 s55, 0\n"
        "  s_cbranch_scc1 " + pfx + "epi_A\n"
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1536\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(48);
    emit_row_dot(32, 36, 1);
    emit_row_dot(40, 44, 2);
    emit_load_x();
    s += "  s_waitcnt vmcnt(0)\n";
    emit_sel_sx();

    s +=
        "  s_sub_u32 s55, s55, 1\n"
        "  s_cmp_eq_u32 s55, 0\n"
        "  s_cbranch_scc1 " + pfx + "epi_B\n"
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1536\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(32);
    emit_row_dot(48, 52, 1);
    emit_row_dot(56, 60, 2);
    emit_load_x();
    s += "  s_waitcnt vmcnt(0)\n";
    emit_sel_sx();
    s += "  s_branch " + pfx + "loop\n";

    s += pfx + "epi_A:\n";
    emit_row_dot(32, 36, 1);
    emit_row_dot(40, 44, 2);
    s +=
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1536\n"
        "  s_addc_u32 s35, s35, 0\n"
        "  s_branch " + pfx + "tail_chk\n";

    s += pfx + "epi_B:\n";
    emit_row_dot(48, 52, 1);
    emit_row_dot(56, 60, 2);
    s +=
        "  s_add_u32  s8,  s8,  576\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 576\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1536\n"
        "  s_addc_u32 s35, s35, 0\n";

    s += pfx + "tail_chk:\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_sub_u32 s57, s56, 1\n"
        "  v_min_u32_e32 v11, s57, v3\n"
        "  v_mul_lo_u32      v6, v11, 144\n"
        "  v_lshlrev_b32_e32 v7, 4, v4\n"
        "  v_add_nc_u32_e32  v7, 16, v7\n"
        "  v_add_nc_u32_e32  v7, v6, v7\n"
        "  v_mul_lo_u32      v8, v11, 384\n"
        "  v_and_b32_e32     v12, 6, v4\n"
        "  v_mul_lo_u32      v12, v12, 48\n"
        "  v_add_nc_u32_e32  v8, v8, v12\n"
        "  v_and_b32_e32     v9, 1, v4\n"
        "  v_lshlrev_b32_e32 v9, 4, v9\n"
        "  v_add_nc_u32_e32  v9, v8, v9\n";
    emit_load_x();
    emit_load_w(32);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_sel_sx();
    s += "  v_mov_b32_e32 v12, 0\n  v_mov_b32_e32 v13, 0\n";
    emit_row_dot(32, 36, 12);
    emit_row_dot(40, 44, 13);
    s +=
        "  v_cmp_gt_u32_e32  vcc_lo, s56, v3\n"
        "  v_cndmask_b32_e32 v12, 0, v12, vcc_lo\n"
        "  v_cndmask_b32_e32 v13, 0, v13, vcc_lo\n"
        "  v_add_f32_e32     v1, v1, v12\n"
        "  v_add_f32_e32     v2, v2, v13\n";

    s += pfx + "reduce:\n";
    static const char * kSw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v64, v1 offset:"; s += kSw[st]; s += "\n";
        s += "  ds_swizzle_b32 v65, v2 offset:"; s += kSw[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v64\n";
        s += "  v_add_f32_e32 v2, v2, v65\n";
    }
    s += pfx + "store_out:\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
        "  s_and_saveexec_b32 s40, vcc_lo\n"
        "  s_cbranch_execz " + pfx + "exit\n";
    if (is_glu) {
        s +=
            "  v_mul_f32_e32 v64, 0xbfb8aa3b, v1\n"
            "  v_exp_f32_e32 v64, v64\n"
            "  v_add_f32_e32 v64, 1.0, v64\n"
            "  v_rcp_f32_e32 v64, v64\n"
            "  v_mul_f32_e32 v1, v1, v64\n"
            "  v_mul_f32_e32 v1, v1, v2\n"
            "  global_store_b32 v10, v1, s[30:31]\n";
    } else {
        s +=
            "  s_add_u32 s25, s28, 1\n"
            "  s_cmp_lt_u32 s25, s17\n"
            "  s_cbranch_scc0 " + pfx + "st1\n"
            "  global_store_b64 v10, v[1:2], s[30:31]\n"
            "  s_branch " + pfx + "exit\n"
            + pfx + "st1:\n"
            "  global_store_b32 v10, v1, s[30:31]\n";
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}

inline void append_mul_mat_w32_q4_K_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q4_K_q8_r2
  .workgroup_id x y z
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  s_load_b128 s[40:43], s[0:1], 0x30
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq4q8_exit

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
    emit_q4_K_q8_r2_body(s, ".Lmmq4q8_", false);
}

inline void append_mul_mat_qkv3_q4_K_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv3_q4_K_q8_r2
  .workgroup_id x
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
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
  s_cbranch_scc1 .Lmmqkv3q4q8_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lmmqkv3q4q8_sel1
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s21
  s_sub_u32  s28,      s2, s25
  s_branch   .Lmmqkv3q4q8_go
.Lmmqkv3q4q8_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[12:13]
  s_mov_b32  s17,      s19
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv3q4q8_go
.Lmmqkv3q4q8_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s20
  s_sub_u32  s28,      s2, s24

.Lmmqkv3q4q8_go:
  s_mov_b32    s16, s18
  s_mov_b32    s20, s22
  s_lshl_b32   s28, s28, 3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv3q4q8_exit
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
    emit_q4_K_q8_r2_body(s, ".Lmmqkv3q4q8_", false);
}

inline void append_mul_mat_glu_q4_K_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_glu_q4_K_q8
  .workgroup_id x y
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 56
  .max_workgroup_size 128
  .arg by_value 0 56

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x10
  s_load_b128 s[16:19], s[0:1], 0x20
  s_load_b64  s[20:21], s[0:1], 0x30
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmgluq4q8_exit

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
    emit_q4_K_q8_r2_body(s, ".Lmmgluq4q8_", true);
}


// Shared inline helper: 1-row Q4_K dot4 block using q8_1_fast in v[16:31]
// Uses v[64:71] as scratch, s[60:66] as bit constants:
//   s60=0x0f0f0f0f, s61=0x3f3f, s62=0x3030, s63=0xf0f0f0f0, s64=0xaaaaaaaa, s65=0xff, s66=0x0f0f
inline void emit_q4_K_q8_row_s60(std::string & s, int h0, int q0, int dst_sum) {
    char b[4096];
    std::snprintf(b, sizeof(b),
        "  v_mov_b32_e32 v64, 0\n"
        "  v_mov_b32_e32 v65, 0\n"
        "  v_and_b32_e32 v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4, v%d\n"
        "  v_and_b32_e32 v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v16, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v65, v67, v24, v65 neg_lo:[1,1,0]\n"
        "  v_and_b32_e32 v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4, v%d\n"
        "  v_and_b32_e32 v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v17, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v65, v67, v25, v65 neg_lo:[1,1,0]\n"
        "  v_and_b32_e32 v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4, v%d\n"
        "  v_and_b32_e32 v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v18, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v65, v67, v26, v65 neg_lo:[1,1,0]\n"
        "  v_and_b32_e32 v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4, v%d\n"
        "  v_and_b32_e32 v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v19, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v65, v67, v27, v65 neg_lo:[1,1,0]\n"
        "  v_cvt_f32_i32_e32 v64, v64\n"
        "  v_cvt_f32_i32_e32 v65, v65\n"
        "  v_mul_f32_e32 v64, v64, v20\n"
        "  v_mul_f32_e32 v65, v65, v28\n"
        "  v_lshrrev_b32_e32 v66, v5, v%d\n"
        "  v_lshrrev_b32_e32 v67, v5, v%d\n"
        "  v_lshrrev_b32_e32 v68, v5, v%d\n"
        "  v_and_b32_e32 v69, s61, v66\n"
        "  v_lshrrev_b32_e32 v70, 2, v66\n"
        "  v_and_b32_e32 v70, s62, v70\n"
        "  v_and_b32_e32 v71, s66, v68\n"
        "  v_or_b32_e32 v70, v70, v71\n"
        "  v_cndmask_b32_e64 v69, v69, v70, s63\n"
        "  v_and_b32_e32 v70, s61, v67\n"
        "  v_lshrrev_b32_e32 v71, 4, v68\n"
        "  v_and_b32_e32 v71, s66, v71\n"
        "  v_lshrrev_b32_e32 v67, 2, v67\n"
        "  v_and_b32_e32 v67, s62, v67\n"
        "  v_or_b32_e32 v71, v71, v67\n"
        "  v_cndmask_b32_e64 v70, v70, v71, s63\n"
        "  v_and_b32_e32 v66, s65, v69\n"
        "  v_lshrrev_b32_e32 v67, 8, v69\n"
        "  v_and_b32_e32 v68, s65, v70\n"
        "  v_lshrrev_b32_e32 v69, 8, v70\n"
        "  v_cvt_f32_u32_e32 v66, v66\n"
        "  v_cvt_f32_u32_e32 v67, v67\n"
        "  v_cvt_f32_u32_e32 v68, v68\n"
        "  v_cvt_f32_u32_e32 v69, v69\n"
        "  v_mul_f32_e32 v64, v64, v66\n"
        "  v_fmac_f32_e32 v64, v65, v67\n"
        "  v_mul_f32_e32 v68, v68, v21\n"
        "  v_fmac_f32_e32 v68, v69, v29\n"
        "  v_cvt_f32_f16_e32 v70, v%d\n"
        "  v_lshrrev_b32_e32 v71, 16, v%d\n"
        "  v_cvt_f32_f16_e32 v71, v71\n"
        "  v_mul_f32_e32 v64, v64, v70\n"
        "  v_mul_f32_e32 v68, v68, v71\n"
        "  v_sub_f32_e32 v64, v64, v68\n"
        "  v_add_f32_e32 v%d, v%d, v64\n",
        q0, q0, q0 + 1, q0 + 1, q0 + 2, q0 + 2, q0 + 3, q0 + 3,
        h0 + 1, h0 + 2, h0 + 3,
        h0, h0,
        dst_sum, dst_sum);
    s += b;
}

inline void append_mul_mat_vec1_q4_K_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_q4_K_q8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  v_lshrrev_b32_e32 v2, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmv1q4q8_exit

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

  ; Wave w starts at blk = w * 4, strides by 16 blocks (2304 B W, 6144 B q8)
  s_lshl_b32   s68, s29, 2
  s_mul_i32    s32, s68, 144
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  0
  s_mul_i32    s32, s68, 384
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, 0

  v_mov_b32_e32 v1, 0
  v_lshrrev_b32_e32 v3, 3, v0
  v_and_b32_e32     v4, 7, v0
  v_and_b32_e32     v5, 2, v4
  v_lshlrev_b32_e32 v5, 3, v5
  v_mul_lo_u32      v6, v3, 144
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v3, 384
  v_and_b32_e32     v10, 6, v4
  v_mul_lo_u32      v10, v10, 48
  v_add_nc_u32_e32  v8, v8, v10
  v_and_b32_e32     v9, 1, v4
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9
  v_mov_b32_e32     v10, 0
  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f

  s_add_u32 s69, s68, 4
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lmmv1q4q8_tail

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64

.Lmmv1q4q8_loop:
  s_add_u32 s68, s68, 16
  s_add_u32 s69, s68, 4
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lmmv1q4q8_epi_A
  s_add_u32  s8,  s8,  2304
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 6144
  s_addc_u32 s35, s35, 0
  global_load_b128 v[48:51], v6, s[8:9]
  global_load_b128 v[52:55], v7, s[8:9]
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64

  s_add_u32 s68, s68, 16
  s_add_u32 s69, s68, 4
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lmmv1q4q8_epi_B
  s_add_u32  s8,  s8,  2304
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 6144
  s_addc_u32 s35, s35, 0
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
  s_branch .Lmmv1q4q8_loop

.Lmmv1q4q8_epi_A:
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  2304
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 6144
  s_addc_u32 s35, s35, 0
  s_branch .Lmmv1q4q8_tail

.Lmmv1q4q8_epi_B:
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  2304
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 6144
  s_addc_u32 s35, s35, 0

.Lmmv1q4q8_tail:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lmmv1q4q8_reduce
  s_sub_u32 s69, s16, s68
  s_sub_u32 s70, s69, 1
  v_min_u32_e32 v11, s70, v3
  v_mul_lo_u32      v6, v11, 144
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v11, 384
  v_and_b32_e32     v12, 6, v4
  v_mul_lo_u32      v12, v12, 48
  v_add_nc_u32_e32  v8, v8, v12
  v_and_b32_e32     v9, 1, v4
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
  v_mov_b32_e32 v12, 0
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 12);
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, s69, v3
  v_cndmask_b32_e32 v12, 0, v12, vcc_lo
  v_add_f32_e32 v1, v1, v12

.Lmmv1q4q8_reduce:
  ds_swizzle_b32 v64, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64

  v_lshlrev_b32_e32 v2, 2, v2
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  ds_store_b32 v2, v1
  s_mov_b32 exec_lo, s40
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lmmv1q4q8_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lmmv1q4q8_exit
  ds_load_b128 v[64:67], v10
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v64, v64, v65
  v_add_f32_e32 v66, v66, v67
  v_add_f32_e32 v64, v64, v66
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lmmv1q4q8_st
  v_mul_f32_e32 v64, s23, v64
  v_mul_f32_e32 v65, 0xbfb8aa3b, v64
  v_exp_f32_e32 v65, v65
  v_add_f32_e32 v65, 0x3f800000, v65
  v_rcp_f32_e32 v65, v65
  v_mul_f32_e32 v64, v64, v65
.Lmmv1q4q8_st:
  global_store_b32 v10, v64, s[30:31]
.Lmmv1q4q8_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_mul_mat_id_w32_q4_K_q8_bias_se_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_q4_K_q8_bias_se_r2
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(q8)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk, N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11(q8_stride), nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; bias_va, seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; bias_nb1, seslot_nb0, seslot_nb1, n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidq4q8_exit

  ; dst_ptr -> s[30:31]
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; q8 x_ptr -> s[34:35]
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidq4q8_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidq4q8_nox:
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  ; Load e = ids[slot, tok] and check se_ids
  s_mul_i32    s32, s3, s24
  s_mul_i32    s33, s4, s25
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[12:13], s32
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidq4q8_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidq4q8_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidq4q8_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidq4q8_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidq4q8_se_hit
  s_branch .Lmmidq4q8_q4k
.Lmmidq4q8_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
.Lmmidq4q8_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidq4q8_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidq4q8_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidq4q8_se_lp0

  ; ---- Fast Q8_0 x Q8_1 v_dot4_i32_iu8 Super-Expert branch ----
  ; 4 lanes/block -> 8 blocks (256 weights) per iter, unrolled x2 (512 weights/iter)!
.Lmmidq4q8_se_hit:
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x70     ; se_w_va, se_nb1, se_nb2
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s42, s59
  s_mul_hi_u32 s33, s42, s59
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33
  s_mul_i32    s32, s25, s58
  s_mul_hi_u32 s33, s25, s58
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s58
  s_mul_hi_u32 s33, s28, s58
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  ; If bit 17 of s55 is set, se_w is Q4_K! Reuse Q4_K dot4 body directly (s44=0, no bias, s20=se_nb1)
  s_bitcmp1_b32 s55, 19
  s_cbranch_scc0 .Lmmidq4q8_se_q8
  s_mov_b32     s20, s58
  s_branch      .Lmmidq4q8_q4k_body
.Lmmidq4q8_se_q8:

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v3, 2, v0             ; blk = lane >> 2 (0..7)
  v_and_b32_e32     v4, 3, v0             ; lib = lane & 3  (0..3)
  v_mul_lo_u32      v6, v3, 34            ; wd_off = blk * 34
  v_lshlrev_b32_e32 v7, 3, v4             ; lib * 8
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7            ; wq_off = blk * 34 + 2 + lib * 8
  v_mul_lo_u32      v8, v3, 48            ; xm_off = blk * 48
  v_lshlrev_b32_e32 v9, 3, v4
  v_add_nc_u32_e32  v9, v8, v9            ; xq_off = blk * 48 + lib * 8
  s_mov_b32 s25, 0
.Lmmidq4q8_se_lp:
  s_cmp_lt_u32 s25, s16
  s_cbranch_scc0 .Lmmidq4q8_reduce
  ; Check if 2 Q4_K-sized chunks (16 Q8_0 blocks) remain
  s_add_u32 s32, s25, 2
  s_cmp_gt_u32 s32, s16
  s_cbranch_scc1 .Lmmidq4q8_se_1
  global_load_b64  v[16:17], v9, s[34:35]
  global_load_b32  v18,      v8, s[34:35] offset:32
  global_load_u16  v20,      v6, s[8:9]
  global_load_b64  v[22:23], v7, s[8:9]
  global_load_u16  v24,      v6, s[10:11]
  global_load_b64  v[26:27], v7, s[10:11]
  global_load_b64  v[32:33], v9, s[34:35] offset:384
  global_load_b32  v34,      v8, s[34:35] offset:416
  global_load_u16  v36,      v6, s[8:9]   offset:272
  global_load_b64  v[38:39], v7, s[8:9]   offset:272
  global_load_u16  v40,      v6, s[10:11] offset:272
  global_load_b64  v[42:43], v7, s[10:11] offset:272
  s_waitcnt vmcnt(6)
  v_mov_b32_e32     v64, 0
  v_dot4_i32_iu8    v64, v22, v16, v64 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v64, v23, v17, v64 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v64, v64
  v_cvt_f32_f16_e32 v20, v20
  v_mul_f32_e32     v20, v20, v18
  v_fmac_f32_e32    v1,  v64, v20
  v_mov_b32_e32     v65, 0
  v_dot4_i32_iu8    v65, v26, v16, v65 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v65, v27, v17, v65 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v65, v65
  v_cvt_f32_f16_e32 v24, v24
  v_mul_f32_e32     v24, v24, v18
  v_fmac_f32_e32    v2,  v65, v24
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v64, 0
  v_dot4_i32_iu8    v64, v38, v32, v64 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v64, v39, v33, v64 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v64, v64
  v_cvt_f32_f16_e32 v36, v36
  v_mul_f32_e32     v36, v36, v34
  v_fmac_f32_e32    v1,  v64, v36
  v_mov_b32_e32     v65, 0
  v_dot4_i32_iu8    v65, v42, v32, v65 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v65, v43, v33, v65 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v65, v65
  v_cvt_f32_f16_e32 v40, v40
  v_mul_f32_e32     v40, v40, v34
  v_fmac_f32_e32    v2,  v65, v40
  s_add_u32  s8,  s8,  544
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 544
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 768
  s_addc_u32 s35, s35, 0
  s_add_u32  s25, s25, 2
  s_branch .Lmmidq4q8_se_lp
.Lmmidq4q8_se_1:
  global_load_b64  v[16:17], v9, s[34:35]
  global_load_b32  v18,      v8, s[34:35] offset:32
  global_load_u16  v20,      v6, s[8:9]
  global_load_b64  v[22:23], v7, s[8:9]
  global_load_u16  v24,      v6, s[10:11]
  global_load_b64  v[26:27], v7, s[10:11]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v64, 0
  v_dot4_i32_iu8    v64, v22, v16, v64 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v64, v23, v17, v64 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v64, v64
  v_cvt_f32_f16_e32 v20, v20
  v_mul_f32_e32     v20, v20, v18
  v_fmac_f32_e32    v1,  v64, v20
  v_mov_b32_e32     v65, 0
  v_dot4_i32_iu8    v65, v26, v16, v65 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v65, v27, v17, v65 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v65, v65
  v_cvt_f32_f16_e32 v24, v24
  v_mul_f32_e32     v24, v24, v18
  v_fmac_f32_e32    v2,  v65, v24
  s_branch .Lmmidq4q8_reduce

  ; ---- Fast Q4_K x Q8_1 v_dot4_i32_iu8 Expert branch ----
.Lmmidq4q8_q4k:
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidq4q8_zero
  s_mov_b32    s44, 1

  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidq4q8_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidq4q8_boff_done
.Lmmidq4q8_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidq4q8_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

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

.Lmmidq4q8_q4k_body:
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v3, 3, v0
  v_and_b32_e32     v4, 7, v0
  v_and_b32_e32     v5, 2, v4
  v_lshlrev_b32_e32 v5, 3, v5
  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f

  ; Special 100%-lane-utilized fast path for K=512 (s16 == 2, ffn_down_exps!)
  ; Lanes 0..15 compute r0 (blk 0,1), Lanes 16..31 compute r1 (blk 0,1)
  s_cmp_eq_u32 s16, 2
  s_cbranch_scc0 .Lmmidq4q8_gen
  s_add_u32 s32, s28, 1
  s_cmp_lt_u32 s32, s17
  s_cbranch_scc0 .Lmmidq4q8_gen
  v_and_b32_e32     v11, 1, v3            ; blk_in_2 (0 or 1)
  v_lshrrev_b32_e32 v12, 1, v3            ; half_wave (0 for r0, 1 for r1)
  v_mul_lo_u32      v6, v11, 144
  v_mul_lo_u32      v12, v12, s20         ; 0 or row_bytes
  v_add_nc_u32_e32  v6, v6, v12
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v11, 384
  v_and_b32_e32     v10, 6, v4
  v_mul_lo_u32      v10, v10, 48
  v_add_nc_u32_e32  v8, v8, v10
  v_and_b32_e32     v9, 1, v4
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    s += R"ASM(  ds_swizzle_b32 v64, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v2, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  s_branch .Lmmidq4q8_after_red

.Lmmidq4q8_gen:
  v_mul_lo_u32      v6, v3, 144
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v3, 384
  v_and_b32_e32     v10, 6, v4
  v_mul_lo_u32      v10, v10, 48
  v_add_nc_u32_e32  v8, v8, v10
  v_and_b32_e32     v9, 1, v4
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9
  s_lshr_b32 s68, s16, 2
  s_and_b32  s69, s16, 3
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidq4q8_tail_chk

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[40:43], v6, s[10:11]
  global_load_b128 v[44:47], v7, s[10:11]
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64

.Lmmidq4q8_loop:
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidq4q8_epi_A
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0
  global_load_b128 v[48:51], v6, s[8:9]
  global_load_b128 v[52:55], v7, s[8:9]
  global_load_b128 v[56:59], v6, s[10:11]
  global_load_b128 v[60:63], v7, s[10:11]
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    emit_q4_K_q8_row_s60(s, 40, 44, 2);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64

  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidq4q8_epi_B
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[40:43], v6, s[10:11]
  global_load_b128 v[44:47], v7, s[10:11]
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 1);
    emit_q4_K_q8_row_s60(s, 56, 60, 2);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
  s_branch .Lmmidq4q8_loop

.Lmmidq4q8_epi_A:
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    emit_q4_K_q8_row_s60(s, 40, 44, 2);
    s += R"ASM(  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0
  s_branch .Lmmidq4q8_tail_chk

.Lmmidq4q8_epi_B:
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 1);
    emit_q4_K_q8_row_s60(s, 56, 60, 2);
    s += R"ASM(  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0

.Lmmidq4q8_tail_chk:
  s_cmp_eq_u32 s69, 0
  s_cbranch_scc1 .Lmmidq4q8_reduce
  s_sub_u32 s70, s69, 1
  v_min_u32_e32 v11, s70, v3
  v_mul_lo_u32      v6, v11, 144
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v11, 384
  v_and_b32_e32     v12, 6, v4
  v_mul_lo_u32      v12, v12, 48
  v_add_nc_u32_e32  v8, v8, v12
  v_and_b32_e32     v9, 1, v4
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[40:43], v6, s[10:11]
  global_load_b128 v[44:47], v7, s[10:11]
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
  v_mov_b32_e32 v12, 0
  v_mov_b32_e32 v13, 0
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 12);
    emit_q4_K_q8_row_s60(s, 40, 44, 13);
    s += R"ASM(  v_cmp_gt_u32_e32  vcc_lo, s69, v3
  v_cndmask_b32_e32 v12, 0, v12, vcc_lo
  v_cndmask_b32_e32 v13, 0, v13, vcc_lo
  v_add_f32_e32     v1, v1, v12
  v_add_f32_e32     v2, v2, v13

.Lmmidq4q8_reduce:
)ASM";
    static const char * kSwId[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v64, v1 offset:"; s += kSwId[st]; s += "\n";
        s += "  ds_swizzle_b32 v65, v2 offset:"; s += kSwId[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v64\n";
        s += "  v_add_f32_e32 v2, v2, v65\n";
    }
    s += R"ASM(.Lmmidq4q8_after_red:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4q8_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidq4q8_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidq4q8_bf16
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4q8_bf32_1
  global_load_b64 v[33:34], v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v34
  s_branch .Lmmidq4q8_st
.Lmmidq4q8_bf32_1:
  global_load_b32 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v33
  s_branch .Lmmidq4q8_st
.Lmmidq4q8_bf16:
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4q8_bf16_1
  global_load_b32 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v34, 16, v33
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v34, v34
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v34
  s_branch .Lmmidq4q8_st
.Lmmidq4q8_bf16_1:
  global_load_u16 v33, v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v33, v33
  v_add_f32_e32 v1, v1, v33
.Lmmidq4q8_st:
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4q8_st1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidq4q8_exit
.Lmmidq4q8_st1:
  global_store_b32 v32, v1, s[30:31]
  s_branch .Lmmidq4q8_exit

.Lmmidq4q8_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidq4q8_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidq4q8_z1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidq4q8_exit
.Lmmidq4q8_z1:
  global_store_b32 v32, v1, s[30:31]
.Lmmidq4q8_exit:
  s_endpgm
.end_kernel
)ASM";
}

// hc_up_gate_mean_q4_K_q8: 4 streams (c=0..3) in parallel per wave32 (8 lanes/stream),
// 2 output columns (j0, j0+1) per wave32 sharing 1 q8_1_fast block of lo[256] in VGPRs!
inline void append_hc_up_gate_mean_q4_K_q8(std::string & s) {
    s += R"ASM(
.kernel hc_up_gate_mean_q4_K_q8
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 512
  .kernarg_size 80
  .max_workgroup_size 256
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va(8:9), lo_f32_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va(12:13), w_va(14:15)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  ; 1) Waves 0..3 issue lo_f32 loads FIRST (1KB hot in L2 cache from hc_down!)
  s_cmp_lt_u32 s29, 4
  s_cbranch_scc0 .Lhcugmq4q8_skip_lold
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s40, s29, 7
  v_lshlrev_b32_e32 v2, 2, v0
  v_add_nc_u32_e32  v2, s40, v2
  global_load_b32   v3, v2, s[34:35]
  global_load_b32   v4, v2, s[34:35] offset:512
.Lhcugmq4q8_skip_lold:

  ; 2) While lo_f32 loads from L2, compute j0 = tgid_x*32 + wave*4 and all DRAM addresses!
  s_lshl_b32   s28, s2,  5
  s_lshl_b32   s36, s29, 2
  s_add_u32    s28, s28, s36              ; j0
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32              ; w_vec ptr
  s_addc_u32   s45, s15, s33
  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32              ; xn ptr
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s30, s30, s32              ; dst ptr
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s8,  s8,  s32              ; w_up j0
  s_addc_u32   s9,  s9,  s33
  s_add_u32    s10, s8,  s17              ; w_up j1
  s_addc_u32   s11, s9,  0
  s_add_u32    s48, s10, s17              ; w_up j2
  s_addc_u32   s49, s11, 0
  s_add_u32    s50, s48, s17              ; w_up j3
  s_addc_u32   s51, s49, 0

  s_mul_i32    s38, s16, s17
  v_lshrrev_b32_e32 v59, 3, v0            ; stream c (0..3)
  v_and_b32_e32     v60, 7, v0            ; q (0..7)
  v_mul_lo_u32      v57, v59, s38         ; c * n_embd * nb01 (w_up base off)
  v_lshlrev_b32_e32 v58, 4, v60
  v_add_nc_u32_e32  v58, 16, v58
  v_add_nc_u32_e32  v58, v57, v58         ; w_up qs off
  v_lshlrev_b32_e32 v61, 2, v59           ; c*4 for w_vec
  s_lshl_b32        s39, s16, 2
  v_mul_lo_u32      v62, v59, s39         ; c*n_embd*4 for xn

  ; Wait ONLY for lo_f32 (L2 hit!), then immediately launch j0,j1 + xn + w_vec DRAM loads BEFORE LDS quantize!
  s_waitcnt vmcnt(0)
  global_load_b128 v[32:35], v57, s[8:9]
  global_load_b128 v[36:39], v58, s[8:9]
  global_load_b128 v[40:43], v57, s[10:11]
  global_load_b128 v[44:47], v58, s[10:11]
  global_load_b128 v[52:55], v62, s[22:23] ; xn[c, j0..j3]
  global_load_b32  v56,      v61, s[44:45] ; w_vec[c]

  ; 3) Waves 0..3 cooperative LDS quantize of lo_f32[256] -> lds[384] OVERLAPPED with DRAM fetches above!
  s_cmp_lt_u32 s29, 4
  s_cbranch_scc0 .Lhcugmq4q8_after_q
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 48
  v_add_nc_u32_e32 v5, s41, v0

  ; Block A (v3) -> lds[wave*48]
  v_and_b32_e32 v6, s60, v3
  ds_swizzle_b32 v7, v6 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  v_mul_f32_e32 v8, s61, v6
  v_rcp_f32_e32 v9, v6
  v_mul_f32_e32 v9, s62, v9
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v9, 0, v9, vcc_lo
  v_mul_f32_e32 v10, v3, v9
  v_rndne_f32_e32 v10, v10
  v_cvt_i32_f32_e32 v10, v10
  v_min_i32_e32 v10, s64, v10
  v_max_i32_e32 v10, s63, v10
  ds_store_b8 v5, v10
  v_mov_b32_e32 v11, v10
  ds_swizzle_b32 v12, v11 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  v_cvt_f32_i32_e32 v11, v11
  v_mul_f32_e32 v11, v11, v8
  ds_swizzle_b32 v12, v11 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v13, v11, v12
  v_mov_b32_e32 v16, v8
  v_mov_b32_e32 v17, v11
  v_mov_b32_e32 v18, v12
  v_mov_b32_e32 v19, v13
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  ds_store_b128 v5, v[16:19] offset:32
  s_mov_b32 exec_lo, s42

  ; Block B (v4) -> lds[wave*48 + 192]
  v_and_b32_e32 v6, s60, v4
  ds_swizzle_b32 v7, v6 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v6, v6, v7
  v_mul_f32_e32 v8, s61, v6
  v_rcp_f32_e32 v9, v6
  v_mul_f32_e32 v9, s62, v9
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v9, 0, v9, vcc_lo
  v_mul_f32_e32 v10, v4, v9
  v_rndne_f32_e32 v10, v10
  v_cvt_i32_f32_e32 v10, v10
  v_min_i32_e32 v10, s64, v10
  v_max_i32_e32 v10, s63, v10
  ds_store_b8 v5, v10 offset:192
  v_mov_b32_e32 v11, v10
  ds_swizzle_b32 v12, v11 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v11, v11, v12
  v_cvt_f32_i32_e32 v11, v11
  v_mul_f32_e32 v11, v11, v8
  ds_swizzle_b32 v12, v11 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v13, v11, v12
  v_mov_b32_e32 v16, v8
  v_mov_b32_e32 v17, v11
  v_mov_b32_e32 v18, v12
  v_mov_b32_e32 v19, v13
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  ds_store_b128 v5, v[16:19] offset:224
  s_mov_b32 exec_lo, s42
  s_waitcnt lgkmcnt(0)
.Lhcugmq4q8_after_q:
  s_barrier

  ; 4) Load lo_q8 from LDS + wait for j0/j1, then prefetch j2/j3 while computing j0/j1!
  v_and_b32_e32     v5,  2, v60
  v_lshlrev_b32_e32 v5,  3, v5            ; s_shift for emit_q4_K_q8_row_s60
  v_and_b32_e32     v8,  6, v60
  v_mul_lo_u32      v8,  v8, 48
  v_and_b32_e32     v9,  1, v60
  v_lshlrev_b32_e32 v9,  4, v9
  v_add_nc_u32_e32  v9,  v8, v9
  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v8 offset:32
  ds_load_b128 v[24:27], v9 offset:48
  ds_load_b128 v[28:31], v8 offset:80

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt lgkmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
  s_waitcnt vmcnt(0)
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[32:35], v57, s[48:49]
  global_load_b128 v[36:39], v58, s[48:49]
)ASM";
    emit_q4_K_q8_row_s60(s, 40, 44, 2);
    s += R"ASM(  global_load_b128 v[40:43], v57, s[50:51]
  global_load_b128 v[44:47], v58, s[50:51]
  s_waitcnt vmcnt(2)
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 3);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_q4_K_q8_row_s60(s, 40, 44, 4);
    s += R"ASM(  ; 3-step intra-stream reduction (8 lanes/stream) for all 4 columns!
)ASM";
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
    s += R"ASM(  ; sigmoid(v1..v4) * w_vec(v56) * xn(v52..v55)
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
  v_mul_f32_e32 v1, v1, v56
  v_mul_f32_e32 v2, v2, v56
  v_mul_f32_e32 v3, v3, v56
  v_mul_f32_e32 v4, v4, v56
  v_mul_f32_e32 v1, v1, v52
  v_mul_f32_e32 v2, v2, v53
  v_mul_f32_e32 v3, v3, v54
  v_mul_f32_e32 v4, v4, v55

  ; Cross-stream sum (lanes 0, 8, 16, 24)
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

  s_load_b64   s[46:47], s[0:1], 0x40     ; q8_va
  s_load_b32   s52,      s[0:1], 0x48     ; q8_nb1
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lhcugmq4q8_after_f32
  v_mov_b32_e32 v32, 0
  global_store_b128 v32, v[1:4], s[30:31]
  s_lshl_b32    s36, s29, 4               ; wave * 16
  v_mov_b32_e32 v32, s36
  ds_store_b128 v32, v[1:4] offset:384
.Lhcugmq4q8_after_f32:
  s_mov_b32 exec_lo, s42
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcugmq4q8_exit
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lhcugmq4q8_exit

  ; Wave 0 quantizes all 32 outputs in lds[0..127] -> q8_1_fast (48B)!
  s_mul_i32    s32, s3, s52               ; t * q8_nb1
  s_mul_hi_u32 s33, s3, s52
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33
  s_mul_i32    s32, s2, 48                ; tgid_x * 48
  s_mul_hi_u32 s33, s2, 48
  s_add_u32    s46, s46, s32
  s_addc_u32   s47, s47, s33

  v_lshlrev_b32_e32 v2, 2, v0
  ds_load_b32 v3, v2 offset:384
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_waitcnt lgkmcnt(0)

  v_and_b32_e32 v4, s60, v3
  ds_swizzle_b32 v5, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  v_mul_f32_e32 v6, s61, v4
  v_rcp_f32_e32 v7, v4
  v_mul_f32_e32 v7, s62, v7
  v_cmp_lt_f32_e32 vcc_lo, 0, v4
  v_cndmask_b32_e32 v7, 0, v7, vcc_lo
  v_mul_f32_e32 v8, v3, v7
  v_rndne_f32_e32 v8, v8
  v_cvt_i32_f32_e32 v8, v8
  v_min_i32_e32 v8, s64, v8
  v_max_i32_e32 v8, s63, v8
  global_store_b8 v0, v8, s[46:47]
  v_mov_b32_e32 v9, v8
  ds_swizzle_b32 v10, v9 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  v_cvt_f32_i32_e32 v9, v9
  v_mul_f32_e32 v9, v9, v6
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v11, v9, v10
  v_mov_b32_e32 v12, v6
  v_mov_b32_e32 v13, v9
  v_mov_b32_e32 v14, v10
  v_mov_b32_e32 v15, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lhcugmq4q8_exit
  global_store_b128 v0, v[12:15], s[46:47] offset:32
.Lhcugmq4q8_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_mul_mat_id_glu_q8out_q4_K_bias_se(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_glu_q8out_q4_K_bias_se
  .workgroup_id x y
  .vgprs 72
  .sgprs 96
  .lds 128
  .kernarg_size 144
  .max_workgroup_size 256
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va(8:9), up_va(10:11)
  s_load_b64  s[34:35], s[0:1], 0x10      ; src1_q8_va(34:35)
  s_load_b64  s[36:37], s[0:1], 0x18      ; ids_va(36:37)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b64  s[32:33], s[0:1], 0x28      ; gbias_va(32:33)
  s_load_b128 s[48:51], s[0:1], 0x30      ; ubias_va(48:49), seids_va(50:51)
  s_load_b128 s[52:55], s[0:1], 0x40      ; se_gate_va(52:53), se_up_va(54:55)
  s_load_b128 s[16:19], s[0:1], 0x50      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x60      ; nb01(20), nb02(21), nb11(22), ids_nb0(23)
  s_load_b128 s[24:27], s[0:1], 0x70      ; dst_nb1(24), q8_out_stride(25), bias_nb1(26), n_se_flags(27)
  s_load_b128 s[40:43], s[0:1], 0x80      ; se_nb1(40), se_nb2(41), q8_out_va(42:43)
  v_lshrrev_b32_e32 v15, 5, v0            ; wave_id (0..7)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v15
  s_waitcnt lgkmcnt(0)

  ; r0 = tgid_x * 32 + wave * 4 -> s28
  s_lshl_b32   s28, s2, 5
  s_lshl_b32   s38, s29, 2
  s_add_u32    s28, s28, s38

  ; dst_f32 ptr -> s[30:31] (&dst[slot, r0])
  s_mul_i32    s46, s3, s24
  s_mul_hi_u32 s47, s3, s24
  s_add_u32    s30, s30, s46
  s_addc_u32   s31, s31, s47
  s_lshl_b32   s46, s28, 2
  s_lshr_b32   s47, s28, 30
  s_add_u32    s30, s30, s46
  s_addc_u32   s31, s31, s47

  ; src1_q8 ptr -> s[34:35]
  s_and_b32    s46, s19, 0x7fffffff
  s_cmp_gt_u32 s46, 1
  s_cbranch_scc0 .Lmmidglu_nox
  s_mul_i32    s46, s3, s22
  s_mul_hi_u32 s47, s3, s22
  s_add_u32    s34, s34, s46
  s_addc_u32   s35, s35, s47
.Lmmidglu_nox:

  ; Load expert e = ids[slot] -> s39
  s_mul_i32    s46, s3, s23
  s_load_b32   s39, s[36:37], s46
  s_and_b32    s45, s27, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidglu_se_gen
  s_load_b128  s[56:59], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s44, 0
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lmmidglu_se_hit
  s_mov_b32    s44, 1
  s_cmp_eq_u32 s57, s39
  s_cbranch_scc1 .Lmmidglu_se_hit
  s_mov_b32    s44, 2
  s_cmp_eq_u32 s58, s39
  s_cbranch_scc1 .Lmmidglu_se_hit
  s_mov_b32    s44, 3
  s_cmp_eq_u32 s59, s39
  s_cbranch_scc1 .Lmmidglu_se_hit
  s_branch .Lmmidglu_q4k
.Lmmidglu_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s44, 0
.Lmmidglu_se_lp0:
  s_cmp_lt_u32 s44, s45
  s_cbranch_scc0 .Lmmidglu_q4k
  s_lshl_b32   s46, s44, 2
  s_load_b32   s56, s[50:51], s46
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lmmidglu_se_hit
  s_add_u32    s44, s44, 1
  s_branch .Lmmidglu_se_lp0

.Lmmidglu_se_hit:
  ; SE expert hit (slot s44): compute base pointers into s[8:9] (gate) and s[10:11] (up)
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
  s_mov_b32    s44, 0                     ; no bias for SE
  s_mov_b32    s20, s40                   ; row_bytes = se_nb1
  s_bitcmp1_b32 s27, 19
  s_cbranch_scc1 .Lmmidglu_q4k_body

  ; Q8_0 SE path (4 pairs of rows, 4 lanes/Q8_0 block -> 8 blocks = 256 weights/iter)
  s_add_u32    s70, s8,  s20
  s_addc_u32   s71, s9,  0
  s_add_u32    s72, s10, s20
  s_addc_u32   s73, s11, 0
  s_add_u32    s74, s70, s20
  s_addc_u32   s75, s71, 0
  s_add_u32    s76, s72, s20
  s_addc_u32   s77, s73, 0
  s_add_u32    s78, s74, s20
  s_addc_u32   s79, s75, 0
  s_add_u32    s80, s76, s20
  s_addc_u32   s81, s77, 0
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0
  v_lshrrev_b32_e32 v6, 2, v0
  v_and_b32_e32     v7, 3, v0
  v_mul_lo_u32      v12, v6, 48
  v_lshlrev_b32_e32 v13, 3, v7
  v_add_nc_u32_e32  v13, v12, v13
  v_mul_lo_u32      v6, v6, 34
  v_lshlrev_b32_e32 v7, 3, v7
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  s_mov_b32 s68, 0
.Lmmidglu_seq8_lp:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lmmidglu_reduce
  global_load_b64  v[16:17], v13, s[34:35]
  global_load_b32  v18,      v12, s[34:35] offset:32
  global_load_u16  v20, v6, s[8:9]
  global_load_b64  v[22:23], v7, s[8:9]
  global_load_u16  v24, v6, s[10:11]
  global_load_b64  v[26:27], v7, s[10:11]
  global_load_u16  v28, v6, s[70:71]
  global_load_b64  v[30:31], v7, s[70:71]
  global_load_u16  v32, v6, s[72:73]
  global_load_b64  v[34:35], v7, s[72:73]
  global_load_u16  v36, v6, s[74:75]
  global_load_b64  v[38:39], v7, s[74:75]
  global_load_u16  v40, v6, s[76:77]
  global_load_b64  v[42:43], v7, s[76:77]
  global_load_u16  v44, v6, s[78:79]
  global_load_b64  v[46:47], v7, s[78:79]
  global_load_u16  v48, v6, s[80:81]
  global_load_b64  v[50:51], v7, s[80:81]
  s_waitcnt vmcnt(0)
)ASM";
    const int dregs[8] = { 20, 24, 28, 32, 36, 40, 44, 48 };
    const int qregs[8] = { 22, 26, 30, 34, 38, 42, 46, 50 };
    const int aregs[8] = {  1,  8,  2,  9,  3, 10,  4, 11 };
    for (int p = 0; p < 8; ++p) {
        char qb[512];
        std::snprintf(qb, sizeof(qb),
            "  v_mov_b32_e32 v64, 0\n"
            "  v_dot4_i32_iu8 v64, v%d, v16, v64 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v64, v%d, v17, v64 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v64, v64\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_mul_f32_e32 v%d, v%d, v18\n"
            "  v_fmac_f32_e32 v%d, v64, v%d\n",
            qregs[p], qregs[p] + 1, dregs[p], dregs[p], dregs[p], dregs[p], aregs[p], dregs[p]);
        s += qb;
    }
    s += R"ASM(  s_add_u32 s8,  s8,  272
  s_addc_u32 s9,  s9,  0
  s_add_u32 s10, s10, 272
  s_addc_u32 s11, s11, 0
  s_add_u32 s70, s70, 272
  s_addc_u32 s71, s71, 0
  s_add_u32 s72, s72, 272
  s_addc_u32 s73, s73, 0
  s_add_u32 s74, s74, 272
  s_addc_u32 s75, s75, 0
  s_add_u32 s76, s76, 272
  s_addc_u32 s77, s77, 0
  s_add_u32 s78, s78, 272
  s_addc_u32 s79, s79, 0
  s_add_u32 s80, s80, 272
  s_addc_u32 s81, s81, 0
  s_add_u32 s34, s34, 384
  s_addc_u32 s35, s35, 0
  s_add_u32 s68, s68, 1
  s_branch .Lmmidglu_seq8_lp

.Lmmidglu_q4k:
  s_mov_b32    s44, 1                     ; has bias
  ; gbias_ptr -> s[32:33], ubias_ptr -> s[48:49]
  s_mul_i32    s46, s39, s26
  s_mul_hi_u32 s47, s39, s26
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lmmidglu_bf16off
  s_lshl_b32   s46, s28, 2
  s_lshr_b32   s47, s28, 30
  s_branch .Lmmidglu_boff_done
.Lmmidglu_bf16off:
  s_lshl_b32   s46, s28, 1
  s_lshr_b32   s47, s28, 31
.Lmmidglu_boff_done:
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47

  ; gate_base(s8:9) and up_base(s10:11) for expert e, row r0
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

.Lmmidglu_q4k_body:
  ; Precompute pointers for rows r0+1 (s70:73), r0+2 (s74:77), r0+3 (s78:81)
  s_add_u32    s70, s8,  s20
  s_addc_u32   s71, s9,  0
  s_add_u32    s72, s10, s20
  s_addc_u32   s73, s11, 0
  s_add_u32    s74, s70, s20
  s_addc_u32   s75, s71, 0
  s_add_u32    s76, s72, s20
  s_addc_u32   s77, s73, 0
  s_add_u32    s78, s74, s20
  s_addc_u32   s79, s75, 0
  s_add_u32    s80, s76, s20
  s_addc_u32   s81, s77, 0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v8, 0
  v_mov_b32_e32 v9, 0
  v_mov_b32_e32 v10, 0
  v_mov_b32_e32 v11, 0

  v_lshrrev_b32_e32 v14, 3, v0            ; grp = lane >> 3 (0..3)
  v_and_b32_e32     v12, 7, v0            ; lib = lane & 7
  v_and_b32_e32     v5,  2, v12
  v_lshlrev_b32_e32 v5,  3, v5            ; sh16
  v_mul_lo_u32      v6, v14, 144          ; h_off
  v_lshlrev_b32_e32 v7,  4, v12
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7            ; q_off
  v_mul_lo_u32      v13, v14, 384
  v_and_b32_e32     v14, 6, v12
  v_mul_lo_u32      v14, v14, 48
  v_add_nc_u32_e32  v13, v13, v14         ; xm_off -> v13
  v_and_b32_e32     v12, 1, v12
  v_lshlrev_b32_e32 v12, 4, v12
  v_add_nc_u32_e32  v12, v13, v12         ; xq_off -> v12

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f
  s_lshr_b32 s68, s16, 2                  ; K / 1024 iterations

.Lmmidglu_lp:
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglu_reduce
  ; Load x (4 loads) + pair 0 (g0, u0 -> v[32:47])
  global_load_b128 v[16:19], v12, s[34:35]
  global_load_b128 v[20:23], v13, s[34:35] offset:32
  global_load_b128 v[24:27], v12, s[34:35] offset:48
  global_load_b128 v[28:31], v13, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[40:43], v6, s[10:11]
  global_load_b128 v[44:47], v7, s[10:11]
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64

  ; Issue pair 1 (g1, u1 -> v[48:63]) while computing pair 0 (v1, v8)
  global_load_b128 v[48:51], v6, s[70:71]
  global_load_b128 v[52:55], v7, s[70:71]
  global_load_b128 v[56:59], v6, s[72:73]
  global_load_b128 v[60:63], v7, s[72:73]
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    emit_q4_K_q8_row_s60(s, 40, 44, 8);
    s += R"ASM(  s_waitcnt vmcnt(0)
  ; Issue pair 2 (g2, u2 -> v[32:47]) while computing pair 1 (v2, v9)
  global_load_b128 v[32:35], v6, s[74:75]
  global_load_b128 v[36:39], v7, s[74:75]
  global_load_b128 v[40:43], v6, s[76:77]
  global_load_b128 v[44:47], v7, s[76:77]
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 2);
    emit_q4_K_q8_row_s60(s, 56, 60, 9);
    s += R"ASM(  s_waitcnt vmcnt(0)
  ; Issue pair 3 (g3, u3 -> v[48:63]) while computing pair 2 (v3, v10)
  global_load_b128 v[48:51], v6, s[78:79]
  global_load_b128 v[52:55], v7, s[78:79]
  global_load_b128 v[56:59], v6, s[80:81]
  global_load_b128 v[60:63], v7, s[80:81]
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 3);
    emit_q4_K_q8_row_s60(s, 40, 44, 10);
    s += R"ASM(  s_waitcnt vmcnt(0)
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s70, s70, 576
  s_addc_u32 s71, s71, 0
  s_add_u32  s72, s72, 576
  s_addc_u32 s73, s73, 0
  s_add_u32  s74, s74, 576
  s_addc_u32 s75, s75, 0
  s_add_u32  s76, s76, 576
  s_addc_u32 s77, s77, 0
  s_add_u32  s78, s78, 576
  s_addc_u32 s79, s79, 0
  s_add_u32  s80, s80, 576
  s_addc_u32 s81, s81, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0
  s_sub_u32  s68, s68, 1
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 4);
    emit_q4_K_q8_row_s60(s, 56, 60, 11);
    s += "  s_branch .Lmmidglu_lp\n\n.Lmmidglu_reduce:\n";

    static const char * kSwG[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char sb[1024];
        std::snprintf(sb, sizeof(sb),
            "  ds_swizzle_b32 v32, v1  offset:%s\n"
            "  ds_swizzle_b32 v33, v2  offset:%s\n"
            "  ds_swizzle_b32 v34, v3  offset:%s\n"
            "  ds_swizzle_b32 v35, v4  offset:%s\n"
            "  ds_swizzle_b32 v36, v8  offset:%s\n"
            "  ds_swizzle_b32 v37, v9  offset:%s\n"
            "  ds_swizzle_b32 v38, v10 offset:%s\n"
            "  ds_swizzle_b32 v39, v11 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1,  v1,  v32\n"
            "  v_add_f32_e32 v2,  v2,  v33\n"
            "  v_add_f32_e32 v3,  v3,  v34\n"
            "  v_add_f32_e32 v4,  v4,  v35\n"
            "  v_add_f32_e32 v8,  v8,  v36\n"
            "  v_add_f32_e32 v9,  v9,  v37\n"
            "  v_add_f32_e32 v10, v10, v38\n"
            "  v_add_f32_e32 v11, v11, v39\n",
            kSwG[st], kSwG[st], kSwG[st], kSwG[st],
            kSwG[st], kSwG[st], kSwG[st], kSwG[st]);
        s += sb;
    }
    s += R"ASM(  ; Lane 0 of each wave adds bias (if s44!=0), computes silu(gate)*up, stores to dst_f32 + lds[wave*16]
  v_mov_b32_e32 v14, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lmmidglu_after_st
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidglu_silu
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lmmidglu_bf16
  global_load_b128 v[32:35], v14, s[32:33]
  global_load_b128 v[36:39], v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1,  v1,  v32
  v_add_f32_e32 v2,  v2,  v33
  v_add_f32_e32 v3,  v3,  v34
  v_add_f32_e32 v4,  v4,  v35
  v_add_f32_e32 v8,  v8,  v36
  v_add_f32_e32 v9,  v9,  v37
  v_add_f32_e32 v10, v10, v38
  v_add_f32_e32 v11, v11, v39
  s_branch .Lmmidglu_silu
.Lmmidglu_bf16:
  global_load_b64 v[32:33], v14, s[32:33]
  global_load_b64 v[36:37], v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v34, 16, v32
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v34, v34
  v_lshrrev_b32_e32 v35, 16, v33
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v35, v35
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v34
  v_add_f32_e32 v3, v3, v33
  v_add_f32_e32 v4, v4, v35
  v_lshrrev_b32_e32 v38, 16, v36
  v_cvt_f32_f16_e32 v36, v36
  v_cvt_f32_f16_e32 v38, v38
  v_lshrrev_b32_e32 v39, 16, v37
  v_cvt_f32_f16_e32 v37, v37
  v_cvt_f32_f16_e32 v39, v39
  v_add_f32_e32 v8,  v8,  v36
  v_add_f32_e32 v9,  v9,  v38
  v_add_f32_e32 v10, v10, v37
  v_add_f32_e32 v11, v11, v39

.Lmmidglu_silu:
  v_mul_f32_e32 v32, 0xbfb8aa3b, v1
  v_mul_f32_e32 v33, 0xbfb8aa3b, v2
  v_mul_f32_e32 v34, 0xbfb8aa3b, v3
  v_mul_f32_e32 v35, 0xbfb8aa3b, v4
  v_exp_f32_e32 v32, v32
  v_exp_f32_e32 v33, v33
  v_exp_f32_e32 v34, v34
  v_exp_f32_e32 v35, v35
  v_add_f32_e32 v32, 0x3f800000, v32
  v_add_f32_e32 v33, 0x3f800000, v33
  v_add_f32_e32 v34, 0x3f800000, v34
  v_add_f32_e32 v35, 0x3f800000, v35
  v_rcp_f32_e32 v32, v32
  v_rcp_f32_e32 v33, v33
  v_rcp_f32_e32 v34, v34
  v_rcp_f32_e32 v35, v35
  v_mul_f32_e32 v1, v1, v32
  v_mul_f32_e32 v2, v2, v33
  v_mul_f32_e32 v3, v3, v34
  v_mul_f32_e32 v4, v4, v35
  v_mul_f32_e32 v1, v1, v8
  v_mul_f32_e32 v2, v2, v9
  v_mul_f32_e32 v3, v3, v10
  v_mul_f32_e32 v4, v4, v11

  global_store_b128 v14, v[1:4], s[30:31]
  v_lshlrev_b32_e32 v32, 4, v15           ; wave * 16
  ds_store_b128 v32, v[1:4]
.Lmmidglu_after_st:
  s_mov_b32 exec_lo, s70
  s_waitcnt lgkmcnt(0)
  s_barrier

  ; Wave 0 quantizes all 32 SwiGLU outputs in lds[0..127] directly to q8_1_fast (48B)!
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lmmidglu_exit

  s_mul_i32    s46, s3, s25               ; slot * q8_out_stride
  s_mul_hi_u32 s47, s3, s25
  s_add_u32    s42, s42, s46
  s_addc_u32   s43, s43, s47
  s_mul_i32    s46, s2, 48                ; tgid_x * 48
  s_mul_hi_u32 s47, s2, 48
  s_add_u32    s42, s42, s46
  s_addc_u32   s43, s43, s47

  v_lshlrev_b32_e32 v2, 2, v0
  ds_load_b32 v3, v2
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_waitcnt lgkmcnt(0)

  v_and_b32_e32 v4, s60, v3
  ds_swizzle_b32 v5, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v4, v4, v5

  v_mul_f32_e32 v6, s61, v4
  v_rcp_f32_e32 v7, v4
  v_mul_f32_e32 v7, s62, v7
  v_cmp_lt_f32_e32 vcc_lo, 0, v4
  v_cndmask_b32_e32 v7, 0, v7, vcc_lo

  v_mul_f32_e32 v8, v3, v7
  v_rndne_f32_e32 v8, v8
  v_cvt_i32_f32_e32 v8, v8
  v_min_i32_e32 v8, s64, v8
  v_max_i32_e32 v8, s63, v8
  global_store_b8 v0, v8, s[42:43]

  v_mov_b32_e32 v9, v8
  ds_swizzle_b32 v10, v9 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10
  ds_swizzle_b32 v10, v9 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v9, v9, v10

  v_cvt_f32_i32_e32 v9, v9
  v_mul_f32_e32 v9, v9, v6
  ds_swizzle_b32 v10, v9 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v11, v9, v10

  v_mov_b32_e32 v12, v6
  v_mov_b32_e32 v13, v9
  v_mov_b32_e32 v14, v10
  v_mov_b32_e32 v15, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lmmidglu_exit
  global_store_b128 v0, v[12:15], s[42:43] offset:32
.Lmmidglu_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =========================================================================
// Specialized 4-row/wave32 (16 rows/WG) ping-pong K=512 ffn_down_exps kernel!
// Cuts WG count in half (2048 -> 1024), adds full DRAM ping-pong + 2x x reuse!
// =========================================================================
inline void append_mul_mat_id_w32_q4_K_q8_k512_r4(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_q4_K_q8_k512_r4
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(q8)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(2), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11, nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; bias_va, seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; bias_nb1, seslot_nb0, seslot_nb1, n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  ; r0 = tgid_x * 16 + wave * 4 -> s28
  s_lshl_b32   s28, s2,  4
  s_lshl_b32   s29, s29, 2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidk5r4_exit

  ; dst_ptr -> s[30:31]
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; q8 x_ptr -> s[34:35]
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidk5r4_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidk5r4_nox:

  ; Load e = ids[slot] -> s29 and check se_ids
  s_mul_i32    s32, s3, s24
  s_load_b32   s29, s[12:13], s32
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidk5r4_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidk5r4_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidk5r4_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidk5r4_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidk5r4_se_hit
  s_branch .Lmmidk5r4_q4k
.Lmmidk5r4_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
.Lmmidk5r4_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidk5r4_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidk5r4_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidk5r4_se_lp0

.Lmmidk5r4_se_hit:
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
  s_branch     .Lmmidk5r4_body

.Lmmidk5r4_q4k:
  s_or_b32     s44, s48, s49
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidk5r4_nobias
  s_mov_b32    s44, 1
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidk5r4_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidk5r4_boff_done
.Lmmidk5r4_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidk5r4_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
.Lmmidk5r4_nobias:

  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

.Lmmidk5r4_body:
  ; s[8:9] = r0 ptr, s[10:11] = r2 ptr (r0 + 2 * row_bytes)
  s_lshl_b32   s32, s20, 1
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  0

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v3, 3, v0
  v_and_b32_e32     v4, 7, v0
  v_and_b32_e32     v5, 2, v4
  v_lshlrev_b32_e32 v5, 3, v5
  v_and_b32_e32     v11, 1, v3            ; blk (0 or 1)
  v_lshrrev_b32_e32 v12, 1, v3            ; half_wave (0 for r0/r2, 1 for r1/r3)
  v_mul_lo_u32      v6, v11, 144
  v_mul_lo_u32      v12, v12, s20
  v_add_nc_u32_e32  v6, v6, v12
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v11, 384
  v_and_b32_e32     v12, 6, v4
  v_mul_lo_u32      v12, v12, 48
  v_add_nc_u32_e32  v8, v8, v12
  v_and_b32_e32     v9, 1, v4
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f

  ; Issue x + r0/r1 + r2/r3 ALL AT ONCE (8 loads in flight!)
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v8, s[34:35] offset:32
  global_load_b128 v[24:27], v9, s[34:35] offset:48
  global_load_b128 v[28:31], v8, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[48:51], v6, s[10:11]
  global_load_b128 v[52:55], v7, s[10:11]
  s_waitcnt vmcnt(2)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_q4_K_q8_row_s60(s, 48, 52, 2);
    s += R"ASM(  ; 4-step swizzle within each 16-lane half for BOTH v1 (r0/r1) and v2 (r2/r3)
  ds_swizzle_b32 v64, v1 offset:0x201f
  ds_swizzle_b32 v65, v2 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65
  ds_swizzle_b32 v64, v1 offset:0x101f
  ds_swizzle_b32 v65, v2 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65
  ds_swizzle_b32 v64, v1 offset:0x081f
  ds_swizzle_b32 v65, v2 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65
  ds_swizzle_b32 v64, v1 offset:0x041f
  ds_swizzle_b32 v65, v2 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65

  ; Gather r1 from lane 16 into v3, r3 from lane 16 into v4 -> lane 0 has [r0, r1, r2, r3] in v[1,3,2,4]!
  ds_swizzle_b32 v3, v1 offset:0x401f
  ds_swizzle_b32 v4, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v64, v2
  v_mov_b32_e32 v2,  v3
  v_mov_b32_e32 v3,  v64

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidk5r4_exit
  v_mov_b32_e32 v32, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidk5r4_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidk5r4_bf16
  global_load_b128 v[33:36], v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v34
  v_add_f32_e32 v3, v3, v35
  v_add_f32_e32 v4, v4, v36
  s_branch .Lmmidk5r4_st
.Lmmidk5r4_bf16:
  global_load_b64 v[33:34], v32, s[48:49]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v35, 16, v33
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v35, v35
  v_lshrrev_b32_e32 v36, 16, v34
  v_cvt_f32_f16_e32 v34, v34
  v_cvt_f32_f16_e32 v36, v36
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v35
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v36
.Lmmidk5r4_st:
  global_store_b128 v32, v[1:4], s[30:31]
.Lmmidk5r4_exit:
  s_endpgm
.end_kernel
)ASM";
}


// =========================================================================
// 1-wave/WG (2 rows/WG) Q4_K dot4 kernel with optional fused scale+silu (ka.pad!=0)
// Ideal for N=128..256, K=2048..8192 (hc_attn_down, hc_ffn_down, indexer.k_proj).
// =========================================================================
inline void append_mul_mat_w32_q4_K_q8_r2_w1(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q4_K_q8_r2_w1
  .workgroup_id x y z
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  v_and_b32_e32 v0, 31, v0
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1                 ; r0 = wg_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq4w1_exit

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
    // Reuse emit_q4_K_q8_r2_body logic inline with optional scale+silu on s23 (ka.pad)
    std::string body;
    emit_q4_K_q8_r2_body(body, ".Lmmq4w1_", false);
    const std::string old_st =
        "  s_add_u32 s25, s28, 1\n"
        "  s_cmp_lt_u32 s25, s17\n"
        "  s_cbranch_scc0 .Lmmq4w1_st1\n"
        "  global_store_b64 v10, v[1:2], s[30:31]\n";
    const std::string new_st =
        "  s_cmp_eq_u32 s23, 0\n"
        "  s_cbranch_scc1 .Lmmq4w1_nosilu\n"
        "  v_mul_f32_e32 v1, s23, v1\n"
        "  v_mul_f32_e32 v2, s23, v2\n"
        "  v_mul_f32_e32 v64, 0xbfb8aa3b, v1\n"
        "  v_mul_f32_e32 v65, 0xbfb8aa3b, v2\n"
        "  v_exp_f32_e32 v64, v64\n"
        "  v_exp_f32_e32 v65, v65\n"
        "  v_add_f32_e32 v64, 0x3f800000, v64\n"
        "  v_add_f32_e32 v65, 0x3f800000, v65\n"
        "  v_rcp_f32_e32 v64, v64\n"
        "  v_rcp_f32_e32 v65, v65\n"
        "  v_mul_f32_e32 v1, v1, v64\n"
        "  v_mul_f32_e32 v2, v2, v65\n"
        ".Lmmq4w1_nosilu:\n" + old_st;
    size_t pos = body.find(old_st);
    if (pos != std::string::npos) body.replace(pos, old_st.size(), new_st);
    s += body;
}

// =========================================================================
// Fast v_dot4_i32_iu8 Q8_0 x Q8_1 1-wave/WG (2 rows/WG) kernel for ffn_gate_inp!
// Uses already-cached ffn_norm q8_1_fast (ZERO extra quantize!).
// =========================================================================
inline void append_mul_mat_w32_q8_0_q8_r2_w1(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q8_0_q8_r2_w1
  .workgroup_id x y z
  .vgprs 48
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(Q8_0), src1(q8_1_fast)
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_q8(blocks of 32), N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  v_and_b32_e32 v0, 31, v0
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 1
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmq8w1_exit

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

  ; 4 lanes/block -> 8 blocks/iter, unrolled x2 = 16 Q8_0 blocks (512 weights) per iter!
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v3, 2, v0
  v_and_b32_e32     v4, 3, v0
  v_mul_lo_u32      v6, v3, 34
  v_lshlrev_b32_e32 v7, 3, v4
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v3, 48
  v_lshlrev_b32_e32 v9, 3, v4
  v_add_nc_u32_e32  v9, v8, v9
  s_mov_b32 s25, 0
.Lmmq8w1_lp:
  s_add_u32 s32, s25, 16
  s_cmp_gt_u32 s32, s16
  s_cbranch_scc1 .Lmmq8w1_rem8
  global_load_b64  v[16:17], v9, s[34:35]
  global_load_b32  v18,      v8, s[34:35] offset:32
  global_load_u16  v20,      v6, s[8:9]
  global_load_b64  v[22:23], v7, s[8:9]
  global_load_u16  v24,      v6, s[10:11]
  global_load_b64  v[26:27], v7, s[10:11]
  global_load_b64  v[32:33], v9, s[34:35] offset:384
  global_load_b32  v34,      v8, s[34:35] offset:416
  global_load_u16  v36,      v6, s[8:9]   offset:272
  global_load_b64  v[38:39], v7, s[8:9]   offset:272
  global_load_u16  v40,      v6, s[10:11] offset:272
  global_load_b64  v[42:43], v7, s[10:11] offset:272
  s_waitcnt vmcnt(6)
  v_mov_b32_e32     v44, 0
  v_dot4_i32_iu8    v44, v22, v16, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v44, v23, v17, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_cvt_f32_f16_e32 v20, v20
  v_mul_f32_e32     v20, v20, v18
  v_fmac_f32_e32    v1,  v44, v20
  v_mov_b32_e32     v45, 0
  v_dot4_i32_iu8    v45, v26, v16, v45 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v45, v27, v17, v45 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v45, v45
  v_cvt_f32_f16_e32 v24, v24
  v_mul_f32_e32     v24, v24, v18
  v_fmac_f32_e32    v2,  v45, v24
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v44, 0
  v_dot4_i32_iu8    v44, v38, v32, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v44, v39, v33, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_cvt_f32_f16_e32 v36, v36
  v_mul_f32_e32     v36, v36, v34
  v_fmac_f32_e32    v1,  v44, v36
  v_mov_b32_e32     v45, 0
  v_dot4_i32_iu8    v45, v42, v32, v45 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v45, v43, v33, v45 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v45, v45
  v_cvt_f32_f16_e32 v40, v40
  v_mul_f32_e32     v40, v40, v34
  v_fmac_f32_e32    v2,  v45, v40
  s_add_u32  s8,  s8,  544
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 544
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 768
  s_addc_u32 s35, s35, 0
  s_add_u32  s25, s25, 16
  s_branch .Lmmq8w1_lp
.Lmmq8w1_rem8:
  s_cmp_lt_u32 s25, s16
  s_cbranch_scc0 .Lmmq8w1_red
  global_load_b64  v[16:17], v9, s[34:35]
  global_load_b32  v18,      v8, s[34:35] offset:32
  global_load_u16  v20,      v6, s[8:9]
  global_load_b64  v[22:23], v7, s[8:9]
  global_load_u16  v24,      v6, s[10:11]
  global_load_b64  v[26:27], v7, s[10:11]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32     v44, 0
  v_dot4_i32_iu8    v44, v22, v16, v44 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v44, v23, v17, v44 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v44, v44
  v_cvt_f32_f16_e32 v20, v20
  v_mul_f32_e32     v20, v20, v18
  v_fmac_f32_e32    v1,  v44, v20
  v_mov_b32_e32     v45, 0
  v_dot4_i32_iu8    v45, v26, v16, v45 neg_lo:[1,1,0]
  v_dot4_i32_iu8    v45, v27, v17, v45 neg_lo:[1,1,0]
  v_cvt_f32_i32_e32 v45, v45
  v_cvt_f32_f16_e32 v24, v24
  v_mul_f32_e32     v24, v24, v18
  v_fmac_f32_e32    v2,  v45, v24
.Lmmq8w1_red:
  ds_swizzle_b32 v44, v1 offset:0x401f
  ds_swizzle_b32 v45, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v44
  v_add_f32_e32 v2, v2, v45
  ds_swizzle_b32 v44, v1 offset:0x201f
  ds_swizzle_b32 v45, v2 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v44
  v_add_f32_e32 v2, v2, v45
  ds_swizzle_b32 v44, v1 offset:0x101f
  ds_swizzle_b32 v45, v2 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v44
  v_add_f32_e32 v2, v2, v45
  ds_swizzle_b32 v44, v1 offset:0x081f
  ds_swizzle_b32 v45, v2 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v44
  v_add_f32_e32 v2, v2, v45
  ds_swizzle_b32 v44, v1 offset:0x041f
  ds_swizzle_b32 v45, v2 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v44
  v_add_f32_e32 v2, v2, v45
  v_mov_b32_e32 v10, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lmmq8w1_exit
  s_add_u32 s25, s28, 1
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 .Lmmq8w1_st1
  global_store_b64 v10, v[1:2], s[30:31]
  s_branch .Lmmq8w1_exit
.Lmmq8w1_st1:
  global_store_b32 v10, v1, s[30:31]
.Lmmq8w1_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =========================================================================
// Inline-LDS K=512 (shexp_down!) 4-row/wave32 (16 rows/WG) ping-pong Q4_K kernel!
// Quantizes f32 x[512] into 768B LDS cooperatively (4 waves x 4 blocks of 32),
// eliminating 40 quantize_f32_to_q8_1_fast launches + 40 barriers + 2x faster shexp_down!
// =========================================================================
inline void append_mul_mat_w32_q4_K_k512_r4_lds(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_q4_K_k512_r4_lds
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 768
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0(Q4_K), src1(f32 x[512])
  s_load_b64  s[14:15], s[0:1], 0x10      ; dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; K_blk(2), N
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01, nb11, nb1, pad
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  ; 1) Issue x_f32[512] loads FIRST (hot in L2 from glu!) into v[40:43]
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s40, s29, 7
  v_lshlrev_b32_e32 v2, 2, v0
  v_add_nc_u32_e32  v2, s40, v2
  global_load_b32   v40, v2, s[34:35]
  global_load_b32   v41, v2, s[34:35] offset:512
  global_load_b32   v42, v2, s[34:35] offset:1024
  global_load_b32   v43, v2, s[34:35] offset:1536

  ; 2) While x_f32 loads from L2, compute weight pointers + offsets and launch ALL 4 DRAM weight loads!
  s_lshl_b32   s28, s2, 4
  s_lshl_b32   s36, s29, 2
  s_add_u32    s28, s28, s36              ; r0 = wg_x*16 + wave*4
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
  s_lshl_b32   s32, s20, 1
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  0

  v_lshrrev_b32_e32 v3,  3, v0
  v_and_b32_e32     v4,  7, v0
  v_and_b32_e32     v11, 1, v3
  v_lshrrev_b32_e32 v12, 1, v3
  v_mul_lo_u32      v6,  v11, 144
  v_mul_lo_u32      v12, v12, s20
  v_add_nc_u32_e32  v6,  v6,  v12
  v_lshlrev_b32_e32 v7,  4,   v4
  v_add_nc_u32_e32  v7,  16,  v7
  v_add_nc_u32_e32  v7,  v6,  v7

  s_waitcnt vmcnt(0)                      ; x_f32 ready from L2!
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmk5lds_skip_wld
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[48:51], v6, s[10:11]
  global_load_b128 v[52:55], v7, s[10:11]
.Lmmk5lds_skip_wld:

  ; 3) Cooperative LDS quantize of x_f32[512] -> lds[768] 100% OVERLAPPED with DRAM weight fetches!
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 48
  v_add_nc_u32_e32 v5, s41, v0
)ASM";
    for (int p = 0; p < 4; ++p) {
        char qb[4096];
        std::snprintf(qb, sizeof(qb),
            "  v_and_b32_e32 v6, s60, v%d\n"
            "  ds_swizzle_b32 v7, v6 offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x201f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x101f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  v_mul_f32_e32 v8, s61, v6\n"
            "  v_rcp_f32_e32 v9, v6\n"
            "  v_mul_f32_e32 v9, s62, v9\n"
            "  v_cmp_lt_f32_e32 vcc_lo, 0, v6\n"
            "  v_cndmask_b32_e32 v9, 0, v9, vcc_lo\n"
            "  v_mul_f32_e32 v10, v%d, v9\n"
            "  v_rndne_f32_e32 v10, v10\n"
            "  v_cvt_i32_f32_e32 v10, v10\n"
            "  v_min_i32_e32 v10, s64, v10\n"
            "  v_max_i32_e32 v10, s63, v10\n"
            "  ds_store_b8 v5, v10 offset:%d\n"
            "  v_mov_b32_e32 v11, v10\n"
            "  ds_swizzle_b32 v12, v11 offset:0x201f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  ds_swizzle_b32 v12, v11 offset:0x101f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  ds_swizzle_b32 v12, v11 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  ds_swizzle_b32 v12, v11 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  v_cvt_f32_i32_e32 v11, v11\n"
            "  v_mul_f32_e32 v11, v11, v8\n"
            "  ds_swizzle_b32 v12, v11 offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v13, v11, v12\n"
            "  v_mov_b32_e32 v16, v8\n"
            "  v_mov_b32_e32 v17, v11\n"
            "  v_mov_b32_e32 v18, v12\n"
            "  v_mov_b32_e32 v19, v13\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s42, vcc_lo\n"
            "  ds_store_b128 v5, v[16:19] offset:%d\n"
            "  s_mov_b32 exec_lo, s42\n",
            40 + p, 40 + p, p * 192, p * 192 + 32);
        s += qb;
    }
    s += R"ASM(  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmk5lds_exit

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_and_b32_e32     v5,  2, v4
  v_lshlrev_b32_e32 v5,  3, v5
  v_and_b32_e32     v11, 1, v3
  v_mul_lo_u32      v8,  v11, 384
  v_and_b32_e32     v12, 6, v4
  v_mul_lo_u32      v12, v12, 48
  v_add_nc_u32_e32  v8,  v8,  v12
  v_and_b32_e32     v9,  1,   v4
  v_lshlrev_b32_e32 v9,  4,   v9
  v_add_nc_u32_e32  v9,  v8,  v9

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f

  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v8 offset:32
  ds_load_b128 v[24:27], v9 offset:48
  ds_load_b128 v[28:31], v8 offset:80
  s_waitcnt lgkmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
  s_waitcnt vmcnt(2)
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_q4_K_q8_row_s60(s, 48, 52, 2);
    s += R"ASM(  ds_swizzle_b32 v64, v1 offset:0x201f
  ds_swizzle_b32 v65, v2 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65
  ds_swizzle_b32 v64, v1 offset:0x101f
  ds_swizzle_b32 v65, v2 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65
  ds_swizzle_b32 v64, v1 offset:0x081f
  ds_swizzle_b32 v65, v2 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65
  ds_swizzle_b32 v64, v1 offset:0x041f
  ds_swizzle_b32 v65, v2 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  v_add_f32_e32 v2, v2, v65
  ds_swizzle_b32 v3, v1 offset:0x401f
  ds_swizzle_b32 v4, v2 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v64, v2
  v_mov_b32_e32 v2,  v3
  v_mov_b32_e32 v3,  v64
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmk5lds_exit
  v_mov_b32_e32 v32, 0
  global_store_b128 v32, v[1:4], s[30:31]
.Lmmk5lds_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_mul_mat_id_glu_w32_q4_K_q8_bias_se_r2(std::string & s) {
    // 1 output (1 gate row + 1 up row = 2 rows/wave, 4 outputs/WG) with full double-buffered K-prefetch
    // Matches mul_mat_w32_q4_K_q8_r2 (230 GB/s) and doubles WG count to 1024 WGs for MoE K=2048 N=512!
    s += R"ASM(
.kernel mul_mat_id_glu_w32_q4_K_q8_bias_se_r2
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 144
  .max_workgroup_size 128
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va(8:9), up_va(10:11)
  s_load_b64  s[34:35], s[0:1], 0x10      ; src1_q8_va(34:35)
  s_load_b64  s[36:37], s[0:1], 0x18      ; ids_va(36:37)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b64  s[32:33], s[0:1], 0x28      ; gbias_va(32:33)
  s_load_b128 s[48:51], s[0:1], 0x30      ; ubias_va(48:49), seids_va(50:51)
  s_load_b128 s[52:55], s[0:1], 0x40      ; se_gate_va(52:53), se_up_va(54:55)
  s_load_b128 s[16:19], s[0:1], 0x50      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x60      ; nb01(20), nb02(21), nb11(22), ids_nb0(23)
  s_load_b128 s[24:27], s[0:1], 0x70      ; dst_nb1(24), dst_nb2(25), bias_nb1(26), n_se_flags(27)
  s_load_b64  s[40:41], s[0:1], 0x80      ; se_nb1(40), se_nb2(41)
  v_lshrrev_b32_e32 v15, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v15
  s_waitcnt lgkmcnt(0)

  ; r0 = tgid_x * 4 + wave -> s28
  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidglur2_exit

  ; dst_f32 ptr -> s[30:31]
  s_mul_i32    s46, s3, s24
  s_mul_hi_u32 s47, s3, s24
  s_add_u32    s30, s30, s46
  s_addc_u32   s31, s31, s47
  s_lshl_b32   s46, s28, 2
  s_lshr_b32   s47, s28, 30
  s_add_u32    s30, s30, s46
  s_addc_u32   s31, s31, s47

  ; src1_q8 ptr -> s[34:35]
  s_and_b32    s46, s19, 0x7fffffff
  s_cmp_gt_u32 s46, 1
  s_cbranch_scc0 .Lmmidglur2_nox
  s_mul_i32    s46, s3, s22
  s_mul_hi_u32 s47, s3, s22
  s_add_u32    s34, s34, s46
  s_addc_u32   s35, s35, s47
.Lmmidglur2_nox:

  ; Load e = ids[slot] -> s39
  s_mul_i32    s46, s3, s23
  s_load_b32   s39, s[36:37], s46
  s_and_b32    s45, s27, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidglur2_se_gen
  s_load_b128  s[56:59], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s44, 0
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lmmidglur2_se_hit
  s_mov_b32    s44, 1
  s_cmp_eq_u32 s57, s39
  s_cbranch_scc1 .Lmmidglur2_se_hit
  s_mov_b32    s44, 2
  s_cmp_eq_u32 s58, s39
  s_cbranch_scc1 .Lmmidglur2_se_hit
  s_mov_b32    s44, 3
  s_cmp_eq_u32 s59, s39
  s_cbranch_scc1 .Lmmidglur2_se_hit
  s_branch .Lmmidglur2_q4k
.Lmmidglur2_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s44, 0
.Lmmidglur2_se_lp0:
  s_cmp_lt_u32 s44, s45
  s_cbranch_scc0 .Lmmidglur2_q4k
  s_lshl_b32   s46, s44, 2
  s_load_b32   s56, s[50:51], s46
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lmmidglur2_se_hit
  s_add_u32    s44, s44, 1
  s_branch .Lmmidglur2_se_lp0

.Lmmidglur2_se_hit:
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
  s_mov_b32    s20, s40
  s_bitcmp1_b32 s27, 19
  s_cbranch_scc1 .Lmmidglur2_q4k_body

  ; Q8_0 SE path (1 pair: g0, u0)
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v8, 0
  v_lshrrev_b32_e32 v6, 2, v0
  v_and_b32_e32     v7, 3, v0
  v_mul_lo_u32      v12, v6, 48
  v_lshlrev_b32_e32 v13, 3, v7
  v_add_nc_u32_e32  v13, v12, v13
  v_mul_lo_u32      v6, v6, 34
  v_lshlrev_b32_e32 v7, 3, v7
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  s_mov_b32 s68, 0
.Lmmidglur2_seq8_lp:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lmmidglur2_reduce
  global_load_b64  v[16:17], v13, s[34:35]
  global_load_b32  v18,      v12, s[34:35] offset:32
  global_load_u16  v20, v6, s[8:9]
  global_load_b64  v[22:23], v7, s[8:9]
  global_load_u16  v24, v6, s[10:11]
  global_load_b64  v[26:27], v7, s[10:11]
  s_waitcnt vmcnt(0)
)ASM";
    const int dr[2] = { 20, 24 };
    const int qr[2] = { 22, 26 };
    const int ar[2] = {  1,  8 };
    for (int p = 0; p < 2; ++p) {
        char qb[512];
        std::snprintf(qb, sizeof(qb),
            "  v_mov_b32_e32 v64, 0\n"
            "  v_dot4_i32_iu8 v64, v%d, v16, v64 neg_lo:[1,1,0]\n"
            "  v_dot4_i32_iu8 v64, v%d, v17, v64 neg_lo:[1,1,0]\n"
            "  v_cvt_f32_i32_e32 v64, v64\n"
            "  v_cvt_f32_f16_e32 v%d, v%d\n"
            "  v_mul_f32_e32 v%d, v%d, v18\n"
            "  v_fmac_f32_e32 v%d, v64, v%d\n",
            qr[p], qr[p] + 1, dr[p], dr[p], dr[p], dr[p], ar[p], dr[p]);
        s += qb;
    }
    s += R"ASM(  s_add_u32 s8,  s8,  272
  s_addc_u32 s9,  s9,  0
  s_add_u32 s10, s10, 272
  s_addc_u32 s11, s11, 0
  s_add_u32 s34, s34, 384
  s_addc_u32 s35, s35, 0
  s_add_u32 s68, s68, 1
  s_branch .Lmmidglur2_seq8_lp

.Lmmidglur2_q4k:
  s_or_b32     s44, s32, s33
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidglur2_nobias
  s_mov_b32    s44, 1
  s_mul_i32    s46, s39, s26
  s_mul_hi_u32 s47, s39, s26
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lmmidglur2_bf16off
  s_lshl_b32   s46, s28, 2
  s_lshr_b32   s47, s28, 30
  s_branch .Lmmidglur2_boff_done
.Lmmidglur2_bf16off:
  s_lshl_b32   s46, s28, 1
  s_lshr_b32   s47, s28, 31
.Lmmidglur2_boff_done:
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47
.Lmmidglur2_nobias:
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

.Lmmidglur2_q4k_body:
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v8, 0

  v_lshrrev_b32_e32 v14, 3, v0
  v_and_b32_e32     v12, 7, v0
  v_and_b32_e32     v5,  2, v12
  v_lshlrev_b32_e32 v5,  3, v5
  v_mul_lo_u32      v6, v14, 144
  v_lshlrev_b32_e32 v7,  4, v12
  v_add_nc_u32_e32  v7, 16, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v13, v14, 384
  v_and_b32_e32     v14, 6, v12
  v_mul_lo_u32      v14, v14, 48
  v_add_nc_u32_e32  v13, v13, v14
  v_and_b32_e32     v12, 1, v12
  v_lshlrev_b32_e32 v12, 4, v12
  v_add_nc_u32_e32  v12, v13, v12

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f
  s_lshr_b32 s68, s16, 2

  ; Prologue: issue x(0) + BufA(0) + (if s68>1) BufB(1) ALL IN FLIGHT!
  global_load_b128 v[16:19], v12, s[34:35]
  global_load_b128 v[20:23], v13, s[34:35] offset:32
  global_load_b128 v[24:27], v12, s[34:35] offset:48
  global_load_b128 v[28:31], v13, s[34:35] offset:80
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[40:43], v6, s[10:11]
  global_load_b128 v[44:47], v7, s[10:11]
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglur2_last_A
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0
  global_load_b128 v[48:51], v6, s[8:9]
  global_load_b128 v[52:55], v7, s[8:9]
  global_load_b128 v[56:59], v6, s[10:11]
  global_load_b128 v[60:63], v7, s[10:11]

.Lmmidglur2_lp:
  ; BufA + x(cur) ready while BufB(next) streams from DRAM!
  s_waitcnt vmcnt(4)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    emit_q4_K_q8_row_s60(s, 40, 44, 8);
    s += R"ASM(  global_load_b128 v[16:19], v12, s[34:35]
  global_load_b128 v[20:23], v13, s[34:35] offset:32
  global_load_b128 v[24:27], v12, s[34:35] offset:48
  global_load_b128 v[28:31], v13, s[34:35] offset:80
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglur2_last_B
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0
  global_load_b128 v[32:35], v6, s[8:9]
  global_load_b128 v[36:39], v7, s[8:9]
  global_load_b128 v[40:43], v6, s[10:11]
  global_load_b128 v[44:47], v7, s[10:11]
  s_waitcnt vmcnt(4)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 1);
    emit_q4_K_q8_row_s60(s, 56, 60, 8);
    s += R"ASM(  global_load_b128 v[16:19], v12, s[34:35]
  global_load_b128 v[20:23], v13, s[34:35] offset:32
  global_load_b128 v[24:27], v12, s[34:35] offset:48
  global_load_b128 v[28:31], v13, s[34:35] offset:80
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglur2_last_A
  s_add_u32  s8,  s8,  576
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 576
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1536
  s_addc_u32 s35, s35, 0
  global_load_b128 v[48:51], v6, s[8:9]
  global_load_b128 v[52:55], v7, s[8:9]
  global_load_b128 v[56:59], v6, s[10:11]
  global_load_b128 v[60:63], v7, s[10:11]
  s_branch .Lmmidglur2_lp

.Lmmidglur2_last_A:
  s_waitcnt vmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    emit_q4_K_q8_row_s60(s, 40, 44, 8);
    s += "  s_branch .Lmmidglur2_reduce\n\n.Lmmidglur2_last_B:\n  s_waitcnt vmcnt(0)\n  v_cndmask_b32_e64 v21, v21, v22, s64\n  v_cndmask_b32_e64 v29, v29, v30, s64\n";
    emit_q4_K_q8_row_s60(s, 48, 52, 1);
    emit_q4_K_q8_row_s60(s, 56, 60, 8);
    s += "\n.Lmmidglur2_reduce:\n";
    static const char * kSwG2[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v34, v8 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v8, v8, v34\n",
            kSwG2[st], kSwG2[st]);
        s += sb;
    }
    s += R"ASM(  v_mov_b32_e32 v14, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lmmidglur2_exit
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidglur2_silu
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lmmidglur2_bf16
  global_load_b32 v32, v14, s[32:33]
  global_load_b32 v34, v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v8, v8, v34
  s_branch .Lmmidglur2_silu
.Lmmidglur2_bf16:
  global_load_u16 v32, v14, s[32:33]
  global_load_u16 v34, v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v34, v34
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v8, v8, v34
.Lmmidglur2_silu:
  v_mul_f32_e32 v32, 0xbfb8aa3b, v1
  v_exp_f32_e32 v32, v32
  v_add_f32_e32 v32, 0x3f800000, v32
  v_rcp_f32_e32 v32, v32
  v_mul_f32_e32 v1, v1, v32
  v_mul_f32_e32 v1, v1, v8
  global_store_b32 v14, v1, s[30:31]
.Lmmidglur2_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =========================================================================
// Inline-LDS 8-row/wave32 (32 rows/WG -> 512 WGs!) K=512 ffn_down_exps kernel!
// Quantizes f32 x[slot, 512] into 768B LDS (ZERO separate quantize launch!)
// and computes 8 rows/wave32 (4 pairs) with full 4-stage DRAM ping-pong!
// =========================================================================
inline void append_mul_mat_id_w32_q4_K_k512_r8_lds(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_q4_K_k512_r8_lds
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 768
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(f32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(2), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11(f32 stride), nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; bias_va, seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; bias_nb1, seslot_nb0, seslot_nb1, n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  ; 1) Issue x_f32[512] loads FIRST (hot in L2 from glu!) into v[40:43]
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidk5r8_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidk5r8_nox:
  s_lshl_b32   s40, s29, 7
  v_lshlrev_b32_e32 v2, 2, v0
  v_add_nc_u32_e32  v2, s40, v2
  global_load_b32   v40, v2, s[34:35]
  global_load_b32   v41, v2, s[34:35] offset:512
  global_load_b32   v42, v2, s[34:35] offset:1024
  global_load_b32   v43, v2, s[34:35] offset:1536
  s_mul_i32         s41, s29, 48
  v_add_nc_u32_e32  v68, s41, v0          ; save LDS store offset in v68

  ; 2) While x_f32 loads from L2, resolve expert + se_ids + row pointers and launch pairs 0 & 1 DRAM loads!
  s_lshl_b32   s28, s2,  5
  s_lshl_b32   s32, s29, 3
  s_add_u32    s28, s28, s32              ; r0 = wg_x*32 + wave*8

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s24
  s_load_b32   s29, s[12:13], s32         ; e = ids[slot]
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidk5r8_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidk5r8_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidk5r8_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidk5r8_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidk5r8_se_hit
  s_branch .Lmmidk5r8_q4k
.Lmmidk5r8_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
.Lmmidk5r8_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidk5r8_q4k
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidk5r8_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidk5r8_se_lp0

.Lmmidk5r8_se_hit:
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
  s_branch     .Lmmidk5r8_ptrs

.Lmmidk5r8_q4k:
  s_or_b32     s44, s48, s49
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidk5r8_nobias
  s_mov_b32    s44, 1
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidk5r8_bf16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidk5r8_boff_done
.Lmmidk5r8_bf16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidk5r8_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
.Lmmidk5r8_nobias:
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

.Lmmidk5r8_ptrs:
  s_lshl_b32   s32, s20, 1
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  0
  s_add_u32    s70, s10, s32
  s_addc_u32   s71, s11, 0
  s_add_u32    s72, s70, s32
  s_addc_u32   s73, s71, 0

  v_lshrrev_b32_e32 v14, 3, v0
  v_and_b32_e32     v13, 7, v0
  v_and_b32_e32     v11, 1, v14
  v_lshrrev_b32_e32 v12, 1, v14
  v_mul_lo_u32      v69, v11, 144
  v_mul_lo_u32      v12, v12, s20
  v_add_nc_u32_e32  v69, v69, v12         ; save weight hdr off in v69
  v_lshlrev_b32_e32 v70, 4,   v13
  v_add_nc_u32_e32  v70, 16,  v70
  v_add_nc_u32_e32  v70, v69, v70         ; save weight qs off in v70

  s_waitcnt vmcnt(0)                      ; x_f32 ready from L2!
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidk5r8_skip_wld
  global_load_b128 v[32:35], v69, s[8:9]
  global_load_b128 v[36:39], v70, s[8:9]
  global_load_b128 v[48:51], v69, s[10:11]
  global_load_b128 v[52:55], v70, s[10:11]
.Lmmidk5r8_skip_wld:

  ; 3) Cooperative LDS quantize of x_f32[512] -> lds[768] 100% OVERLAPPED with pairs 0 & 1 DRAM fetches!
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
)ASM";
    for (int p = 0; p < 4; ++p) {
        char qb[4096];
        std::snprintf(qb, sizeof(qb),
            "  v_and_b32_e32 v6, s60, v%d\n"
            "  ds_swizzle_b32 v7, v6 offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x201f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x101f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  ds_swizzle_b32 v7, v6 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_max_f32_e32 v6, v6, v7\n"
            "  v_mul_f32_e32 v8, s61, v6\n"
            "  v_rcp_f32_e32 v9, v6\n"
            "  v_mul_f32_e32 v9, s62, v9\n"
            "  v_cmp_lt_f32_e32 vcc_lo, 0, v6\n"
            "  v_cndmask_b32_e32 v9, 0, v9, vcc_lo\n"
            "  v_mul_f32_e32 v10, v%d, v9\n"
            "  v_rndne_f32_e32 v10, v10\n"
            "  v_cvt_i32_f32_e32 v10, v10\n"
            "  v_min_i32_e32 v10, s64, v10\n"
            "  v_max_i32_e32 v10, s63, v10\n"
            "  ds_store_b8 v68, v10 offset:%d\n"
            "  v_mov_b32_e32 v11, v10\n"
            "  ds_swizzle_b32 v12, v11 offset:0x201f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  ds_swizzle_b32 v12, v11 offset:0x101f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  ds_swizzle_b32 v12, v11 offset:0x081f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  ds_swizzle_b32 v12, v11 offset:0x041f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_nc_u32_e32 v11, v11, v12\n"
            "  v_cvt_f32_i32_e32 v11, v11\n"
            "  v_mul_f32_e32 v11, v11, v8\n"
            "  ds_swizzle_b32 v12, v11 offset:0x401f\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v13, v11, v12\n"
            "  v_mov_b32_e32 v16, v8\n"
            "  v_mov_b32_e32 v17, v11\n"
            "  v_mov_b32_e32 v18, v12\n"
            "  v_mov_b32_e32 v19, v13\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
            "  s_and_saveexec_b32 s42, vcc_lo\n"
            "  ds_store_b128 v68, v[16:19] offset:%d\n"
            "  s_mov_b32 exec_lo, s42\n",
            40 + p, 40 + p, p * 192, p * 192 + 32);
        s += qb;
    }
    s += R"ASM(  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidk5r8_exit

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_mov_b32_e32 v6, v69
  v_mov_b32_e32 v7, v70
  v_and_b32_e32     v13, 7, v0
  v_and_b32_e32     v5,  2, v13
  v_lshlrev_b32_e32 v5,  3, v5
  v_and_b32_e32     v11, 1, v14
  v_mul_lo_u32      v8,  v11, 384
  v_and_b32_e32     v12, 6, v13
  v_mul_lo_u32      v12, v12, 48
  v_add_nc_u32_e32  v8,  v8,  v12
  v_and_b32_e32     v9,  1,   v13
  v_lshlrev_b32_e32 v9,  4,   v9
  v_add_nc_u32_e32  v9,  v8,  v9

  s_mov_b32 s60, 0x0f0f0f0f
  s_mov_b32 s61, 0x3f3f
  s_mov_b32 s62, 0x3030
  s_mov_b32 s63, 0xf0f0f0f0
  s_mov_b32 s64, 0xaaaaaaaa
  s_mov_b32 s65, 0xff
  s_mov_b32 s66, 0x0f0f

  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v8 offset:32
  ds_load_b128 v[24:27], v9 offset:48
  ds_load_b128 v[28:31], v8 offset:80
  s_waitcnt lgkmcnt(0)
  v_cndmask_b32_e64 v21, v21, v22, s64
  v_cndmask_b32_e64 v29, v29, v30, s64

  s_waitcnt vmcnt(2)
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[32:35], v6, s[70:71]
  global_load_b128 v[36:39], v7, s[70:71]
  s_waitcnt vmcnt(2)
)ASM";
    emit_q4_K_q8_row_s60(s, 48, 52, 2);
    s += R"ASM(  global_load_b128 v[48:51], v6, s[72:73]
  global_load_b128 v[52:55], v7, s[72:73]
  s_waitcnt vmcnt(2)
)ASM";
    emit_q4_K_q8_row_s60(s, 32, 36, 3);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_q4_K_q8_row_s60(s, 48, 52, 4);
    s += R"ASM(  ; 4-step swizzle within each 16-lane half for all 4 pairs!
)ASM";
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
    s += R"ASM(  ; Gather odd rows (r1,r3,r5,r7) from lane 16 -> v[8:11], reorder into v[32:39] = [r0..r7]!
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
  s_cbranch_execz .Lmmidk5r8_exit
  v_mov_b32_e32 v14, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidk5r8_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidk5r8_bf16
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
  s_branch .Lmmidk5r8_st
.Lmmidk5r8_bf16:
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
.Lmmidk5r8_st:
  global_store_b128 v14, v[32:35], s[30:31]
  global_store_b128 v14, v[36:39], s[30:31] offset:16
.Lmmidk5r8_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_mul_mat_small_kn_f32(std::string & s) {
    // F32 batched matmul specialized for tiny K (<= 16), tiny N (<= 8), large M (>= 64):
    // 64 threads parallelize along M (m = wg_x*64 + tid), looping over n=0..N-1 and k=0..K-1.
    // Eliminates millions of tiny split-K workgroups (e.g. Inkling2 BlockAttnRes weighted sums).
    // Uses ka_mul_mat_vec4_t with M stored in pad (offset 0x2c).
    s += R"ASM(
.kernel mul_mat_small_kn_f32
  .workgroup_id x y z
  .vgprs 16
  .sgprs 32
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 64
  .arg by_value 0 64

  s_mov_b32   s20, s4                     ; b = wg_z
  s_load_b128 s[4:7],   s[0:1], 0x0       ; s[4:5]=src0, s[6:7]=src1
  s_load_b128 s[8:11],  s[0:1], 0x10      ; s[8:9]=dst, s10=K, s11=N
  s_load_b128 s[12:15], s[0:1], 0x20      ; s12=nb01, s13=nb11, s14=nb1, s15=M (pad)
  s_load_b128 s[16:19], s[0:1], 0x30      ; s16=nb02, s17=nb12, s18=nb2, s19=r2
  s_waitcnt lgkmcnt(0)

  v_lshl_add_u32   v1, s2, 6, v0          ; m = wg_x * 64 + tid
  v_cmp_gt_u32_e32 vcc_lo, s15, v1
  s_and_saveexec_b32 s21, vcc_lo
  s_cbranch_execz .Lmm_skn_done

  s_mov_b32 s21, s20                      ; b0 = b
  s_cmp_gt_u32 s19, 1
  s_cbranch_scc0 .Lmm_skn_r2_done
  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Lmm_skn_r2_done
  v_cvt_f32_u32_e32 v2, s20
  v_cvt_f32_u32_e32 v3, s19
  v_rcp_f32_e32     v3, v3
  v_mul_f32_e32     v2, v2, v3
  v_cvt_u32_f32_e32 v2, v2
  v_readfirstlane_b32 s21, v2
  s_mul_i32         s22, s21, s19
  s_cmp_gt_u32      s22, s20
  s_cbranch_scc0    .Lmm_skn_r2_lo
  s_sub_u32         s21, s21, 1
  s_sub_u32         s22, s22, s19
.Lmm_skn_r2_lo:
  s_sub_u32         s22, s20, s22
  s_cmp_ge_u32      s22, s19
  s_cbranch_scc0    .Lmm_skn_r2_done
  s_add_u32         s21, s21, 1
.Lmm_skn_r2_done:

  s_mul_i32    s22, s21, s16
  s_mul_hi_u32 s23, s21, s16
  s_add_u32    s4,  s4,  s22
  s_addc_u32   s5,  s5,  s23
  s_mul_i32    s22, s20, s17
  s_mul_hi_u32 s23, s20, s17
  s_add_u32    s6,  s6,  s22
  s_addc_u32   s7,  s7,  s23
  s_mul_i32    s22, s20, s18
  s_mul_hi_u32 s23, s20, s18
  s_add_u32    s8,  s8,  s22
  s_addc_u32   s9,  s9,  s23

  ; p1 = src1 + m * nb11 -> v[2:3], pd = dst + m * nb1 -> v[4:5]
  v_mul_lo_u32        v6, v1, s13
  v_mul_hi_u32        v7, v1, s13
  v_add_co_u32        v2, vcc_lo, s6, v6
  v_add_co_ci_u32_e32 v3, vcc_lo, s7, v7, vcc_lo
  v_mul_lo_u32        v6, v1, s14
  v_mul_hi_u32        v7, v1, s14
  v_add_co_u32        v4, vcc_lo, s8, v6
  v_add_co_ci_u32_e32 v5, vcc_lo, s9, v7, vcc_lo
  v_mov_b32_e32       v11, 0

  s_mov_b32 s22, 0
.Lmm_skn_nloop:
  s_cmp_lt_u32 s22, s11
  s_cbranch_scc0 .Lmm_skn_done
  s_mov_b32 s24, s4
  s_mov_b32 s25, s5
  v_mov_b32_e32 v8, v2
  v_mov_b32_e32 v9, v3
  v_mov_b32_e32 v6, 0
  s_mov_b32 s23, 0
.Lmm_skn_kloop:
  s_cmp_lt_u32 s23, s10
  s_cbranch_scc0 .Lmm_skn_store
  global_load_b32 v10, v11, s[24:25]
  global_load_b32 v7,  v[8:9], off
  s_waitcnt vmcnt(0)
  v_fma_f32       v6, v10, v7, v6
  s_add_u32       s24, s24, 4
  s_addc_u32      s25, s25, 0
  v_add_co_u32        v8, vcc_lo, 4, v8
  v_add_co_ci_u32_e32 v9, vcc_lo, 0, v9, vcc_lo
  s_add_u32       s23, s23, 1
  s_branch .Lmm_skn_kloop
.Lmm_skn_store:
  global_store_b32 v[4:5], v6, off
  v_add_co_u32        v4, vcc_lo, 4, v4
  v_add_co_ci_u32_e32 v5, vcc_lo, 0, v5, vcc_lo
  s_add_u32       s4, s4, s12
  s_addc_u32      s5, s5, 0
  s_add_u32       s22, s22, 1
  s_branch .Lmm_skn_nloop
.Lmm_skn_done:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_fast_matmul_kernels(std::string & s, bool is_gfx12 = false) {
    append_mul_mat_w32_q4_K(s);
    append_mul_mat_w32_q4_K_r2(s);
    append_quantize_f32_to_q8_1_fast(s);
    append_mul_mat_w32_q4_K_q8_r2(s);
    append_mul_mat_qkv3_q4_K_q8_r2(s);
    append_mul_mat_glu_q4_K_q8(s);
    append_mul_mat_vec1_q4_K_q8(s);
    append_mul_mat_id_w32_q4_K_q8_bias_se_r2(s);
    append_hc_up_gate_mean_q4_K_q8(s);
    append_mul_mat_id_glu_q8out_q4_K_bias_se(s);
    append_mul_mat_id_w32_q4_K_q8_k512_r4(s);
    append_mul_mat_w32_q4_K_q8_r2_w1(s);
    append_mul_mat_w32_q8_0_q8_r2_w1(s);
    append_mul_mat_w32_q4_K_k512_r4_lds(s);
    append_mul_mat_id_glu_w32_q4_K_q8_bias_se_r2(s);
    append_mul_mat_id_w32_q4_K_k512_r8_lds(s);
    append_mul_mat_qkv3_q4_K_r2(s);
    append_mul_mat_glu_q4_K(s);
    append_mul_mat_vec1_q4_K(s);
    append_mul_mat_w32_q5_K(s);
    append_mul_mat_id_w32_q4_K(s);
    append_mul_mat_id_w32_q4_K_r2(s);
    append_mul_mat_id_w32_q4_K_bias_se(s);
    append_mul_mat_id_w32_q4_K_bias_se_r2(s);
    append_mul_mat_id_t8_q4_K_bias_se(s);
    append_mul_mat_id_t8_q4_K_bias_se_r2_m5(s);
    append_mul_mat_id_t8_q4_K_bias_se_r4_m4(s);
    append_mul_mat_id_glu_t8_q4_K_bias_se_m5(s);
    append_mul_mat_id_glu_w32_q4_K(s);
    append_mul_mat_w32_q6_K(s, "mul_mat_w32_q6_K", true);
    append_mul_mat_w32_q6_K(s, "mul_mat_w32_q6_K_1w", false);
    append_mul_mat_w32_q6_K_r2(s);
    append_mul_mat_w32_q6_K_r2_m5(s);
    append_mul_mat_w32_q6_K_r2_m3(s);
    append_mul_mat_w32_q6_K_r4_m(s, "mul_mat_w32_q6_K_r4_m3", ".Lmmq6r4m3_", 3);
    append_mul_mat_w32_q6_K_r4_m(s, "mul_mat_w32_q6_K_r4_m4", ".Lmmq6r4m4_", 4);
    append_mul_mat_w32_q6_K_m8(s);
    append_mul_mat_w32_q8_0_m8(s);
    append_mul_mat_w32_q8_0_r2_m5_impl(s, "mul_mat_w32_q8_0_r2_m5", ".Lmmq8r2m5_", false);
    append_mul_mat_w32_q8_0_r2_m5_impl(s, "mul_mat_w32_q8_0_r2_m3", ".Lmmq8r2m3_", true);
    append_mul_mat_qkv3_q6_K_r2(s);
    append_mul_mat_qkv3_q6_K_r2_m5(s);
    append_mul_mat_qkv3_q6_K_r2_m3(s);
    append_mul_mat_qkv3_q6_K_r4_m(s, "mul_mat_qkv3_q6_K_r4_m3", ".Lmmqkv3q6r4m3_", 3);
    append_mul_mat_qkv3_q6_K_r4_m(s, "mul_mat_qkv3_q6_K_r4_m4", ".Lmmqkv3q6r4m4_", 4);
    append_mul_mat_w32_r8_q8_0(s);
    append_mul_mat_vec1_bf16(s);
    append_mul_mat_small_k_f32(s);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_f32",  MM_F32,  false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_f16",  MM_F16,  false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_bf16", MM_BF16, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q8_0", MM_Q8_0, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q4_0", MM_Q4_0, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_mxfp4", MM_MXFP4, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q4_K", MM_Q4_K, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q6_K", MM_Q6_K, false);

    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_f32",  MM_F32,  true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_f16",  MM_F16,  true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_bf16", MM_BF16, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q8_0", MM_Q8_0, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q8_0_se", MM_Q8_0, true, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q4_0", MM_Q4_0, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_mxfp4", MM_MXFP4, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q4_K", MM_Q4_K, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q6_K", MM_Q6_K, true);

    append_mul_mat_w32_kernel(s, "mul_mat_w32_f32",     MM_F32,  false);
    append_mul_mat_w32_kernel(s, "mul_mat_w32_q8_0",    MM_Q8_0, false);
    append_mul_mat_w32_kernel(s, "mul_mat_id_w32_q8_0", MM_Q8_0, true);

    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_f32",  MM_F32);
    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_f16",  MM_F16);
    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_bf16", MM_BF16);
    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_q8_0", MM_Q8_0);

    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_f32",  MM_F32,  is_gfx12);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_f16",  MM_F16,  is_gfx12);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_bf16", MM_BF16, is_gfx12);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_q8_0", MM_Q8_0, is_gfx12);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_q4_K", MM_Q4_K, is_gfx12);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_q6_K", MM_Q6_K, is_gfx12);
    if (is_gfx12) {
        append_mul_mat_wmma_m16_kernel(s, "mul_mat_wmma_f16_m16",  MM_F16);
        append_mul_mat_wmma_m16_kernel(s, "mul_mat_wmma_bf16_m16", MM_BF16);
        append_mul_mat_wmma_m16_kernel(s, "mul_mat_wmma_q8_0_m16", MM_Q8_0);
    }

    append_mul_mat_glu_kernel(s, "mul_mat_glu_f32",     MM_F32,  false);
    append_mul_mat_glu_kernel(s, "mul_mat_glu_q8_0",    MM_Q8_0, false);
    append_mul_mat_glu_kernel(s, "mul_mat_glu_q6_K",    MM_Q6_K, false);
    append_mul_mat_glu_q6_K_m5(s);
    append_mul_mat_glu_q6_K_m3(s);
    append_mul_mat_glu_kernel(s, "mul_mat_id_glu_q8_0", MM_Q8_0, true);
    append_mul_mat_id_wsum_q8_0(s);
    append_mul_mat_vec1_q8_0(s);
    append_mul_mat_vec1_q8_0_m5(s);
    append_mul_mat_vec1_f32(s);
    append_mul_mat_id_t8_q8_0(s);
    append_mul_mat_id_t8_16b(s, "mul_mat_id_t8_bf16", true);
    append_mul_mat_id_t8_16b(s, "mul_mat_id_t8_f16",  false);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_w32_r1_bf16",    true,  1, false);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_w32_r4_bf16",    true,  4, false);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_w32_bf16_r16",   true,  4, false, true);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_w32_r1_f16",     false, 1, false);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_w32_r4_f16",     false, 4, false);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_w32_f16_r16",    false, 4, false, true);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_id_w32_r4_bf16", true,  4, true);
    append_mul_mat_w32_16b_kernel(s, "mul_mat_id_w32_r4_f16",  false, 4, true);
    append_mul_mat_id_wmma_16b_t32(s, "mul_mat_id_wmma_bf16", true,  is_gfx12);
    append_mul_mat_id_wmma_16b_t32(s, "mul_mat_id_wmma_f16",  false, is_gfx12);
    append_mul_mat_id_wmma_kernel(s, "mul_mat_id_wmma_q8_0",   MM_Q8_0);
    append_mul_mat_id_wmma_q8_0_t32(s, is_gfx12);
    append_mul_mat_id_w32_mxfp4(s);
    append_mul_mat_id_wmma_mxfp4_t32(s, is_gfx12);
    append_mul_mat_id_wmma_q4_K_t32(s, is_gfx12);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_pq4_1", MM_PQ4_1, is_gfx12);
    append_mul_mat_id_wmma_pq4_1_t32(s, is_gfx12);
    append_mul_mat_small_kn_f32(s);
    append_pq4_kernels(s);
}

} // namespace ggml_kiln
