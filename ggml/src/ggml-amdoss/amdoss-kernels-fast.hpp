#pragma once

// High-performance GFX11 AMDGCN matmul & MoE kernel generators for ggml-amdoss.
// - mul_mat_vec4_{f32,f16,bf16,q8_0,q4_0}: 4 output rows/WG, 4 wave32s (128 threads) splitting K
//   with vectorized b128/b64 loads, pipelined ds_swizzle_b32 intra-wave reduction, and 64 B LDS combine.
// - mul_mat_id_vec4_{f32,f16,bf16,q8_0,q4_0}: single-dispatch MoE routed expert matmul
//   (.workgroup_id x y z = {n_tile, slot, tok}), 128 threads/WG Split-K, zero host id readback.
// - mul_mat_tile64_{f32,f16,bf16,q8_0}: 64x64x16 LDS-tiled 4x4 register-blocked prefill GEMM
//   (256 threads/WG, bank-conflict-free 68-float LDS stride, 64x weight & activation reuse).

#include <cstdint>
#include <cstdio>
#include <string>

namespace ggml_amdoss {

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
    uint64_t gate_va;    // 0:   Q4_K gate [K, N, n_expert]
    uint64_t up_va;      // 8:   Q4_K up   [K, N, n_expert]
    uint64_t src1_va;    // 16:  F32 x     [K, n_x, n_tok]
    uint64_t ids_va;     // 24:  I32 ids   [n_used, n_tok]
    uint64_t dst_va;     // 32:  F32 dst   [N, n_used, n_tok]
    uint64_t bgate_va;   // 40:  F32/F16 gate lb.bias [N, n_expert]
    uint64_t bup_va;     // 48:  F32/F16 up   lb.bias [N, n_expert]
    uint64_t segate_va;  // 56:  Q8_0 SE gate [K, N, n_se]
    uint64_t seup_va;    // 64:  Q8_0 SE up   [K, N, n_se]
    uint64_t seids_va;   // 72:  I32 se_ids [n_se]
    uint32_t K_blk;      // 80:  K / 256 (Q4_K blocks; Q8_0 blocks = K_blk * 8)
    uint32_t N;          // 84:  output rows
    uint32_t n_expert;   // 88
    uint32_t n_x;        // 92
    uint32_t nb_g1;      // 96
    uint32_t nb_g2;      // 100
    uint32_t nb_u1;      // 104
    uint32_t nb_u2;      // 108
    uint32_t nb11;       // 112
    uint32_t nb12;       // 116
    uint32_t ids_nb0;    // 120
    uint32_t ids_nb1;    // 124
    uint32_t dst_nb1;    // 128
    uint32_t dst_nb2;    // 132
    uint32_t bg_nb1;     // 136
    uint32_t bu_nb1;     // 140
    uint32_t se_nb1;     // 144
    uint32_t se_nb2;     // 148
    uint32_t n_se_flags; // 152: bits[15:0]=n_se, bit[16]=bg_f16, bit[17]=bu_f16
    uint32_t pad0;       // 156
};
static_assert(sizeof(ka_mul_mat_id_glu_q4k_bias_se_t) == 160, "ka_mul_mat_id_glu_q4k_bias_se_t size");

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

enum mm_kind_t {
    MM_F32  = 0,
    MM_F16  = 1,
    MM_BF16 = 2,
    MM_Q8_0 = 3,
    MM_Q4_0 = 4,
    MM_Q4_K = 5,
    MM_Q6_K = 6,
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
        // 128 lanes x 4 floats = 512 floats per iteration!
        s += R"ASM(
  s_and_b32     s18, s16, 0xfffffe00      ; K_vec = K & ~511
  s_mov_b32     s19, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; byte_off = tid * 16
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
inline void append_mul_mat_wmma_kernel(std::string & s, const char * name, mm_kind_t kind) {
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
        s += wbuf;
    }

    s += R"ASM(
  s_barrier
  s_add_u32 s18, s18, 64
  s_branch )ASM" + pfx + R"ASM(kloop

)ASM" + pfx + R"ASM(store:
  ; Lane mapping of WMMA D[r]:
  ;   i = n_local = lane & 15 (from A = src0)
  ;   j = m_local = 2*r + ((lane >> 4) & 1) (from B = src1)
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
  v_add_nc_u32_e32  v46, v43, v41         ; m0 = m_base + wy*32 + half
  v_add_nc_u32_e32  v47, 16,  v46         ; m1 = m0 + 16
)ASM";

    // Emit coalesced stores for C00/C01 (m0 + 2*r) and C10/C11 (m1 + 2*r)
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
                r * 2, m_reg, rlbl.c_str(), c0_base + r, c1_base + r, rlbl.c_str());
            s += sbuf;
        }
    }

    s += "  s_endpgm\n.end_kernel\n";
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
inline void append_mul_mat_id_wmma_q8_0_t32(std::string & s) {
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

  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq8t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int r = 0; r < 16; ++r) {
        char sbuf[1024];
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
            r * 2, r, r, r);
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
// mul_mat_id_wmma_q4_K_t32: Coalesced BK=64 GFX11 WMMA 64x32x64 Q4_K MoE GEMM!
//   Uses moe_plan_t32 (up to 32 pairs/task, 136 B/task), 128 threads (4 waves),
//   14,080 B LDS (4 WGs/CU). Requires K % 256 == 0 (ka.K in elements!).
//   Supports skip_zero (bit 31 of n_x).
// =============================================================================
inline void append_mul_mat_id_wmma_q4_K_t32(std::string & s) {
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

  v_cmp_gt_u32_e32 vcc_lo, s17, v40
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz .Lq4t32_exit
  v_lshlrev_b32_e32 v42, 2, v40
)ASM";
    for (int r = 0; r < 16; ++r) {
        char sbuf[1024];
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
            r * 2, r, r, r);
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

// =============================================================================
// Coalesced BK=64 64x32x64 GFX11 WMMA MoE GEMM for BF16/F16 (moe_plan_t32)!
//   16 rows x 8 lanes/row (b128 = 8 halfs/lane = 64 halfs = 128 B/row, 100% coalesced!),
//   4 W passes + 2 X passes -> 8x v_wmma_f32_16x16x16_{bf16,f16} per barrier pair!
//   Works for ANY (K % 16 == 0). LDS = 14,080 B (4 WGs/CU).
// =============================================================================
inline void append_mul_mat_id_wmma_16b_t32(std::string & s, const char * name, bool is_bf16) {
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
  s_mov_b32         s39, 0x07060302       ; BF16 pack permute mask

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
        s += wb;
    }
    s += "  s_branch " + pfx + "knext\n" + pfx + "wmma4:\n";
    for (int kk = 0; kk < 4; ++kk) {
        int off = kk * 32;
        char wb[512];
        std::snprintf(wb, sizeof(wb),
            "  ds_load_b128 v[16:19], v51 offset:%d\n"
            "  ds_load_b128 v[20:23], v51 offset:%d\n"
            "  ds_load_b128 v[24:27], v52 offset:%d\n"
            "  ds_load_b128 v[28:31], v52 offset:%d\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  %s v[0:7], v[24:31], v[16:23], v[0:7]\n",
            off, off + 16, off, off + 16, wmma_op);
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
  v_cmp_gt_u32_e32  vcc_lo, s17, v48
  s_and_saveexec_b32 s35, vcc_lo
  s_cbranch_execz )ASM" + pfx + R"ASM(exit
  v_lshlrev_b32_e32 v50, 2, v48
)ASM";
    for (int k = 0; k < 16; ++k) {
        if (k == 8) {
            s += "  s_cmp_gt_u32 s29, 16\n  s_cbranch_scc0 " + pfx + "exit\n";
        }
        char sb[1024];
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
            k * 2, pfx.c_str(), k, k, pfx.c_str(), k);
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
.Lmmw32q4k_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmw32q4k_reduce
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

  s_and_b32         s18, s16, 0xfffffffe  ; K_2 = K_blk & ~1
  s_mov_b32         s25, 0
.Lmmw32q6r2_lp2:
  s_cmp_lt_u32  s25, s18
  s_cbranch_scc0 .Lmmw32q6r2_tail
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:256
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_b32  v22, v8, s[8:9]
  global_load_u16  v23, v6, s[10:11]
  global_load_b32  v24, v7, s[10:11]
  global_load_b32  v25, v8, s[10:11]
  global_load_b128 v[31:34], v5, s[34:35] offset:1024
  global_load_b128 v[35:38], v5, s[34:35] offset:1280
  global_load_u16  v39, v6, s[8:9]   offset:210
  global_load_b32  v40, v7, s[8:9]   offset:210
  global_load_b32  v41, v8, s[8:9]   offset:210
  global_load_u16  v42, v6, s[10:11] offset:210
  global_load_b32  v43, v7, s[10:11] offset:210
  global_load_b32  v44, v8, s[10:11] offset:210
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
    emit_q6_blk(31, 35, 6,  39, 40, 41, 3,  42, 43, 44, 0);
    s += R"ASM(  v_add_nc_u32_e32  v6,  420,  v6
  v_add_nc_u32_e32  v7,  420,  v7
  v_add_nc_u32_e32  v8,  420,  v8
  v_add_nc_u32_e32  v5,  2048, v5
  s_add_u32         s25, s25,  2
  s_branch .Lmmw32q6r2_lp2

.Lmmw32q6r2_tail:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmw32q6r2_reduce
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[34:35] offset:256
  global_load_u16  v20, v6, s[8:9]
  global_load_b32  v21, v7, s[8:9]
  global_load_b32  v22, v8, s[8:9]
  global_load_u16  v23, v6, s[10:11]
  global_load_b32  v24, v7, s[10:11]
  global_load_b32  v25, v8, s[10:11]
)ASM";
    emit_q6_blk(12, 16, 6, 20, 21, 22, 3, 23, 24, 25, 0);
    s += ".Lmmw32q6r2_reduce:\n";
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
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmw32q6r2_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_ge_u32  s25, 2
  s_cbranch_scc0 .Lmmw32q6r2_st1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmw32q6r2_exit
.Lmmw32q6r2_st1:
  global_store_b32 v32, v1, s[30:31]
.Lmmw32q6r2_exit:
  s_endpgm
.end_kernel
)ASM";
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

  s_bitcmp1_b32 s55, 17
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
// mul_mat_id_glu_w32_q4_K_bias_se: Zero-LDS WG=128 (8 rows/WG) fused MoE
//   Q4_K Gate+Up+SwiGLU + lb.bias + inline Q8_0 Super-Experts (25-27 nodes -> 1 launch)!
//   Grid = { ceil(N/8), n_used, n_tok }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_id_glu_w32_q4_K_bias_se(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_glu_w32_q4_K_bias_se
  .workgroup_id x y z
  .vgprs 40
  .sgprs 64
  .lds 0
  .kernarg_size 160
  .max_workgroup_size 128
  .arg by_value 0 160

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=gate_va, s[10:11]=up_va
  s_load_b128 s[12:15], s[0:1], 0x10      ; s[12:13]=src1_va, s[14:15]=ids_va
  s_load_b64  s[30:31], s[0:1], 0x20      ; s[30:31]=dst_va
  s_load_b64  s[50:51], s[0:1], 0x48      ; s[50:51]=seids_va
  s_load_b128 s[16:19], s[0:1], 0x50      ; s16=K_blk, s17=N, s18=n_expert, s19=n_x
  s_load_b128 s[20:23], s[0:1], 0x60      ; s20=nb_g1, s21=nb_g2, s22=nb_u1, s23=nb_u2
  s_load_b128 s[24:27], s[0:1], 0x70      ; s24=nb11, s25=nb12, s26=ids_nb0, s27=ids_nb1
  s_load_b128 s[40:43], s[0:1], 0x80      ; s40=dst_nb1, s41=dst_nb2, s42=bg_nb1, s43=bu_nb1
  s_load_b128 s[52:55], s[0:1], 0x90      ; s52=se_nb1, s53=se_nb2, s54=n_se_flags, s55=pad
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3                ; wg_x * 8
  s_lshl_b32   s29, s29, 1                ; wave_id * 2
  s_add_u32    s28, s28, s29              ; r0
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidgluq4bse_exit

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

  ; x_ptr = src1 + [slot*nb11] + tok*nb12 -> s[34:35]
  s_mov_b32    s34, s12
  s_mov_b32    s35, s13
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidgluq4bse_nox
  s_mul_i32    s32, s3, s24
  s_mul_hi_u32 s33, s3, s24
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidgluq4bse_nox:
  s_mul_i32    s32, s4, s25
  s_mul_hi_u32 s33, s4, s25
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33

  ; Load e = ids[slot, tok] -> s29 and check against se_ids[0..n_se-1]
  s_mul_i32    s32, s3, s26
  s_mul_i32    s33, s4, s27
  s_add_u32    s32, s32, s33
  s_load_b32   s29, s[14:15], s32
  s_and_b32    s45, s54, 0xffff           ; n_se
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidgluq4bse_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s46, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidgluq4bse_se_path
  s_mov_b32    s46, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidgluq4bse_se_path
  s_mov_b32    s46, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidgluq4bse_se_path
  s_mov_b32    s46, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidgluq4bse_se_path
  s_branch .Lmmidgluq4bse_q4k_path
.Lmmidgluq4bse_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s46, 0
.Lmmidgluq4bse_se_lp0:
  s_cmp_lt_u32 s46, s45
  s_cbranch_scc0 .Lmmidgluq4bse_q4k_path
  s_lshl_b32   s32, s46, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidgluq4bse_se_path
  s_add_u32    s46, s46, 1
  s_branch .Lmmidgluq4bse_se_lp0

  ; ---- Q8_0 Super-Expert Gate+Up+SwiGLU path (no bias, s44 = 0) ----
.Lmmidgluq4bse_se_path:
  s_mov_b32    s44, 0
  s_load_b64   s[8:9],   s[0:1], 0x38     ; segate_va
  s_load_b64   s[12:13], s[0:1], 0x40     ; seup_va
  s_sub_u32    s36, s17, 1
  s_add_u32    s37, s28, 1
  s_min_u32    s37, s37, s36
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s46, s53
  s_mul_hi_u32 s33, s46, s53
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33

  s_mul_i32    s32, s37, s52
  s_mul_hi_u32 s33, s37, s52
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_add_u32    s14, s12, s32
  s_addc_u32   s15, s13, s33

  s_mul_i32    s32, s28, s52
  s_mul_hi_u32 s33, s28, s52
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_add_u32    s12, s12, s32
  s_addc_u32   s13, s13, s33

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
  s_lshl_b32        s16, s16, 3           ; K_q8 = K_blk * 8
  s_mov_b32         s25, 0
.Lmmidgluq4bse_se_loop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidgluq4bse_reduce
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
  s_branch .Lmmidgluq4bse_se_loop

  ; ---- Normal Q4_K + lb.bias Gate+Up+SwiGLU path (s44 = 1) ----
.Lmmidgluq4bse_q4k_path:
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidgluq4bse_zero
  s_mov_b32    s44, 1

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
.Lmmidgluq4bse_qloop:
  s_cmp_lt_u32  s25, s16
  s_cbranch_scc0 .Lmmidgluq4bse_reduce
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
  s_branch .Lmmidgluq4bse_qloop

.Lmmidgluq4bse_reduce:
)ASM";
    append_swizzle_reduce4(s);
    s += R"ASM(  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidgluq4bse_exit

  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidgluq4bse_swiglu

  ; Load bgate_va (0x28) and bup_va (0x30) and add biases to v1..v4
  s_load_b64   s[48:49], s[0:1], 0x28
  s_load_b64   s[56:57], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s29, s42
  s_mul_hi_u32 s33, s29, s42
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_mul_i32    s32, s29, s43
  s_mul_hi_u32 s33, s29, s43
  s_add_u32    s56, s56, s32
  s_addc_u32   s57, s57, s33

  s_bitcmp1_b32 s54, 16
  s_cbranch_scc1 .Lmmidgluq4bse_bg_f16
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_cmp_lt_u32 s25, 2
  s_cbranch_scc1 .Lmmidgluq4bse_bg_f32_1
  global_load_b64 v[33:34], v32, s[48:49]
  s_branch .Lmmidgluq4bse_bu_start
.Lmmidgluq4bse_bg_f32_1:
  global_load_b32 v33, v32, s[48:49]
  v_mov_b32_e32   v34, 0
  s_branch .Lmmidgluq4bse_bu_start
.Lmmidgluq4bse_bg_f16:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_cmp_lt_u32 s25, 2
  s_cbranch_scc1 .Lmmidgluq4bse_bg_f16_1
  global_load_b32 v33, v32, s[48:49]
  s_branch .Lmmidgluq4bse_bu_start
.Lmmidgluq4bse_bg_f16_1:
  global_load_u16 v33, v32, s[48:49]

.Lmmidgluq4bse_bu_start:
  s_bitcmp1_b32 s54, 17
  s_cbranch_scc1 .Lmmidgluq4bse_bu_f16
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s56, s56, s32
  s_addc_u32   s57, s57, s33
  s_cmp_lt_u32 s25, 2
  s_cbranch_scc1 .Lmmidgluq4bse_bu_f32_1
  global_load_b64 v[35:36], v32, s[56:57]
  s_branch .Lmmidgluq4bse_b_add
.Lmmidgluq4bse_bu_f32_1:
  global_load_b32 v35, v32, s[56:57]
  v_mov_b32_e32   v36, 0
  s_branch .Lmmidgluq4bse_b_add
.Lmmidgluq4bse_bu_f16:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
  s_add_u32    s56, s56, s32
  s_addc_u32   s57, s57, s33
  s_cmp_lt_u32 s25, 2
  s_cbranch_scc1 .Lmmidgluq4bse_bu_f16_1
  global_load_b32 v35, v32, s[56:57]
  s_branch .Lmmidgluq4bse_b_add
.Lmmidgluq4bse_bu_f16_1:
  global_load_u16 v35, v32, s[56:57]

.Lmmidgluq4bse_b_add:
  s_waitcnt vmcnt(0)
  s_bitcmp1_b32 s54, 16
  s_cbranch_scc0 .Lmmidgluq4bse_bg_ready
  v_lshrrev_b32_e32 v34, 16, v33
  v_cvt_f32_f16_e32 v33, v33
  v_cvt_f32_f16_e32 v34, v34
.Lmmidgluq4bse_bg_ready:
  s_bitcmp1_b32 s54, 17
  s_cbranch_scc0 .Lmmidgluq4bse_bu_ready
  v_lshrrev_b32_e32 v36, 16, v35
  v_cvt_f32_f16_e32 v35, v35
  v_cvt_f32_f16_e32 v36, v36
.Lmmidgluq4bse_bu_ready:
  v_add_f32_e32 v1, v1, v33
  v_add_f32_e32 v2, v2, v34
  v_add_f32_e32 v3, v3, v35
  v_add_f32_e32 v4, v4, v36

.Lmmidgluq4bse_swiglu:
  v_mul_f32_e32 v33, 0xbfb8aa3b, v1
  v_mul_f32_e32 v34, 0xbfb8aa3b, v2
  v_exp_f32_e32 v33, v33
  v_exp_f32_e32 v34, v34
  v_add_f32_e32 v33, 0x3f800000, v33
  v_add_f32_e32 v34, 0x3f800000, v34
  v_rcp_f32_e32 v33, v33
  v_rcp_f32_e32 v34, v34
  v_mul_f32_e32 v1,  v1, v33
  v_mul_f32_e32 v2,  v2, v34
  v_mul_f32_e32 v1,  v1, v3
  v_mul_f32_e32 v2,  v2, v4

  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidgluq4bse_st1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidgluq4bse_exit
.Lmmidgluq4bse_st1:
  global_store_b32 v32, v1, s[30:31]
  s_branch .Lmmidgluq4bse_exit

.Lmmidgluq4bse_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidgluq4bse_exit
  s_sub_u32     s25, s17, s28
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v1,  0
  v_mov_b32_e32 v2,  0
  s_cmp_lt_u32  s25, 2
  s_cbranch_scc1 .Lmmidgluq4bse_z1
  global_store_b64 v32, v[1:2], s[30:31]
  s_branch .Lmmidgluq4bse_exit
.Lmmidgluq4bse_z1:
  global_store_b32 v32, v1, s[30:31]
.Lmmidgluq4bse_exit:
  s_endpgm
.end_kernel
)ASM";
}

// =============================================================================
// mul_mat_w32_r1_f32: Zero-LDS, zero-s_barrier WG=128 (4 waves x 1 row = 4 rows/WG)
//   2x-unrolled b128 F32 matvec (K % 4 == 0). Targets MoE routers [2048, 256].
//   Grid = { ceil(N/4), M, ne2 }, WG = { 128, 1, 1 }, LDS = 0.
// =============================================================================
inline void append_mul_mat_w32_r1_f32(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_r1_f32
  .workgroup_id x y z
  .vgprs 32
  .sgprs 48
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; s[8:9]=src0, s[10:11]=src1
  s_load_b64  s[14:15], s[0:1], 0x10      ; s[14:15]=dst
  s_load_b64  s[16:17], s[0:1], 0x18      ; s16=K (floats, mult of 4), s17=N
  s_load_b128 s[20:23], s[0:1], 0x20      ; s20=nb01, s21=nb11, s22=nb1, s23=pad
  s_load_b128 s[40:43], s[0:1], 0x30      ; s40=nb02, s41=nb12, s42=nb2, s43=r2
  v_lshrrev_b32_e32 v1, 5, v0             ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_eq_u32 s4, 0
  s_cbranch_scc1 .Lmmw32f32_noz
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
  s_cbranch_scc1 .Lmmw32f32_zdiv_done
  s_mov_b32    s44, 0
  s_mov_b32    s45, s4
.Lmmw32f32_zdiv:
  s_cmp_ge_u32 s45, s43
  s_cbranch_scc0 .Lmmw32f32_zdiv_done
  s_sub_u32    s45, s45, s43
  s_add_u32    s44, s44, 1
  s_branch .Lmmw32f32_zdiv
.Lmmw32f32_zdiv_done:
  s_mul_i32    s32, s44, s40
  s_mul_hi_u32 s33, s44, s40
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
.Lmmw32f32_noz:

  s_lshl_b32   s28, s2, 2                 ; wg_x * 4
  s_add_u32    s28, s28, s29              ; r = wg_x*4 + wave_id
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmw32f32_exit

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
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; src0_row = src0 + r*nb01 -> s[8:9]
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  v_lshlrev_b32_e32 v5, 4, v0             ; lane * 16 B
  s_lshr_b32    s16, s16, 2               ; k4 = K / 4
  s_and_b32     s18, s16, 0xffffffc0      ; k4 & ~63 (256 floats/iter)
  s_mov_b32     s19, 0
.Lmmw32f32_u2:
  s_cmp_lt_u32  s19, s18
  s_cbranch_scc0 .Lmmw32f32_tail
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[8:9]
  global_load_b128 v[20:23], v5, s[34:35] offset:512
  global_load_b128 v[24:27], v5, s[8:9]   offset:512
  s_waitcnt vmcnt(2)
  v_fmac_f32_e32 v1, v12, v16
  v_fmac_f32_e32 v2, v13, v17
  v_fmac_f32_e32 v3, v14, v18
  v_fmac_f32_e32 v4, v15, v19
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v20, v24
  v_fmac_f32_e32 v2, v21, v25
  v_fmac_f32_e32 v3, v22, v26
  v_fmac_f32_e32 v4, v23, v27
  v_add_nc_u32_e32 v5, 1024, v5
  s_add_u32     s19, s19, 64
  s_branch .Lmmw32f32_u2
.Lmmw32f32_tail:
  s_cmp_lt_u32  s19, s16
  s_cbranch_scc0 .Lmmw32f32_red
  v_add_nc_u32_e32 v6, s19, v0
  v_cmp_gt_u32_e32 vcc_lo, s16, v6
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lmmw32f32_tail_nx
  global_load_b128 v[12:15], v5, s[34:35]
  global_load_b128 v[16:19], v5, s[8:9]
  s_waitcnt vmcnt(0)
  v_fmac_f32_e32 v1, v12, v16
  v_fmac_f32_e32 v2, v13, v17
  v_fmac_f32_e32 v3, v14, v18
  v_fmac_f32_e32 v4, v15, v19
.Lmmw32f32_tail_nx:
  s_mov_b32 exec_lo, s36
  v_add_nc_u32_e32 v5, 512, v5
  s_add_u32     s19, s19, 32
  s_branch .Lmmw32f32_tail
.Lmmw32f32_red:
  v_add_f32_e32 v1, v1, v2
  v_add_f32_e32 v3, v3, v4
  v_add_f32_e32 v1, v1, v3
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
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Lmmw32f32_exit
  v_mov_b32_e32 v2, 0
  global_store_b32 v2, v1, s[30:31]
.Lmmw32f32_exit:
  s_endpgm
.end_kernel
)ASM";
}

inline void append_fast_matmul_kernels(std::string & s) {
    append_mul_mat_w32_q4_K(s);
    append_mul_mat_id_w32_q4_K(s);
    append_mul_mat_id_w32_q4_K_r2(s);
    append_mul_mat_id_w32_q4_K_bias_se(s);
    append_mul_mat_id_glu_w32_q4_K_bias_se(s);
    append_mul_mat_id_glu_w32_q4_K(s);
    append_mul_mat_w32_q6_K(s, "mul_mat_w32_q6_K", true);
    append_mul_mat_w32_q6_K(s, "mul_mat_w32_q6_K_1w", false);
    append_mul_mat_w32_q6_K_r2(s);
    append_mul_mat_w32_r8_q8_0(s);
    append_mul_mat_vec1_bf16(s);
    append_mul_mat_small_k_f32(s);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_f32",  MM_F32,  false);
    append_mul_mat_w32_r1_f32(s);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_f16",  MM_F16,  false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_bf16", MM_BF16, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q8_0", MM_Q8_0, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q4_0", MM_Q4_0, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q4_K", MM_Q4_K, false);
    append_mul_mat_vec4_kernel(s, "mul_mat_vec4_q6_K", MM_Q6_K, false);

    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_f32",  MM_F32,  true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_f16",  MM_F16,  true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_bf16", MM_BF16, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q8_0", MM_Q8_0, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q8_0_se", MM_Q8_0, true, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q4_0", MM_Q4_0, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q4_K", MM_Q4_K, true);
    append_mul_mat_vec4_kernel(s, "mul_mat_id_vec4_q6_K", MM_Q6_K, true);

    append_mul_mat_w32_kernel(s, "mul_mat_w32_f32",     MM_F32,  false);
    append_mul_mat_w32_kernel(s, "mul_mat_w32_q8_0",    MM_Q8_0, false);
    append_mul_mat_w32_kernel(s, "mul_mat_id_w32_q8_0", MM_Q8_0, true);

    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_f32",  MM_F32);
    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_f16",  MM_F16);
    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_bf16", MM_BF16);
    append_mul_mat_tile64_kernel(s, "mul_mat_tile64_q8_0", MM_Q8_0);

    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_f32",  MM_F32);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_f16",  MM_F16);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_bf16", MM_BF16);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_q8_0", MM_Q8_0);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_q4_K", MM_Q4_K);
    append_mul_mat_wmma_kernel(s, "mul_mat_wmma_q6_K", MM_Q6_K);

    append_mul_mat_glu_kernel(s, "mul_mat_glu_f32",     MM_F32,  false);
    append_mul_mat_glu_kernel(s, "mul_mat_glu_q8_0",    MM_Q8_0, false);
    append_mul_mat_glu_kernel(s, "mul_mat_glu_q6_K",    MM_Q6_K, false);
    append_mul_mat_glu_kernel(s, "mul_mat_id_glu_q8_0", MM_Q8_0, true);
    append_mul_mat_id_wsum_q8_0(s);
    append_mul_mat_vec1_q8_0(s);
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
    append_mul_mat_id_wmma_16b_t32(s, "mul_mat_id_wmma_bf16", true);
    append_mul_mat_id_wmma_16b_t32(s, "mul_mat_id_wmma_f16",  false);
    append_mul_mat_id_wmma_kernel(s, "mul_mat_id_wmma_q8_0",   MM_Q8_0);
    append_mul_mat_id_wmma_q8_0_t32(s);
    append_mul_mat_id_wmma_q4_K_t32(s);
}

} // namespace ggml_amdoss
