#pragma once

// =================================================================================================
// Native GFX11 Wave32 (auto-lowered to GFX9 Wave64 with 0 hazards) Extreme KV-Cache Compression
// Kernels for ggml-kiln (zero ROCm / zero HIP / zero LLVM):
//
//   1. TurboQuant / PolarQuant + 1-bit QJL (Google Research, 2025/2026)
//      - kv_tq_qjl_pack_f32       : FWHT + Lloyd-Max 2/3-bit + optional 1-bit QJL pack
//      - fattn_tq_qjl_decode_f32  : 4-Wave32 Split-KV fused decode + DuoAttention streaming mask
//                                   + optional FP16 V + single final JL^T / FWHT^T unrotation
//
//   2. OSCAR (Together AI, ICLR 2026)
//      - kv_oscar_pack_f32        : Orthogonal covariance rotation + clipped INT2 pack (2.25 bpw)
//      - fattn_oscar_decode_f32   : 4-Wave32 Split-KV fused INT2 decode + exact FP16 sink/recent
//                                   + single final R_V^T unrotation
//
//   3. The 2KB Token / KVBits (Lucian Bicsi, Dec 2026)
//      - kv_2kb_encode_f32        : Shared cross-layer INT4 Q4_0-compatible block encoder (18 B/32)
//      - fattn_2kb_decode_f32     : 2-Wave32 Split-KV cyclic sector-sharded direct INT4 code-space
//                                   attention (folds q -> q_code, accumulates z_code, projects W_V
//                                   once - zero BF16/FP16 KV unpacking!)
// =================================================================================================

#include <cstdint>
#include <string>

namespace ggml_kiln {

// -------------------------------------------------------------------------------------------------
// Packed Kernarg Structs (field offsets match .kernarg_size and s_load_* offsets below)
// -------------------------------------------------------------------------------------------------

struct alignas(8) ka_kv_tq_qjl_pack_t {
    uint64_t src_va;      //   0: [n_vec, d] FP32
    uint64_t dst_va;      //   8: [n_vec, dst_stride] uint8_t
    uint32_t d;           //  16: 64, 128, or 256
    uint32_t bits;        //  20: 2 or 3
    uint32_t with_qjl;    //  24: 0 or 1
    uint32_t dst_stride;  //  28: bytes per packed vector
    uint32_t rot_m[8];    //  32: 256 SplitMix64 sign bits for FWHT rotation
    uint32_t jl_m[8];     //  64: 256 SplitMix64 sign bits for QJL projection
    uint32_t src_stride;  //  96: bytes per input vector (default d * 4)
    uint32_t pad;         // 100
};
static_assert(sizeof(ka_kv_tq_qjl_pack_t) == 104, "ka_kv_tq_qjl_pack_t size");

struct alignas(8) ka_fattn_tq_qjl_decode_t {
    uint64_t q_va;          //   0: [n_head_q, d] FP32
    uint64_t k_packed_va;   //   8: [n_head_kv, n_kv, k_stride] uint8_t
    uint64_t v_packed_va;   //  16: [n_head_kv, n_kv, v_stride] uint8_t (0 if v_fp16_va != 0)
    uint64_t v_fp16_va;     //  24: optional [n_head_kv, n_kv, d] FP16 (0 if packed V)
    uint64_t out_va;        //  32: [n_head_q, d] FP32
    uint64_t duo_va;        //  40: optional [n_head_kv] uint8_t streaming head mask (0 = off)
    uint32_t n_head_q;      //  48
    uint32_t n_head_kv;     //  52
    uint32_t n_kv;          //  56
    uint32_t d;             //  60: 64, 128, or 256
    uint32_t k_bits;        //  64: 2 or 3
    uint32_t v_bits;        //  68: 2 or 3
    uint32_t k_with_qjl;    //  72: 0 or 1
    uint32_t v_with_qjl;    //  76: 0 or 1
    uint32_t k_stride;      //  80: bytes per packed K vector
    uint32_t v_stride;      //  84: bytes per packed V vector
    float    scale_log2e;   //  88: scale * 1.4426950408889634f
    uint32_t duo_sink;      //  92
    uint32_t duo_window;    //  96
    uint32_t gqa;           // 100: n_head_q / n_head_kv
    uint32_t rot_m[8];      // 104: 256 SplitMix64 sign bits for FWHT rotation
    uint32_t jl_m[8];       // 136: 256 SplitMix64 sign bits for QJL projection
};
static_assert(sizeof(ka_fattn_tq_qjl_decode_t) == 168, "ka_fattn_tq_qjl_decode_t size");

struct alignas(8) ka_kv_oscar_pack_t {
    uint64_t src_va;      //  0: [n_vec, d] FP32
    uint64_t rot_va;      //  8: optional [n_head_kv, d, d] FP32 (0 = identity)
    uint64_t dst_va;      // 16: [n_vec, dst_stride] uint8_t
    uint32_t d;           // 24: 64, 128, or 256 (multiple of 4)
    uint32_t dst_stride;  // 28: 4 + d/4
    uint32_t vecs_per_h;  // 32: vectors per kv head (0 -> single shared R[d,d])
    float    clip_sigma;  // 36: >0 clips to mean +/- clip_sigma*sd; <=0 uses min/max
    uint32_t src_stride;  // 40: bytes per input vector
    uint32_t pad;         // 44
};
static_assert(sizeof(ka_kv_oscar_pack_t) == 48, "ka_kv_oscar_pack_t size");

struct alignas(8) ka_fattn_oscar_decode_t {
    uint64_t q_va;          //  0: [n_head_q, d] FP32
    uint64_t k_packed_va;   //  8: [n_head_kv, n_kv, stride] uint8_t
    uint64_t v_packed_va;   // 16: [n_head_kv, n_kv, stride] uint8_t
    uint64_t rot_k_va;      // 24: optional [n_head_kv, d, d] FP32 (0 = identity)
    uint64_t rot_v_va;      // 32: optional [n_head_kv, d, d] FP32 (0 = identity)
    uint64_t k_exact_va;    // 40: optional [n_head_kv, n_kv, d] FP16
    uint64_t v_exact_va;    // 48: optional [n_head_kv, n_kv, d] FP16
    uint64_t out_va;        // 56: [n_head_q, d] FP32
    uint32_t n_head_q;      // 64
    uint32_t n_head_kv;     // 68
    uint32_t n_kv;          // 72
    uint32_t d;             // 76: 64, 128, or 256
    uint32_t stride;        // 80: 4 + d/4
    uint32_t gqa;           // 84: n_head_q / n_head_kv
    float    scale_log2e;   // 88: scale * 1.4426950408889634f
    uint32_t n_sink;        // 92
    uint32_t recent_start;  // 96: (n_recent > 0 && n_kv > n_recent) ? (n_kv - n_recent) : n_kv
    uint32_t has_exact;     // 100: 1 if k_exact_va && v_exact_va else 0
};
static_assert(sizeof(ka_fattn_oscar_decode_t) == 104, "ka_fattn_oscar_decode_t size");

struct alignas(8) ka_kv_2kb_encode_t {
    uint64_t src_va;        //  0: [n_tok, d_lat] FP32
    uint64_t dst_va;        //  8: [n_tok, n_lat_blocks * 18] uint8_t
    uint32_t n_lat_blocks;  // 16: d_lat / 32
    uint32_t src_stride;    // 20: d_lat * 4
    uint32_t dst_stride;    // 24: n_lat_blocks * 18
    uint32_t pad;           // 28
};
static_assert(sizeof(ka_kv_2kb_encode_t) == 32, "ka_kv_2kb_encode_t size");

struct alignas(8) ka_fattn_2kb_decode_t {
    uint64_t q_va;            //   0: [n_head_q, d_head] FP32
    uint64_t codes_va;        //   8: [n_kv, tok_stride] uint8_t (shared cross-layer INT4 codes)
    uint64_t wk_va;           //  16: [n_head_kv, d_head, d_slice] FP32
    uint64_t wv_va;           //  24: [n_head_kv, d_head, d_slice] FP32
    uint64_t k_exact_va;      //  32: optional [n_head_kv, n_kv, d_head] FP16
    uint64_t v_exact_va;      //  40: optional [n_head_kv, n_kv, d_head] FP16
    uint64_t out_va;          //  48: [n_head_q, d_head] FP32
    uint32_t n_head_q;        //  56
    uint32_t n_head_kv;       //  60
    uint32_t n_kv;            //  64
    uint32_t d_head;          //  68: <= 256
    uint32_t n_lat_blocks;    //  72: d_lat / 32
    uint32_t slice_block_off; //  76: cyclic starting block for this layer
    uint32_t slice_blocks;    //  80: <= 128 (d_slice <= 4096)
    uint32_t tok_stride;      //  84: n_lat_blocks * 18
    uint32_t gqa;             //  88: n_head_q / n_head_kv
    float    scale_log2e;     //  92: scale * 1.4426950408889634f
    uint32_t n_sink;          //  96
    uint32_t recent_start;    // 100
    uint32_t has_exact;       // 104
    uint32_t pad;             // 108
};
static_assert(sizeof(ka_fattn_2kb_decode_t) == 112, "ka_fattn_2kb_decode_t size");

inline void append_kv_compress_kernels(std::string & s) {
    // =========================================================================
    // 1. kv_tq_qjl_pack_f32
    //    Grid: (n_vec, 1, 1), WG: (32, 1, 1) - 1 Wave32 per vector (0 barriers)
    //    LDS:
    //      0x000..0x3ff (1024 B): u[0..255] FP32
    //      0x400..0x7ff (1024 B): q_idx[0..255] U32
    //      0x800..0x81f (  32 B): rot_m[0..7] U32
    //      0x820..0x83f (  32 B): jl_m[0..7] U32
    //      0x840..0x86f (  48 B): centroids c2[4] + c3[8] FP32
    // =========================================================================
    s += R"ASM(
.kernel kv_tq_qjl_pack_f32
  .workgroup_id x
  .vgprs 32
  .sgprs 48
  .lds 2176
  .kernarg_size 104

  s_load_b64  s[4:5],   s[0:1], 0      ; src_va
  s_load_b64  s[6:7],   s[0:1], 8      ; dst_va
  s_load_b32  s8,       s[0:1], 16     ; d
  s_load_b32  s9,       s[0:1], 20     ; bits (2 or 3)
  s_load_b32  s10,      s[0:1], 24     ; with_qjl (0 or 1)
  s_load_b32  s11,      s[0:1], 28     ; dst_stride
  s_load_b32  s12,      s[0:1], 96     ; src_stride
  s_waitcnt   lgkmcnt(0)

  ; Copy rot_m[0..7] & jl_m[0..7] (16 dwords from kernarg +32..+95) into LDS[0x800..0x83f]
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_lshlrev_b32_e32 v1, 2, v0          ; byte off 0..60
  v_add_nc_u32_e32  v2, 32, v1
  global_load_b32   v3, v2, s[0:1]
  s_waitcnt         vmcnt(0)
  v_add_nc_u32_e32  v4, 0x800, v1
  ds_store_b32      v4, v3
  s_mov_b32         exec_lo, s13

  ; Initialize centroid LUT in LDS[0x840..0x86f] (lanes 0..11)
  ; c2: -1.510418, -0.452780, +0.452780, +1.510418
  ; c3: -2.151946, -1.343909, -0.756005, -0.245094, +0.245094, +0.756005, +1.343909, +2.151946
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_mov_b32_e32 v1, 0x840
  v_mov_b32_e32 v2, 0xbfc1555a         ; -1.510418
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x844
  v_mov_b32_e32 v2, 0xbee7d25f         ; -0.452780
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x848
  v_mov_b32_e32 v2, 0x3ee7d25f         ; +0.452780
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x84c
  v_mov_b32_e32 v2, 0x3fc1555a         ; +1.510418
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x850
  v_mov_b32_e32 v2, 0xc009b988         ; -2.151946
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x854
  v_mov_b32_e32 v2, 0xbfac050e         ; -1.343909
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x858
  v_mov_b32_e32 v2, 0xbf418987         ; -0.756005
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x85c
  v_mov_b32_e32 v2, 0xbe7af937         ; -0.245094
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x860
  v_mov_b32_e32 v2, 0x3e7af937         ; +0.245094
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x864
  v_mov_b32_e32 v2, 0x3f418987         ; +0.756005
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x868
  v_mov_b32_e32 v2, 0x3fac050e         ; +1.343909
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x86c
  v_mov_b32_e32 v2, 0x4009b988         ; +2.151946
  ds_store_b32  v1, v2
  s_mov_b32     exec_lo, s13
  s_waitcnt     lgkmcnt(0)

  ; Compute per-vector base pointers: src += wg_x * src_stride, dst += wg_x * dst_stride
  s_mul_i32     s14, s2, s12
  s_mul_hi_u32  s15, s2, s12
  s_add_u32     s4,  s4, s14
  s_addc_u32    s5,  s5, s15

  s_mul_i32     s14, s2, s11
  s_mul_hi_u32  s15, s2, s11
  s_add_u32     s6,  s6, s14
  s_addc_u32    s7,  s7, s15

  ; 1) Load x[0..d-1], accumulate sum-of-squares in v10, apply rot_m signs, store to LDS[0..4*d-4]
  v_mov_b32_e32 v10, 0
  s_mov_b32     s16, 0                 ; base = 0
.Ltqp_load:
  v_add_nc_u32_e32  v1, s16, v0        ; i = base + lane
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[4:5]
  ; Load rot_m[i >> 5]
  v_lshrrev_b32_e32 v4, 5, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x800, v4
  ds_load_b32       v5, v4
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_fma_f32         v10, v3, v3, v10
  ; Extract sign bit: bit = (rot_m >> (i & 31)) & 1; bit==0 -> flip sign bit (xor 0x80000000)
  v_and_b32_e32     v6, 31, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_xor_b32_e32     v7, 0x80000000, v3
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  ds_store_b32      v2, v3
  s_add_u32         s16, s16, 32
  s_cmp_lt_u32      s16, s8
  s_cbranch_scc1    .Ltqp_load
  s_waitcnt         lgkmcnt(0)

  ; Wave32 reduction for norm_sq (v10)
  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  v_sqrt_f32_e32 v10, v10              ; v10 = norm_x
  v_readfirstlane_b32 s18, v10         ; s18 = norm_x

  ; If norm_x == 0, zero-fill dst_stride bytes and return
  s_and_b32     s19, s18, 0x7fffffff
  s_cmp_eq_u32  s19, 0
  s_cbranch_scc0 .Ltqp_nonzero
  v_mov_b32_e32 v2, 0
  s_mov_b32     s16, 0
.Ltqp_zloop:
  v_add_nc_u32_e32 v1, s16, v0
  v_cmp_gt_u32_e32 vcc_lo, s11, v1
  s_and_saveexec_b32 s13, vcc_lo
  global_store_b8  v1, v2, s[6:7]
  s_mov_b32        exec_lo, s13
  s_add_u32        s16, s16, 32
  s_cmp_lt_u32     s16, s11
  s_cbranch_scc1   .Ltqp_zloop
  s_endpgm

.Ltqp_nonzero:
  ; Clamp finite norm_x to 65504.0 before FP16 store so Inf*0=NaN never happens
  v_mov_b32_e32 v12, 0x477fe000        ; 65504.0f
  v_min_f32_e32 v11, v12, v10
  v_cvt_f16_f32_e32 v11, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_mov_b32_e32 v1, 0
  global_store_b16 v1, v11, s[6:7]
  s_mov_b32     exec_lo, s13

  ; 2) In-place FWHT on LDS[0..d-1] (len = 1, 2, 4, ..., d/2)
  s_lshr_b32    s20, s8, 1             ; half_d = d / 2
  s_mov_b32     s21, 1                 ; len = 1
  s_mov_b32     s22, 0                 ; shift = 0
.Ltqp_fwht1_stage:
  s_sub_u32     s23, s21, 1            ; len_mask = len - 1
  s_mov_b32     s16, 0                 ; p_base = 0
.Ltqp_fwht1_pair:
  v_add_nc_u32_e32  v1, s16, v0        ; p = p_base + lane
  v_cmp_gt_u32_e32  vcc_lo, s20, v1
  s_and_saveexec_b32 s13, vcc_lo
  v_lshrrev_b32_e32 v2, s22, v1        ; blk = p >> shift
  v_and_b32_e32     v3, s23, v1        ; off = p & (len - 1)
  v_lshlrev_b32_e32 v2, s22, v2
  v_lshlrev_b32_e32 v2, 1, v2          ; blk * 2 * len
  v_add_nc_u32_e32  v2, v2, v3         ; i0
  v_add_nc_u32_e32  v3, s21, v2        ; i1 = i0 + len
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_mov_b32         exec_lo, s13
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s16, s16, 32
  s_cmp_lt_u32      s16, s20
  s_cbranch_scc1    .Ltqp_fwht1_pair
  s_lshl_b32        s21, s21, 1
  s_add_u32         s22, s22, 1
  s_cmp_lt_u32      s21, s8
  s_cbranch_scc1    .Ltqp_fwht1_stage

  ; Compute inv_norm = 1.0f / norm_x (exact Newton-Raphson step on rcp)
  v_rcp_f32_e32     v12, v10
  v_mov_b32_e32     v13, 2.0
  v_fma_f32         v14, -v10, v12, v13
  v_mul_f32_e32     v12, v12, v14      ; v12 = inv_norm_x
  ; z[i] = FWHT(rot*x)[i] * inv_norm_x == u[i] * sqrt(d) (exact cancellation!)
  ; residual r_scaled[i] = z[i] - c[q[i]], norm_r = ||r_scaled||_2 / sqrt(d)
  v_mov_b32_e32     v20, 0             ; r_scaled_sq accum
  s_mov_b32         s16, 0
  s_cmp_eq_u32      s9, 2
  s_cbranch_scc0    .Ltqp_q3_loop

.Ltqp_q2_loop:
  v_add_nc_u32_e32  v1, s16, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2             ; fwht[i]
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, v3, v12        ; z = fwht[i] / norm_x
  ; Quantize 2-bit: q = (z >= -0.981599) + (z >= 0.0) + (z >= +0.981599)
  v_mov_b32_e32     v4, 0
  v_mov_b32_e32     v5, 1
  v_cmp_le_f32_e32  vcc_lo, 0xbf7b4a43, v3 ; -0.981599 <= z
  v_cndmask_b32_e32 v6, v4, v5, vcc_lo
  v_cmp_le_f32_e32  vcc_lo, 0, v3          ; 0.0 <= z
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7
  v_cmp_le_f32_e32  vcc_lo, 0x3f7b4a43, v3 ; +0.981599 <= z
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7             ; v6 = q_idx in 0..3
  v_add_nc_u32_e32  v8, 0x400, v2
  ds_store_b32      v8, v6                 ; store q_idx[i]
  ; Look up c2[q_idx] from LDS[0x840 + q*4]
  v_lshlrev_b32_e32 v8, 2, v6
  v_add_nc_u32_e32  v8, 0x840, v8
  ds_load_b32       v9, v8
  s_waitcnt         lgkmcnt(0)
  v_sub_f32_e32     v3, v3, v9             ; r_scaled = z - c2[q]
  v_fma_f32         v20, v3, v3, v20
  ds_store_b32      v2, v3                 ; overwrite LDS[i] with r_scaled
  s_add_u32         s16, s16, 32
  s_cmp_lt_u32      s16, s8
  s_cbranch_scc1    .Ltqp_q2_loop
  s_waitcnt         lgkmcnt(0)
  s_branch          .Ltqp_pack_idx

.Ltqp_q3_loop:
  v_add_nc_u32_e32  v1, s16, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, v3, v12            ; z
  v_mov_b32_e32     v4, 0
  v_mov_b32_e32     v5, 1
  v_cmp_le_f32_e32  vcc_lo, 0xbfdfbc39, v3 ; -1.747927
  v_cndmask_b32_e32 v6, v4, v5, vcc_lo
  v_cmp_le_f32_e32  vcc_lo, 0xbf8664dc, v3 ; -1.049957
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7
  v_cmp_le_f32_e32  vcc_lo, 0xbf00240b, v3 ; -0.500550
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7
  v_cmp_le_f32_e32  vcc_lo, 0, v3          ; 0.0
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7
  v_cmp_le_f32_e32  vcc_lo, 0x3f00240b, v3 ; +0.500550
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7
  v_cmp_le_f32_e32  vcc_lo, 0x3f8664dc, v3 ; +1.049957
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7
  v_cmp_le_f32_e32  vcc_lo, 0x3fdfbc39, v3 ; +1.747927
  v_cndmask_b32_e32 v7, v4, v5, vcc_lo
  v_add_nc_u32_e32  v6, v6, v7             ; v6 = q_idx in 0..7
  v_add_nc_u32_e32  v8, 0x400, v2
  ds_store_b32      v8, v6
  v_lshlrev_b32_e32 v8, 2, v6
  v_add_nc_u32_e32  v8, 0x850, v8
  ds_load_b32       v9, v8
  s_waitcnt         lgkmcnt(0)
  v_sub_f32_e32     v3, v3, v9
  v_fma_f32         v20, v3, v3, v20
  ds_store_b32      v2, v3
  s_add_u32         s16, s16, 32
  s_cmp_lt_u32      s16, s8
  s_cbranch_scc1    .Ltqp_q3_loop
  s_waitcnt         lgkmcnt(0)

.Ltqp_pack_idx:
  ; idx_offset = with_qjl ? 4 : 2
  s_lshl_b32        s24, s10, 1
  s_add_u32         s24, s24, 2        ; s24 = idx_off (2 or 4)
  s_cmp_eq_u32      s9, 2
  s_cbranch_scc0    .Ltqp_pack3

  ; Pack 2-bit: d/4 bytes (16, 32, or 64)
  s_lshr_b32        s25, s8, 2         ; n_bytes = d / 4
  s_mov_b32         s16, 0
.Ltqp_p2_loop:
  v_add_nc_u32_e32  v1, s16, v0        ; b = byte index
  v_cmp_gt_u32_e32  vcc_lo, s25, v1
  s_and_saveexec_b32 s13, vcc_lo
  v_lshlrev_b32_e32 v2, 4, v1          ; 4*b * 4 bytes = b << 4
  v_add_nc_u32_e32  v2, 0x400, v2
  ds_load_b32       v3, v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v4, v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v5, v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v6, v2
  s_waitcnt         lgkmcnt(0)
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 4, v5
  v_lshlrev_b32_e32 v6, 6, v6
  v_or_b32_e32      v3, v3, v4
  v_or_b32_e32      v5, v5, v6
  v_or_b32_e32      v3, v3, v5
  v_add_nc_u32_e32  v7, s24, v1
  global_store_b8   v7, v3, s[6:7]
  s_mov_b32         exec_lo, s13
  s_add_u32         s16, s16, 32
  s_cmp_lt_u32      s16, s25
  s_cbranch_scc1    .Ltqp_p2_loop
  s_branch          .Ltqp_qjl_check

.Ltqp_pack3:
  ; Pack 3-bit: d/8 groups (8, 16, or 32 <= 32, single pass!) -> 3 bytes per group
  s_lshr_b32        s25, s8, 3         ; n_grp = d / 8
  v_cmp_gt_u32_e32  vcc_lo, s25, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_lshlrev_b32_e32 v2, 5, v0          ; 8*g * 4 = g << 5
  v_add_nc_u32_e32  v2, 0x400, v2
  ds_load_b32       v3,  v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v4,  v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v5,  v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v6,  v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v7,  v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v8,  v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v9,  v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v10, v2
  s_waitcnt         lgkmcnt(0)
  v_lshlrev_b32_e32 v4,  3,  v4
  v_lshlrev_b32_e32 v5,  6,  v5
  v_lshlrev_b32_e32 v6,  9,  v6
  v_lshlrev_b32_e32 v7,  12, v7
  v_lshlrev_b32_e32 v8,  15, v8
  v_lshlrev_b32_e32 v9,  18, v9
  v_lshlrev_b32_e32 v10, 21, v10
  v_or_b32_e32      v3, v3, v4
  v_or_b32_e32      v5, v5, v6
  v_or_b32_e32      v7, v7, v8
  v_or_b32_e32      v9, v9, v10
  v_or_b32_e32      v3, v3, v5
  v_or_b32_e32      v7, v7, v9
  v_or_b32_e32      v3, v3, v7         ; 24-bit packed word
  v_mul_lo_u32      v11, v0, 3
  v_add_nc_u32_e32  v11, s24, v11
  global_store_b8   v11, v3, s[6:7]
  v_lshrrev_b32_e32 v4, 8, v3
  v_add_nc_u32_e32  v11, 1, v11
  global_store_b8   v11, v4, s[6:7]
  v_lshrrev_b32_e32 v5, 16, v3
  v_add_nc_u32_e32  v11, 1, v11
  global_store_b8   v11, v5, s[6:7]
  s_mov_b32         exec_lo, s13

.Ltqp_qjl_check:
  s_cmp_eq_u32      s10, 0
  s_cbranch_scc1    .Ltqp_done

  ; Reduce r_scaled_sq (v20) -> norm_r = sqrt(r_scaled_sq / d)
  ds_swizzle_b32 v21, v20 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  ds_swizzle_b32 v21, v20 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v20, v20, v21
  v_cvt_f32_u32_e32 v22, s8
  v_rcp_f32_e32     v22, v22
  v_mul_f32_e32     v20, v20, v22
  v_sqrt_f32_e32    v20, v20           ; norm_r
  v_mov_b32_e32     v22, 0x477fe000
  v_min_f32_e32     v21, v22, v20
  v_cvt_f16_f32_e32 v21, v21
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_mov_b32_e32     v1, 2
  global_store_b16  v1, v21, s[6:7]
  s_mov_b32         exec_lo, s13

  ; Apply jl_m signs to r_scaled in LDS[0..d-1]
  s_mov_b32         s16, 0
.Ltqp_jlsign:
  v_add_nc_u32_e32  v1, s16, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2
  v_lshrrev_b32_e32 v4, 5, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x820, v4
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v6, 31, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_xor_b32_e32     v7, 0x80000000, v3
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  ds_store_b32      v2, v3
  s_add_u32         s16, s16, 32
  s_cmp_lt_u32      s16, s8
  s_cbranch_scc1    .Ltqp_jlsign
  s_waitcnt         lgkmcnt(0)

  ; FWHT #2 on LDS[0..d-1]
  s_lshr_b32    s20, s8, 1
  s_mov_b32     s21, 1
  s_mov_b32     s22, 0
.Ltqp_fwht2_stage:
  s_sub_u32     s23, s21, 1
  s_mov_b32     s16, 0
.Ltqp_fwht2_pair:
  v_add_nc_u32_e32  v1, s16, v0
  v_cmp_gt_u32_e32  vcc_lo, s20, v1
  s_and_saveexec_b32 s13, vcc_lo
  v_lshrrev_b32_e32 v2, s22, v1
  v_and_b32_e32     v3, s23, v1
  v_lshlrev_b32_e32 v2, s22, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s21, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_mov_b32         exec_lo, s13
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s16, s16, 32
  s_cmp_lt_u32      s16, s20
  s_cbranch_scc1    .Ltqp_fwht2_pair
  s_lshl_b32        s21, s21, 1
  s_add_u32         s22, s22, 1
  s_cmp_lt_u32      s21, s8
  s_cbranch_scc1    .Ltqp_fwht2_stage

  ; Pack QJL sign bits: d/8 bytes (<= 32 lanes) at offset = 4 + idx_bytes
  ; idx_bytes = (bits == 2) ? (d / 4) : (3 * d / 8)
  s_lshr_b32        s25, s8, 3         ; n_qjl_bytes = d / 8
  s_lshr_b32        s26, s8, 2         ; d / 4
  s_cmp_eq_u32      s9, 2
  s_cbranch_scc1    .Ltqp_qjl_off_ready
  s_mul_i32         s26, s25, 3        ; 3 * d / 8
.Ltqp_qjl_off_ready:
  s_add_u32         s26, s26, 4        ; qjl_off = 4 + idx_bytes
  v_cmp_gt_u32_e32  vcc_lo, s25, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_lshlrev_b32_e32 v2, 5, v0          ; byte_idx * 8 * 4
  v_mov_b32_e32     v3, 0              ; packed sign byte
  v_mov_b32_e32     v4, 0              ; zero
  s_mov_b32         s27, 0
.Ltqp_qjl_bit:
  ds_load_b32       v5, v2
  s_waitcnt         lgkmcnt(0)
  v_mov_b32_e32     v6, 1
  v_lshlrev_b32_e32 v6, s27, v6
  v_cmp_le_f32_e32  vcc_lo, 0, v5      ; v5 >= 0.0f
  v_cndmask_b32_e32 v6, v4, v6, vcc_lo
  v_or_b32_e32      v3, v3, v6
  v_add_nc_u32_e32  v2, 4, v2
  s_add_u32         s27, s27, 1
  s_cmp_lt_u32      s27, 8
  s_cbranch_scc1    .Ltqp_qjl_bit
  v_add_nc_u32_e32  v7, s26, v0
  global_store_b8   v7, v3, s[6:7]
  s_mov_b32         exec_lo, s13

.Ltqp_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 2. fattn_tq_qjl_decode_f32
    //    Grid: (n_head_q, 1, 1), WG: (128, 1, 1) - 4 Wave32 Split-KV per Q head
    //    LDS (10,496 B):
    //      0x0000..0x03ff (1024 B): q_rot[0..255]
    //      0x0400..0x07ff (1024 B): q_jl[0..255]
    //      0x0800..0x17ff (4096 B): acc_mse[4][0..255] (wave-disjoint)
    //      0x1800..0x27ff (4096 B): acc_qjl[4][0..255] (wave-disjoint)
    //      0x2800..0x281f (  32 B): rot_m[0..7]
    //      0x2820..0x283f (  32 B): jl_m[0..7]
    //      0x2840..0x286f (  48 B): centroids c2[4] + c3[8]
    //      0x2870..0x288f (  32 B): m_w[4], l_w[4]
    // =========================================================================
    s += R"ASM(
.kernel fattn_tq_qjl_decode_f32
  .workgroup_id x
  .vgprs 48
  .sgprs 64
  .lds 10496
  .kernarg_size 168

  s_load_b64  s[4:5],   s[0:1], 0      ; q_va
  s_load_b64  s[6:7],   s[0:1], 8      ; k_packed_va
  s_load_b64  s[8:9],   s[0:1], 16     ; v_packed_va
  s_load_b64  s[10:11], s[0:1], 24     ; v_fp16_va
  s_load_b64  s[12:13], s[0:1], 32     ; out_va
  s_load_b64  s[14:15], s[0:1], 40     ; duo_va
  s_load_b32  s16,      s[0:1], 56     ; n_kv
  s_load_b32  s17,      s[0:1], 60     ; d
  s_load_b32  s18,      s[0:1], 64     ; k_bits
  s_load_b32  s19,      s[0:1], 68     ; v_bits
  s_load_b32  s20,      s[0:1], 72     ; k_with_qjl
  s_load_b32  s21,      s[0:1], 76     ; v_with_qjl
  s_load_b32  s22,      s[0:1], 80     ; k_stride
  s_load_b32  s23,      s[0:1], 84     ; v_stride
  s_load_b32  s24,      s[0:1], 88     ; scale_log2e
  s_load_b32  s25,      s[0:1], 92     ; duo_sink
  s_load_b32  s26,      s[0:1], 96     ; duo_window
  s_load_b32  s27,      s[0:1], 100    ; gqa
  s_waitcnt   lgkmcnt(0)

  ; wave = v0 >> 5 (0..3), lane = v0 & 31 (0..31)
  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s28, v1          ; s28 = wave (0..3)
  v_and_b32_e32     v0, 31, v0         ; v0  = lane (0..31)

  ; Compute hkv = wg_x / gqa (simple scalar loop; gqa <= 16)
  s_mov_b32     s29, 0                 ; hkv
  s_mov_b32     s30, s2                ; rem = wg_x
.Ltqd_div_gqa:
  s_cmp_lt_u32  s30, s27
  s_cbranch_scc1 .Ltqd_div_done
  s_sub_u32     s30, s30, s27
  s_add_u32     s29, s29, 1
  s_branch      .Ltqd_div_gqa
.Ltqd_div_done:

  ; Advance q_va += wg_x * d * 4, out_va += wg_x * d * 4
  s_lshl_b32    s30, s17, 2            ; d * 4
  s_mul_i32     s31, s2, s30
  s_mul_hi_u32  s32, s2, s30
  s_add_u32     s4,  s4, s31
  s_addc_u32    s5,  s5, s32
  s_add_u32     s12, s12, s31
  s_addc_u32    s13, s13, s32

  ; Guard n_kv == 0 -> write zeros and exit
  s_cmp_eq_u32  s16, 0
  s_cbranch_scc0 .Ltqd_has_kv
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Ltqd_exit
  v_mov_b32_e32 v2, 0
  s_mov_b32     s33, 0
.Ltqd_zout:
  v_add_nc_u32_e32  v1, s33, v0
  v_lshlrev_b32_e32 v1, 2, v1
  global_store_b32  v1, v2, s[12:13]
  s_add_u32         s33, s33, 32
  s_cmp_lt_u32      s33, s17
  s_cbranch_scc1    .Ltqd_zout
.Ltqd_exit:
  s_endpgm

.Ltqd_has_kv:
  ; Advance k_packed_va += hkv * n_kv * k_stride
  s_mul_i32     s31, s29, s16          ; hkv * n_kv
  s_mul_i32     s32, s31, s22
  s_mul_hi_u32  s33, s31, s22
  s_add_u32     s6,  s6, s32
  s_addc_u32    s7,  s7, s33

  ; Advance v_packed_va or v_fp16_va
  s_or_b32      s34, s10, s11          ; has_v_fp16 = (v_fp16_va != 0)
  s_cmp_eq_u32  s34, 0
  s_cbranch_scc0 .Ltqd_adv_vfp16
  s_mul_i32     s32, s31, s23
  s_mul_hi_u32  s33, s31, s23
  s_add_u32     s8,  s8, s32
  s_addc_u32    s9,  s9, s33
  s_branch      .Ltqd_adv_vdone
.Ltqd_adv_vfp16:
  s_lshl_b32    s35, s17, 1            ; d * 2 bytes
  s_mul_i32     s32, s31, s35
  s_mul_hi_u32  s33, s31, s35
  s_add_u32     s10, s10, s32
  s_addc_u32    s11, s11, s33
.Ltqd_adv_vdone:

  ; Compute DuoAttention skip interval [s35, s36) (empty when s35 >= s36)
  s_mov_b32     s35, s16               ; skip_lo = n_kv
  s_mov_b32     s36, s16               ; skip_hi = n_kv
  s_or_b32      s37, s14, s15
  s_cmp_eq_u32  s37, 0
  s_cbranch_scc1 .Ltqd_duo_done
  v_mov_b32_e32 v1, s29
  global_load_u8 v2, v1, s[14:15]
  s_waitcnt     vmcnt(0)
  v_readfirstlane_b32 s37, v2
  s_cmp_eq_u32  s37, 0
  s_cbranch_scc1 .Ltqd_duo_done
  s_add_u32     s38, s25, s26          ; duo_sink + duo_window
  s_cmp_lt_u32  s38, s16               ; skip only if sink + window < n_kv
  s_cbranch_scc0 .Ltqd_duo_done
  s_mov_b32     s35, s25               ; skip_lo = duo_sink
  s_sub_u32     s36, s16, s26          ; skip_hi = n_kv - duo_window
.Ltqd_duo_done:

  ; Compute inv_sqrt_d in s37 (1/sqrt(d)) and inv_d in s38 (1/d)
  v_cvt_f32_u32_e32 v2, s17
  v_sqrt_f32_e32    v3, v2
  v_rcp_f32_e32     v3, v3
  v_readfirstlane_b32 s37, v3          ; s37 = inv_sqrt_d
  v_rcp_f32_e32     v4, v2
  v_readfirstlane_b32 s38, v4          ; s38 = inv_d

  ; Wave 0 prepares rot_m/jl_m, centroid LUT, q_rot[0..d-1], and q_jl[0..d-1] in LDS
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Ltqd_prep_barrier

  ; Copy rot_m[0..7] & jl_m[0..7] (kernarg +104..+167) -> LDS[0x2800..0x283f]
  v_cmp_gt_u32_e32 vcc_lo, 16, v0
  s_and_saveexec_b32 s39, vcc_lo
  v_lshlrev_b32_e32 v1, 2, v0
  v_add_nc_u32_e32  v2, 104, v1
  global_load_b32   v3, v2, s[0:1]
  s_waitcnt         vmcnt(0)
  v_add_nc_u32_e32  v4, 0x2800, v1
  ds_store_b32      v4, v3
  s_mov_b32         exec_lo, s39

  ; Init centroid LUT in LDS[0x2840..0x286f]
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s39, vcc_lo
  v_mov_b32_e32 v1, 0x2840
  v_mov_b32_e32 v2, 0xbfc1555a
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2844
  v_mov_b32_e32 v2, 0xbee7d25f
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2848
  v_mov_b32_e32 v2, 0x3ee7d25f
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x284c
  v_mov_b32_e32 v2, 0x3fc1555a
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2850
  v_mov_b32_e32 v2, 0xc009b988
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2854
  v_mov_b32_e32 v2, 0xbfac050e
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2858
  v_mov_b32_e32 v2, 0xbf418987
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x285c
  v_mov_b32_e32 v2, 0xbe7af937
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2860
  v_mov_b32_e32 v2, 0x3e7af937
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2864
  v_mov_b32_e32 v2, 0x3f418987
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x2868
  v_mov_b32_e32 v2, 0x3fac050e
  ds_store_b32  v1, v2
  v_mov_b32_e32 v1, 0x286c
  v_mov_b32_e32 v2, 0x4009b988
  ds_store_b32  v1, v2
  s_mov_b32     exec_lo, s39
  s_waitcnt     lgkmcnt(0)

  ; Load q[0..d-1] * rot_m signs -> LDS[0..4*d-4]
  s_mov_b32     s40, 0
.Ltqd_qload:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[4:5]
  v_lshrrev_b32_e32 v4, 5, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2800, v4
  ds_load_b32       v5, v4
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 31, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_xor_b32_e32     v7, 0x80000000, v3
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  ds_store_b32      v2, v3
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_qload
  s_waitcnt         lgkmcnt(0)

  ; FWHT on q_rot in LDS[0..4*d-4]
  s_lshr_b32    s41, s17, 1
  s_mov_b32     s42, 1
  s_mov_b32     s43, 0
.Ltqd_qfwht1_s:
  s_sub_u32     s44, s42, 1
  s_mov_b32     s40, 0
.Ltqd_qfwht1_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_cmp_gt_u32_e32  vcc_lo, s41, v1
  s_and_saveexec_b32 s39, vcc_lo
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_mov_b32         exec_lo, s39
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s41
  s_cbranch_scc1    .Ltqd_qfwht1_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, s17
  s_cbranch_scc1    .Ltqd_qfwht1_s

  ; Scale q_rot by inv_sqrt_d (s37) and if k_with_qjl prepare q_jl in LDS[0x400..]
  s_mov_b32     s40, 0
.Ltqd_qscale:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2
  v_lshrrev_b32_e32 v4, 5, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2820, v4
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s37, v3        ; q_rot[i]
  ds_store_b32      v2, v3
  s_cmp_eq_u32      s20, 0
  s_cbranch_scc1    .Ltqd_qscale_next
  v_and_b32_e32     v6, 31, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_xor_b32_e32     v7, 0x80000000, v3
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  v_add_nc_u32_e32  v8, 0x400, v2
  ds_store_b32      v8, v3
.Ltqd_qscale_next:
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_qscale
  s_waitcnt         lgkmcnt(0)

  ; FWHT #2 on q_jl in LDS[0x400..0x400+4*d-4] if k_with_qjl != 0
  s_cmp_eq_u32  s20, 0
  s_cbranch_scc1 .Ltqd_prep_barrier
  s_lshr_b32    s41, s17, 1
  s_mov_b32     s42, 1
  s_mov_b32     s43, 0
.Ltqd_qfwht2_s:
  s_sub_u32     s44, s42, 1
  s_mov_b32     s40, 0
.Ltqd_qfwht2_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_cmp_gt_u32_e32  vcc_lo, s41, v1
  s_and_saveexec_b32 s39, vcc_lo
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v2, 0x400, v2
  v_add_nc_u32_e32  v3, 0x400, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_mov_b32         exec_lo, s39
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s41
  s_cbranch_scc1    .Ltqd_qfwht2_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, s17
  s_cbranch_scc1    .Ltqd_qfwht2_s

.Ltqd_prep_barrier:
  ; Each wave zeros its own acc_mse[wave] (0x0800 + wave*1024) and acc_qjl[wave] (0x1800 + wave*1024)
  s_lshl_b32    s45, s28, 10           ; wave_off = wave * 1024
  s_add_u32     s46, s45, 0x0800       ; acc_mse_base
  s_add_u32     s47, s45, 0x1800       ; acc_qjl_base
  v_mov_b32_e32 v2, 0
  s_mov_b32     s40, 0
.Ltqd_zacc:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v3, s46, v1
  v_add_nc_u32_e32  v4, s47, v1
  ds_store_b32      v3, v2
  ds_store_b32      v4, v2
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_zacc
  s_waitcnt         lgkmcnt(0)
  s_barrier

  ; Precompute K & V meta offsets + QJL offsets
  ; k_idx_off = k_with_qjl ? 4 : 2; k_qjl_off = 4 + (k_bits==2 ? d/4 : 3*d/8)
  s_lshl_b32    s48, s20, 1
  s_add_u32     s48, s48, 2            ; s48 = k_idx_off
  s_lshr_b32    s49, s17, 2            ; d/4
  s_cmp_eq_u32  s18, 2
  s_cbranch_scc1 .Ltqd_kqoff_ok
  s_lshr_b32    s49, s17, 3
  s_mul_i32     s49, s49, 3
.Ltqd_kqoff_ok:
  s_add_u32     s49, s49, 4            ; s49 = k_qjl_off

  s_lshl_b32    s50, s21, 1
  s_add_u32     s50, s50, 2            ; s50 = v_idx_off
  s_lshr_b32    s51, s17, 2
  s_cmp_eq_u32  s19, 2
  s_cbranch_scc1 .Ltqd_vqoff_ok
  s_lshr_b32    s51, s17, 3
  s_mul_i32     s51, s51, 3
.Ltqd_vqoff_ok:
  s_add_u32     s51, s51, 4            ; s51 = v_qjl_off

  ; Online softmax state for this wave: s52 = m_w (-1e30f), s53 = l_w (0.0f)
  s_mov_b32     s52, 0xf1a10000        ; -1e30f (approx -1.59e30f, safe finite sentinel)
  s_mov_b32     s53, 0                 ; l_w = 0.0f

  ; Main token loop: t = wave, wave + 4, ... (< n_kv), with DuoAttention skip
  s_mov_b32     s54, s28               ; t = wave
.Ltqd_tloop:
  s_cmp_lt_u32  s54, s16
  s_cbranch_scc0 .Ltqd_tloop_done

  ; DuoAttention fast skip: if t >= skip_lo && t < skip_hi -> jump to first t >= skip_hi with (t&3)==wave
  s_cmp_lt_u32  s54, s35
  s_cbranch_scc1 .Ltqd_t_active
  s_cmp_lt_u32  s54, s36
  s_cbranch_scc0 .Ltqd_t_active
  ; t = ((skip_hi + 3 - wave) & ~3) + wave (actually first k*4 + wave >= skip_hi)
  s_sub_u32     s55, s36, s28          ; skip_hi - wave (may wrap if skip_hi < wave, handled below)
  s_cmp_lt_u32  s36, s28
  s_cbranch_scc1 .Ltqd_t_active
  s_add_u32     s55, s55, 3
  s_and_b32     s55, s55, 0xfffffffc
  s_add_u32     s54, s55, s28
  s_cmp_lt_u32  s54, s16
  s_cbranch_scc0 .Ltqd_tloop_done

.Ltqd_t_active:
  ; Compute k_ptr = k_packed_va + t * k_stride -> s[56:57]
  s_mul_i32     s56, s54, s22
  s_mul_hi_u32  s57, s54, s22
  s_add_u32     s56, s6, s56
  s_addc_u32    s57, s7, s57

  ; Load norm_k (FP16 at +0) and optional norm_rk (FP16 at +2)
  v_mov_b32_e32 v1, 0
  global_load_u16 v2, v1, s[56:57]
  s_waitcnt     vmcnt(0)
  v_cvt_f32_f16_e32 v2, v2
  v_readfirstlane_b32 s58, v2          ; s58 = norm_k

  v_mov_b32_e32 v10, 0                 ; mse_dot accum
  v_mov_b32_e32 v11, 0                 ; qjl_dot accum
  s_and_b32     s55, s58, 0x7fffffff
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Ltqd_k_zero

  ; Accumulate K MSE dot over i = lane, lane+32, ...
  s_mov_b32     s40, 0
.Ltqd_kloop:
  v_add_nc_u32_e32  v1, s40, v0        ; i
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2             ; q_rot[i]
  s_cmp_eq_u32      s18, 2
  s_cbranch_scc0    .Ltqd_k3
  ; 2-bit K
  v_lshrrev_b32_e32 v4, 2, v1          ; i >> 2
  v_add_nc_u32_e32  v4, s48, v4
  global_load_u8    v5, v4, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 3, v1
  v_lshlrev_b32_e32 v6, 1, v6
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 3, v5          ; q_idx
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v5, 0x2840, v5
  ds_load_b32       v7, v5             ; c2[q_idx]
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v10, v3, v7, v10
  s_branch          .Ltqd_kqjl_part
.Ltqd_k3:
  ; 3-bit K: group g = i >> 3, r = i & 7, byte off = k_idx_off + g*3
  v_lshrrev_b32_e32 v4, 3, v1
  v_mul_lo_u32      v4, v4, 3
  v_add_nc_u32_e32  v4, s48, v4
  global_load_u8    v5, v4, s[56:57]
  v_add_nc_u32_e32  v6, 1, v4
  global_load_u8    v7, v6, s[56:57]
  v_add_nc_u32_e32  v6, 2, v4
  global_load_u8    v8, v6, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_lshlrev_b32_e32 v7, 8, v7
  v_lshlrev_b32_e32 v8, 16, v8
  v_or_b32_e32      v5, v5, v7
  v_or_b32_e32      v5, v5, v8
  v_and_b32_e32     v6, 7, v1
  v_mul_lo_u32      v6, v6, 3
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 7, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v5, 0x2850, v5
  ds_load_b32       v7, v5             ; c3[q_idx]
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v10, v3, v7, v10

.Ltqd_kqjl_part:
  s_cmp_eq_u32      s20, 0
  s_cbranch_scc1    .Ltqd_knext
  v_add_nc_u32_e32  v4, 0x400, v2
  ds_load_b32       v3, v4             ; q_jl[i]
  v_lshrrev_b32_e32 v4, 3, v1
  v_add_nc_u32_e32  v4, s49, v4
  global_load_u8    v5, v4, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 7, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_xor_b32_e32     v7, 0x80000000, v3
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  v_add_f32_e32     v11, v11, v3
.Ltqd_knext:
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_kloop

  ; Reduce mse_dot (v10) and qjl_dot (v11) via ds_swizzle
  ds_swizzle_b32 v12, v10 offset:0x401f
  ds_swizzle_b32 v13, v11 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v12
  v_add_f32_e32 v11, v11, v13
  ds_swizzle_b32 v12, v10 offset:0x201f
  ds_swizzle_b32 v13, v11 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v12
  v_add_f32_e32 v11, v11, v13
  ds_swizzle_b32 v12, v10 offset:0x101f
  ds_swizzle_b32 v13, v11 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v12
  v_add_f32_e32 v11, v11, v13
  ds_swizzle_b32 v12, v10 offset:0x081f
  ds_swizzle_b32 v13, v11 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v12
  v_add_f32_e32 v11, v11, v13
  ds_swizzle_b32 v12, v10 offset:0x041f
  ds_swizzle_b32 v13, v11 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v12
  v_add_f32_e32 v11, v11, v13

  ; dot = norm_k * inv_sqrt_d * mse_dot [+ norm_k * norm_rk * (sqrt(pi/2)/d) * qjl_dot]
  v_mul_f32_e32 v10, s37, v10
  v_mul_f32_e32 v10, s58, v10
  s_cmp_eq_u32  s20, 0
  s_cbranch_scc1 .Ltqd_k_zero
  v_mov_b32_e32 v1, 2
  global_load_u16 v2, v1, s[56:57]
  s_waitcnt     vmcnt(0)
  v_cvt_f32_f16_e32 v2, v2             ; norm_rk
  v_mul_f32_e32 v2, s58, v2
  v_mul_f32_e32 v2, s38, v2            ; / d
  v_mul_f32_e32 v2, 0x3fa06c99, v2     ; * sqrt(pi/2) = 1.2533141373f
  v_fma_f32     v10, v2, v11, v10

.Ltqd_k_zero:
  ; score_log2 = dot * scale_log2e
  v_mul_f32_e32 v10, s24, v10
  v_readfirstlane_b32 s59, v10         ; s59 = score_log2

  ; Online softmax update (s52 = m_w, s53 = l_w) -> weight w in s60
  s_and_b32     s55, s53, 0x7fffffff
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc0 .Ltqd_sm_notfirst
  ; First token seen by this wave
  s_mov_b32     s52, s59               ; m_w = score
  s_mov_b32     s53, 0x3f800000        ; l_w = 1.0f
  s_mov_b32     s60, 0x3f800000        ; w = 1.0f
  s_branch      .Ltqd_v_accum

.Ltqd_sm_notfirst:
  v_mov_b32_e32 v12, s52               ; m_w
  v_mov_b32_e32 v13, s59               ; score
  v_cmp_lt_f32_e32 vcc_lo, v12, v13    ; m_w < score?
  s_cbranch_vccnz .Ltqd_sm_newmax
  ; score <= m_w: no rescale! w = exp2(score - m_w), l_w += w
  v_sub_f32_e32 v14, v13, v12
  v_exp_f32_e32 v14, v14               ; w
  v_readfirstlane_b32 s60, v14
  v_mov_b32_e32 v15, s53
  v_add_f32_e32 v15, v15, v14
  v_readfirstlane_b32 s53, v15
  s_branch      .Ltqd_v_accum

.Ltqd_sm_newmax:
  ; score > m_w: alpha = exp2(m_w - score), rescale acc_mse & acc_qjl, l_w = l_w*alpha + 1, m_w = score, w = 1
  v_sub_f32_e32 v14, v12, v13
  v_exp_f32_e32 v14, v14               ; alpha
  v_readfirstlane_b32 s61, v14         ; s61 = alpha
  v_mov_b32_e32 v15, s53
  v_mov_b32_e32 v16, 1.0
  v_fma_f32     v15, v15, v14, v16
  v_readfirstlane_b32 s53, v15
  s_mov_b32     s52, s59
  s_mov_b32     s60, 0x3f800000        ; w = 1.0f
  s_mov_b32     s40, 0
.Ltqd_rescale:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, s46, v1
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s61, v3
  ds_store_b32      v2, v3
  s_cmp_eq_u32      s21, 0
  s_cbranch_scc1    .Ltqd_rescale_next
  s_cmp_eq_u32      s34, 0             ; v_fp16 doesn't use acc_qjl
  s_cbranch_scc0    .Ltqd_rescale_next
  v_add_nc_u32_e32  v4, s47, v1
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v5, s61, v5
  ds_store_b32      v4, v5
.Ltqd_rescale_next:
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_rescale
  s_waitcnt         lgkmcnt(0)

.Ltqd_v_accum:
  ; Check FP16 V vs Packed TQ(+QJL) V
  s_cmp_eq_u32  s34, 0
  s_cbranch_scc1 .Ltqd_v_packed

  ; FP16 V: v_ptr = v_fp16_va + t * d * 2
  s_lshl_b32    s55, s17, 1
  s_mul_i32     s56, s54, s55
  s_mul_hi_u32  s57, s54, s55
  s_add_u32     s56, s10, s56
  s_addc_u32    s57, s11, s57
  s_mov_b32     s40, 0
.Ltqd_vfp16_loop:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 1, v1
  global_load_u16   v3, v2, s[56:57]
  v_lshlrev_b32_e32 v4, 2, v1
  v_add_nc_u32_e32  v4, s46, v4
  ds_load_b32       v5, v4
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v3, v3
  v_fma_f32         v5, s60, v3, v5
  ds_store_b32      v4, v5
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_vfp16_loop
  s_waitcnt         lgkmcnt(0)
  s_branch          .Ltqd_t_next

.Ltqd_v_packed:
  ; Packed V: v_ptr = v_packed_va + t * v_stride
  s_mul_i32     s56, s54, s23
  s_mul_hi_u32  s57, s54, s23
  s_add_u32     s56, s8, s56
  s_addc_u32    s57, s9, s57
  v_mov_b32_e32 v1, 0
  global_load_u16 v2, v1, s[56:57]
  s_waitcnt     vmcnt(0)
  v_cvt_f32_f16_e32 v2, v2             ; norm_v
  v_readfirstlane_b32 s58, v2
  s_and_b32     s55, s58, 0x7fffffff
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Ltqd_t_next

  ; v_mse_scale = w * norm_v * inv_sqrt_d -> s61
  v_mul_f32_e32 v2, s60, v2
  v_mul_f32_e32 v3, s37, v2
  v_readfirstlane_b32 s61, v3          ; s61 = w * norm_v / sqrt(d)

  ; Optional v_qjl_scale = w * norm_v * norm_rv * (sqrt(2/pi) / d) -> s62
  s_mov_b32     s62, 0
  s_cmp_eq_u32  s21, 0
  s_cbranch_scc1 .Ltqd_vploop_start
  v_mov_b32_e32 v1, 2
  global_load_u16 v4, v1, s[56:57]
  s_waitcnt     vmcnt(0)
  v_cvt_f32_f16_e32 v4, v4             ; norm_rv
  v_mul_f32_e32 v4, v2, v4             ; w * norm_v * norm_rv
  v_mul_f32_e32 v4, s38, v4            ; / d
  v_mul_f32_e32 v4, 0x3f4c422a, v4     ; * sqrt(2/pi) = 0.7978845608f
  v_readfirstlane_b32 s62, v4

.Ltqd_vploop_start:
  s_mov_b32     s40, 0
.Ltqd_vploop:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v9, s46, v2
  ds_load_b32       v10, v9            ; acc_mse[i]
  s_cmp_eq_u32      s19, 2
  s_cbranch_scc0    .Ltqd_v3
  ; 2-bit V
  v_lshrrev_b32_e32 v4, 2, v1
  v_add_nc_u32_e32  v4, s50, v4
  global_load_u8    v5, v4, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 3, v1
  v_lshlrev_b32_e32 v6, 1, v6
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 3, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v5, 0x2840, v5
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v10, s61, v7, v10
  ds_store_b32      v9, v10
  s_branch          .Ltqd_vqjl_part
.Ltqd_v3:
  v_lshrrev_b32_e32 v4, 3, v1
  v_mul_lo_u32      v4, v4, 3
  v_add_nc_u32_e32  v4, s50, v4
  global_load_u8    v5, v4, s[56:57]
  v_add_nc_u32_e32  v6, 1, v4
  global_load_u8    v7, v6, s[56:57]
  v_add_nc_u32_e32  v6, 2, v4
  global_load_u8    v8, v6, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_lshlrev_b32_e32 v7, 8, v7
  v_lshlrev_b32_e32 v8, 16, v8
  v_or_b32_e32      v5, v5, v7
  v_or_b32_e32      v5, v5, v8
  v_and_b32_e32     v6, 7, v1
  v_mul_lo_u32      v6, v6, 3
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 7, v5
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v5, 0x2850, v5
  ds_load_b32       v7, v5
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v10, s61, v7, v10
  ds_store_b32      v9, v10

.Ltqd_vqjl_part:
  s_and_b32         s55, s62, 0x7fffffff
  s_cmp_eq_u32      s55, 0
  s_cbranch_scc1    .Ltqd_vpnext
  v_add_nc_u32_e32  v9, s47, v2
  ds_load_b32       v10, v9
  v_lshrrev_b32_e32 v4, 3, v1
  v_add_nc_u32_e32  v4, s51, v4
  global_load_u8    v5, v4, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 7, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_mov_b32_e32     v7, s62
  v_xor_b32_e32     v8, 0x80000000, v7
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7, v8, v7, vcc_lo
  v_add_f32_e32     v10, v10, v7
  ds_store_b32      v9, v10
.Ltqd_vpnext:
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_vploop
  s_waitcnt         lgkmcnt(0)

.Ltqd_t_next:
  s_add_u32     s54, s54, 4
  s_branch      .Ltqd_tloop

.Ltqd_tloop_done:
  ; Each wave stores (m_w, l_w) into LDS[0x2870 + wave*4] and LDS[0x2880 + wave*4]
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s39, vcc_lo
  v_mov_b32_e32     v1, s28
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x2870, v1
  v_mov_b32_e32     v3, s52
  ds_store_b32      v2, v3
  v_add_nc_u32_e32  v2, 0x2880, v1
  v_mov_b32_e32     v3, s53
  ds_store_b32      v2, v3
  s_mov_b32         exec_lo, s39
  s_waitcnt         lgkmcnt(0)
  s_barrier

  ; Wave 0 merges all 4 waves, runs final JL^T + FWHT^T ONCE, divides by l_tot, stores out
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Ltqd_done

  ; Load m_0..m_3 and l_0..l_3 into VGPRs
  v_mov_b32_e32 v1, 0x2870
  ds_load_b32   v2, v1                 ; m0
  v_mov_b32_e32 v1, 0x2874
  ds_load_b32   v3, v1                 ; m1
  v_mov_b32_e32 v1, 0x2878
  ds_load_b32   v4, v1                 ; m2
  v_mov_b32_e32 v1, 0x287c
  ds_load_b32   v5, v1                 ; m3
  v_mov_b32_e32 v1, 0x2880
  ds_load_b32   v6, v1                 ; l0
  v_mov_b32_e32 v1, 0x2884
  ds_load_b32   v7, v1                 ; l1
  v_mov_b32_e32 v1, 0x2888
  ds_load_b32   v8, v1                 ; l2
  v_mov_b32_e32 v1, 0x288c
  ds_load_b32   v9, v1                 ; l3
  s_waitcnt     lgkmcnt(0)

  ; m_tot = max over waves with l_w > 0
  v_mov_b32_e32 v10, 0xf1a10000
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_max_f32_e32 v11, v10, v2
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_max_f32_e32 v11, v10, v3
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_max_f32_e32 v11, v10, v4
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_max_f32_e32 v11, v10, v5
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo ; v10 = m_tot

  ; Compute per-wave scale a_w = (l_w > 0) ? exp2(m_w - m_tot) : 0
  v_mov_b32_e32 v16, 0
  v_sub_f32_e32 v12, v2, v10
  v_exp_f32_e32 v12, v12
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v12, v16, v12, vcc_lo ; a0
  v_sub_f32_e32 v13, v3, v10
  v_exp_f32_e32 v13, v13
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v13, v16, v13, vcc_lo ; a1
  v_sub_f32_e32 v14, v4, v10
  v_exp_f32_e32 v14, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v14, v16, v14, vcc_lo ; a2
  v_sub_f32_e32 v15, v5, v10
  v_exp_f32_e32 v15, v15
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v15, v16, v15, vcc_lo ; a3

  ; l_tot = l0*a0 + l1*a1 + l2*a2 + l3*a3 -> inv_l in s60
  v_mul_f32_e32 v17, v6, v12
  v_fma_f32     v17, v7, v13, v17
  v_fma_f32     v17, v8, v14, v17
  v_fma_f32     v17, v9, v15, v17
  v_rcp_f32_e32 v18, v17
  v_mov_b32_e32 v19, 2.0
  v_fma_f32     v19, -v17, v18, v19
  v_mul_f32_e32 v18, v18, v19
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v18, v16, v18, vcc_lo
  v_readfirstlane_b32 s60, v18         ; s60 = inv_l
  v_readfirstlane_b32 s56, v12         ; a0
  v_readfirstlane_b32 s57, v13         ; a1
  v_readfirstlane_b32 s58, v14         ; a2
  v_readfirstlane_b32 s59, v15         ; a3

  ; Merge acc_mse[0..3] into LDS[0x0800..] and acc_qjl[0..3] into LDS[0x1800..]
  s_mov_b32     s40, 0
.Ltqd_merge:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x0800, v1
  ds_load_b32       v3, v2
  v_add_nc_u32_e32  v2, 0x0c00, v1
  ds_load_b32       v4, v2
  v_add_nc_u32_e32  v2, 0x1000, v1
  ds_load_b32       v5, v2
  v_add_nc_u32_e32  v2, 0x1400, v1
  ds_load_b32       v6, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s56, v3
  v_fma_f32         v3, s57, v4, v3
  v_fma_f32         v3, s58, v5, v3
  v_fma_f32         v3, s59, v6, v3
  v_add_nc_u32_e32  v2, 0x0800, v1
  ds_store_b32      v2, v3

  s_cmp_eq_u32      s34, 0
  s_cbranch_scc0    .Ltqd_merge_next
  s_cmp_eq_u32      s21, 0
  s_cbranch_scc1    .Ltqd_merge_next
  v_add_nc_u32_e32  v2, 0x1800, v1
  ds_load_b32       v3, v2
  v_add_nc_u32_e32  v2, 0x1c00, v1
  ds_load_b32       v4, v2
  v_add_nc_u32_e32  v2, 0x2000, v1
  ds_load_b32       v5, v2
  v_add_nc_u32_e32  v2, 0x2400, v1
  ds_load_b32       v6, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s56, v3
  v_fma_f32         v3, s57, v4, v3
  v_fma_f32         v3, s58, v5, v3
  v_fma_f32         v3, s59, v6, v3
  v_add_nc_u32_e32  v2, 0x1800, v1
  ds_store_b32      v2, v3
.Ltqd_merge_next:
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_merge
  s_waitcnt         lgkmcnt(0)

  ; If FP16 V, simply multiply acc_mse[0] by inv_l and store!
  s_cmp_eq_u32      s34, 0
  s_cbranch_scc1    .Ltqd_unrot_v
  s_mov_b32         s40, 0
.Ltqd_store_vfp16:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x0800, v1
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s60, v3
  global_store_b32  v1, v3, s[12:13]
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_store_vfp16
  s_endpgm

.Ltqd_unrot_v:
  ; If v_with_qjl != 0: apply JL adjoint to acc_qjl (FWHT then jl_m signs) and add to acc_mse
  s_cmp_eq_u32      s21, 0
  s_cbranch_scc1    .Ltqd_vfwht
  s_lshr_b32        s41, s17, 1
  s_mov_b32         s42, 1
  s_mov_b32         s43, 0
.Ltqd_jl_adj_s:
  s_sub_u32         s44, s42, 1
  s_mov_b32         s40, 0
.Ltqd_jl_adj_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_cmp_gt_u32_e32  vcc_lo, s41, v1
  s_and_saveexec_b32 s39, vcc_lo
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v2, 0x1800, v2
  v_add_nc_u32_e32  v3, 0x1800, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_mov_b32         exec_lo, s39
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s41
  s_cbranch_scc1    .Ltqd_jl_adj_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, s17
  s_cbranch_scc1    .Ltqd_jl_adj_s

  s_mov_b32         s40, 0
.Ltqd_jl_add:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v3, 0x0800, v2
  v_add_nc_u32_e32  v4, 0x1800, v2
  ds_load_b32       v5, v3
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v7, 5, v1
  v_lshlrev_b32_e32 v7, 2, v7
  v_add_nc_u32_e32  v7, 0x2820, v7
  ds_load_b32       v8, v7
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v9, 31, v1
  v_lshrrev_b32_e32 v8, v9, v8
  v_and_b32_e32     v8, 1, v8
  v_xor_b32_e32     v10, 0x80000000, v6
  v_cmp_ne_u32_e32  vcc_lo, 0, v8
  v_cndmask_b32_e32 v6, v10, v6, vcc_lo
  v_add_f32_e32     v5, v5, v6
  ds_store_b32      v3, v5
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_jl_add
  s_waitcnt         lgkmcnt(0)

.Ltqd_vfwht:
  ; Final FWHT unrotate on LDS[0x0800..]: FWHT then rot_m signs * (inv_sqrt_d * inv_l)
  s_lshr_b32        s41, s17, 1
  s_mov_b32         s42, 1
  s_mov_b32         s43, 0
.Ltqd_vfwht_s:
  s_sub_u32         s44, s42, 1
  s_mov_b32         s40, 0
.Ltqd_vfwht_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_cmp_gt_u32_e32  vcc_lo, s41, v1
  s_and_saveexec_b32 s39, vcc_lo
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v2, 0x0800, v2
  v_add_nc_u32_e32  v3, 0x0800, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_mov_b32         exec_lo, s39
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s41
  s_cbranch_scc1    .Ltqd_vfwht_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, s17
  s_cbranch_scc1    .Ltqd_vfwht_s

  ; Final scale = inv_sqrt_d * inv_l -> s61
  v_mov_b32_e32     v1, s37
  v_mul_f32_e32     v1, s60, v1
  v_readfirstlane_b32 s61, v1

  s_mov_b32         s40, 0
.Ltqd_vstore:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v3, 0x0800, v2
  ds_load_b32       v4, v3
  v_lshrrev_b32_e32 v5, 5, v1
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v5, 0x2800, v5
  ds_load_b32       v6, v5
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v7, 31, v1
  v_lshrrev_b32_e32 v6, v7, v6
  v_and_b32_e32     v6, 1, v6
  v_mul_f32_e32     v4, s61, v4
  v_xor_b32_e32     v8, 0x80000000, v4
  v_cmp_ne_u32_e32  vcc_lo, 0, v6
  v_cndmask_b32_e32 v4, v8, v4, vcc_lo
  global_store_b32  v2, v4, s[12:13]
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, s17
  s_cbranch_scc1    .Ltqd_vstore

.Ltqd_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 3. kv_oscar_pack_f32
    //    Grid: (n_vec, 1, 1), WG: (32, 1, 1) - 1 Wave32 per vector
    //    LDS (3072 B):
    //      0x000..0x3ff (1024 B): x[0..255]
    //      0x400..0x7ff (1024 B): y[0..255] (rotated)
    //      0x800..0xbff (1024 B): q[0..255] U32
    // =========================================================================
    s += R"ASM(
.kernel kv_oscar_pack_f32
  .workgroup_id x
  .vgprs 28
  .sgprs 44
  .lds 3072
  .kernarg_size 48

  s_load_b64  s[4:5],   s[0:1], 0      ; src_va
  s_load_b64  s[6:7],   s[0:1], 8      ; rot_va (0 = identity)
  s_load_b64  s[8:9],   s[0:1], 16     ; dst_va
  s_load_b32  s10,      s[0:1], 24     ; d
  s_load_b32  s11,      s[0:1], 28     ; dst_stride (4 + d/4)
  s_load_b32  s12,      s[0:1], 32     ; vecs_per_h
  s_load_b32  s13,      s[0:1], 36     ; clip_sigma
  s_load_b32  s14,      s[0:1], 40     ; src_stride
  s_waitcnt   lgkmcnt(0)

  ; Advance src_va += wg_x * src_stride, dst_va += wg_x * dst_stride
  s_mul_i32     s15, s2, s14
  s_mul_hi_u32  s16, s2, s14
  s_add_u32     s4,  s4, s15
  s_addc_u32    s5,  s5, s16
  s_mul_i32     s15, s2, s11
  s_mul_hi_u32  s16, s2, s11
  s_add_u32     s8,  s8, s15
  s_addc_u32    s9,  s9, s16

  ; Load x[0..d-1] into LDS[0x000..]
  s_mov_b32     s17, 0
.Losp_load:
  v_add_nc_u32_e32  v1, s17, v0
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[4:5]
  s_waitcnt         vmcnt(0)
  ds_store_b32      v2, v3
  s_add_u32         s17, s17, 32
  s_cmp_lt_u32      s17, s10
  s_cbranch_scc1    .Losp_load
  s_waitcnt         lgkmcnt(0)

  ; If rot_va == 0, copy x -> y (LDS[0x400..]); else compute y = R[hkv] @ x
  s_or_b32      s18, s6, s7
  s_cmp_eq_u32  s18, 0
  s_cbranch_scc0 .Losp_rot
  s_mov_b32     s17, 0
.Losp_copy:
  v_add_nc_u32_e32  v1, s17, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_add_nc_u32_e32  v4, 0x400, v2
  ds_store_b32      v4, v3
  s_add_u32         s17, s17, 32
  s_cmp_lt_u32      s17, s10
  s_cbranch_scc1    .Losp_copy
  s_waitcnt         lgkmcnt(0)
  s_branch          .Losp_stats

.Losp_rot:
  ; Compute hkv = (vecs_per_h > 0) ? (wg_x / vecs_per_h) : 0
  s_mov_b32     s19, 0
  s_cmp_eq_u32  s12, 0
  s_cbranch_scc1 .Losp_hkv_ok
  s_mov_b32     s20, s2
.Losp_div:
  s_cmp_lt_u32  s20, s12
  s_cbranch_scc1 .Losp_hkv_ok
  s_sub_u32     s20, s20, s12
  s_add_u32     s19, s19, 1
  s_branch      .Losp_div
.Losp_hkv_ok:
  ; rot_va += hkv * d * d * 4
  s_mul_i32     s20, s10, s10
  s_lshl_b32    s20, s20, 2            ; d*d*4
  s_mul_i32     s15, s19, s20
  s_mul_hi_u32  s16, s19, s20
  s_add_u32     s6,  s6, s15
  s_addc_u32    s7,  s7, s16

  ; y[r] = dot(R[r, 0..d-1], x[0..d-1]) for r = 0..d-1 (all 32 lanes cooperate on each row r!)
  s_lshl_b32    s21, s10, 2            ; row_bytes = d * 4
  s_mov_b32     s22, 0                 ; r = 0
.Losp_row:
  v_mov_b32_e32 v10, 0
  s_mov_b32     s17, 0
.Losp_col:
  v_add_nc_u32_e32  v1, s17, v0
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[6:7]
  ds_load_b32       v4, v2
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_fma_f32         v10, v3, v4, v10
  s_add_u32         s17, s17, 32
  s_cmp_lt_u32      s17, s10
  s_cbranch_scc1    .Losp_col
  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s23, vcc_lo
  v_mov_b32_e32     v2, s22
  v_lshlrev_b32_e32 v2, 2, v2
  v_add_nc_u32_e32  v2, 0x400, v2
  ds_store_b32      v2, v10
  s_mov_b32         exec_lo, s23
  s_add_u32     s6,  s6, s21
  s_addc_u32    s7,  s7, 0
  s_add_u32     s22, s22, 1
  s_cmp_lt_u32  s22, s10
  s_cbranch_scc1 .Losp_row
  s_waitcnt     lgkmcnt(0)

.Losp_stats:
  ; Compute (lo, hi) either via clip_sigma > 0 (mean +/- clip_sigma*sd) or exact (min, max)
  v_mov_b32_e32 v10, 0                 ; sum
  v_mov_b32_e32 v11, 0                 ; sum2
  v_mov_b32_e32 v12, 0x7f7fffff        ; +FLT_MAX (min)
  v_mov_b32_e32 v13, 0xff7fffff        ; -FLT_MAX (max)
  s_mov_b32     s17, 0
.Losp_stat_loop:
  v_add_nc_u32_e32  v1, s17, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v2, 0x400, v2
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v10, v10, v3
  v_fma_f32         v11, v3, v3, v11
  v_min_f32_e32     v12, v12, v3
  v_max_f32_e32     v13, v13, v3
  s_add_u32         s17, s17, 32
  s_cmp_lt_u32      s17, s10
  s_cbranch_scc1    .Losp_stat_loop

  ; Wave32 reduce sum, sum2, min, max
  ds_swizzle_b32 v14, v10 offset:0x401f
  ds_swizzle_b32 v15, v11 offset:0x401f
  ds_swizzle_b32 v16, v12 offset:0x401f
  ds_swizzle_b32 v17, v13 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v14
  v_add_f32_e32 v11, v11, v15
  v_min_f32_e32 v12, v12, v16
  v_max_f32_e32 v13, v13, v17
  ds_swizzle_b32 v14, v10 offset:0x201f
  ds_swizzle_b32 v15, v11 offset:0x201f
  ds_swizzle_b32 v16, v12 offset:0x201f
  ds_swizzle_b32 v17, v13 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v14
  v_add_f32_e32 v11, v11, v15
  v_min_f32_e32 v12, v12, v16
  v_max_f32_e32 v13, v13, v17
  ds_swizzle_b32 v14, v10 offset:0x101f
  ds_swizzle_b32 v15, v11 offset:0x101f
  ds_swizzle_b32 v16, v12 offset:0x101f
  ds_swizzle_b32 v17, v13 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v14
  v_add_f32_e32 v11, v11, v15
  v_min_f32_e32 v12, v12, v16
  v_max_f32_e32 v13, v13, v17
  ds_swizzle_b32 v14, v10 offset:0x081f
  ds_swizzle_b32 v15, v11 offset:0x081f
  ds_swizzle_b32 v16, v12 offset:0x081f
  ds_swizzle_b32 v17, v13 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v14
  v_add_f32_e32 v11, v11, v15
  v_min_f32_e32 v12, v12, v16
  v_max_f32_e32 v13, v13, v17
  ds_swizzle_b32 v14, v10 offset:0x041f
  ds_swizzle_b32 v15, v11 offset:0x041f
  ds_swizzle_b32 v16, v12 offset:0x041f
  ds_swizzle_b32 v17, v13 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v14
  v_add_f32_e32 v11, v11, v15
  v_min_f32_e32 v12, v12, v16          ; lo = min
  v_max_f32_e32 v13, v13, v17          ; hi = max

  ; If clip_sigma > 0 (not negative and not zero), override lo/hi
  v_mov_b32_e32 v18, s13
  v_cmp_lt_f32_e32 vcc_lo, 0, v18
  s_cbranch_vccz .Losp_range_ready
  v_cvt_f32_u32_e32 v19, s10
  v_rcp_f32_e32     v19, v19           ; 1/d
  v_mul_f32_e32     v10, v10, v19      ; mean
  v_mul_f32_e32     v11, v11, v19      ; mean2
  v_fma_f32         v11, -v10, v10, v11 ; var
  v_mov_b32_e32     v19, 0
  v_max_f32_e32     v11, v19, v11
  v_sqrt_f32_e32    v11, v11           ; sd
  v_mul_f32_e32     v11, v18, v11      ; clip_sigma * sd
  v_sub_f32_e32     v12, v10, v11      ; lo = mean - clip*sd
  v_add_f32_e32     v13, v10, v11      ; hi = mean + clip*sd

.Losp_range_ready:
  ; scale = max(0, hi - lo) * (1/3), store FP16 scale (+0) and zero (+2), roundtrip both
  v_sub_f32_e32     v14, v13, v12
  v_mov_b32_e32     v15, 0
  v_max_f32_e32     v14, v15, v14
  v_mul_f32_e32     v14, 0x3eaaaaab, v14 ; / 3.0f
  v_cvt_f16_f32_e32 v16, v14           ; h_scale
  v_cvt_f16_f32_e32 v17, v12           ; h_zero
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s23, vcc_lo
  v_mov_b32_e32     v1, 0
  global_store_b16  v1, v16, s[8:9]
  v_mov_b32_e32     v1, 2
  global_store_b16  v1, v17, s[8:9]
  s_mov_b32         exec_lo, s23

  v_cvt_f32_f16_e32 v14, v16           ; r_scale
  v_cvt_f32_f16_e32 v12, v17           ; r_zero
  v_rcp_f32_e32     v15, v14
  v_mov_b32_e32     v18, 2.0
  v_fma_f32         v18, -v14, v15, v18
  v_mul_f32_e32     v15, v15, v18      ; inv_s
  v_mov_b32_e32     v19, 0
  v_cmp_lt_f32_e32  vcc_lo, 0x0d800000, v14 ; r_scale > ~1e-30
  v_cndmask_b32_e32 v15, v19, v15, vcc_lo
  v_readfirstlane_b32 s24, v12         ; r_zero
  v_readfirstlane_b32 s25, v15         ; inv_s

  ; Quantize y[i] -> q[i] in {0..3} into LDS[0x800..]
  v_mov_b32_e32     v20, 0
  v_mov_b32_e32     v21, 0x40400000    ; 3.0f
  s_mov_b32         s17, 0
.Losp_qloop:
  v_add_nc_u32_e32  v1, s17, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v3, 0x400, v2
  ds_load_b32       v4, v3
  s_waitcnt         lgkmcnt(0)
  v_subrev_f32_e32  v4, s24, v4        ; y - r_zero
  v_mul_f32_e32     v4, s25, v4        ; * inv_s
  v_rndne_f32_e32   v4, v4
  v_max_f32_e32     v4, v20, v4
  v_min_f32_e32     v4, v21, v4
  v_cvt_i32_f32_e32 v4, v4
  v_add_nc_u32_e32  v3, 0x800, v2
  ds_store_b32      v3, v4
  s_add_u32         s17, s17, 32
  s_cmp_lt_u32      s17, s10
  s_cbranch_scc1    .Losp_qloop
  s_waitcnt         lgkmcnt(0)

  ; Pack 4 x 2-bit indices per byte to dst[4 + b]
  s_lshr_b32        s26, s10, 2        ; d / 4 bytes
  s_mov_b32         s17, 0
.Losp_pack:
  v_add_nc_u32_e32  v1, s17, v0
  v_cmp_gt_u32_e32  vcc_lo, s26, v1
  s_and_saveexec_b32 s23, vcc_lo
  v_lshlrev_b32_e32 v2, 4, v1
  v_add_nc_u32_e32  v2, 0x800, v2
  ds_load_b32       v3, v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v4, v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v5, v2
  v_add_nc_u32_e32  v2, 4, v2
  ds_load_b32       v6, v2
  s_waitcnt         lgkmcnt(0)
  v_lshlrev_b32_e32 v4, 2, v4
  v_lshlrev_b32_e32 v5, 4, v5
  v_lshlrev_b32_e32 v6, 6, v6
  v_or_b32_e32      v3, v3, v4
  v_or_b32_e32      v5, v5, v6
  v_or_b32_e32      v3, v3, v5
  v_add_nc_u32_e32  v7, 4, v1
  global_store_b8   v7, v3, s[8:9]
  s_mov_b32         exec_lo, s23
  s_add_u32         s17, s17, 32
  s_cmp_lt_u32      s17, s26
  s_cbranch_scc1    .Losp_pack

  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 4. fattn_oscar_decode_f32
    //    Grid: (n_head_q, 1, 1), WG: (128, 1, 1) - 4 Wave32 Split-KV per Q head
    //    LDS (10,304 B):
    //      0x0000..0x03ff (1024 B): q_orig[0..255]
    //      0x0400..0x07ff (1024 B): q_rot[0..255]
    //      0x0800..0x17ff (4096 B): acc_rot[4][0..255] (wave-disjoint)
    //      0x1800..0x27ff (4096 B): acc_exact[4][0..255] (wave-disjoint)
    //      0x2800..0x281f (  32 B): m_w[4], l_w[4]
    // =========================================================================
    s += R"ASM(
.kernel fattn_oscar_decode_f32
  .workgroup_id x
  .vgprs 44
  .sgprs 64
  .lds 10304
  .kernarg_size 104

  s_load_b64  s[4:5],   s[0:1], 0      ; q_va
  s_load_b64  s[6:7],   s[0:1], 8      ; k_packed_va
  s_load_b64  s[8:9],   s[0:1], 16     ; v_packed_va
  s_load_b64  s[10:11], s[0:1], 24     ; rot_k_va
  s_load_b64  s[12:13], s[0:1], 32     ; rot_v_va
  s_load_b64  s[14:15], s[0:1], 40     ; k_exact_va
  s_load_b64  s[16:17], s[0:1], 48     ; v_exact_va
  s_load_b64  s[18:19], s[0:1], 56     ; out_va
  s_load_b32  s20,      s[0:1], 72     ; n_kv
  s_load_b32  s21,      s[0:1], 76     ; d
  s_load_b32  s22,      s[0:1], 80     ; stride (4 + d/4)
  s_load_b32  s23,      s[0:1], 84     ; gqa
  s_load_b32  s24,      s[0:1], 88     ; scale_log2e
  s_load_b32  s25,      s[0:1], 92     ; n_sink
  s_load_b32  s26,      s[0:1], 96     ; recent_start
  s_load_b32  s27,      s[0:1], 100    ; has_exact
  s_waitcnt   lgkmcnt(0)

  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s28, v1          ; wave (0..3)
  v_and_b32_e32     v0, 31, v0         ; lane (0..31)

  ; hkv = wg_x / gqa
  s_mov_b32     s29, 0
  s_mov_b32     s30, s2
.Losd_div:
  s_cmp_lt_u32  s30, s23
  s_cbranch_scc1 .Losd_div_ok
  s_sub_u32     s30, s30, s23
  s_add_u32     s29, s29, 1
  s_branch      .Losd_div
.Losd_div_ok:

  ; Advance q_va & out_va by wg_x * d * 4
  s_lshl_b32    s30, s21, 2
  s_mul_i32     s31, s2, s30
  s_mul_hi_u32  s32, s2, s30
  s_add_u32     s4,  s4, s31
  s_addc_u32    s5,  s5, s32
  s_add_u32     s18, s18, s31
  s_addc_u32    s19, s19, s32

  s_cmp_eq_u32  s20, 0
  s_cbranch_scc0 .Losd_has_kv
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Losd_exit
  v_mov_b32_e32 v2, 0
  s_mov_b32     s33, 0
.Losd_zout:
  v_add_nc_u32_e32  v1, s33, v0
  v_lshlrev_b32_e32 v1, 2, v1
  global_store_b32  v1, v2, s[18:19]
  s_add_u32         s33, s33, 32
  s_cmp_lt_u32      s33, s21
  s_cbranch_scc1    .Losd_zout
.Losd_exit:
  s_endpgm

.Losd_has_kv:
  ; Advance k_packed, v_packed by hkv * n_kv * stride
  s_mul_i32     s31, s29, s20          ; hkv * n_kv
  s_mul_i32     s32, s31, s22
  s_mul_hi_u32  s33, s31, s22
  s_add_u32     s6,  s6, s32
  s_addc_u32    s7,  s7, s33
  s_add_u32     s8,  s8, s32
  s_addc_u32    s9,  s9, s33

  ; Advance k_exact, v_exact by hkv * n_kv * d * 2 (if has_exact)
  s_cmp_eq_u32  s27, 0
  s_cbranch_scc1 .Losd_no_ex_adv
  s_lshl_b32    s34, s21, 1            ; d * 2
  s_mul_i32     s32, s31, s34
  s_mul_hi_u32  s33, s31, s34
  s_add_u32     s14, s14, s32
  s_addc_u32    s15, s15, s33
  s_add_u32     s16, s16, s32
  s_addc_u32    s17, s17, s33
.Losd_no_ex_adv:

  ; Advance rot_k & rot_v by hkv * d * d * 4
  s_mul_i32     s34, s21, s21
  s_lshl_b32    s34, s34, 2
  s_mul_i32     s32, s29, s34
  s_mul_hi_u32  s33, s29, s34
  s_or_b32      s35, s10, s11          ; has_rot_k
  s_cmp_eq_u32  s35, 0
  s_cbranch_scc1 .Losd_no_rk_adv
  s_add_u32     s10, s10, s32
  s_addc_u32    s11, s11, s33
.Losd_no_rk_adv:
  s_or_b32      s36, s12, s13          ; has_rot_v
  s_cmp_eq_u32  s36, 0
  s_cbranch_scc1 .Losd_no_rv_adv
  s_add_u32     s12, s12, s32
  s_addc_u32    s13, s13, s33
.Losd_no_rv_adv:

  ; Wave 0 loads q_orig into LDS[0x000..] and computes q_rot = R_K @ q into LDS[0x400..]
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Losd_prep_zero
  s_mov_b32     s37, 0
.Losd_qload:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[4:5]
  s_waitcnt         vmcnt(0)
  ds_store_b32      v2, v3
  s_cmp_eq_u32      s35, 0
  s_cbranch_scc0    .Losd_qload_n
  v_add_nc_u32_e32  v4, 0x400, v2
  ds_store_b32      v4, v3
.Losd_qload_n:
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_qload
  s_waitcnt         lgkmcnt(0)

  s_cmp_eq_u32  s35, 0
  s_cbranch_scc1 .Losd_prep_zero
  ; Compute q_rot[r] = dot(R_K[r, :], q_orig)
  s_mov_b32     s38, s10
  s_mov_b32     s39, s11
  s_mov_b32     s40, 0                 ; r = 0
.Losd_qrot_r:
  v_mov_b32_e32 v10, 0
  s_mov_b32     s37, 0
.Losd_qrot_c:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[38:39]
  ds_load_b32       v4, v2
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_fma_f32         v10, v3, v4, v10
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_qrot_c
  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s41, vcc_lo
  v_mov_b32_e32     v2, s40
  v_lshlrev_b32_e32 v2, 2, v2
  v_add_nc_u32_e32  v2, 0x400, v2
  ds_store_b32      v2, v10
  s_mov_b32         exec_lo, s41
  s_add_u32         s38, s38, s30      ; + d*4
  s_addc_u32        s39, s39, 0
  s_add_u32         s40, s40, 1
  s_cmp_lt_u32      s40, s21
  s_cbranch_scc1    .Losd_qrot_r
  s_waitcnt         lgkmcnt(0)

.Losd_prep_zero:
  s_lshl_b32    s45, s28, 10
  s_add_u32     s46, s45, 0x0800       ; acc_rot_base
  s_add_u32     s47, s45, 0x1800       ; acc_exact_base
  v_mov_b32_e32 v2, 0
  s_mov_b32     s37, 0
.Losd_zacc:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v3, s46, v1
  v_add_nc_u32_e32  v4, s47, v1
  ds_store_b32      v3, v2
  ds_store_b32      v4, v2
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_zacc
  s_waitcnt         lgkmcnt(0)
  s_barrier

  ; Online softmax state: s52 = m_w, s53 = l_w
  s_mov_b32     s52, 0xf1a10000
  s_mov_b32     s53, 0
  s_mov_b32     s54, s28               ; t = wave
.Losd_tloop:
  s_cmp_lt_u32  s54, s20
  s_cbranch_scc0 .Losd_tloop_done

  ; Determine is_exact = has_exact && (t < n_sink || t >= recent_start) -> s55
  s_mov_b32     s55, 0
  s_cmp_eq_u32  s27, 0
  s_cbranch_scc1 .Losd_k_int2
  s_cmp_lt_u32  s54, s25
  s_cbranch_scc1 .Losd_k_exact
  s_cmp_ge_u32  s54, s26
  s_cbranch_scc0 .Losd_k_int2

.Losd_k_exact:
  s_mov_b32     s55, 1
  s_lshl_b32    s41, s21, 1            ; d * 2
  s_mul_i32     s56, s54, s41
  s_mul_hi_u32  s57, s54, s41
  s_add_u32     s56, s14, s56
  s_addc_u32    s57, s15, s57
  v_mov_b32_e32 v10, 0
  s_mov_b32     s37, 0
.Losd_kex_loop:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2             ; q_orig[i]
  v_lshlrev_b32_e32 v4, 1, v1
  global_load_u16   v5, v4, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v5, v5
  v_fma_f32         v10, v3, v5, v10
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_kex_loop
  s_branch          .Losd_k_reduce

.Losd_k_int2:
  s_mul_i32     s56, s54, s22
  s_mul_hi_u32  s57, s54, s22
  s_add_u32     s56, s6, s56
  s_addc_u32    s57, s7, s57
  v_mov_b32_e32 v1, 0
  global_load_u16 v2, v1, s[56:57]     ; ks
  v_mov_b32_e32 v1, 2
  global_load_u16 v3, v1, s[56:57]     ; kz
  s_waitcnt     vmcnt(0)
  v_cvt_f32_f16_e32 v2, v2
  v_cvt_f32_f16_e32 v3, v3
  v_readfirstlane_b32 s58, v2          ; ks
  v_readfirstlane_b32 s59, v3          ; kz

  v_mov_b32_e32 v10, 0
  s_mov_b32     s37, 0
.Losd_ki2_loop:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v2, 0x400, v2
  ds_load_b32       v3, v2             ; q_rot[i]
  v_lshrrev_b32_e32 v4, 2, v1
  v_add_nc_u32_e32  v4, 4, v4
  global_load_u8    v5, v4, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 3, v1
  v_lshlrev_b32_e32 v6, 1, v6
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 3, v5
  v_cvt_f32_u32_e32 v5, v5
  v_mov_b32_e32     v7, s59
  v_fma_f32         v5, v5, s58, v7    ; kz + q * ks
  v_fma_f32         v10, v3, v5, v10
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_ki2_loop

.Losd_k_reduce:
  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  v_mul_f32_e32 v10, s24, v10          ; score_log2
  v_readfirstlane_b32 s59, v10

  ; Online softmax update -> w in s60
  s_and_b32     s41, s53, 0x7fffffff
  s_cmp_eq_u32  s41, 0
  s_cbranch_scc0 .Losd_sm_nf
  s_mov_b32     s52, s59
  s_mov_b32     s53, 0x3f800000
  s_mov_b32     s60, 0x3f800000
  s_branch      .Losd_v_accum

.Losd_sm_nf:
  v_mov_b32_e32 v12, s52
  v_mov_b32_e32 v13, s59
  v_cmp_lt_f32_e32 vcc_lo, v12, v13
  s_cbranch_vccnz .Losd_sm_newmax
  v_sub_f32_e32 v14, v13, v12
  v_exp_f32_e32 v14, v14
  v_readfirstlane_b32 s60, v14
  v_mov_b32_e32 v15, s53
  v_add_f32_e32 v15, v15, v14
  v_readfirstlane_b32 s53, v15
  s_branch      .Losd_v_accum

.Losd_sm_newmax:
  v_sub_f32_e32 v14, v12, v13
  v_exp_f32_e32 v14, v14
  v_readfirstlane_b32 s61, v14         ; alpha
  v_mov_b32_e32 v15, s53
  v_mov_b32_e32 v16, 1.0
  v_fma_f32     v15, v15, v14, v16
  v_readfirstlane_b32 s53, v15
  s_mov_b32     s52, s59
  s_mov_b32     s60, 0x3f800000
  s_mov_b32     s37, 0
.Losd_rescale:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, s46, v1
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s61, v3
  ds_store_b32      v2, v3
  s_cmp_eq_u32      s27, 0
  s_cbranch_scc1    .Losd_rescale_n
  v_add_nc_u32_e32  v4, s47, v1
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v5, s61, v5
  ds_store_b32      v4, v5
.Losd_rescale_n:
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_rescale
  s_waitcnt         lgkmcnt(0)

.Losd_v_accum:
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Losd_v_int2

  ; Exact FP16 V -> acc_exact[wave]
  s_lshl_b32    s41, s21, 1
  s_mul_i32     s56, s54, s41
  s_mul_hi_u32  s57, s54, s41
  s_add_u32     s56, s16, s56
  s_addc_u32    s57, s17, s57
  s_mov_b32     s37, 0
.Losd_vex_loop:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v2, 1, v1
  global_load_u16   v3, v2, s[56:57]
  v_lshlrev_b32_e32 v4, 2, v1
  v_add_nc_u32_e32  v4, s47, v4
  ds_load_b32       v5, v4
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v3, v3
  v_fma_f32         v5, s60, v3, v5
  ds_store_b32      v4, v5
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_vex_loop
  s_waitcnt         lgkmcnt(0)
  s_branch          .Losd_t_next

.Losd_v_int2:
  s_mul_i32     s56, s54, s22
  s_mul_hi_u32  s57, s54, s22
  s_add_u32     s56, s8, s56
  s_addc_u32    s57, s9, s57
  v_mov_b32_e32 v1, 0
  global_load_u16 v2, v1, s[56:57]     ; vs
  v_mov_b32_e32 v1, 2
  global_load_u16 v3, v1, s[56:57]     ; vz
  s_waitcnt     vmcnt(0)
  v_cvt_f32_f16_e32 v2, v2
  v_cvt_f32_f16_e32 v3, v3
  v_mul_f32_e32 v2, s60, v2            ; w * vs
  v_mul_f32_e32 v3, s60, v3            ; w * vz
  v_readfirstlane_b32 s58, v2          ; w_vs
  v_readfirstlane_b32 s59, v3          ; w_vz

  s_mov_b32     s37, 0
.Losd_vi2_loop:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v9, s46, v2
  ds_load_b32       v10, v9
  v_lshrrev_b32_e32 v4, 2, v1
  v_add_nc_u32_e32  v4, 4, v4
  global_load_u8    v5, v4, s[56:57]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 3, v1
  v_lshlrev_b32_e32 v6, 1, v6
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 3, v5
  v_cvt_f32_u32_e32 v5, v5
  v_add_f32_e32     v10, s59, v10      ; acc + w*vz
  v_fma_f32         v10, v5, s58, v10  ; + q * (w*vs)
  ds_store_b32      v9, v10
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_vi2_loop
  s_waitcnt         lgkmcnt(0)

.Losd_t_next:
  s_add_u32     s54, s54, 4
  s_branch      .Losd_tloop

.Losd_tloop_done:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s41, vcc_lo
  v_mov_b32_e32     v1, s28
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x2800, v1
  v_mov_b32_e32     v3, s52
  ds_store_b32      v2, v3
  v_add_nc_u32_e32  v2, 0x2810, v1
  v_mov_b32_e32     v3, s53
  ds_store_b32      v2, v3
  s_mov_b32         exec_lo, s41
  s_waitcnt         lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Losd_done

  v_mov_b32_e32 v1, 0x2800
  ds_load_b32   v2, v1
  v_mov_b32_e32 v1, 0x2804
  ds_load_b32   v3, v1
  v_mov_b32_e32 v1, 0x2808
  ds_load_b32   v4, v1
  v_mov_b32_e32 v1, 0x280c
  ds_load_b32   v5, v1
  v_mov_b32_e32 v1, 0x2810
  ds_load_b32   v6, v1
  v_mov_b32_e32 v1, 0x2814
  ds_load_b32   v7, v1
  v_mov_b32_e32 v1, 0x2818
  ds_load_b32   v8, v1
  v_mov_b32_e32 v1, 0x281c
  ds_load_b32   v9, v1
  s_waitcnt     lgkmcnt(0)

  v_mov_b32_e32 v10, 0xf1a10000
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_max_f32_e32 v11, v10, v2
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_max_f32_e32 v11, v10, v3
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_max_f32_e32 v11, v10, v4
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_max_f32_e32 v11, v10, v5
  v_cndmask_b32_e32 v10, v10, v11, vcc_lo

  v_mov_b32_e32 v16, 0
  v_sub_f32_e32 v12, v2, v10
  v_exp_f32_e32 v12, v12
  v_cmp_lt_f32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v12, v16, v12, vcc_lo
  v_sub_f32_e32 v13, v3, v10
  v_exp_f32_e32 v13, v13
  v_cmp_lt_f32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v13, v16, v13, vcc_lo
  v_sub_f32_e32 v14, v4, v10
  v_exp_f32_e32 v14, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v14, v16, v14, vcc_lo
  v_sub_f32_e32 v15, v5, v10
  v_exp_f32_e32 v15, v15
  v_cmp_lt_f32_e32 vcc_lo, 0, v9
  v_cndmask_b32_e32 v15, v16, v15, vcc_lo

  v_mul_f32_e32 v17, v6, v12
  v_fma_f32     v17, v7, v13, v17
  v_fma_f32     v17, v8, v14, v17
  v_fma_f32     v17, v9, v15, v17
  v_rcp_f32_e32 v18, v17
  v_mov_b32_e32 v19, 2.0
  v_fma_f32     v19, -v17, v18, v19
  v_mul_f32_e32 v18, v18, v19
  v_cmp_lt_f32_e32 vcc_lo, 0, v17
  v_cndmask_b32_e32 v18, v16, v18, vcc_lo
  v_readfirstlane_b32 s60, v18         ; inv_l
  v_readfirstlane_b32 s56, v12         ; a0
  v_readfirstlane_b32 s57, v13         ; a1
  v_readfirstlane_b32 s58, v14         ; a2
  v_readfirstlane_b32 s59, v15         ; a3

  ; Merge acc_rot[0..3] -> LDS[0x0800..] and acc_exact[0..3] -> LDS[0x1800..]
  s_mov_b32     s37, 0
.Losd_merge:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x0800, v1
  ds_load_b32       v3, v2
  v_add_nc_u32_e32  v2, 0x0c00, v1
  ds_load_b32       v4, v2
  v_add_nc_u32_e32  v2, 0x1000, v1
  ds_load_b32       v5, v2
  v_add_nc_u32_e32  v2, 0x1400, v1
  ds_load_b32       v6, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s56, v3
  v_fma_f32         v3, s57, v4, v3
  v_fma_f32         v3, s58, v5, v3
  v_fma_f32         v3, s59, v6, v3
  v_add_nc_u32_e32  v2, 0x0800, v1
  ds_store_b32      v2, v3

  v_add_nc_u32_e32  v2, 0x1800, v1
  ds_load_b32       v3, v2
  v_add_nc_u32_e32  v2, 0x1c00, v1
  ds_load_b32       v4, v2
  v_add_nc_u32_e32  v2, 0x2000, v1
  ds_load_b32       v5, v2
  v_add_nc_u32_e32  v2, 0x2400, v1
  ds_load_b32       v6, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s56, v3
  v_fma_f32         v3, s57, v4, v3
  v_fma_f32         v3, s58, v5, v3
  v_fma_f32         v3, s59, v6, v3
  v_add_nc_u32_e32  v2, 0x1800, v1
  ds_store_b32      v2, v3
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_merge
  s_waitcnt         lgkmcnt(0)

  ; Final output: out[c] = (acc_exact[c] + (R_V^T @ acc_rot)[c]) * inv_l
  s_cmp_eq_u32      s36, 0
  s_cbranch_scc0    .Losd_unrot_v
  s_mov_b32         s37, 0
.Losd_store_id:
  v_add_nc_u32_e32  v1, s37, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x0800, v1
  v_add_nc_u32_e32  v3, 0x1800, v1
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v4, v4, v5
  v_mul_f32_e32     v4, s60, v4
  global_store_b32  v1, v4, s[18:19]
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_store_id
  s_endpgm

.Losd_unrot_v:
  ; (R_V^T @ acc_rot)[c] = sum_r R_V[r, c] * acc_rot[r]
  ; Parallel across columns c = base + lane (32 coalesced floats per row r!)
  s_mov_b32         s37, 0
.Losd_uv_col:
  v_add_nc_u32_e32  v1, s37, v0        ; c
  v_lshlrev_b32_e32 v2, 2, v1          ; c * 4
  v_add_nc_u32_e32  v3, 0x1800, v2
  ds_load_b32       v10, v3            ; init with acc_exact[c]
  s_waitcnt         lgkmcnt(0)
  s_mov_b32         s38, s12           ; R_V row ptr lo
  s_mov_b32         s39, s13           ; R_V row ptr hi
  s_mov_b32         s40, 0             ; r = 0
.Losd_uv_row:
  v_mov_b32_e32     v4, s40
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x0800, v4
  ds_load_b32       v5, v4             ; acc_rot[r] (broadcast)
  global_load_b32   v6, v2, s[38:39]   ; R_V[r, c] (coalesced!)
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_fma_f32         v10, v5, v6, v10
  s_add_u32         s38, s38, s30      ; + d * 4
  s_addc_u32        s39, s39, 0
  s_add_u32         s40, s40, 1
  s_cmp_lt_u32      s40, s21
  s_cbranch_scc1    .Losd_uv_row
  v_mul_f32_e32     v10, s60, v10
  global_store_b32  v2, v10, s[18:19]
  s_add_u32         s37, s37, 32
  s_cmp_lt_u32      s37, s21
  s_cbranch_scc1    .Losd_uv_col

.Losd_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 5. kv_2kb_encode_f32
    //    Grid: (n_lat_blocks, n_tok, 1), WG: (32, 1, 1) - 1 lane per element!
    //    Encodes 32 floats -> 18-byte Q4_0-compatible INT4 block (0 barriers).
    // =========================================================================
    s += R"ASM(
.kernel kv_2kb_encode_f32
  .workgroup_id x y
  .vgprs 20
  .sgprs 24
  .lds 128
  .kernarg_size 32

  s_load_b64  s[4:5], s[0:1], 0        ; src_va
  s_load_b64  s[6:7], s[0:1], 8        ; dst_va
  s_load_b32  s8,     s[0:1], 20       ; src_stride
  s_load_b32  s9,     s[0:1], 24       ; dst_stride
  s_waitcnt   lgkmcnt(0)

  ; src += wg_y * src_stride + wg_x * 128
  s_mul_i32     s10, s3, s8
  s_mul_hi_u32  s11, s3, s8
  s_lshl_b32    s12, s2, 7             ; wg_x * 128
  s_add_u32     s10, s10, s12
  s_addc_u32    s11, s11, 0
  s_add_u32     s4,  s4, s10
  s_addc_u32    s5,  s5, s11

  ; dst += wg_y * dst_stride + wg_x * 18
  s_mul_i32     s10, s3, s9
  s_mul_hi_u32  s11, s3, s9
  s_mul_i32     s12, s2, 18
  s_add_u32     s10, s10, s12
  s_addc_u32    s11, s11, 0
  s_add_u32     s6,  s6, s10
  s_addc_u32    s7,  s7, s11

  ; Load z[lane]
  v_lshlrev_b32_e32 v1, 2, v0
  global_load_b32   v2, v1, s[4:5]
  s_waitcnt         vmcnt(0)
  v_and_b32_e32     v3, 0x7fffffff, v2 ; abs(z)

  ; Wave32 max reduction of abs(z)
  ds_swizzle_b32 v4, v3 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v3, v3, v4
  ds_swizzle_b32 v4, v3 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v3, v3, v4             ; amax

  ; d_blk = amax / 7.0f -> FP16 -> store +0..1 -> roundtrip -> inv_d
  v_mul_f32_e32     v3, 0x3e124925, v3 ; 1/7.0f = 0.142857149f
  v_cvt_f16_f32_e32 v4, v3
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_mov_b32_e32     v5, 0
  global_store_b16  v5, v4, s[6:7]
  s_mov_b32         exec_lo, s13

  v_cvt_f32_f16_e32 v3, v4             ; rd
  v_rcp_f32_e32     v5, v3
  v_mov_b32_e32     v6, 2.0
  v_fma_f32         v6, -v3, v5, v6
  v_mul_f32_e32     v5, v5, v6         ; inv_d
  v_mov_b32_e32     v7, 0
  v_cmp_lt_f32_e32  vcc_lo, 0x0d800000, v3
  v_cndmask_b32_e32 v5, v7, v5, vcc_lo

  ; q = clamp(lrintf(z * inv_d) + 8, 0, 15)
  v_mul_f32_e32     v2, v2, v5
  v_rndne_f32_e32   v2, v2
  v_mov_b32_e32     v6, 0x41000000     ; 8.0f
  v_add_f32_e32     v2, v2, v6
  v_mov_b32_e32     v8, 0x41700000     ; 15.0f
  v_max_f32_e32     v2, v7, v2
  v_min_f32_e32     v2, v8, v2
  v_cvt_i32_f32_e32 v2, v2             ; q in 0..15

  ; Store q[lane] in LDS[lane*4], then lanes 0..15 pack (q[k] | (q[k+16] << 4)) -> dst[2+k]
  ds_store_b32      v1, v2
  s_waitcnt         lgkmcnt(0)
  v_cmp_gt_u32_e32  vcc_lo, 16, v0
  s_and_saveexec_b32 s13, vcc_lo
  v_add_nc_u32_e32  v9, 64, v1         ; (lane + 16) * 4
  ds_load_b32       v10, v9
  s_waitcnt         lgkmcnt(0)
  v_lshlrev_b32_e32 v10, 4, v10
  v_or_b32_e32      v2, v2, v10
  v_add_nc_u32_e32  v11, 2, v0
  global_store_b8   v11, v2, s[6:7]
  s_mov_b32         exec_lo, s13

  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 6. fattn_2kb_decode_f32 (v3: 8-Wave32 Block-Parallel + Single-Read c_buf)
    //    Grid: (n_head_q, 1, 1), WG: (256, 1, 1) - 8 Wave32s partition slice_blocks
    //    Supports d_head <= 256, d_slice <= 4096 (slice_blocks <= 128).
    //    Reads each token's INT4 code ONCE into LDS c_buf (zero DRAM reads for V!).
    //    LDS (51,264 B < 64 KiB):
    //      0x0000..0x3fff (16384 B): q_code[0..4095]
    //      0x4000..0x7fff (16384 B): z_code[0..4095] (wave-disjoint by b % 8)
    //      0x8000..0xbfff (16384 B): c_buf[0..4095]  (wave-disjoint by b % 8)
    //      0xc000..0xc3ff ( 1024 B): acc_exact[0..255]
    //      0xc400..0xc7ff ( 1024 B): q_orig[0..255]
    //      0xc800..0xc81f (   32 B): w_dot[8]
    // =========================================================================
    s += R"ASM(
.kernel fattn_2kb_decode_f32
  .workgroup_id x
  .vgprs 44
  .sgprs 64
  .lds 51264
  .kernarg_size 112

  s_load_b64  s[4:5],   s[0:1], 0      ; q_va
  s_load_b64  s[6:7],   s[0:1], 8      ; codes_va
  s_load_b64  s[8:9],   s[0:1], 16     ; wk_va
  s_load_b64  s[10:11], s[0:1], 24     ; wv_va
  s_load_b64  s[12:13], s[0:1], 32     ; k_exact_va
  s_load_b64  s[14:15], s[0:1], 40     ; v_exact_va
  s_load_b64  s[16:17], s[0:1], 48     ; out_va
  s_load_b32  s18,      s[0:1], 64     ; n_kv
  s_load_b32  s19,      s[0:1], 68     ; d_head
  s_load_b32  s20,      s[0:1], 72     ; n_lat_blocks
  s_load_b32  s21,      s[0:1], 76     ; slice_block_off
  s_load_b32  s22,      s[0:1], 80     ; slice_blocks
  s_load_b32  s23,      s[0:1], 84     ; tok_stride
  s_load_b32  s24,      s[0:1], 88     ; gqa
  s_load_b32  s25,      s[0:1], 92     ; scale_log2e
  s_load_b32  s26,      s[0:1], 96     ; n_sink
  s_load_b32  s27,      s[0:1], 100    ; recent_start
  s_load_b32  s28,      s[0:1], 104    ; has_exact
  s_waitcnt   lgkmcnt(0)

  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s29, v1          ; wave (0..7)
  v_and_b32_e32     v0, 31, v0         ; lane (0..31)

  ; hkv = wg_x / gqa
  s_mov_b32     s30, 0
  s_mov_b32     s31, s2
.Lk2d_div:
  s_cmp_lt_u32  s31, s24
  s_cbranch_scc1 .Lk2d_div_ok
  s_sub_u32     s31, s31, s24
  s_add_u32     s30, s30, 1
  s_branch      .Lk2d_div
.Lk2d_div_ok:

  ; Advance q_va, out_va by wg_x * d_head * 4
  s_lshl_b32    s31, s19, 2
  s_mul_i32     s32, s2, s31
  s_mul_hi_u32  s33, s2, s31
  s_add_u32     s4,  s4, s32
  s_addc_u32    s5,  s5, s33
  s_add_u32     s16, s16, s32
  s_addc_u32    s17, s17, s33

  s_cmp_eq_u32  s18, 0
  s_cbranch_scc0 .Lk2d_has_kv
  s_cmp_eq_u32  s29, 0
  s_cbranch_scc0 .Lk2d_exit
  v_mov_b32_e32 v2, 0
  s_mov_b32     s34, 0
.Lk2d_zout:
  v_add_nc_u32_e32  v1, s34, v0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s35, vcc_lo
  v_lshlrev_b32_e32 v1, 2, v1
  global_store_b32  v1, v2, s[16:17]
  s_mov_b32         exec_lo, s35
  s_add_u32         s34, s34, 32
  s_cmp_lt_u32      s34, s19
  s_cbranch_scc1    .Lk2d_zout
.Lk2d_exit:
  s_endpgm

.Lk2d_has_kv:
  s_lshl_b32    s32, s22, 5            ; d_slice = slice_blocks * 32
  s_lshl_b32    s33, s32, 2            ; d_slice * 4

  ; Advance wk_va, wv_va by hkv * d_head * d_slice * 4
  s_mul_i32     s34, s19, s33
  s_mul_i32     s35, s30, s34
  s_mul_hi_u32  s36, s30, s34
  s_add_u32     s8,  s8, s35
  s_addc_u32    s9,  s9, s36
  s_add_u32     s10, s10, s35
  s_addc_u32    s11, s11, s36

  ; Advance k_exact, v_exact by hkv * n_kv * d_head * 2
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc1 .Lk2d_no_ex_adv
  s_mul_i32     s34, s30, s18
  s_lshl_b32    s35, s19, 1
  s_mul_i32     s36, s34, s35
  s_mul_hi_u32  s37, s34, s35
  s_add_u32     s12, s12, s36
  s_addc_u32    s13, s13, s37
  s_add_u32     s14, s14, s36
  s_addc_u32    s15, s15, s37
.Lk2d_no_ex_adv:

  ; Wave 0 loads q_orig[0..d_head-1] -> LDS[0xc400..] and zeros acc_exact[0xc000..]
  s_cmp_eq_u32  s29, 0
  s_cbranch_scc0 .Lk2d_qload_done
  v_mov_b32_e32 v4, 0
  s_mov_b32     s34, 0
.Lk2d_qload:
  v_add_nc_u32_e32  v1, s34, v0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s35, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[4:5]
  s_waitcnt         vmcnt(0)
  v_add_nc_u32_e32  v5, 0xc400, v2
  ds_store_b32      v5, v3
  v_add_nc_u32_e32  v5, 0xc000, v2
  ds_store_b32      v5, v4
  s_mov_b32         exec_lo, s35
  s_add_u32         s34, s34, 32
  s_cmp_lt_u32      s34, s19
  s_cbranch_scc1    .Lk2d_qload
  s_waitcnt         lgkmcnt(0)
.Lk2d_qload_done:
  s_barrier

  ; All 8 waves fold q_code (blocks b = wave, wave+8, ...) AND zero their z_code blocks!
  v_mov_b32_e32 v19, 0
  s_mov_b32     s34, s29
.Lk2d_qfold_b:
  s_cmp_lt_u32  s34, s22
  s_cbranch_scc0 .Lk2d_qfold_done
  v_mov_b32_e32     v1, s34
  v_lshlrev_b32_e32 v1, 5, v1
  v_add_nc_u32_e32  v1, v1, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v3, 0x4000, v2
  ds_store_b32      v3, v19
  v_mov_b32_e32     v10, 0
  s_mov_b32         s36, s8
  s_mov_b32         s37, s9
  s_mov_b32         s38, 0
.Lk2d_qfold_i:
  v_mov_b32_e32     v3, s38
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v3, 0xc400, v3
  ds_load_b32       v4, v3
  global_load_b32   v5, v2, s[36:37]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_fma_f32         v10, v4, v5, v10
  s_add_u32         s36, s36, s33
  s_addc_u32        s37, s37, 0
  s_add_u32         s38, s38, 1
  s_cmp_lt_u32      s38, s19
  s_cbranch_scc1    .Lk2d_qfold_i
  ds_store_b32      v2, v10
  s_add_u32         s34, s34, 8
  s_branch          .Lk2d_qfold_b
.Lk2d_qfold_done:
  s_waitcnt         lgkmcnt(0)
  s_barrier

  v_and_b32_e32     v20, 15, v0
  v_add_nc_u32_e32  v20, 2, v20
  v_lshrrev_b32_e32 v21, 4, v0
  v_lshlrev_b32_e32 v21, 2, v21
  v_mov_b32_e32     v22, s29
  v_lshlrev_b32_e32 v22, 2, v22
  v_add_nc_u32_e32  v22, 0xc800, v22   ; &w_dot[wave]

  s_mov_b32     s42, 0xf1a10000
  s_mov_b32     s43, 0
  s_mov_b32     s44, 0
.Lk2d_tloop:
  s_cmp_lt_u32  s44, s18
  s_cbranch_scc0 .Lk2d_tloop_done

  s_mov_b32     s45, 0
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc1 .Lk2d_k_int4
  s_cmp_lt_u32  s44, s26
  s_cbranch_scc1 .Lk2d_k_exact
  s_cmp_ge_u32  s44, s27
  s_cbranch_scc0 .Lk2d_k_int4

.Lk2d_k_exact:
  s_mov_b32     s45, 1
  v_mov_b32_e32 v10, 0
  s_cmp_eq_u32  s29, 0
  s_cbranch_scc0 .Lk2d_k_reduce
  s_lshl_b32    s46, s19, 1
  s_mul_i32     s48, s44, s46
  s_mul_hi_u32  s49, s44, s46
  s_add_u32     s48, s12, s48
  s_addc_u32    s49, s13, s49
  s_mov_b32     s34, 0
.Lk2d_kex_loop:
  v_add_nc_u32_e32  v1, s34, v0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s35, vcc_lo
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v2, 0xc400, v2
  ds_load_b32       v3, v2
  v_lshlrev_b32_e32 v4, 1, v1
  global_load_u16   v5, v4, s[48:49]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v5, v5
  v_fma_f32         v10, v3, v5, v10
  s_mov_b32         exec_lo, s35
  s_add_u32         s34, s34, 32
  s_cmp_lt_u32      s34, s19
  s_cbranch_scc1    .Lk2d_kex_loop
  s_branch          .Lk2d_k_reduce

.Lk2d_k_int4:
  s_mul_i32     s48, s44, s23
  s_mul_hi_u32  s49, s44, s23
  s_add_u32     s48, s6, s48
  s_addc_u32    s49, s7, s49

  v_mov_b32_e32 v10, 0
  s_mov_b32     s46, s29               ; b = wave (stride 8, 2-block pipelined = 16 blocks in flight!)
.Lk2d_k4_blk2:
  s_add_u32     s50, s46, 8
  s_cmp_lt_u32  s50, s22
  s_cbranch_scc0 .Lk2d_k4_tail

  s_add_u32     s47, s21, s46
.Lk2d_m0:
  s_cmp_lt_u32  s47, s20
  s_cbranch_scc1 .Lk2d_m0_ok
  s_sub_u32     s47, s47, s20
  s_branch      .Lk2d_m0
.Lk2d_m0_ok:
  s_add_u32     s51, s21, s50
.Lk2d_m1:
  s_cmp_lt_u32  s51, s20
  s_cbranch_scc1 .Lk2d_m1_ok
  s_sub_u32     s51, s51, s20
  s_branch      .Lk2d_m1
.Lk2d_m1_ok:

  s_mul_i32         s52, s47, 18
  s_mul_i32         s53, s51, 18
  v_mov_b32_e32     v1, s52
  global_load_u16   v2, v1, s[48:49]
  v_add_nc_u32_e32  v3, s52, v20
  global_load_u8    v4, v3, s[48:49]
  v_mov_b32_e32     v11, s53
  global_load_u16   v12, v11, s[48:49]
  v_add_nc_u32_e32  v13, s53, v20
  global_load_u8    v14, v13, s[48:49]

  v_mov_b32_e32     v5, s46
  v_lshlrev_b32_e32 v5, 5, v5
  v_add_nc_u32_e32  v5, v5, v0
  v_lshlrev_b32_e32 v5, 2, v5
  ds_load_b32       v6, v5
  v_mov_b32_e32     v15, s50
  v_lshlrev_b32_e32 v15, 5, v15
  v_add_nc_u32_e32  v15, v15, v0
  v_lshlrev_b32_e32 v15, 2, v15
  ds_load_b32       v16, v15
  s_waitcnt         vmcnt(0) lgkmcnt(0)

  v_cvt_f32_f16_e32 v2, v2
  v_lshrrev_b32_e32 v4, v21, v4
  v_and_b32_e32     v4, 15, v4
  v_subrev_nc_u32_e32 v4, 8, v4
  v_cvt_f32_i32_e32 v4, v4
  v_mul_f32_e32     v4, v4, v2
  v_fma_f32         v10, v6, v4, v10
  v_add_nc_u32_e32  v7, 0x8000, v5
  ds_store_b32      v7, v4

  v_cvt_f32_f16_e32 v12, v12
  v_lshrrev_b32_e32 v14, v21, v14
  v_and_b32_e32     v14, 15, v14
  v_subrev_nc_u32_e32 v14, 8, v14
  v_cvt_f32_i32_e32 v14, v14
  v_mul_f32_e32     v14, v14, v12
  v_fma_f32         v10, v16, v14, v10
  v_add_nc_u32_e32  v17, 0x8000, v15
  ds_store_b32      v17, v14

  s_add_u32         s46, s46, 16
  s_branch          .Lk2d_k4_blk2

.Lk2d_k4_tail:
  s_cmp_lt_u32  s46, s22
  s_cbranch_scc0 .Lk2d_k_reduce
  s_add_u32     s47, s21, s46
.Lk2d_mt:
  s_cmp_lt_u32  s47, s20
  s_cbranch_scc1 .Lk2d_mt_ok
  s_sub_u32     s47, s47, s20
  s_branch      .Lk2d_mt
.Lk2d_mt_ok:
  s_mul_i32         s52, s47, 18
  v_mov_b32_e32     v1, s52
  global_load_u16   v2, v1, s[48:49]
  v_add_nc_u32_e32  v3, s52, v20
  global_load_u8    v4, v3, s[48:49]
  v_mov_b32_e32     v5, s46
  v_lshlrev_b32_e32 v5, 5, v5
  v_add_nc_u32_e32  v5, v5, v0
  v_lshlrev_b32_e32 v5, 2, v5
  ds_load_b32       v6, v5
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v2, v2
  v_lshrrev_b32_e32 v4, v21, v4
  v_and_b32_e32     v4, 15, v4
  v_subrev_nc_u32_e32 v4, 8, v4
  v_cvt_f32_i32_e32 v4, v4
  v_mul_f32_e32     v4, v4, v2
  v_fma_f32         v10, v6, v4, v10
  v_add_nc_u32_e32  v7, 0x8000, v5
  ds_store_b32      v7, v4

.Lk2d_k_reduce:
  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s35, vcc_lo
  ds_store_b32      v22, v10
  s_mov_b32         exec_lo, s35
  s_waitcnt         lgkmcnt(0)
  s_barrier

  ; Sum w_dot[0..7] across lanes 0..7 via 3 swizzles (1 LDS load per lane!)
  v_and_b32_e32     v1, 7, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v1, 0xc800, v1
  ds_load_b32       v2, v1
  s_waitcnt         lgkmcnt(0)
  ds_swizzle_b32    v3, v2 offset:0x101f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v2, v2, v3
  ds_swizzle_b32    v3, v2 offset:0x081f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v2, v2, v3
  ds_swizzle_b32    v3, v2 offset:0x041f
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v2, v2, v3
  v_mul_f32_e32     v2, s25, v2
  v_readfirstlane_b32 s51, v2

  ; Online softmax update (identical on all 8 waves) -> w in s52
  s_and_b32     s50, s43, 0x7fffffff
  s_cmp_eq_u32  s50, 0
  s_cbranch_scc0 .Lk2d_sm_nf
  s_mov_b32     s42, s51
  s_mov_b32     s43, 0x3f800000
  s_mov_b32     s52, 0x3f800000
  s_branch      .Lk2d_v_accum

.Lk2d_sm_nf:
  v_mov_b32_e32 v12, s42
  v_mov_b32_e32 v13, s51
  v_cmp_lt_f32_e32 vcc_lo, v12, v13
  s_cbranch_vccnz .Lk2d_sm_newmax
  v_sub_f32_e32 v14, v13, v12
  v_exp_f32_e32 v14, v14
  v_readfirstlane_b32 s52, v14
  v_mov_b32_e32 v15, s43
  v_add_f32_e32 v15, v15, v14
  v_readfirstlane_b32 s43, v15
  s_branch      .Lk2d_v_accum

.Lk2d_sm_newmax:
  v_sub_f32_e32 v14, v12, v13
  v_exp_f32_e32 v14, v14
  v_readfirstlane_b32 s53, v14
  v_mov_b32_e32 v15, s43
  v_mov_b32_e32 v16, 1.0
  v_fma_f32     v15, v15, v14, v16
  v_readfirstlane_b32 s43, v15
  s_mov_b32     s42, s51
  s_mov_b32     s52, 0x3f800000
  s_mov_b32     s46, s29
.Lk2d_rescale_z:
  s_cmp_lt_u32  s46, s22
  s_cbranch_scc0 .Lk2d_rescale_z_done
  v_mov_b32_e32     v1, s46
  v_lshlrev_b32_e32 v1, 5, v1
  v_add_nc_u32_e32  v1, v1, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x4000, v1
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s53, v3
  ds_store_b32      v2, v3
  s_add_u32         s46, s46, 8
  s_branch          .Lk2d_rescale_z
.Lk2d_rescale_z_done:
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc1 .Lk2d_rescale_done
  s_cmp_eq_u32  s29, 0
  s_cbranch_scc0 .Lk2d_rescale_done
  s_mov_b32     s34, 0
.Lk2d_rescale_e:
  v_add_nc_u32_e32  v1, s34, v0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s35, vcc_lo
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0xc000, v1
  ds_load_b32       v3, v2
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, s53, v3
  ds_store_b32      v2, v3
  s_mov_b32         exec_lo, s35
  s_add_u32         s34, s34, 32
  s_cmp_lt_u32      s34, s19
  s_cbranch_scc1    .Lk2d_rescale_e
.Lk2d_rescale_done:
  s_waitcnt         lgkmcnt(0)

.Lk2d_v_accum:
  s_cmp_eq_u32  s45, 0
  s_cbranch_scc1 .Lk2d_v_from_cbuf

  s_cmp_eq_u32  s29, 0
  s_cbranch_scc0 .Lk2d_t_next
  s_lshl_b32    s46, s19, 1
  s_mul_i32     s48, s44, s46
  s_mul_hi_u32  s49, s44, s46
  s_add_u32     s48, s14, s48
  s_addc_u32    s49, s15, s49
  s_mov_b32     s34, 0
.Lk2d_vex_loop:
  v_add_nc_u32_e32  v1, s34, v0
  v_cmp_gt_u32_e32  vcc_lo, s19, v1
  s_and_saveexec_b32 s35, vcc_lo
  v_lshlrev_b32_e32 v2, 1, v1
  global_load_u16   v3, v2, s[48:49]
  v_lshlrev_b32_e32 v4, 2, v1
  v_add_nc_u32_e32  v4, 0xc000, v4
  ds_load_b32       v5, v4
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_cvt_f32_f16_e32 v3, v3
  v_fma_f32         v5, s52, v3, v5
  ds_store_b32      v4, v5
  s_mov_b32         exec_lo, s35
  s_add_u32         s34, s34, 32
  s_cmp_lt_u32      s34, s19
  s_cbranch_scc1    .Lk2d_vex_loop
  s_waitcnt         lgkmcnt(0)
  s_branch          .Lk2d_t_next

.Lk2d_v_from_cbuf:
  s_mov_b32     s46, s29
.Lk2d_vcb_loop:
  s_cmp_lt_u32  s46, s22
  s_cbranch_scc0 .Lk2d_vcb_done
  v_mov_b32_e32     v1, s46
  v_lshlrev_b32_e32 v1, 5, v1
  v_add_nc_u32_e32  v1, v1, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x4000, v1
  v_add_nc_u32_e32  v3, 0x8000, v1
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v4, s52, v5, v4
  ds_store_b32      v2, v4
  s_add_u32         s46, s46, 8
  s_branch          .Lk2d_vcb_loop
.Lk2d_vcb_done:
  s_waitcnt         lgkmcnt(0)

.Lk2d_t_next:
  s_add_u32     s44, s44, 1
  s_branch      .Lk2d_tloop

.Lk2d_tloop_done:
  s_barrier
  v_mov_b32_e32 v11, s43
  v_rcp_f32_e32 v12, v11
  v_mov_b32_e32 v13, 2.0
  v_fma_f32     v13, -v11, v12, v13
  v_mul_f32_e32 v12, v12, v13
  v_mov_b32_e32 v8, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v11
  v_cndmask_b32_e32 v12, v8, v12, vcc_lo
  v_readfirstlane_b32 s56, v12

  s_mov_b32     s34, s29
.Lk2d_proj_i:
  s_cmp_lt_u32  s34, s19
  s_cbranch_scc0 .Lk2d_done
  s_mul_i32     s48, s34, s33
  s_mul_hi_u32  s49, s34, s33
  s_add_u32     s48, s10, s48
  s_addc_u32    s49, s11, s49
  v_mov_b32_e32 v10, 0
  s_mov_b32     s36, 0
.Lk2d_proj_j:
  v_add_nc_u32_e32  v1, s36, v0
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[48:49]
  v_add_nc_u32_e32  v4, 0x4000, v2
  ds_load_b32       v5, v4
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_fma_f32         v10, v3, v5, v10
  s_add_u32         s36, s36, 32
  s_cmp_lt_u32      s36, s32
  s_cbranch_scc1    .Lk2d_proj_j

  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v11

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s35, vcc_lo
  v_mov_b32_e32     v2, s34
  v_lshlrev_b32_e32 v2, 2, v2
  v_add_nc_u32_e32  v3, 0xc000, v2
  ds_load_b32       v4, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v10, v10, v4
  v_mul_f32_e32     v10, s56, v10
  global_store_b32  v2, v10, s[16:17]
  s_mov_b32         exec_lo, s35
  s_add_u32         s34, s34, 8
  s_branch          .Lk2d_proj_i

.Lk2d_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 7. fattn_oscar_decode_d128_f32 (Fast Path: d == 128, 8 Wave32s = WG 256!)
    //    Register-resident q_rot/q_orig/acc_rot/acc_exact (4 elems/lane = 1 byte/lane!).
    //    ZERO LDS traffic inside the n_kv token loop; K and V loads issued simultaneously!
    //    LDS (8,256 B):
    //      0x0000..0x0fff (4096 B): acc_rot[8][128]   (during setup: 0x0000=q_orig, 0x0200=q_rot)
    //      0x1000..0x1fff (4096 B): acc_exact[8][128]
    //      0x2000..0x203f (  64 B): m_w[8], l_w[8]
    // =========================================================================
    s += R"ASM(
.kernel fattn_oscar_decode_d128_f32
  .workgroup_id x
  .vgprs 48
  .sgprs 64
  .lds 8256
  .kernarg_size 104

  s_load_b64  s[4:5],   s[0:1], 0      ; q_va
  s_load_b64  s[6:7],   s[0:1], 8      ; k_packed_va
  s_load_b64  s[8:9],   s[0:1], 16     ; v_packed_va
  s_load_b64  s[10:11], s[0:1], 24     ; rot_k_va
  s_load_b64  s[12:13], s[0:1], 32     ; rot_v_va
  s_load_b64  s[14:15], s[0:1], 40     ; k_exact_va
  s_load_b64  s[16:17], s[0:1], 48     ; v_exact_va
  s_load_b64  s[18:19], s[0:1], 56     ; out_va
  s_load_b32  s20,      s[0:1], 72     ; n_kv
  s_load_b32  s23,      s[0:1], 84     ; gqa
  s_load_b32  s24,      s[0:1], 88     ; scale_log2e
  s_load_b32  s25,      s[0:1], 92     ; n_sink
  s_load_b32  s26,      s[0:1], 96     ; recent_start
  s_load_b32  s27,      s[0:1], 100    ; has_exact
  s_waitcnt   lgkmcnt(0)

  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s28, v1          ; wave (0..7)
  v_and_b32_e32     v0, 31, v0         ; lane (0..31)

  ; hkv = wg_x / gqa
  s_mov_b32     s29, 0
  s_mov_b32     s30, s2
.Losf_div:
  s_cmp_lt_u32  s30, s23
  s_cbranch_scc1 .Losf_div_ok
  s_sub_u32     s30, s30, s23
  s_add_u32     s29, s29, 1
  s_branch      .Losf_div
.Losf_div_ok:

  ; Advance q_va, out_va by wg_x * 512
  s_lshl_b32    s31, s2, 9
  s_lshr_b32    s32, s2, 23
  s_add_u32     s4,  s4, s31
  s_addc_u32    s5,  s5, s32
  s_add_u32     s18, s18, s31
  s_addc_u32    s19, s19, s32

  s_cmp_eq_u32  s20, 0
  s_cbranch_scc0 .Losf_has_kv
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Losf_exit
  v_mov_b32_e32 v2, 0
  v_lshlrev_b32_e32 v1, 4, v0          ; lane * 16
  global_store_b32 v1, v2, s[18:19]
  v_add_nc_u32_e32 v1, 4, v1
  global_store_b32 v1, v2, s[18:19]
  v_add_nc_u32_e32 v1, 4, v1
  global_store_b32 v1, v2, s[18:19]
  v_add_nc_u32_e32 v1, 4, v1
  global_store_b32 v1, v2, s[18:19]
.Losf_exit:
  s_endpgm

.Losf_has_kv:
  ; Advance k_packed, v_packed by hkv * n_kv * 36
  s_mul_i32     s31, s29, s20
  s_mul_i32     s32, s31, 36
  s_mul_hi_u32  s33, s31, 36
  s_add_u32     s6,  s6, s32
  s_addc_u32    s7,  s7, s33
  s_add_u32     s8,  s8, s32
  s_addc_u32    s9,  s9, s33

  ; Advance k_exact, v_exact by hkv * n_kv * 256
  s_cmp_eq_u32  s27, 0
  s_cbranch_scc1 .Losf_no_ex_adv
  s_lshl_b32    s32, s31, 8
  s_lshr_b32    s33, s31, 24
  s_add_u32     s14, s14, s32
  s_addc_u32    s15, s15, s33
  s_add_u32     s16, s16, s32
  s_addc_u32    s17, s17, s33
.Losf_no_ex_adv:

  ; Advance rot_k, rot_v by hkv * 65536 (128*128*4)
  s_lshl_b32    s32, s29, 16
  s_lshr_b32    s33, s29, 16
  s_or_b32      s35, s10, s11
  s_cmp_eq_u32  s35, 0
  s_cbranch_scc1 .Losf_no_rk
  s_add_u32     s10, s10, s32
  s_addc_u32    s11, s11, s33
.Losf_no_rk:
  s_or_b32      s36, s12, s13
  s_cmp_eq_u32  s36, 0
  s_cbranch_scc1 .Losf_no_rv
  s_add_u32     s12, s12, s32
  s_addc_u32    s13, s13, s33
.Losf_no_rv:

  ; Load q_orig[4*lane + 0..3] directly into v21..v24 on ALL 8 waves!
  v_lshlrev_b32_e32 v1, 4, v0          ; lane * 16 bytes
  global_load_b32   v21, v1, s[4:5]
  v_add_nc_u32_e32  v2, 4, v1
  global_load_b32   v22, v2, s[4:5]
  v_add_nc_u32_e32  v3, 8, v1
  global_load_b32   v23, v3, s[4:5]
  v_add_nc_u32_e32  v4, 12, v1
  global_load_b32   v24, v4, s[4:5]
  s_waitcnt         vmcnt(0)

  ; If rot_k == 0, q_rot = q_orig; else cooperatively compute q_rot = R_K @ q_orig in LDS[0x200..0x3ff]
  s_cmp_eq_u32  s35, 0
  s_cbranch_scc0 .Losf_do_rk
  v_mov_b32_e32 v16, v21
  v_mov_b32_e32 v17, v22
  v_mov_b32_e32 v18, v23
  v_mov_b32_e32 v19, v24
  s_branch      .Losf_qrot_ready

.Losf_do_rk:
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Losf_rk_wait_q
  ds_store_b32  v1, v21
  ds_store_b32  v2, v22
  ds_store_b32  v3, v23
  ds_store_b32  v4, v24
  s_waitcnt     lgkmcnt(0)
.Losf_rk_wait_q:
  s_barrier
  ; All 8 waves compute 16 rows each: r = wave, wave+8, ... (< 128)
  s_mov_b32     s40, s28
.Losf_rk_row:
  s_lshl_b32    s38, s40, 9            ; r * 512
  s_add_u32     s38, s10, s38
  s_addc_u32    s39, s11, 0
  ; Load 4 elems per lane (c = 4*lane + 0..3) and dot with v21..v24 (q_orig already in VGPRs!)
  global_load_b32 v5, v1, s[38:39]
  global_load_b32 v6, v2, s[38:39]
  global_load_b32 v7, v3, s[38:39]
  global_load_b32 v8, v4, s[38:39]
  s_waitcnt       vmcnt(0)
  v_mul_f32_e32   v10, v5, v21
  v_fma_f32       v10, v6, v22, v10
  v_fma_f32       v10, v7, v23, v10
  v_fma_f32       v10, v8, v24, v10
  ds_swizzle_b32  v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32   v10, v10, v11
  ds_swizzle_b32  v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32   v10, v10, v11
  ds_swizzle_b32  v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32   v10, v10, v11
  ds_swizzle_b32  v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32   v10, v10, v11
  ds_swizzle_b32  v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32   v10, v10, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s41, vcc_lo
  v_mov_b32_e32     v9, s40
  v_lshlrev_b32_e32 v9, 2, v9
  v_add_nc_u32_e32  v9, 0x200, v9
  ds_store_b32      v9, v10
  s_mov_b32         exec_lo, s41
  s_add_u32         s40, s40, 8
  s_cmp_lt_u32      s40, 128
  s_cbranch_scc1    .Losf_rk_row
  s_waitcnt         lgkmcnt(0)
  s_barrier
  ; Load q_rot[4*lane + 0..3] into v16..v19 on all 8 waves!
  v_add_nc_u32_e32 v5, 0x200, v1
  ds_load_b32      v16, v5
  v_add_nc_u32_e32 v5, 4, v5
  ds_load_b32      v17, v5
  v_add_nc_u32_e32 v5, 4, v5
  ds_load_b32      v18, v5
  v_add_nc_u32_e32 v5, 4, v5
  ds_load_b32      v19, v5
  s_waitcnt        lgkmcnt(0)
  s_barrier

.Losf_qrot_ready:
  ; Precompute q_rot_sum4 in v20, zero acc_rot (v25..v28) & acc_exact (v29..v32)
  v_add_f32_e32 v20, v16, v17
  v_add_f32_e32 v20, v20, v18
  v_add_f32_e32 v20, v20, v19
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0
  v_mov_b32_e32 v32, 0
  v_add_nc_u32_e32  v33, 4, v0         ; packed byte offset = 4 + lane
  v_lshlrev_b32_e32 v34, 3, v0         ; FP16 offset = lane * 8 (4 x FP16)

  ; Online softmax state: s52 = m_w, s53 = l_w, s54 = t = wave (stride 8)
  s_mov_b32     s52, 0xf1a10000
  s_mov_b32     s53, 0
  s_mov_b32     s54, s28
.Losf_tloop:
  s_cmp_lt_u32  s54, s20
  s_cbranch_scc0 .Losf_tloop_done

  s_cmp_eq_u32  s27, 0
  s_cbranch_scc1 .Losf_check_u4
  s_cmp_lt_u32  s54, s25
  s_cbranch_scc1 .Losf_exact_tok
  s_cmp_ge_u32  s54, s26
  s_cbranch_scc1 .Losf_exact_tok
  ; If t + 24 < recent_start, run 4-token pipelined batch!
  s_add_u32     s40, s54, 24
  s_cmp_lt_u32  s40, s26
  s_cbranch_scc1 .Losf_int2_u4
  s_branch      .Losf_int2_tok

.Losf_check_u4:
  s_add_u32     s40, s54, 24
  s_cmp_lt_u32  s40, s20
  s_cbranch_scc0 .Losf_int2_tok

.Losf_int2_u4:
  ; 4-TOKEN PIPELINED PREFETCH: issue 4 tokens (t, t+8, t+16, t+24) K+V loads in ONE vmcnt(0)!
  s_mul_i32     s56, s54, 36
  s_mul_hi_u32  s57, s54, 36
  s_add_u32     s60, s8, s56
  s_addc_u32    s61, s9, s57           ; v_ptr0
  s_add_u32     s56, s6, s56
  s_addc_u32    s57, s7, s57           ; k_ptr0

  ; Offsets: +0, +288, +576, +864 (stride 8 * 36 = 288 B!)
  s_load_b32    s42, s[56:57], 0
  s_load_b32    s43, s[56:57], 288
  s_load_b32    s44, s[56:57], 576
  s_load_b32    s45, s[56:57], 864
  s_load_b32    s46, s[60:61], 0
  s_load_b32    s47, s[60:61], 288
  s_load_b32    s48, s[60:61], 576
  s_load_b32    s49, s[60:61], 864

  v_add_nc_u32_e32 v1, 288, v33
  v_add_nc_u32_e32 v2, 576, v33
  v_add_nc_u32_e32 v3, 864, v33
  global_load_u8 v35, v33, s[56:57]    ; K0
  global_load_u8 v36, v1,  s[56:57]    ; K1
  global_load_u8 v37, v2,  s[56:57]    ; K2
  global_load_u8 v38, v3,  s[56:57]    ; K3
  global_load_u8 v39, v33, s[60:61]    ; V0
  global_load_u8 v40, v1,  s[60:61]    ; V1
  global_load_u8 v41, v2,  s[60:61]    ; V2
  global_load_u8 v42, v3,  s[60:61]    ; V3
  s_waitcnt      vmcnt(0) lgkmcnt(0)

  ; Process all 4 tokens at pure VALU speed (ZERO DRAM stalls!)
  ; --- Token 0 ---
  s_and_b32 s40, s42, 0xffff
  s_lshr_b32 s41, s42, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_and_b32_e32 v1, 3, v35
  v_lshrrev_b32_e32 v2, 2, v35
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v35
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v35
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32 v10, v16, v1
  v_fma_f32 v10, v17, v2, v10
  v_fma_f32 v10, v18, v3, v10
  v_fma_f32 v10, v19, v4, v10
  v_mul_f32_e32 v10, v10, v7
  v_fma_f32 v10, v20, v8, v10
  ; --- Token 1 ---
  s_and_b32 s40, s43, 0xffff
  s_lshr_b32 s41, s43, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_and_b32_e32 v1, 3, v36
  v_lshrrev_b32_e32 v2, 2, v36
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v36
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v36
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32 v12, v16, v1
  v_fma_f32 v12, v17, v2, v12
  v_fma_f32 v12, v18, v3, v12
  v_fma_f32 v12, v19, v4, v12
  v_mul_f32_e32 v12, v12, v7
  v_fma_f32 v12, v20, v8, v12
  ; --- Token 2 ---
  s_and_b32 s40, s44, 0xffff
  s_lshr_b32 s41, s44, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_and_b32_e32 v1, 3, v37
  v_lshrrev_b32_e32 v2, 2, v37
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v37
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v37
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32 v13, v16, v1
  v_fma_f32 v13, v17, v2, v13
  v_fma_f32 v13, v18, v3, v13
  v_fma_f32 v13, v19, v4, v13
  v_mul_f32_e32 v13, v13, v7
  v_fma_f32 v13, v20, v8, v13
  ; --- Token 3 ---
  s_and_b32 s40, s45, 0xffff
  s_lshr_b32 s41, s45, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_and_b32_e32 v1, 3, v38
  v_lshrrev_b32_e32 v2, 2, v38
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v38
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v38
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32 v14, v16, v1
  v_fma_f32 v14, v17, v2, v14
  v_fma_f32 v14, v18, v3, v14
  v_fma_f32 v14, v19, v4, v14
  v_mul_f32_e32 v14, v14, v7
  v_fma_f32 v14, v20, v8, v14

  ; Pipelined 4-way Wave32 swizzle reduction (all 4 scores reduced together!)
  ds_swizzle_b32 v1, v10 offset:0x401f
  ds_swizzle_b32 v2, v12 offset:0x401f
  ds_swizzle_b32 v3, v13 offset:0x401f
  ds_swizzle_b32 v4, v14 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  v_add_f32_e32 v13, v13, v3
  v_add_f32_e32 v14, v14, v4
  ds_swizzle_b32 v1, v10 offset:0x201f
  ds_swizzle_b32 v2, v12 offset:0x201f
  ds_swizzle_b32 v3, v13 offset:0x201f
  ds_swizzle_b32 v4, v14 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  v_add_f32_e32 v13, v13, v3
  v_add_f32_e32 v14, v14, v4
  ds_swizzle_b32 v1, v10 offset:0x101f
  ds_swizzle_b32 v2, v12 offset:0x101f
  ds_swizzle_b32 v3, v13 offset:0x101f
  ds_swizzle_b32 v4, v14 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  v_add_f32_e32 v13, v13, v3
  v_add_f32_e32 v14, v14, v4
  ds_swizzle_b32 v1, v10 offset:0x081f
  ds_swizzle_b32 v2, v12 offset:0x081f
  ds_swizzle_b32 v3, v13 offset:0x081f
  ds_swizzle_b32 v4, v14 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  v_add_f32_e32 v13, v13, v3
  v_add_f32_e32 v14, v14, v4
  ds_swizzle_b32 v1, v10 offset:0x041f
  ds_swizzle_b32 v2, v12 offset:0x041f
  ds_swizzle_b32 v3, v13 offset:0x041f
  ds_swizzle_b32 v4, v14 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  v_add_f32_e32 v13, v13, v3
  v_add_f32_e32 v14, v14, v4
  v_mul_f32_e32 v10, s24, v10          ; sc0
  v_mul_f32_e32 v12, s24, v12          ; sc1
  v_mul_f32_e32 v13, s24, v13          ; sc2
  v_mul_f32_e32 v14, s24, v14          ; sc3

  ; Single batched online softmax over all 4 tokens (at most ONE rescale!)
  v_max_f32_e32 v1, v10, v12
  v_max_f32_e32 v2, v13, v14
  v_max_f32_e32 v1, v1, v2             ; m4 = max(sc0..sc3)
  v_mov_b32_e32 v2, s52                ; m_old
  s_and_b32     s40, s53, 0x7fffffff
  s_cmp_eq_u32  s40, 0
  s_cbranch_scc1 .Losf_u4_first
  v_max_f32_e32 v3, v2, v1             ; m_new = max(m_old, m4)
  v_cmp_lt_f32_e32 vcc_lo, v2, v3      ; m_old < m_new?
  s_cbranch_vccz .Losf_u4_norescale
  v_sub_f32_e32 v4, v2, v3
  v_exp_f32_e32 v4, v4                 ; alpha
  v_mul_f32_e32 v25, v4, v25
  v_mul_f32_e32 v26, v4, v26
  v_mul_f32_e32 v27, v4, v27
  v_mul_f32_e32 v28, v4, v28
  v_mul_f32_e32 v29, v4, v29
  v_mul_f32_e32 v30, v4, v30
  v_mul_f32_e32 v31, v4, v31
  v_mul_f32_e32 v32, v4, v32
  v_mov_b32_e32 v15, s53
  v_mul_f32_e32 v15, v15, v4           ; l_old * alpha
  s_branch      .Losf_u4_weights
.Losf_u4_first:
  v_mov_b32_e32 v3, v1                 ; m_new = m4
  v_mov_b32_e32 v15, 0
  s_branch      .Losf_u4_weights
.Losf_u4_norescale:
  v_mov_b32_e32 v15, s53
.Losf_u4_weights:
  v_readfirstlane_b32 s52, v3          ; m_w = m_new
  v_sub_f32_e32 v10, v10, v3
  v_sub_f32_e32 v12, v12, v3
  v_sub_f32_e32 v13, v13, v3
  v_sub_f32_e32 v14, v14, v3
  v_exp_f32_e32 v10, v10               ; w0
  v_exp_f32_e32 v12, v12               ; w1
  v_exp_f32_e32 v13, v13               ; w2
  v_exp_f32_e32 v14, v14               ; w3
  v_add_f32_e32 v15, v15, v10
  v_add_f32_e32 v15, v15, v12
  v_add_f32_e32 v15, v15, v13
  v_add_f32_e32 v15, v15, v14
  v_readfirstlane_b32 s53, v15         ; l_w updated

  ; Accumulate V0..V3 directly into v25..v28!
  ; V0 (s46, v39, w0=v10)
  s_and_b32 s40, s46, 0xffff
  s_lshr_b32 s41, s46, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_mul_f32_e32 v7, v10, v7
  v_mul_f32_e32 v8, v10, v8
  v_and_b32_e32 v1, 3, v39
  v_lshrrev_b32_e32 v2, 2, v39
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v39
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v39
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_add_f32_e32 v25, v25, v8
  v_add_f32_e32 v26, v26, v8
  v_add_f32_e32 v27, v27, v8
  v_add_f32_e32 v28, v28, v8
  v_fma_f32 v25, v1, v7, v25
  v_fma_f32 v26, v2, v7, v26
  v_fma_f32 v27, v3, v7, v27
  v_fma_f32 v28, v4, v7, v28
  ; V1 (s47, v40, w1=v12)
  s_and_b32 s40, s47, 0xffff
  s_lshr_b32 s41, s47, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_mul_f32_e32 v7, v12, v7
  v_mul_f32_e32 v8, v12, v8
  v_and_b32_e32 v1, 3, v40
  v_lshrrev_b32_e32 v2, 2, v40
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v40
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v40
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_add_f32_e32 v25, v25, v8
  v_add_f32_e32 v26, v26, v8
  v_add_f32_e32 v27, v27, v8
  v_add_f32_e32 v28, v28, v8
  v_fma_f32 v25, v1, v7, v25
  v_fma_f32 v26, v2, v7, v26
  v_fma_f32 v27, v3, v7, v27
  v_fma_f32 v28, v4, v7, v28
  ; V2 (s48, v41, w2=v13)
  s_and_b32 s40, s48, 0xffff
  s_lshr_b32 s41, s48, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_mul_f32_e32 v7, v13, v7
  v_mul_f32_e32 v8, v13, v8
  v_and_b32_e32 v1, 3, v41
  v_lshrrev_b32_e32 v2, 2, v41
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v41
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v41
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_add_f32_e32 v25, v25, v8
  v_add_f32_e32 v26, v26, v8
  v_add_f32_e32 v27, v27, v8
  v_add_f32_e32 v28, v28, v8
  v_fma_f32 v25, v1, v7, v25
  v_fma_f32 v26, v2, v7, v26
  v_fma_f32 v27, v3, v7, v27
  v_fma_f32 v28, v4, v7, v28
  ; V3 (s49, v42, w3=v14)
  s_and_b32 s40, s49, 0xffff
  s_lshr_b32 s41, s49, 16
  v_cvt_f32_f16_e32 v7, s40
  v_cvt_f32_f16_e32 v8, s41
  v_mul_f32_e32 v7, v14, v7
  v_mul_f32_e32 v8, v14, v8
  v_and_b32_e32 v1, 3, v42
  v_lshrrev_b32_e32 v2, 2, v42
  v_and_b32_e32 v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v42
  v_and_b32_e32 v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v42
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_add_f32_e32 v25, v25, v8
  v_add_f32_e32 v26, v26, v8
  v_add_f32_e32 v27, v27, v8
  v_add_f32_e32 v28, v28, v8
  v_fma_f32 v25, v1, v7, v25
  v_fma_f32 v26, v2, v7, v26
  v_fma_f32 v27, v3, v7, v27
  v_fma_f32 v28, v4, v7, v28

  s_add_u32     s54, s54, 32
  s_branch      .Losf_tloop

.Losf_int2_tok:
  ; DUAL-ISSUE K & V loads together -> ONE single s_waitcnt!
  s_mul_i32     s56, s54, 36
  s_mul_hi_u32  s57, s54, 36
  s_add_u32     s60, s8, s56
  s_addc_u32    s61, s9, s57           ; v_ptr
  s_add_u32     s56, s6, s56
  s_addc_u32    s57, s7, s57           ; k_ptr

  s_load_b32      s58, s[56:57], 0     ; {kz:16, ks:16}
  s_load_b32      s59, s[60:61], 0     ; {vz:16, vs:16}
  global_load_u8  v5, v33, s[56:57]    ; K 4 x 2-bit
  global_load_u8  v6, v33, s[60:61]    ; V 4 x 2-bit
  s_waitcnt       vmcnt(0) lgkmcnt(0)

  ; Unpack K scale & zero + 4 x 2-bit dot product (ZERO LDS!)
  s_and_b32       s40, s58, 0xffff
  s_lshr_b32      s41, s58, 16
  v_cvt_f32_f16_e32 v7, s40            ; ks
  v_cvt_f32_f16_e32 v8, s41            ; kz
  v_and_b32_e32     v1, 3, v5
  v_lshrrev_b32_e32 v2, 2, v5
  v_and_b32_e32     v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v5
  v_and_b32_e32     v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v5
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_mul_f32_e32     v10, v16, v1
  v_fma_f32         v10, v17, v2, v10
  v_fma_f32         v10, v18, v3, v10
  v_fma_f32         v10, v19, v4, v10
  v_mul_f32_e32     v10, v10, v7
  v_fma_f32         v10, v20, v8, v10

  ; 5-step Wave32 swizzle reduce -> score_log2
  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  v_mul_f32_e32  v10, s24, v10
  v_readfirstlane_b32 s55, v10         ; score_log2

  ; Online softmax update (rescale VGPRs v25..v32 ONLY when score > m_w!)
  s_and_b32      s40, s53, 0x7fffffff
  s_cmp_eq_u32   s40, 0
  s_cbranch_scc0 .Losf_i2_nf
  s_mov_b32      s52, s55
  s_mov_b32      s53, 0x3f800000
  s_mov_b32      s62, 0x3f800000       ; w = 1.0f
  s_branch       .Losf_i2_vacc
.Losf_i2_nf:
  v_mov_b32_e32  v12, s52
  v_mov_b32_e32  v13, s55
  v_cmp_lt_f32_e32 vcc_lo, v12, v13
  s_cbranch_vccnz .Losf_i2_newmax
  v_sub_f32_e32  v14, v13, v12
  v_exp_f32_e32  v14, v14
  v_readfirstlane_b32 s62, v14
  v_mov_b32_e32  v15, s53
  v_add_f32_e32  v15, v15, v14
  v_readfirstlane_b32 s53, v15
  s_branch       .Losf_i2_vacc
.Losf_i2_newmax:
  v_sub_f32_e32  v14, v12, v13
  v_exp_f32_e32  v14, v14              ; alpha
  v_mov_b32_e32  v15, s53
  v_mov_b32_e32  v11, 1.0
  v_fma_f32      v15, v15, v14, v11
  v_readfirstlane_b32 s53, v15
  s_mov_b32      s52, s55
  s_mov_b32      s62, 0x3f800000
  v_mul_f32_e32  v25, v14, v25
  v_mul_f32_e32  v26, v14, v26
  v_mul_f32_e32  v27, v14, v27
  v_mul_f32_e32  v28, v14, v28
  v_mul_f32_e32  v29, v14, v29
  v_mul_f32_e32  v30, v14, v30
  v_mul_f32_e32  v31, v14, v31
  v_mul_f32_e32  v32, v14, v32

.Losf_i2_vacc:
  ; V already in s59 / v6! Accumulate directly into v25..v28!
  s_and_b32       s40, s59, 0xffff
  s_lshr_b32      s41, s59, 16
  v_cvt_f32_f16_e32 v7, s40            ; vs
  v_cvt_f32_f16_e32 v8, s41            ; vz
  v_mul_f32_e32     v7, s62, v7        ; w * vs
  v_mul_f32_e32     v8, s62, v8        ; w * vz
  v_and_b32_e32     v1, 3, v6
  v_lshrrev_b32_e32 v2, 2, v6
  v_and_b32_e32     v2, 3, v2
  v_lshrrev_b32_e32 v3, 4, v6
  v_and_b32_e32     v3, 3, v3
  v_lshrrev_b32_e32 v4, 6, v6
  v_cvt_f32_u32_e32 v1, v1
  v_cvt_f32_u32_e32 v2, v2
  v_cvt_f32_u32_e32 v3, v3
  v_cvt_f32_u32_e32 v4, v4
  v_add_f32_e32     v25, v25, v8
  v_add_f32_e32     v26, v26, v8
  v_add_f32_e32     v27, v27, v8
  v_add_f32_e32     v28, v28, v8
  v_fma_f32         v25, v1, v7, v25
  v_fma_f32         v26, v2, v7, v26
  v_fma_f32         v27, v3, v7, v27
  v_fma_f32         v28, v4, v7, v28
  s_add_u32         s54, s54, 8
  s_branch          .Losf_tloop

.Losf_exact_tok:
  ; Exact FP16 K & V dual-issued (64-bit coalesced load = 4 x FP16 per lane!)
  s_lshl_b32    s56, s54, 8            ; t * 256
  s_lshr_b32    s57, s54, 24
  s_add_u32     s60, s16, s56
  s_addc_u32    s61, s17, s57          ; v_exact_ptr
  s_add_u32     s56, s14, s56
  s_addc_u32    s57, s15, s57          ; k_exact_ptr
  global_load_b64 v[1:2], v34, s[56:57]
  global_load_b64 v[5:6], v34, s[60:61]
  s_waitcnt       vmcnt(0)
  v_and_b32_e32     v3, 0xffff, v1
  v_lshrrev_b32_e32 v4, 16, v1
  v_and_b32_e32     v7, 0xffff, v2
  v_lshrrev_b32_e32 v8, 16, v2
  v_cvt_f32_f16_e32 v3, v3
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v7, v7
  v_cvt_f32_f16_e32 v8, v8
  v_mul_f32_e32     v10, v21, v3
  v_fma_f32         v10, v22, v4, v10
  v_fma_f32         v10, v23, v7, v10
  v_fma_f32         v10, v24, v8, v10
  ds_swizzle_b32 v11, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  ds_swizzle_b32 v11, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v11
  v_mul_f32_e32  v10, s24, v10
  v_readfirstlane_b32 s55, v10

  s_and_b32      s40, s53, 0x7fffffff
  s_cmp_eq_u32   s40, 0
  s_cbranch_scc0 .Losf_ex_nf
  s_mov_b32      s52, s55
  s_mov_b32      s53, 0x3f800000
  s_mov_b32      s62, 0x3f800000
  s_branch       .Losf_ex_vacc
.Losf_ex_nf:
  v_mov_b32_e32  v12, s52
  v_mov_b32_e32  v13, s55
  v_cmp_lt_f32_e32 vcc_lo, v12, v13
  s_cbranch_vccnz .Losf_ex_newmax
  v_sub_f32_e32  v14, v13, v12
  v_exp_f32_e32  v14, v14
  v_readfirstlane_b32 s62, v14
  v_mov_b32_e32  v15, s53
  v_add_f32_e32  v15, v15, v14
  v_readfirstlane_b32 s53, v15
  s_branch       .Losf_ex_vacc
.Losf_ex_newmax:
  v_sub_f32_e32  v14, v12, v13
  v_exp_f32_e32  v14, v14
  v_mov_b32_e32  v15, s53
  v_mov_b32_e32  v11, 1.0
  v_fma_f32      v15, v15, v14, v11
  v_readfirstlane_b32 s53, v15
  s_mov_b32      s52, s55
  s_mov_b32      s62, 0x3f800000
  v_mul_f32_e32  v25, v14, v25
  v_mul_f32_e32  v26, v14, v26
  v_mul_f32_e32  v27, v14, v27
  v_mul_f32_e32  v28, v14, v28
  v_mul_f32_e32  v29, v14, v29
  v_mul_f32_e32  v30, v14, v30
  v_mul_f32_e32  v31, v14, v31
  v_mul_f32_e32  v32, v14, v32
.Losf_ex_vacc:
  v_and_b32_e32     v3, 0xffff, v5
  v_lshrrev_b32_e32 v4, 16, v5
  v_and_b32_e32     v7, 0xffff, v6
  v_lshrrev_b32_e32 v8, 16, v6
  v_cvt_f32_f16_e32 v3, v3
  v_cvt_f32_f16_e32 v4, v4
  v_cvt_f32_f16_e32 v7, v7
  v_cvt_f32_f16_e32 v8, v8
  v_fma_f32         v29, s62, v3, v29
  v_fma_f32         v30, s62, v4, v30
  v_fma_f32         v31, s62, v7, v31
  v_fma_f32         v32, s62, v8, v32
  s_add_u32         s54, s54, 8
  s_branch          .Losf_tloop

.Losf_tloop_done:
  ; All 8 waves spill acc_rot -> LDS[wave*512..], acc_exact -> LDS[0x1000+wave*512..], (m_w,l_w) -> 0x2000..
  s_lshl_b32        s40, s28, 9        ; wave * 512
  v_lshlrev_b32_e32 v1, 4, v0          ; lane * 16
  v_add_nc_u32_e32  v2, s40, v1
  ds_store_b32      v2, v25
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v26
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v27
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v28
  v_add_nc_u32_e32  v2, s40, v1
  v_add_nc_u32_e32  v2, 0x1000, v2
  ds_store_b32      v2, v29
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v30
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v31
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v32
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s41, vcc_lo
  v_mov_b32_e32     v3, s28
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v4, 0x2000, v3
  v_mov_b32_e32     v5, s52
  ds_store_b32      v4, v5
  v_add_nc_u32_e32  v4, 0x2020, v3
  v_mov_b32_e32     v5, s53
  ds_store_b32      v4, v5
  s_mov_b32         exec_lo, s41
  s_waitcnt         lgkmcnt(0)
  s_barrier

  ; Wave 0 merges all 8 waves, unrotates R_V^T once, stores out
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Losf_done

  ; Lanes 0..7 load m[0..7] and l[0..7], compute m_tot & a_w & l_tot!
  v_and_b32_e32     v1, 7, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x2000, v1
  v_add_nc_u32_e32  v3, 0x2020, v1
  ds_load_b32       v4, v2             ; m_w (for w = lane & 7)
  ds_load_b32       v5, v3             ; l_w
  s_waitcnt         lgkmcnt(0)
  v_mov_b32_e32     v6, 0xf1a10000
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7, v6, v4, vcc_lo ; valid_m
  ; Reduce max across lanes 0..7 using 3 swizzles (0x101f, 0x081f, 0x041f)!
  ds_swizzle_b32 v8, v7 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8            ; m_tot in every lane!
  ; a_w = (l_w > 0) ? exp2(m_w - m_tot) : 0
  v_sub_f32_e32  v9, v4, v7
  v_exp_f32_e32  v9, v9
  v_mov_b32_e32  v10, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v5
  v_cndmask_b32_e32 v9, v10, v9, vcc_lo ; a_w
  ; Store a_w back to LDS[0x2000 + w*4] (lanes 0..7)
  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s41, vcc_lo
  ds_store_b32   v2, v9
  s_mov_b32      exec_lo, s41
  ; l_tot = sum_{w=0..7} l_w * a_w (3 swizzles!)
  v_mul_f32_e32  v11, v5, v9
  ds_swizzle_b32 v12, v11 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v11, v11, v12         ; l_tot
  v_rcp_f32_e32  v13, v11
  v_mov_b32_e32  v14, 2.0
  v_fma_f32      v14, -v11, v13, v14
  v_mul_f32_e32  v13, v13, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v11
  v_cndmask_b32_e32 v13, v10, v13, vcc_lo
  v_readfirstlane_b32 s60, v13         ; s60 = inv_l
  s_waitcnt      lgkmcnt(0)

  ; Merge all 8 waves' acc_rot (0x0000..) & acc_exact (0x1000..) into wave 0 slot
  s_mov_b32     s42, 0                 ; i_base = 0, 32, 64, 96
.Losf_merge_i:
  v_add_nc_u32_e32  v1, s42, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32     v10, 0             ; acc_rot sum
  v_mov_b32_e32     v11, 0             ; acc_exact sum
  s_mov_b32         s43, 0             ; w = 0..7
.Losf_merge_w:
  v_mov_b32_e32     v3, s43
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v3, 0x2000, v3
  ds_load_b32       v4, v3             ; a_w
  s_lshl_b32        s44, s43, 9        ; w * 512
  v_add_nc_u32_e32  v5, s44, v2
  ds_load_b32       v6, v5
  v_add_nc_u32_e32  v7, 0x1000, v5
  ds_load_b32       v8, v7
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v10, v4, v6, v10
  v_fma_f32         v11, v4, v8, v11
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s43, 8
  s_cbranch_scc1    .Losf_merge_w
  ds_store_b32      v2, v10
  v_add_nc_u32_e32  v7, 0x1000, v2
  ds_store_b32      v7, v11
  s_add_u32         s42, s42, 32
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Losf_merge_i
  s_waitcnt         lgkmcnt(0)

  ; Final R_V^T unrotate (or direct store if rot_v == 0)
  s_cmp_eq_u32  s36, 0
  s_cbranch_scc0 .Losf_unrot_v
  s_mov_b32     s42, 0
.Losf_store_id:
  v_add_nc_u32_e32  v1, s42, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2
  v_add_nc_u32_e32  v4, 0x1000, v2
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v3, v3, v5
  v_mul_f32_e32     v3, s60, v3
  global_store_b32  v2, v3, s[18:19]
  s_add_u32         s42, s42, 32
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Losf_store_id
  s_endpgm

.Losf_unrot_v:
  s_mov_b32     s42, 0
.Losf_uv_col:
  v_add_nc_u32_e32  v1, s42, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_add_nc_u32_e32  v3, 0x1000, v2
  ds_load_b32       v10, v3
  s_waitcnt         lgkmcnt(0)
  s_mov_b32         s38, s12
  s_mov_b32         s39, s13
  s_mov_b32         s40, 0
.Losf_uv_row:
  v_mov_b32_e32     v4, s40
  v_lshlrev_b32_e32 v4, 2, v4
  ds_load_b32       v5, v4
  global_load_b32   v6, v2, s[38:39]
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_fma_f32         v10, v5, v6, v10
  s_add_u32         s38, s38, 512
  s_addc_u32        s39, s39, 0
  s_add_u32         s40, s40, 1
  s_cmp_lt_u32      s40, 128
  s_cbranch_scc1    .Losf_uv_row
  v_mul_f32_e32     v10, s60, v10
  global_store_b32  v2, v10, s[18:19]
  s_add_u32         s42, s42, 32
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Losf_uv_col

.Losf_done:
  s_endpgm
.end_kernel
)ASM";

    // =========================================================================
    // 8. fattn_tq_qjl_decode_d128_f32 (Fast Path: d == 128, packed V, 8 Wave32s = WG 256!)
    //    Register-resident q_rot[4], q_jl[4], acc_mse[4], acc_qjl[4] + VGPR centroids!
    //    ZERO LDS reads/writes inside the n_kv token loop; K & V loads dual-issued!
    //    LDS (8,320 B):
    //      0x0000..0x0fff (4096 B): acc_mse[8][128] (during setup: 0x0000=q_rot, 0x0200=q_jl)
    //      0x1000..0x1fff (4096 B): acc_qjl[8][128]
    //      0x2000..0x203f (  64 B): m_w[8], l_w[8]
    //      0x2040..0x207f (  64 B): rot_m[4], jl_m[4]
    // =========================================================================
    s += R"ASM(
.kernel fattn_tq_qjl_decode_d128_f32
  .workgroup_id x
  .vgprs 64
  .sgprs 64
  .lds 8320
  .kernarg_size 168

  s_load_b64  s[4:5],   s[0:1], 0      ; q_va
  s_load_b64  s[6:7],   s[0:1], 8      ; k_packed_va
  s_load_b64  s[8:9],   s[0:1], 16     ; v_packed_va
  s_load_b64  s[12:13], s[0:1], 32     ; out_va
  s_load_b64  s[14:15], s[0:1], 40     ; duo_va
  s_load_b32  s16,      s[0:1], 56     ; n_kv
  s_load_b32  s18,      s[0:1], 64     ; k_bits (2 or 3)
  s_load_b32  s19,      s[0:1], 68     ; v_bits (2 or 3)
  s_load_b32  s20,      s[0:1], 72     ; k_with_qjl
  s_load_b32  s21,      s[0:1], 76     ; v_with_qjl
  s_load_b32  s22,      s[0:1], 80     ; k_stride
  s_load_b32  s23,      s[0:1], 84     ; v_stride
  s_load_b32  s24,      s[0:1], 88     ; scale_log2e
  s_load_b32  s25,      s[0:1], 92     ; duo_sink
  s_load_b32  s26,      s[0:1], 96     ; duo_window
  s_load_b32  s27,      s[0:1], 100    ; gqa
  s_waitcnt   lgkmcnt(0)

  v_lshrrev_b32_e32 v1, 5, v0
  v_readfirstlane_b32 s28, v1          ; wave (0..7)
  v_and_b32_e32     v0, 31, v0         ; lane (0..31)

  ; hkv = wg_x / gqa
  s_mov_b32     s29, 0
  s_mov_b32     s30, s2
.Ltqf_div:
  s_cmp_lt_u32  s30, s27
  s_cbranch_scc1 .Ltqf_div_ok
  s_sub_u32     s30, s30, s27
  s_add_u32     s29, s29, 1
  s_branch      .Ltqf_div
.Ltqf_div_ok:

  ; Advance q_va, out_va by wg_x * 512
  s_lshl_b32    s31, s2, 9
  s_lshr_b32    s32, s2, 23
  s_add_u32     s4,  s4, s31
  s_addc_u32    s5,  s5, s32
  s_add_u32     s12, s12, s31
  s_addc_u32    s13, s13, s32

  s_cmp_eq_u32  s16, 0
  s_cbranch_scc0 .Ltqf_has_kv
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Ltqf_exit
  v_mov_b32_e32 v2, 0
  v_lshlrev_b32_e32 v1, 4, v0
  global_store_b32 v1, v2, s[12:13]
  v_add_nc_u32_e32 v1, 4, v1
  global_store_b32 v1, v2, s[12:13]
  v_add_nc_u32_e32 v1, 4, v1
  global_store_b32 v1, v2, s[12:13]
  v_add_nc_u32_e32 v1, 4, v1
  global_store_b32 v1, v2, s[12:13]
.Ltqf_exit:
  s_endpgm

.Ltqf_has_kv:
  ; Advance k_packed_va, v_packed_va by hkv * n_kv * stride
  s_mul_i32     s31, s29, s16
  s_mul_i32     s32, s31, s22
  s_mul_hi_u32  s33, s31, s22
  s_add_u32     s6,  s6, s32
  s_addc_u32    s7,  s7, s33
  s_mul_i32     s32, s31, s23
  s_mul_hi_u32  s33, s31, s23
  s_add_u32     s8,  s8, s32
  s_addc_u32    s9,  s9, s33

  ; DuoAttention skip [s35, s36)
  s_mov_b32     s35, s16
  s_mov_b32     s36, s16
  s_or_b32      s37, s14, s15
  s_cmp_eq_u32  s37, 0
  s_cbranch_scc1 .Ltqf_duo_ok
  v_mov_b32_e32 v1, s29
  global_load_u8 v2, v1, s[14:15]
  s_waitcnt     vmcnt(0)
  v_readfirstlane_b32 s37, v2
  s_cmp_eq_u32  s37, 0
  s_cbranch_scc1 .Ltqf_duo_ok
  s_add_u32     s38, s25, s26
  s_cmp_lt_u32  s38, s16
  s_cbranch_scc0 .Ltqf_duo_ok
  s_mov_b32     s35, s25
  s_sub_u32     s36, s16, s26
.Ltqf_duo_ok:

  ; Wave 0 prepares rot_m[0..3], jl_m[0..3], q_rot[0..127] (0x0000), q_jl[0..127] (0x0200)
  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Ltqf_prep_wait

  ; Load rot_m[0..3] (kernarg +104..+119) -> LDS[0x2040..0x204f], jl_m[0..3] (+136..+151) -> LDS[0x2050..0x205f]
  v_cmp_gt_u32_e32 vcc_lo, 4, v0
  s_and_saveexec_b32 s39, vcc_lo
  v_lshlrev_b32_e32 v1, 2, v0
  v_add_nc_u32_e32  v2, 104, v1
  global_load_b32   v3, v2, s[0:1]
  v_add_nc_u32_e32  v4, 136, v1
  global_load_b32   v5, v4, s[0:1]
  s_waitcnt         vmcnt(0)
  v_add_nc_u32_e32  v6, 0x2040, v1
  ds_store_b32      v6, v3
  v_add_nc_u32_e32  v6, 0x2050, v1
  ds_store_b32      v6, v5
  s_mov_b32         exec_lo, s39
  s_waitcnt         lgkmcnt(0)

  ; Load q[0..127] * rot_m -> LDS[0x0000..0x01ff]
  s_mov_b32     s40, 0
.Ltqf_qload:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  global_load_b32   v3, v2, s[4:5]
  v_lshrrev_b32_e32 v4, 5, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2040, v4
  ds_load_b32       v5, v4
  s_waitcnt         vmcnt(0) lgkmcnt(0)
  v_and_b32_e32     v6, 31, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_xor_b32_e32     v7, 0x80000000, v3
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  ds_store_b32      v2, v3
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 128
  s_cbranch_scc1    .Ltqf_qload
  s_waitcnt         lgkmcnt(0)

  ; FWHT #1 on q_rot (d=128)
  s_mov_b32     s42, 1
  s_mov_b32     s43, 0
.Ltqf_fw1_s:
  s_sub_u32     s44, s42, 1
  s_mov_b32     s40, 0
.Ltqf_fw1_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 64
  s_cbranch_scc1    .Ltqf_fw1_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ltqf_fw1_s

  ; Scale q_rot by 1/sqrt(128) = 0.0883883476f (0x3db504f3) and prepare q_jl
  s_mov_b32     s40, 0
.Ltqf_qsc:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v3, v2
  v_lshrrev_b32_e32 v4, 5, v1
  v_lshlrev_b32_e32 v4, 2, v4
  v_add_nc_u32_e32  v4, 0x2050, v4
  ds_load_b32       v5, v4
  s_waitcnt         lgkmcnt(0)
  v_mul_f32_e32     v3, 0x3db504f3, v3
  ds_store_b32      v2, v3
  s_cmp_eq_u32      s20, 0
  s_cbranch_scc1    .Ltqf_qsc_n
  v_and_b32_e32     v6, 31, v1
  v_lshrrev_b32_e32 v5, v6, v5
  v_and_b32_e32     v5, 1, v5
  v_xor_b32_e32     v7, 0x80000000, v3
  v_cmp_ne_u32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v3, v7, v3, vcc_lo
  v_add_nc_u32_e32  v8, 0x200, v2
  ds_store_b32      v8, v3
.Ltqf_qsc_n:
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 128
  s_cbranch_scc1    .Ltqf_qsc
  s_waitcnt         lgkmcnt(0)

  s_cmp_eq_u32  s20, 0
  s_cbranch_scc1 .Ltqf_prep_wait
  s_mov_b32     s42, 1
  s_mov_b32     s43, 0
.Ltqf_fw2_s:
  s_sub_u32     s44, s42, 1
  s_mov_b32     s40, 0
.Ltqf_fw2_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v2, 0x200, v2
  v_add_nc_u32_e32  v3, 0x200, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 64
  s_cbranch_scc1    .Ltqf_fw2_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ltqf_fw2_s

.Ltqf_prep_wait:
  s_barrier
  ; All 8 waves load q_rot[4*lane+0..3] -> v16..v19 and q_jl[4*lane+0..3] -> v20..v23 into VGPRs!
  v_lshlrev_b32_e32 v1, 4, v0
  ds_load_b32   v16, v1
  v_add_nc_u32_e32 v2, 4, v1
  ds_load_b32   v17, v2
  v_add_nc_u32_e32 v3, 8, v1
  ds_load_b32   v18, v3
  v_add_nc_u32_e32 v4, 12, v1
  ds_load_b32   v19, v4
  v_add_nc_u32_e32 v1, 0x200, v1
  ds_load_b32   v20, v1
  v_add_nc_u32_e32 v2, 0x200, v2
  ds_load_b32   v21, v2
  v_add_nc_u32_e32 v3, 0x200, v3
  ds_load_b32   v22, v3
  v_add_nc_u32_e32 v4, 0x200, v4
  ds_load_b32   v23, v4
  s_waitcnt     lgkmcnt(0)
  s_barrier

  ; Zero register-resident accumulators v24..v31
  v_mov_b32_e32 v24, 0
  v_mov_b32_e32 v25, 0
  v_mov_b32_e32 v26, 0
  v_mov_b32_e32 v27, 0
  v_mov_b32_e32 v28, 0
  v_mov_b32_e32 v29, 0
  v_mov_b32_e32 v30, 0
  v_mov_b32_e32 v31, 0

  ; Keep centroids in VGPRs v32..v39 (c2 in v32..v35 if 2b, c3 in v32..v39 if 3b; both K & V same bits in fast path,
  ; or load c2 in v40..v43 and c3 in v32..v39 so mixed k_bits/v_bits works too!)
  v_mov_b32_e32 v40, 0xbfc1555a        ; c2[0] = -1.510418
  v_mov_b32_e32 v41, 0xbee7d25f        ; c2[1] = -0.452780
  v_mov_b32_e32 v42, 0x3ee7d25f        ; c2[2] = +0.452780
  v_mov_b32_e32 v43, 0x3fc1555a        ; c2[3] = +1.510418
  v_mov_b32_e32 v32, 0xc009b988        ; c3[0] = -2.151946
  v_mov_b32_e32 v33, 0xbfac050e        ; c3[1] = -1.343909
  v_mov_b32_e32 v34, 0xbf418987        ; c3[2] = -0.756005
  v_mov_b32_e32 v35, 0xbe7af937        ; c3[3] = -0.245094
  v_mov_b32_e32 v36, 0x3e7af937        ; c3[4] = +0.245094
  v_mov_b32_e32 v37, 0x3f418987        ; c3[5] = +0.756005
  v_mov_b32_e32 v38, 0x3fac050e        ; c3[6] = +1.343909
  v_mov_b32_e32 v39, 0x4009b988        ; c3[7] = +2.151946

  ; Precompute K & V byte offsets per lane (invariant!)
  ; k_idx_off = k_with_qjl ? 4 : 2; k_qjl_off = 4 + (k_bits==2 ? 32 : 48)
  s_lshl_b32    s48, s20, 1
  s_add_u32     s48, s48, 2            ; k_idx_off
  s_mov_b32     s49, 36
  s_cmp_eq_u32  s18, 2
  s_cbranch_scc1 .Ltqf_kq_ok
  s_mov_b32     s49, 52
.Ltqf_kq_ok:
  s_lshl_b32    s50, s21, 1
  s_add_u32     s50, s50, 2            ; v_idx_off
  s_mov_b32     s51, 36
  s_cmp_eq_u32  s19, 2
  s_cbranch_scc1 .Ltqf_vq_ok
  s_mov_b32     s51, 52
.Ltqf_vq_ok:

  ; v44 = lane >> 1 (group g in 0..15), v45 = g * 3, v46 = (lane & 1) * 4 (QJL nibble shift)
  ; v47 = (lane & 1) * 12 (3-bit half shift)
  v_lshrrev_b32_e32 v44, 1, v0
  v_mul_lo_u32      v45, v44, 3
  v_and_b32_e32     v46, 1, v0
  v_lshlrev_b32_e32 v46, 2, v46
  v_mul_lo_u32      v47, v46, 3        ; 0 or 12

  ; Online softmax state: s52 = m_w, s53 = l_w, s54 = t = wave (stride 8)
  s_mov_b32     s52, 0xf1a10000
  s_mov_b32     s53, 0
  s_mov_b32     s54, s28
.Ltqf_tloop:
  s_cmp_lt_u32  s54, s16
  s_cbranch_scc0 .Ltqf_tloop_done

  ; DuoAttention fast skip
  s_cmp_lt_u32  s54, s35
  s_cbranch_scc1 .Ltqf_t_active
  s_cmp_lt_u32  s54, s36
  s_cbranch_scc0 .Ltqf_t_active
  s_cmp_lt_u32  s36, s28
  s_cbranch_scc1 .Ltqf_t_active
  s_sub_u32     s55, s36, s28
  s_add_u32     s55, s55, 7
  s_and_b32     s55, s55, 0xfffffff8
  s_add_u32     s54, s55, s28
  s_cmp_lt_u32  s54, s16
  s_cbranch_scc0 .Ltqf_tloop_done

.Ltqf_t_active:
  ; 2-TOKEN PIPELINED FAST PATH for 2-bit K & V (both t and t+8 outside skip window & < n_kv):
  ; Issues K0+K1+V0+V1 ALL together before ONE single s_waitcnt vmcnt(0)!
  s_cmp_eq_u32  s18, 2
  s_cbranch_scc0 .Ltqf_t1_start
  s_cmp_eq_u32  s19, 2
  s_cbranch_scc0 .Ltqf_t1_start
  s_add_u32     s55, s54, 8
  s_cmp_lt_u32  s55, s16
  s_cbranch_scc0 .Ltqf_t1_start
  ; Also ensure t+8 is not inside DuoAttention skip [s35, s36)
  s_cmp_lt_u32  s55, s35
  s_cbranch_scc1 .Ltqf_u2_go
  s_cmp_ge_u32  s55, s36
  s_cbranch_scc0 .Ltqf_t1_start

.Ltqf_u2_go:
  s_mul_i32     s56, s54, s22
  s_mul_hi_u32  s57, s54, s22
  s_add_u32     s56, s6, s56
  s_addc_u32    s57, s7, s57           ; k_ptr0
  s_mul_i32     s60, s54, s23
  s_mul_hi_u32  s61, s54, s23
  s_add_u32     s60, s8, s60
  s_addc_u32    s61, s9, s61           ; v_ptr0
  s_lshl_b32    s58, s22, 3            ; 8 * k_stride
  s_lshl_b32    s59, s23, 3            ; 8 * v_stride

  ; Issue K0, K1, V0, V1 ALL AT ONCE!
  v_mov_b32_e32 v1, 0
  global_load_u16 v48, v1, s[56:57]    ; hk0
  v_mov_b32_e32 v2, s58
  global_load_u16 v55, v2, s[56:57]    ; hk1
  global_load_u16 v56, v1, s[60:61]    ; hv0
  v_mov_b32_e32 v3, s59
  global_load_u16 v57, v3, s[60:61]    ; hv1
  v_add_nc_u32_e32 v4, s48, v0
  global_load_u8 v5,  v4, s[56:57]     ; kidx0
  v_add_nc_u32_e32 v4, s58, v4
  global_load_u8 v58, v4, s[56:57]     ; kidx1
  v_add_nc_u32_e32 v4, s50, v0
  global_load_u8 v59, v4, s[60:61]     ; vidx0
  v_add_nc_u32_e32 v4, s59, v4
  global_load_u8 v60, v4, s[60:61]     ; vidx1
  s_cmp_eq_u32  s20, 0
  s_cbranch_scc1 .Ltqf_u2_nokq
  v_mov_b32_e32 v1, 2
  global_load_u16 v49, v1, s[56:57]    ; hrk0
  v_add_nc_u32_e32 v2, 2, v2
  global_load_u16 v61, v2, s[56:57]    ; hrk1
  v_add_nc_u32_e32 v4, s49, v44
  global_load_u8 v50, v4, s[56:57]     ; kqjl0
  v_add_nc_u32_e32 v4, s58, v4
  global_load_u8 v62, v4, s[56:57]     ; kqjl1
.Ltqf_u2_nokq:
  s_cmp_eq_u32  s21, 0
  s_cbranch_scc1 .Ltqf_u2_wait
  v_mov_b32_e32 v1, 2
  global_load_u16 v51, v1, s[60:61]    ; hrv0
  v_add_nc_u32_e32 v3, 2, v3
  global_load_u16 v52, v3, s[60:61]    ; hrv1
  v_add_nc_u32_e32 v4, s51, v44
  global_load_u8 v53, v4, s[60:61]     ; vqjl0
  v_add_nc_u32_e32 v4, s59, v4
  global_load_u8 v63, v4, s[60:61]     ; vqjl1
.Ltqf_u2_wait:
  s_waitcnt vmcnt(0)

  ; --- K0 dot -> v10 ---
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_mul_f32_e32 v10, v16, v7
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v10, v17, v7, v10
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v10, v18, v7, v10
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v10, v19, v7, v10
  v_cvt_f32_f16_e32 v48, v48
  v_mul_f32_e32 v10, 0x3db504f3, v10
  v_mul_f32_e32 v10, v48, v10

  ; --- K1 dot -> v12 ---
  v_and_b32_e32 v6, 1, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_mul_f32_e32 v12, v16, v7
  v_lshrrev_b32_e32 v58, 2, v58
  v_and_b32_e32 v6, 1, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v12, v17, v7, v12
  v_lshrrev_b32_e32 v58, 2, v58
  v_and_b32_e32 v6, 1, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v12, v18, v7, v12
  v_lshrrev_b32_e32 v58, 2, v58
  v_and_b32_e32 v6, 1, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v58
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v12, v19, v7, v12
  v_cvt_f32_f16_e32 v55, v55
  v_mul_f32_e32 v12, 0x3db504f3, v12
  v_mul_f32_e32 v12, v55, v12

  s_cmp_eq_u32 s20, 0
  s_cbranch_scc1 .Ltqf_u2_swiz
  ; K0 QJL
  v_lshrrev_b32_e32 v50, v46, v50
  v_xor_b32_e32 v6, 0x80000000, v20
  v_and_b32_e32 v7, 1, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v11, v6, v20, vcc_lo
  v_xor_b32_e32 v6, 0x80000000, v21
  v_and_b32_e32 v7, 2, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v21, vcc_lo
  v_add_f32_e32 v11, v11, v8
  v_xor_b32_e32 v6, 0x80000000, v22
  v_and_b32_e32 v7, 4, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v22, vcc_lo
  v_add_f32_e32 v11, v11, v8
  v_xor_b32_e32 v6, 0x80000000, v23
  v_and_b32_e32 v7, 8, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v23, vcc_lo
  v_add_f32_e32 v11, v11, v8
  v_cvt_f32_f16_e32 v49, v49
  v_mul_f32_e32 v49, v48, v49
  v_mul_f32_e32 v49, 0x3c206c99, v49
  v_fma_f32 v10, v49, v11, v10
  ; K1 QJL
  v_lshrrev_b32_e32 v62, v46, v62
  v_xor_b32_e32 v6, 0x80000000, v20
  v_and_b32_e32 v7, 1, v62
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v11, v6, v20, vcc_lo
  v_xor_b32_e32 v6, 0x80000000, v21
  v_and_b32_e32 v7, 2, v62
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v21, vcc_lo
  v_add_f32_e32 v11, v11, v8
  v_xor_b32_e32 v6, 0x80000000, v22
  v_and_b32_e32 v7, 4, v62
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v22, vcc_lo
  v_add_f32_e32 v11, v11, v8
  v_xor_b32_e32 v6, 0x80000000, v23
  v_and_b32_e32 v7, 8, v62
  v_cmp_ne_u32_e32 vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v23, vcc_lo
  v_add_f32_e32 v11, v11, v8
  v_cvt_f32_f16_e32 v61, v61
  v_mul_f32_e32 v61, v55, v61
  v_mul_f32_e32 v61, 0x3c206c99, v61
  v_fma_f32 v12, v61, v11, v12

.Ltqf_u2_swiz:
  ; Pipelined 2-way swizzle reduce
  ds_swizzle_b32 v1, v10 offset:0x401f
  ds_swizzle_b32 v2, v12 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  ds_swizzle_b32 v1, v10 offset:0x201f
  ds_swizzle_b32 v2, v12 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  ds_swizzle_b32 v1, v10 offset:0x101f
  ds_swizzle_b32 v2, v12 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  ds_swizzle_b32 v1, v10 offset:0x081f
  ds_swizzle_b32 v2, v12 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  ds_swizzle_b32 v1, v10 offset:0x041f
  ds_swizzle_b32 v2, v12 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v10, v10, v1
  v_add_f32_e32 v12, v12, v2
  v_mul_f32_e32 v10, s24, v10          ; sc0
  v_mul_f32_e32 v12, s24, v12          ; sc1

  ; Batched 2-token online softmax
  v_max_f32_e32 v1, v10, v12
  v_mov_b32_e32 v2, s52
  s_and_b32     s55, s53, 0x7fffffff
  s_cmp_eq_u32  s55, 0
  s_cbranch_scc1 .Ltqf_u2_first
  v_max_f32_e32 v3, v2, v1
  v_cmp_lt_f32_e32 vcc_lo, v2, v3
  s_cbranch_vccz .Ltqf_u2_nores
  v_sub_f32_e32 v4, v2, v3
  v_exp_f32_e32 v4, v4
  v_mul_f32_e32 v24, v4, v24
  v_mul_f32_e32 v25, v4, v25
  v_mul_f32_e32 v26, v4, v26
  v_mul_f32_e32 v27, v4, v27
  v_mul_f32_e32 v28, v4, v28
  v_mul_f32_e32 v29, v4, v29
  v_mul_f32_e32 v30, v4, v30
  v_mul_f32_e32 v31, v4, v31
  v_mov_b32_e32 v15, s53
  v_mul_f32_e32 v15, v15, v4
  s_branch      .Ltqf_u2_w
.Ltqf_u2_first:
  v_mov_b32_e32 v3, v1
  v_mov_b32_e32 v15, 0
  s_branch      .Ltqf_u2_w
.Ltqf_u2_nores:
  v_mov_b32_e32 v15, s53
.Ltqf_u2_w:
  v_readfirstlane_b32 s52, v3
  v_sub_f32_e32 v10, v10, v3
  v_sub_f32_e32 v12, v12, v3
  v_exp_f32_e32 v10, v10               ; w0
  v_exp_f32_e32 v12, v12               ; w1
  v_add_f32_e32 v15, v15, v10
  v_add_f32_e32 v15, v15, v12
  v_readfirstlane_b32 s53, v15

  ; Accumulate V0 (v56, v59, v51, v53, w0=v10)
  v_cvt_f32_f16_e32 v56, v56
  v_mul_f32_e32 v56, v10, v56
  v_mul_f32_e32 v54, 0x3db504f3, v56
  v_and_b32_e32 v6, 1, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v24, v54, v7, v24
  v_lshrrev_b32_e32 v59, 2, v59
  v_and_b32_e32 v6, 1, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v25, v54, v7, v25
  v_lshrrev_b32_e32 v59, 2, v59
  v_and_b32_e32 v6, 1, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v26, v54, v7, v26
  v_lshrrev_b32_e32 v59, 2, v59
  v_and_b32_e32 v6, 1, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v59
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v27, v54, v7, v27

  ; Accumulate V1 (v57, v60, v52, v63, w1=v12)
  v_cvt_f32_f16_e32 v57, v57
  v_mul_f32_e32 v57, v12, v57
  v_mul_f32_e32 v54, 0x3db504f3, v57
  v_and_b32_e32 v6, 1, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v24, v54, v7, v24
  v_lshrrev_b32_e32 v60, 2, v60
  v_and_b32_e32 v6, 1, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v25, v54, v7, v25
  v_lshrrev_b32_e32 v60, 2, v60
  v_and_b32_e32 v6, 1, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v26, v54, v7, v26
  v_lshrrev_b32_e32 v60, 2, v60
  v_and_b32_e32 v6, 1, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32 v6, 2, v60
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32 v27, v54, v7, v27

  s_cmp_eq_u32 s21, 0
  s_cbranch_scc1 .Ltqf_u2_next
  ; V0 QJL
  v_cvt_f32_f16_e32 v51, v51
  v_mul_f32_e32 v51, v56, v51
  v_mul_f32_e32 v51, 0x3bcc422a, v51
  v_xor_b32_e32 v54, 0x80000000, v51
  v_lshrrev_b32_e32 v53, v46, v53
  v_and_b32_e32 v6, 1, v53
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v51, vcc_lo
  v_add_f32_e32 v28, v28, v7
  v_and_b32_e32 v6, 2, v53
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v51, vcc_lo
  v_add_f32_e32 v29, v29, v7
  v_and_b32_e32 v6, 4, v53
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v51, vcc_lo
  v_add_f32_e32 v30, v30, v7
  v_and_b32_e32 v6, 8, v53
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v51, vcc_lo
  v_add_f32_e32 v31, v31, v7
  ; V1 QJL
  v_cvt_f32_f16_e32 v52, v52
  v_mul_f32_e32 v52, v57, v52
  v_mul_f32_e32 v52, 0x3bcc422a, v52
  v_xor_b32_e32 v54, 0x80000000, v52
  v_lshrrev_b32_e32 v63, v46, v63
  v_and_b32_e32 v6, 1, v63
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v52, vcc_lo
  v_add_f32_e32 v28, v28, v7
  v_and_b32_e32 v6, 2, v63
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v52, vcc_lo
  v_add_f32_e32 v29, v29, v7
  v_and_b32_e32 v6, 4, v63
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v52, vcc_lo
  v_add_f32_e32 v30, v30, v7
  v_and_b32_e32 v6, 8, v63
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v52, vcc_lo
  v_add_f32_e32 v31, v31, v7

.Ltqf_u2_next:
  s_add_u32     s54, s54, 16
  s_branch      .Ltqf_tloop

.Ltqf_t1_start:
  s_mul_i32     s56, s54, s22
  s_mul_hi_u32  s57, s54, s22
  s_add_u32     s56, s6, s56
  s_addc_u32    s57, s7, s57           ; k_ptr

  ; Load K header + indices + optional QJL in ONE vmcnt(0)!
  v_mov_b32_e32 v1, 0
  global_load_u16 v48, v1, s[56:57]    ; h_norm_k
  s_cmp_eq_u32  s20, 0
  s_cbranch_scc1 .Ltqf_no_kr_ld
  v_mov_b32_e32 v2, 2
  global_load_u16 v49, v2, s[56:57]    ; h_norm_rk
  v_add_nc_u32_e32 v3, s49, v44
  global_load_u8   v50, v3, s[56:57]   ; k_qjl_byte
.Ltqf_no_kr_ld:
  s_cmp_eq_u32  s18, 2
  s_cbranch_scc0 .Ltqf_k3_ld
  ; 2-bit K: 1 coalesced byte per lane!
  v_add_nc_u32_e32 v4, s48, v0
  global_load_u8   v5, v4, s[56:57]
  s_waitcnt        vmcnt(0)
  ; Decode 4 x 2-bit centroids via VGPR mux (ZERO LDS!)
  v_mov_b32_e32    v10, 0
  ; elem 0
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_mul_f32_e32    v10, v16, v7
  ; elem 1
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32        v10, v17, v7, v10
  ; elem 2
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32        v10, v18, v7, v10
  ; elem 3
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32        v10, v19, v7, v10
  s_branch         .Ltqf_k_qjl

.Ltqf_k3_ld:
  v_add_nc_u32_e32 v4, s48, v45
  global_load_u8   v5, v4, s[56:57]
  v_add_nc_u32_e32 v6, 1, v4
  global_load_u8   v7, v6, s[56:57]
  v_add_nc_u32_e32 v6, 2, v4
  global_load_u8   v8, v6, s[56:57]
  s_waitcnt        vmcnt(0)
  v_lshlrev_b32_e32 v7, 8, v7
  v_lshlrev_b32_e32 v8, 16, v8
  v_or_b32_e32     v5, v5, v7
  v_or_b32_e32     v5, v5, v8
  v_lshrrev_b32_e32 v5, v47, v5        ; 12 bits = 4 x 3-bit indices
  v_mov_b32_e32    v10, 0
  ; 4 x 3-bit VGPR 8-to-1 muxes (ZERO LDS!)
  ; elem 0
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_mul_f32_e32 v10, v16, v7
  ; elem 1
  v_lshrrev_b32_e32 v5, 3, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_fma_f32 v10, v17, v7, v10
  ; elem 2
  v_lshrrev_b32_e32 v5, 3, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_fma_f32 v10, v18, v7, v10
  ; elem 3
  v_lshrrev_b32_e32 v5, 3, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_fma_f32 v10, v19, v7, v10

.Ltqf_k_qjl:
  v_cvt_f32_f16_e32 v48, v48           ; norm_k
  v_mul_f32_e32     v10, 0x3db504f3, v10 ; * 1/sqrt(128)
  v_mul_f32_e32     v10, v48, v10
  s_cmp_eq_u32      s20, 0
  s_cbranch_scc1    .Ltqf_k_red
  v_lshrrev_b32_e32 v50, v46, v50      ; 4 QJL bits
  v_xor_b32_e32     v6, 0x80000000, v20
  v_and_b32_e32     v7, 1, v50
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v11, v6, v20, vcc_lo
  v_xor_b32_e32     v6, 0x80000000, v21
  v_and_b32_e32     v7, 2, v50
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v21, vcc_lo
  v_add_f32_e32     v11, v11, v8
  v_xor_b32_e32     v6, 0x80000000, v22
  v_and_b32_e32     v7, 4, v50
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v22, vcc_lo
  v_add_f32_e32     v11, v11, v8
  v_xor_b32_e32     v6, 0x80000000, v23
  v_and_b32_e32     v7, 8, v50
  v_cmp_ne_u32_e32  vcc_lo, 0, v7
  v_cndmask_b32_e32 v8, v6, v23, vcc_lo
  v_add_f32_e32     v11, v11, v8
  v_cvt_f32_f16_e32 v49, v49           ; norm_rk
  v_mul_f32_e32     v49, v48, v49
  ; sqrt(pi/2) / 128 = 0.0097915167f (0x3c206c99)
  v_mul_f32_e32     v49, 0x3c206c99, v49
  v_fma_f32         v10, v49, v11, v10

.Ltqf_k_red:
  ; Pre-issue V loads right BEFORE swizzle reduction to hide V latency!
  s_mul_i32     s56, s54, s23
  s_mul_hi_u32  s57, s54, s23
  s_add_u32     s56, s8, s56
  s_addc_u32    s57, s9, s57           ; v_ptr
  v_mov_b32_e32 v1, 0
  global_load_u16 v48, v1, s[56:57]    ; h_norm_v
  s_cmp_eq_u32  s21, 0
  s_cbranch_scc1 .Ltqf_no_vr_ld
  v_mov_b32_e32 v2, 2
  global_load_u16 v49, v2, s[56:57]
  v_add_nc_u32_e32 v3, s51, v44
  global_load_u8   v50, v3, s[56:57]
.Ltqf_no_vr_ld:
  s_cmp_eq_u32  s19, 2
  s_cbranch_scc0 .Ltqf_v3_pre
  v_add_nc_u32_e32 v4, s50, v0
  global_load_u8   v5, v4, s[56:57]
  s_branch         .Ltqf_do_swiz
.Ltqf_v3_pre:
  v_add_nc_u32_e32 v4, s50, v45
  global_load_u8   v5, v4, s[56:57]
  v_add_nc_u32_e32 v6, 1, v4
  global_load_u8   v51, v6, s[56:57]
  v_add_nc_u32_e32 v6, 2, v4
  global_load_u8   v52, v6, s[56:57]

.Ltqf_do_swiz:
  ds_swizzle_b32 v12, v10 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v12
  ds_swizzle_b32 v12, v10 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v12
  ds_swizzle_b32 v12, v10 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v12
  ds_swizzle_b32 v12, v10 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v12
  ds_swizzle_b32 v12, v10 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v10, v10, v12
  v_mul_f32_e32  v10, s24, v10
  v_readfirstlane_b32 s59, v10

  ; Online softmax update -> w in s60
  s_and_b32      s55, s53, 0x7fffffff
  s_cmp_eq_u32   s55, 0
  s_cbranch_scc0 .Ltqf_sm_nf
  s_mov_b32      s52, s59
  s_mov_b32      s53, 0x3f800000
  s_mov_b32      s60, 0x3f800000
  s_branch       .Ltqf_v_wait
.Ltqf_sm_nf:
  v_mov_b32_e32  v12, s52
  v_mov_b32_e32  v13, s59
  v_cmp_lt_f32_e32 vcc_lo, v12, v13
  s_cbranch_vccnz .Ltqf_sm_newmax
  v_sub_f32_e32  v14, v13, v12
  v_exp_f32_e32  v14, v14
  v_readfirstlane_b32 s60, v14
  v_mov_b32_e32  v15, s53
  v_add_f32_e32  v15, v15, v14
  v_readfirstlane_b32 s53, v15
  s_branch       .Ltqf_v_wait
.Ltqf_sm_newmax:
  v_sub_f32_e32  v14, v12, v13
  v_exp_f32_e32  v14, v14
  v_mov_b32_e32  v15, s53
  v_mov_b32_e32  v11, 1.0
  v_fma_f32      v15, v15, v14, v11
  v_readfirstlane_b32 s53, v15
  s_mov_b32      s52, s59
  s_mov_b32      s60, 0x3f800000
  v_mul_f32_e32  v24, v14, v24
  v_mul_f32_e32  v25, v14, v25
  v_mul_f32_e32  v26, v14, v26
  v_mul_f32_e32  v27, v14, v27
  v_mul_f32_e32  v28, v14, v28
  v_mul_f32_e32  v29, v14, v29
  v_mul_f32_e32  v30, v14, v30
  v_mul_f32_e32  v31, v14, v31

.Ltqf_v_wait:
  s_waitcnt      vmcnt(0)
  v_cvt_f32_f16_e32 v48, v48           ; norm_v
  v_mul_f32_e32  v48, s60, v48         ; w * norm_v
  v_mul_f32_e32  v53, 0x3db504f3, v48  ; w * norm_v / sqrt(128)
  s_cmp_eq_u32   s19, 2
  s_cbranch_scc0 .Ltqf_v3_acc

  ; 2-bit V VGPR mux -> acc_mse (v24..v27)
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32        v24, v53, v7, v24
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32        v25, v53, v7, v25
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32        v26, v53, v7, v26
  v_lshrrev_b32_e32 v5, 2, v5
  v_and_b32_e32    v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v40, v41, vcc_lo
  v_cndmask_b32_e32 v8, v42, v43, vcc_lo
  v_and_b32_e32    v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_fma_f32        v27, v53, v7, v27
  s_branch         .Ltqf_vqjl_acc

.Ltqf_v3_acc:
  v_lshlrev_b32_e32 v51, 8, v51
  v_lshlrev_b32_e32 v52, 16, v52
  v_or_b32_e32     v5, v5, v51
  v_or_b32_e32     v5, v5, v52
  v_lshrrev_b32_e32 v5, v47, v5
  ; elem 0
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_fma_f32 v24, v53, v7, v24
  ; elem 1
  v_lshrrev_b32_e32 v5, 3, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_fma_f32 v25, v53, v7, v25
  ; elem 2
  v_lshrrev_b32_e32 v5, 3, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_fma_f32 v26, v53, v7, v26
  ; elem 3
  v_lshrrev_b32_e32 v5, 3, v5
  v_and_b32_e32 v6, 1, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v32, v33, vcc_lo
  v_cndmask_b32_e32 v8, v34, v35, vcc_lo
  v_cndmask_b32_e32 v9, v36, v37, vcc_lo
  v_cndmask_b32_e32 v11, v38, v39, vcc_lo
  v_and_b32_e32 v6, 2, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v8, vcc_lo
  v_cndmask_b32_e32 v9, v9, v11, vcc_lo
  v_and_b32_e32 v6, 4, v5
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v7, v9, vcc_lo
  v_fma_f32 v27, v53, v7, v27

.Ltqf_vqjl_acc:
  s_cmp_eq_u32   s21, 0
  s_cbranch_scc1 .Ltqf_t_next
  v_cvt_f32_f16_e32 v49, v49           ; norm_rv
  v_mul_f32_e32  v49, v48, v49         ; w * norm_v * norm_rv
  ; sqrt(2/pi) / 128 = 0.0062334731f (0x3bcc422a)
  v_mul_f32_e32  v49, 0x3bcc422a, v49
  v_xor_b32_e32  v54, 0x80000000, v49  ; -r_sc
  v_lshrrev_b32_e32 v50, v46, v50
  v_and_b32_e32  v6, 1, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v49, vcc_lo
  v_add_f32_e32  v28, v28, v7
  v_and_b32_e32  v6, 2, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v49, vcc_lo
  v_add_f32_e32  v29, v29, v7
  v_and_b32_e32  v6, 4, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v49, vcc_lo
  v_add_f32_e32  v30, v30, v7
  v_and_b32_e32  v6, 8, v50
  v_cmp_ne_u32_e32 vcc_lo, 0, v6
  v_cndmask_b32_e32 v7, v54, v49, vcc_lo
  v_add_f32_e32  v31, v31, v7

.Ltqf_t_next:
  s_add_u32     s54, s54, 8
  s_branch      .Ltqf_tloop

.Ltqf_tloop_done:
  ; Spill all 8 waves' acc_mse -> 0x0000..0x0fff, acc_qjl -> 0x1000..0x1fff, (m_w,l_w) -> 0x2000..
  s_lshl_b32        s40, s28, 9
  v_lshlrev_b32_e32 v1, 4, v0
  v_add_nc_u32_e32  v2, s40, v1
  ds_store_b32      v2, v24
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v25
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v26
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v27
  v_add_nc_u32_e32  v2, s40, v1
  v_add_nc_u32_e32  v2, 0x1000, v2
  ds_store_b32      v2, v28
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v29
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v30
  v_add_nc_u32_e32  v2, 4, v2
  ds_store_b32      v2, v31
  v_cmp_eq_u32_e32  vcc_lo, 0, v0
  s_and_saveexec_b32 s41, vcc_lo
  v_mov_b32_e32     v3, s28
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v4, 0x2000, v3
  v_mov_b32_e32     v5, s52
  ds_store_b32      v4, v5
  v_add_nc_u32_e32  v4, 0x2020, v3
  v_mov_b32_e32     v5, s53
  ds_store_b32      v4, v5
  s_mov_b32         exec_lo, s41
  s_waitcnt         lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32  s28, 0
  s_cbranch_scc0 .Ltqf_done

  ; Wave 0 merges 8 waves using 3-step swizzle over lanes 0..7
  v_and_b32_e32     v1, 7, v0
  v_lshlrev_b32_e32 v1, 2, v1
  v_add_nc_u32_e32  v2, 0x2000, v1
  v_add_nc_u32_e32  v3, 0x2020, v1
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_mov_b32_e32     v6, 0xf1a10000
  v_cmp_lt_f32_e32  vcc_lo, 0, v5
  v_cndmask_b32_e32 v7, v6, v4, vcc_lo
  ds_swizzle_b32 v8, v7 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  ds_swizzle_b32 v8, v7 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32  v7, v7, v8
  v_sub_f32_e32  v9, v4, v7
  v_exp_f32_e32  v9, v9
  v_mov_b32_e32  v10, 0
  v_cmp_lt_f32_e32 vcc_lo, 0, v5
  v_cndmask_b32_e32 v9, v10, v9, vcc_lo
  v_cmp_gt_u32_e32 vcc_lo, 8, v0
  s_and_saveexec_b32 s41, vcc_lo
  ds_store_b32   v2, v9
  s_mov_b32      exec_lo, s41
  v_mul_f32_e32  v11, v5, v9
  ds_swizzle_b32 v12, v11 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v11, v11, v12
  ds_swizzle_b32 v12, v11 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32  v11, v11, v12
  v_rcp_f32_e32  v13, v11
  v_mov_b32_e32  v14, 2.0
  v_fma_f32      v14, -v11, v13, v14
  v_mul_f32_e32  v13, v13, v14
  v_cmp_lt_f32_e32 vcc_lo, 0, v11
  v_cndmask_b32_e32 v13, v10, v13, vcc_lo
  v_readfirstlane_b32 s60, v13         ; inv_l
  s_waitcnt      lgkmcnt(0)

  ; Merge acc_mse[0..7] -> 0x0000 and acc_qjl[0..7] -> 0x1000
  s_mov_b32     s42, 0
.Ltqf_merge_i:
  v_add_nc_u32_e32  v1, s42, v0
  v_lshlrev_b32_e32 v2, 2, v1
  v_mov_b32_e32     v10, 0
  v_mov_b32_e32     v11, 0
  s_mov_b32         s43, 0
.Ltqf_merge_w:
  v_mov_b32_e32     v3, s43
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v3, 0x2000, v3
  ds_load_b32       v4, v3
  s_lshl_b32        s44, s43, 9
  v_add_nc_u32_e32  v5, s44, v2
  ds_load_b32       v6, v5
  v_add_nc_u32_e32  v7, 0x1000, v5
  ds_load_b32       v8, v7
  s_waitcnt         lgkmcnt(0)
  v_fma_f32         v10, v4, v6, v10
  v_fma_f32         v11, v4, v8, v11
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s43, 8
  s_cbranch_scc1    .Ltqf_merge_w
  ds_store_b32      v2, v10
  v_add_nc_u32_e32  v7, 0x1000, v2
  ds_store_b32      v7, v11
  s_add_u32         s42, s42, 32
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ltqf_merge_i
  s_waitcnt         lgkmcnt(0)

  ; Optional JL adjoint on 0x1000..0x11ff -> add to 0x0000..0x01ff
  s_cmp_eq_u32  s21, 0
  s_cbranch_scc1 .Ltqf_final_fwht
  s_mov_b32     s42, 1
  s_mov_b32     s43, 0
.Ltqf_jla_s:
  s_sub_u32     s44, s42, 1
  s_mov_b32     s40, 0
.Ltqf_jla_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  v_add_nc_u32_e32  v2, 0x1000, v2
  v_add_nc_u32_e32  v3, 0x1000, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 64
  s_cbranch_scc1    .Ltqf_jla_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ltqf_jla_s

  s_mov_b32     s40, 0
.Ltqf_jl_add:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v5, v2
  v_add_nc_u32_e32  v4, 0x1000, v2
  ds_load_b32       v6, v4
  v_lshrrev_b32_e32 v7, 5, v1
  v_lshlrev_b32_e32 v7, 2, v7
  v_add_nc_u32_e32  v7, 0x2050, v7
  ds_load_b32       v8, v7
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v9, 31, v1
  v_lshrrev_b32_e32 v8, v9, v8
  v_and_b32_e32     v8, 1, v8
  v_xor_b32_e32     v10, 0x80000000, v6
  v_cmp_ne_u32_e32  vcc_lo, 0, v8
  v_cndmask_b32_e32 v6, v10, v6, vcc_lo
  v_add_f32_e32     v5, v5, v6
  ds_store_b32      v2, v5
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 128
  s_cbranch_scc1    .Ltqf_jl_add
  s_waitcnt         lgkmcnt(0)

.Ltqf_final_fwht:
  s_mov_b32     s42, 1
  s_mov_b32     s43, 0
.Ltqf_vfw_s:
  s_sub_u32     s44, s42, 1
  s_mov_b32     s40, 0
.Ltqf_vfw_p:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshrrev_b32_e32 v2, s43, v1
  v_and_b32_e32     v3, s44, v1
  v_lshlrev_b32_e32 v2, s43, v2
  v_lshlrev_b32_e32 v2, 1, v2
  v_add_nc_u32_e32  v2, v2, v3
  v_add_nc_u32_e32  v3, s42, v2
  v_lshlrev_b32_e32 v2, 2, v2
  v_lshlrev_b32_e32 v3, 2, v3
  ds_load_b32       v4, v2
  ds_load_b32       v5, v3
  s_waitcnt         lgkmcnt(0)
  v_add_f32_e32     v6, v4, v5
  v_sub_f32_e32     v7, v4, v5
  ds_store_b32      v2, v6
  ds_store_b32      v3, v7
  s_waitcnt         lgkmcnt(0)
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 64
  s_cbranch_scc1    .Ltqf_vfw_p
  s_lshl_b32        s42, s42, 1
  s_add_u32         s43, s43, 1
  s_cmp_lt_u32      s42, 128
  s_cbranch_scc1    .Ltqf_vfw_s

  ; final_scale = (1/sqrt(128)) * inv_l -> s61
  v_mov_b32_e32     v1, 0x3db504f3
  v_mul_f32_e32     v1, s60, v1
  v_readfirstlane_b32 s61, v1
  s_mov_b32         s40, 0
.Ltqf_vstore:
  v_add_nc_u32_e32  v1, s40, v0
  v_lshlrev_b32_e32 v2, 2, v1
  ds_load_b32       v4, v2
  v_lshrrev_b32_e32 v5, 5, v1
  v_lshlrev_b32_e32 v5, 2, v5
  v_add_nc_u32_e32  v5, 0x2040, v5
  ds_load_b32       v6, v5
  s_waitcnt         lgkmcnt(0)
  v_and_b32_e32     v7, 31, v1
  v_lshrrev_b32_e32 v6, v7, v6
  v_and_b32_e32     v6, 1, v6
  v_mul_f32_e32     v4, s61, v4
  v_xor_b32_e32     v8, 0x80000000, v4
  v_cmp_ne_u32_e32  vcc_lo, 0, v6
  v_cndmask_b32_e32 v4, v8, v4, vcc_lo
  global_store_b32  v2, v4, s[12:13]
  s_add_u32         s40, s40, 32
  s_cmp_lt_u32      s40, 128
  s_cbranch_scc1    .Ltqf_vstore

.Ltqf_done:
  s_endpgm
.end_kernel
)ASM";
}

} // namespace ggml_kiln
